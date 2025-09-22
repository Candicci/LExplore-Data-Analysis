import pandas as pd
import seaborn as sns
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.cm as cm  
from community import community_louvain 

from data_preprocessing import correlation_matrix


print("Dimensions de la matrice de corrélation :", correlation_matrix.shape)
print("Type de corrélation utilisé : Spearman")  


#### CRÉATION DU GRAPHE À PARTIR DE VOTRE MATRICE DE CORRÉLATION ####

G = nx.Graph() # variable globale

def build_graph(correlation_matrix, threshold):

    # we filter the weakest correlations under a threshold to avoid having a too densed graph
    strong_correlation_matrix = correlation_matrix.where(np.abs(correlation_matrix) >= threshold, 0)
    # use of absolute value to treat both positive and negative coefficitients the same way

    G = nx.Graph()
    
    # add the nodes (genres de bactéries)
    for genus in strong_correlation_matrix.index:
        G.add_node(genus)
    
    # build the edges from the correlation matrix 
    edge_count = 0
    for i, genus1 in enumerate(strong_correlation_matrix.index):
        for j, genus2 in enumerate(strong_correlation_matrix.index):
            if i < j:  # Éviter les doublons et les boucles
                coeff = strong_correlation_matrix.iloc[i, j]
                if coeff != 0 and abs(coeff) >= threshold:
                    G.add_edge(genus1, genus2, weight=coeff, original_corr=coeff)
                    edge_count += 1
    
    print(f"Seuil utilisé : {threshold}")
    print(f"Nombre de nœuds dans le graphe G : {G.number_of_nodes()}")
    print(f"Nombre d'arêtes créées : {G.number_of_edges()}")
    
    # check if the graph G isn't empty
    if G.number_of_edges() == 0:
        print(f"ATTENTION : Aucune arête créée avec un seuil de {threshold}.")
        return G
    
    # Statistiques supplémentaires
    correlations = [data['original_corr'] for u, v, data in G.edges(data=True)]
    positive_edges = sum(1 for corr in correlations if corr > 0)
    negative_edges = sum(1 for corr in correlations if corr < 0)
    
    print(f"Arêtes positives (co-occurrence) : {positive_edges}")
    print(f"Arêtes négatives (exclusion) : {negative_edges}")
    print(f"Corrélation moyenne : {np.mean(correlations):.3f}")
    print(f"Corrélation max : {np.max(correlations):.3f}")
    print(f"Corrélation min : {np.min(correlations):.3f}")
    
    return G

# 3. Appliquer l'algorithme de Louvain pour détecter les communautés
try:
    partition = community_louvain.best_partition(G, weight='weight', random_state=42)
    
    # Ajouter l'information de communauté aux nœuds du graphe
    for node in G.nodes():
        G.nodes[node]['community'] = partition[node]

    # 4. Analyser les résultats des communautés
    communities = set(partition.values())
    print(f"Nombre de communautés détectées : {len(communities)}")

    # Afficher la taille de chaque communauté
    community_sizes = {}
    for community_id in communities:
        size = sum(1 for node in partition if partition[node] == community_id)
        community_sizes[community_id] = size

    print("Taille des communautés :")
    for comm_id, size in sorted(community_sizes.items(), key=lambda x: x[1], reverse=True):
        print(f"Communauté {comm_id}: {size} genres")

    # Graph visualization with the communities
    if G.number_of_nodes() < 100:  # Visualisation seulement pour les graphes de taille raisonnable
        plt.figure(figsize=(16, 12))
        pos = nx.spring_layout(G, k=1, iterations=50, weight='weight', seed=42)
        cmap = cm.get_cmap('tab20', len(communities))
        
        nx.draw_networkx_nodes(G, pos, 
                             node_color=[partition[node] for node in G.nodes()],
                             node_size=50, 
                             cmap=cmap,
                             alpha=0.8)
        
        if G.number_of_edges() > 0:
            edges = G.edges()
            weights = [G[u][v]['weight'] for u, v in edges]
            nx.draw_networkx_edges(G, pos, 
                                 edgelist=edges,
                                 width=1, 
                                 alpha=0.2,
                                 edge_color=weights,
                                 edge_cmap=plt.cm.RdBu_r)
        
        # Labels seulement pour les nœuds importants
        degrees = dict(G.degree())
        if degrees:  # Vérifier que le dictionnaire n'est pas vide
            important_nodes = [node for node, degree in degrees.items() if degree > np.percentile(list(degrees.values()), 75)]
            labels = {node: node for node in important_nodes}
            nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold')
        
        plt.title(f'Réseau de corrélation des genres bactériens\n{len(communities)} communautés détectées (seuil: {threshold})')
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    else:
        print("Graphe trop grand pour la visualisation standard. Utilisation de la heatmap uniquement.")

   
    # 9. Sauvegarder les résultats
    results_df = pd.DataFrame({
        'Genus': list(partition.keys()),
        'Community': list(partition.values())
    })

    # Ajouter des métriques supplémentaires
    results_df['Degree'] = results_df['Genus'].apply(lambda x: G.degree(x) if x in G.nodes() else 0)
    results_df['Betweenness'] = results_df['Genus'].apply(
        lambda x: nx.betweenness_centrality(G).get(x, 0) if x in G.nodes() else 0
    )
