import pandas as pd
import seaborn as sns
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.cm as cm  
from community import community_louvain 
from data_preprocessing import correlation_matrix



#### CRÉATION DU GRAPHE À PARTIR DE LA MATRICE DE CORRÉLATION ####

def build_graph(correlation_matrix, threshold):
    """
    Construit un graphe à partir de la matrice de corrélation,
    en filtrant les coefficients inférieurs au seuil.
    """
    strong_correlation_matrix = correlation_matrix.where(np.abs(correlation_matrix) >= threshold, 0)
    
    G = nx.Graph()
    
    # ajout des nœuds (genres bactériens)
    for genus in strong_correlation_matrix.index:
        G.add_node(genus)
    
    # ajout des arêtes pondérées
    for i, genus1 in enumerate(strong_correlation_matrix.index):
        for j, genus2 in enumerate(strong_correlation_matrix.index):
            if i < j:  # éviter doublons et boucles
                coeff = strong_correlation_matrix.iloc[i, j]
                if coeff != 0 and abs(coeff) >= threshold:
                    G.add_edge(genus1, genus2, weight=coeff, original_corr=coeff)
    
    print(f"Seuil utilisé : {threshold}")
    print(f"Nombre de nœuds : {G.number_of_nodes()}")
    print(f"Nombre d'arêtes : {G.number_of_edges()}")
    
    return G

def analyze_graph_density(G, threshold):
    """
    Analyse la densité du graphe et avertit l'utilisateur
    si celui-ci est trop vide ou trop dense.
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    
    if n_edges == 0:
        print("Graphe vide : aucune arête créée avec ce seuil.")
        print("Recommandation : essayez un seuil plus bas (ex: 30% à 50%).")
        return False
    
    max_possible_edges = n_nodes * (n_nodes - 1) / 2
    density = n_edges / max_possible_edges if max_possible_edges > 0 else 0
    
    print(f"Densité du graphe : {density:.4f}")
    
    if density < 0.01:
        print("Attention : graphe très peu connecté (sparse).")
    elif density > 0.3:
        print("Attention : graphe très dense.")
    
    return True


# === INTERACTION UTILISATEUR ===
print("\n" + "="*60)
print("CONFIGURATION DU SEUIL DE CORRÉLATION")
print("="*60)

# saisie utilisateur (en pourcentage)
try:
    user_input = float(input("\nEntrez le seuil de corrélation en pourcentage (ex: 70 pour 70%) : "))
    if user_input <= 0 or user_input >= 100:
        raise ValueError("Le pourcentage doit être compris entre 1 et 99.")
    
    user_threshold = user_input / 100.0
    print(f"Seuil choisi : {user_threshold} (soit {user_input}%)")
    
    # construction et analyse du graphe
    G = build_graph(correlation_matrix, user_threshold)
    if not analyze_graph_density(G, user_threshold):
        print("Arrêt du programme (graphe non exploitable).")
        exit()
        
except ValueError as e:
    print(f"Erreur : {e}")
    exit()


# === DÉTECTION DES COMMUNAUTÉS AVEC LOUVAIN ===
try:
    print("\n" + "="*60)
    print("DÉTECTION DES COMMUNAUTÉS (ALGORITHME DE LOUVAIN)")
    print("="*60)
    
    partition = community_louvain.best_partition(G, weight='weight', random_state=42)
    
    # annotation des communautés dans le graphe
    for node in G.nodes():
        G.nodes[node]['community'] = partition[node]

    communities = set(partition.values())
    print(f"Nombre de communautés détectées : {len(communities)}")

    # tailles des communautés
    community_sizes = {}
    for comm_id in communities:
        size = sum(1 for node in partition if partition[node] == comm_id)
        community_sizes[comm_id] = size

    print("\nTaille des communautés :")
    for comm_id, size in sorted(community_sizes.items(), key=lambda x: x[1], reverse=True):
        print(f"   - Communauté {comm_id}: {size} genres")

    # Visualisation (si graphe pas trop grand)
    if G.number_of_nodes() < 100:
        print("\nGénération de la visualisation du graphe...")
        plt.figure(figsize=(16, 12))
        pos = nx.spring_layout(G, k=1, iterations=50, weight='weight', seed=42)
        cmap = cm.get_cmap('tab20', len(communities))
        
        nx.draw_networkx_nodes(
            G, pos, 
            node_color=[partition[node] for node in G.nodes()],
            node_size=50, cmap=cmap, alpha=0.8
        )
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        nx.draw_networkx_edges(G, pos, edgelist=edges, width=1, alpha=0.2,
                               edge_color=weights, edge_cmap=plt.cm.RdBu_r)
        
        degrees = dict(G.degree())
        important_nodes = [node for node, degree in degrees.items() 
                           if degree > np.percentile(list(degrees.values()), 75)]
        labels = {node: node for node in important_nodes}
        nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight='bold')
        
        plt.title(f'Réseau de corrélation des genres bactériens\n{len(communities)} communautés (seuil: {user_threshold})')
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    else:
        print("Graphe trop grand, affichage simplifié des 50 nœuds les plus connectés...")
        degrees = dict(G.degree())
        top_nodes = sorted(degrees, key=lambda x: degrees[x], reverse=True)[:50]
        subG = G.subgraph(top_nodes)
        pos = nx.spring_layout(subG, k=1, iterations=50, weight='weight', seed=42)
        nx.draw(subG, pos, with_labels=True, node_size=50)
        plt.show()

except ValueError as e:
    print(f"Erreur : {e}")
    exit()

    """
    # Heatmap organisée par communautés
    print("\nGénération de la heatmap des communautés...")
    genres_ordered = sorted(partition.keys(), key=lambda x: partition[x])
    correlation_ordered = correlation_matrix.loc[genres_ordered, genres_ordered]

    plt.figure(figsize=(15, 14))
    sns.heatmap(correlation_ordered, cmap='RdBu_r', center=0, square=True,
                xticklabels=False, yticklabels=False, cbar_kws={'shrink': 0.8})

    current_comm = partition[genres_ordered[0]]
    for i, genus in enumerate(genres_ordered):
        if partition[genus] != current_comm:
            plt.axhline(y=i, color='black', linewidth=0.5)
            plt.axvline(x=i, color='black', linewidth=0.5)
            current_comm = partition[genus]

    plt.title(f'Matrice de corrélation organisée par communautés\n{len(communities)} communautés (seuil: {user_threshold})')
    plt.tight_layout()
    plt.show()

    # sauvegarde des résultats
    print("\nSauvegarde des résultats...")
    results_df = pd.DataFrame({
        'Genus': list(partition.keys()),
        'Community': list(partition.values())
    })
    results_df['Degree'] = results_df['Genus'].apply(lambda x: G.degree(x) if x in G.nodes() else 0)
    results_df['Betweenness'] = results_df['Genus'].apply(
        lambda x: nx.betweenness_centrality(G).get(x, 0) if x in G.nodes() else 0
    )
    results_df.to_csv('../results/community_detection_results.csv', index=False)
    print("Résultats sauvegardés dans 'community_detection_results.csv'")
    
except Exception as e:
    print(f"Erreur lors de l'exécution de Louvain : {e}")
    exit()
    """