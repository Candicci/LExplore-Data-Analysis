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
    correlation_matrix[correlation_matrix < 0] = 0 # virer toutes les corrélations négatives
    strong_correlation_matrix = correlation_matrix.where(correlation_matrix >= threshold, 0)
    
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
    
    #print(f"Seuil utilisé : {threshold}")
    #print(f"Nombre de nœuds : {G.number_of_nodes()}")
    #print(f"Nombre d'arêtes : {G.number_of_edges()}")
    
    return G

def analyze_graph_density(G, threshold):
    """
    Analyse la densité du graphe et avertit l'utilisateur
    si celui-ci est trop dense.
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    
    max_possible_edges = n_nodes * (n_nodes - 1) / 2
    density = n_edges / max_possible_edges if max_possible_edges > 0 else 0
    
    print(f"Densité du graphe : {density:.4f}")
    
    if density < 0.01:
        print("Attention : graphe très peu connecté (sparse).")
    elif density > 0.3:
        print("Attention : graphe très dense.")
    
    return True

def visualize_network(G, partition, threshold):
    """
    Visualise le réseau avec couleurs par communauté et tailles proportionnelles
    """
    # === NOUVEAU : FILTRAGE DES COMMUNAUTÉS ===
    from collections import Counter
    community_sizes = Counter(partition.values())
    
    # Demander à l'utilisateur combien de communautés afficher
    print(f"\n{len(community_sizes)} communautés détectées au total")
    user_comm_input = input("Combien de plus grandes communautés voulez-vous afficher ? (recommandé: 10-20) : ")
    n_comm_to_show = int(user_comm_input) if user_comm_input else 15
    
    # Sélectionner les N plus grandes communautés
    top_communities = [comm_id for comm_id, _ in community_sizes.most_common(n_comm_to_show)]
    
    # Créer un sous-graphe avec seulement ces communautés
    nodes_to_keep = [node for node in G.nodes() if partition[node] in top_communities]
    G_filtered = G.subgraph(nodes_to_keep)
    partition_filtered = {node: partition[node] for node in nodes_to_keep}
    
    # Renommer les communautés pour plus de clarté
    comm_renaming = {old_id: f"Com{i+1}" for i, old_id in enumerate(top_communities)}
    partition_renamed = {node: comm_renaming[comm_id] for node, comm_id in partition_filtered.items()}
    
    communities = set(partition_renamed.values())
    # === FIN DU FILTRAGE ===
    
    print(f"\nVisualisation du réseau :")
    print(f"- {G_filtered.number_of_nodes()} nœuds, {G_filtered.number_of_edges()} arêtes")
    print(f"- {len(communities)} communautés affichées (sur {len(community_sizes)} total)")
    
    # Calcul des degrés pour la taille des nœuds
    degrees = dict(G_filtered.degree())
    
    # Figure adaptative
    if G_filtered.number_of_nodes() < 50:
        figsize = (20, 16)
        k_value = 4
        base_node_size = 100
    elif G_filtered.number_of_nodes() < 100:
        figsize = (24, 20)
        k_value = 5
        base_node_size = 80
    else:
        figsize = (28, 22)
        k_value = 6
        base_node_size = 60
    
    plt.figure(figsize=figsize)
    
    # Layout avec espacement adaptatif
    pos = nx.spring_layout(G_filtered, k=k_value, iterations=200, weight='weight', seed=42)
    
    # Palette de couleurs pour les communautés
    cmap = plt.cm.get_cmap('tab20', len(communities))
    
    # 1. Dessiner les arêtes
    edges = G_filtered.edges()
    weights = [G_filtered[u][v]['weight'] for u, v in edges]
    nx.draw_networkx_edges(
        G_filtered, pos, edgelist=edges, 
        width=0.5, alpha=0.1,
        edge_color=weights, edge_cmap=plt.cm.RdBu_r
    )
    
    # 2. Dessiner les nœuds avec tailles proportionnelles au degré
    node_sizes = [base_node_size + degrees[node] * 8 for node in G_filtered.nodes()]
    
    # Convertir les noms de communauté en indices numériques pour la colormap
    comm_names = sorted(communities)
    node_colors = [comm_names.index(partition_renamed[node]) for node in G_filtered.nodes()]
    
    nodes = nx.draw_networkx_nodes(
        G_filtered, pos,
        node_color=node_colors,
        node_size=node_sizes,
        cmap=cmap,
        alpha=0.9,
        edgecolors='black',
        linewidths=0.5
    )
    
    # 3. Étiquetage des nœuds les plus importants
    print("\n" + "="*60)
    print("ÉTIQUETAGE DES NOEUDS LES PLUS CONNECTÉS")
    print("="*60)
    user_input = input("Entrez le nombre de genres que vous voulez étiquetter: ")
    top_n = int(user_input) if user_input else 15
    
    # Trier les nœuds par degré décroissant
    top_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:top_n]
    important_nodes = [node for node, degree in top_nodes]
    labels = {node: node for node in important_nodes}
    font_size = 9
    print(f"Étiquetage des {len(important_nodes)} nœuds les plus connectés")

    nx.draw_networkx_labels(
        G_filtered, pos, labels,
        font_size=font_size,
        font_weight='bold',
        bbox=dict(
            boxstyle='round,pad=0.3',
            facecolor='white',
            alpha=0.9,
            edgecolor='lightgray'
        )
    )
    
    # 4. Légende avec les nouveaux noms de communauté
    from matplotlib.patches import Patch
    legend_elements = []
    
    # Calculer la taille de chaque communauté affichée
    comm_sizes_filtered = Counter(partition_renamed.values())
    
    for i, comm_name in enumerate(comm_names):
        color = cmap(i)
        size = comm_sizes_filtered[comm_name]
        legend_elements.append(
            Patch(facecolor=color, label=f'{comm_name} ({size} nœuds)', alpha=0.8)
        )
    
    # Ajouter une entrée pour les communautés non affichées
    total_hidden = len(community_sizes) - n_comm_to_show
    if total_hidden > 0:
        hidden_nodes = sum(size for comm_id, size in community_sizes.items() 
                          if comm_id not in top_communities)
        legend_elements.append(
            Patch(facecolor='lightgray', 
                  label=f'Autres ({total_hidden} comm., {hidden_nodes} nœuds)', 
                  alpha=0.6)
        )
    
    plt.legend(handles=legend_elements, loc='upper right', 
               bbox_to_anchor=(1.15, 1), fontsize=9)
    
    # 5. Titre informatif
    plt.title(
        f'Réseau de corrélation des genres bactériens\n'
        f'{len(communities)} plus grandes communautés | {G_filtered.number_of_nodes()} nœuds | {G_filtered.number_of_edges()} arêtes | Seuil: {threshold}',
        fontsize=14, pad=25
    )
    
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
    # 6. Statistiques détaillées
    print(f"\n--- STATISTIQUES DÉTAILLÉES ---")
    print(f"Degré moyen: {np.mean(list(degrees.values())):.2f}")
    print(f"Degré max: {max(degrees.values())}")
    print(f"Densité: {nx.density(G_filtered):.4f}")
    
    # Top 5 des nœuds les plus connectés avec leurs nouvelles communautés
    top_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:5]
    print(f"\nTop 5 des genres les plus connectés:")
    for node, degree in top_nodes:
        community = partition_renamed[node]
        print(f"  - {node}: degré {degree} ({community})")
    
    return G_filtered, partition_renamed
        
def get_user_threshold():
    """
    Demande le seuil à l'utilisateur avec gestion robuste des erreurs
    """
    while True:
        try:
            user_input = input("\nEntrez le seuil de corrélation en pourcentage (ex: 70 pour 70%) : ").strip()
            
            # Vérifier si l'input est vide
            if not user_input:
                print("Erreur : Veuillez entrer une valeur.")
                continue
            
            # Remplacer les virgules par des points pour les nombres français
            user_input = user_input.replace(',', '.')
            
            # Convertir en float
            threshold_percent = float(user_input)
            
            # Validation de la plage
            if threshold_percent <= 0 or threshold_percent >= 100:
                print("Erreur : Le pourcentage doit être compris entre 1 et 99.")
                continue
            
            # Conversion en valeur décimale
            threshold_decimal = threshold_percent / 100.0
            
            print(f"Seuil choisi : {threshold_decimal:.3f} (soit {threshold_percent}%)")
            return threshold_decimal, threshold_percent
            
        except ValueError:
            print(f"Erreur : '{user_input}' n'est pas un nombre valide. Veuillez entrer un nombre (ex: 70 ou 70.5).")
        except KeyboardInterrupt:
            print("\nSaisie interrompue par l'utilisateur.")
            exit()
        except Exception as e:
            print(f"Erreur inattendue : {e}")
            continue

# === INTERACTION UTILISATEUR ===
print("\n" + "="*60)
print("CONFIGURATION DU SEUIL DE CORRÉLATION")
print("="*60)

# Récupération du seuil avec gestion d'erreur
user_threshold, user_threshold_percent = get_user_threshold()

# construction et analyse du graphe
G = build_graph(correlation_matrix, user_threshold)
if not analyze_graph_density(G, user_threshold):
    print("Arrêt du programme (graphe non exploitable).")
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

    G_filtered, partition_renamed = visualize_network(G, partition, user_threshold)
   

except ValueError as e:
    print(f"Erreur : {e}")
    exit()
