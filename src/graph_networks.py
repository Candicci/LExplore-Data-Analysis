import pandas as pd
import numpy as np
import networkx as nx

#### FONCTIONS DE CONSTRUCTION ET ANALYSE DU GRAPHE ####

def build_graph(correlation_matrix):
    """
    Construit un graphe complet à partir de la matrice de corrélation
    Toutes les corrélations positives sont incluses (sans seuil)
    """
    corr_matrix = correlation_matrix.copy()
    corr_matrix[corr_matrix < 0] = 0  # vire les corrélations négatives
    
    G = nx.Graph()
    
    # ajout des nœuds
    for genus in corr_matrix.index:
        G.add_node(genus)
    
    # ajout de TOUTES les arêtes avec corrélation positive
    edges_added = 0
    for i, genus1 in enumerate(corr_matrix.index):
        for j, genus2 in enumerate(corr_matrix.index[i+1:], i+1):
            coeff = corr_matrix.iloc[i, j]
            if coeff > 0:
                G.add_edge(genus1, genus2, weight=coeff, original_corr=coeff)
                edges_added += 1
    
    print(f"✅ Graphe COMPLET construit : {G.number_of_nodes()} nœuds, {G.number_of_edges()} arêtes")
    return G

def filter_graph(G, threshold):
    """
    Applique un seuil à un graphe existant, retourne un nouveau graphe filtré
    """
    G_filtered = nx.Graph()
    
    # Copier tous les nœuds
    for node in G.nodes():
        G_filtered.add_node(node)

    # filtre les arêtes qui passent le seuil seulement
    edges_kept = 0
    total_edges = G.number_of_edges()
    
    for u, v, data in G.edges(data=True):
        if data['weight'] >= threshold:
            G_filtered.add_edge(u, v, weight=data['weight'], original_corr=data['original_corr'])
            edges_kept += 1

    print(f"✅ Seuil {threshold:.3f} appliqué : {edges_kept}/{total_edges} arêtes conservées")
    return G_filtered

def find_optimal_threshold(G_complete, target_density=0.05):
    """
    Trouve automatiquement le seuil optimal pour obtenir une densité cible
    """
    print("🎯 Recherche du seuil optimal...")
    print(f"📊 Densité cible : {target_density*100}%")
    
    thresholds = np.arange(0.3, 0.95, 0.05)
    densities = []
    
    for threshold in thresholds:
        # Appliquer le seuil au graphe complet
        G_temp = filter_graph(G_complete, threshold)
        
        # Calculer la densité du graphe filtré
        n_nodes = G_temp.number_of_nodes()
        n_edges = G_temp.number_of_edges()
        density = n_edges / (n_nodes * (n_nodes - 1) / 2) if n_nodes > 1 else 0  
        densities.append(density)
        
        print(f"   Seuil {threshold:.2f} → {n_edges:4d} arêtes, densité: {density:.4f}")
    
    # Trouver le seuil optimal
    optimal_index = np.argmin(np.abs(np.array(densities) - target_density))
    optimal_threshold = thresholds[optimal_index]
    optimal_density = densities[optimal_index]
    
    print(f"\n✅ Seuil optimal trouvé : {optimal_threshold:.3f}")
    print(f"📊 Densité obtenue : {optimal_density:.4f} (cible: {target_density})")
    
    return optimal_threshold

def analyze_graph_structure(G):
    """
    Analyse complète de la structure du graphe
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    max_edges = n_nodes * (n_nodes - 1) / 2
    density = n_edges / max_edges if max_edges > 0 else 0
    
    degrees = [deg for _, deg in G.degree()]
    n_components = nx.number_connected_components(G)
    
    return {
        'n_nodes': n_nodes,
        'n_edges': n_edges,
        'density': density,
        'mean_degree': np.mean(degrees),
        'max_degree': max(degrees),
        'n_components': n_components
    }

def detect_communities_louvain(G):
    """
    Détecte les communautés avec l'algorithme de Louvain
    """
    print("🔍 Détection des communautés (algorithme de Louvain)...")
    
    partition = nx.community.louvain_communities(G, weight='weight', resolution=1.0, seed=42)
    
    # Conversion au format {node: community_id}
    partition_dict = {}
    for comm_id, nodes in enumerate(partition):
        for node in nodes:
            partition_dict[node] = comm_id
    
    modularity = nx.community.modularity(G, partition, weight='weight')
    community_sizes = [len(comm) for comm in partition]
    
    print(f"✅ {len(partition)} communautés détectées")
    print(f"📈 Modularité: {modularity:.4f}")
    
    return {
        'partition': partition_dict,
        'modularity': modularity,
        'n_communities': len(partition),
        'community_sizes': community_sizes
    }

