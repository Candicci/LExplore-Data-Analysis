import pandas as pd
import numpy as np
import networkx as nx
from data_preprocessing import correlation_matrix

#### FONCTIONS DE CONSTRUCTION ET ANALYSE DU GRAPHE ####

def get_genus_metrics(G, genus_name):
    """
    Calcule toutes les métriques pour un genus donné
    
    Args:
        G: networkx.Graph
        genus_name: nom du genus à analyser
    
    Returns:
        dict avec toutes les métriques ou None si genus non trouvé
    """
    # Vérifier si le genus existe (case-insensitive)
    if genus_name not in G.nodes():
        matching = [n for n in G.nodes() if n == genus_name]
        
        if not matching:
            print(f"❌ Genus '{genus_name}' unfound.")
        else:
            genus_name = matching[0]
    
    # Récupérer les voisins et leurs poids
    neighbors = list(G.neighbors(genus_name))
    
    if not neighbors:
        print(f"⚠️  '{genus_name}' n'a aucune connexion (nœud isolé)")
    
    # Calculer les métriques avec les voisins associés
    correlations = [(neighbor, G[genus_name][neighbor]['weight']) for neighbor in neighbors]
    correlations_values = [corr for _, corr in correlations]
    
    # Trouver les voisins avec corrélation max et min
    max_neighbor, max_corr = max(correlations, key=lambda x: x[1])
    min_neighbor, min_corr = min(correlations, key=lambda x: x[1])
    
    metrics = {
        'genus': genus_name,
        'degree': len(neighbors),
        'strength': sum(correlations_values),
        'mean_correlation': np.mean(correlations_values),
        'max_correlation': max_corr,
        'min_correlation': min_corr,
        'max_neighbor': max_neighbor,
        'min_neighbor': min_neighbor,
        'neighbors': neighbors,
        'correlations': correlations  # Liste de tuples (neighbor, corr)
    }
    
    # Affichage amélioré
    print(f"\n{'='*70}")
    print(f"📊 MÉTRIQUES POUR '{genus_name}'")
    print(f"{'='*70}")
    print(f"\n🔗 Degré (nombre de connexions): {metrics['degree']}")
    print(f" Strength (poids total dans le réseau): {metrics['strength']:.3f}")
    print(f"📈 Corrélation moyenne: {metrics['mean_correlation']:.3f}")
    print(f"\n⬆️  Corrélation MAX: {metrics['max_correlation']:.3f} avec '{max_neighbor}'")
    print(f"⬇️  Corrélation MIN: {metrics['min_correlation']:.3f} avec '{min_neighbor}'")
    print(f"\n{'='*70}")
    print(f"📋 LISTE DES {len(neighbors)} VOISINS:")
    print(f"{'='*70}")
    
    # Afficher les voisins ligne par ligne, triés par corrélation décroissante
    sorted_correlations = sorted(correlations, key=lambda x: x[1], reverse=True)
    for i, (neighbor, corr) in enumerate(sorted_correlations, 1):
        if corr >= 0.5:
            indicator = "💪"  # Fort ✅ 
        elif corr <= 0.4:
            indicator = "⚪"  # Moyen
        elif corr < 0.1:
            indicator = "❌"  # Faible
        
        print(f"{i:3d}. {indicator} {neighbor:40s} (r = {corr:.3f})")
    
    print(f"{'='*70}\n")
    
    return metrics



def build_graph(correlation_matrix, min_threshold=0.05, sign='positive'):
    """
    Construit un graphe à partir de la matrice de corrélation
    
    Args:
        correlation_matrix: DataFrame de corrélations (Pearson)
        min_threshold: seuil minimal pour éliminer le bruit (valeur absolue)
        sign: 'positive' pour co-occurrence network, 'negative' pour exclusion network
    
    Returns:
        networkx.Graph avec arêtes pondérées
    """
    corr_matrix = correlation_matrix.copy()
    
    G = nx.Graph()
    
    # Ajouter tous les nœuds (genera)
    for genus in corr_matrix.index:
        G.add_node(genus)
    
    edges_added = 0
    
    # Parcourir la matrice triangulaire supérieure
    for i, genus1 in enumerate(corr_matrix.index):
        for j, genus2 in enumerate(corr_matrix.index[i+1:], i+1):
            coeff = corr_matrix.iloc[i, j]
            
            if sign == 'positive':
                if coeff > min_threshold:
                    G.add_edge(genus1, genus2, weight=coeff, original_corr=coeff)
                    edges_added += 1
                    
            elif sign == 'negative':
                if coeff < -min_threshold:
                    G.add_edge(genus1, genus2, weight=abs(coeff), original_corr=coeff)
                    edges_added += 1
                    
            else:
                raise ValueError("sign doit être 'positive' ou 'negative'")
    
    print(f"✅ Graphe {sign} : {G.number_of_nodes()} nœuds, {edges_added} arêtes (seuil min: {min_threshold})")
    return G



def main():
    G_positive = build_graph(correlation_matrix= correlation_matrix())
    genus_name = input("Entrez le nom du genre que vous cherchez: ")
    get_genus_metrics(G_positive, genus_name)


if __name__ == "__main__":
    main()



def filter_graph(G, threshold):
    """
    Applique un seuil à un graphe existant, retourne un nouveau graphe filtré sur la base d'un seuil de corrélation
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

    #print(f"✅ Seuil {threshold:.3f} appliqué : {edges_kept}/{total_edges} arêtes conservées")
    return G_filtered

def find_optimal_threshold(G_complete, target_density=0.05):
    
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
    
    return optimal_threshold


def detect_communities_louvain(G, resolution=1.0, remove_isolates=False):
    """
    Détecte les communautés avec l'algorithme de Louvain
    
    Args:
        G: networkx.Graph
        resolution: contrôle la granularité (défaut: 1.0)
                   < 1.0 → moins de communautés (plus grosses)
                   > 1.0 → plus de communautés (plus petites)
        remove_isolates: si True, retire les nœuds isolés avant Louvain
    
    Returns:
        dict avec communities, modularity, métriques et statistiques
    """
    import statistics
    
    print("🔍 Détection des communautés (algorithme de Louvain)...")
    
    # Gérer les nœuds isolés
    G_temp = G.copy()
    isolated = list(nx.isolates(G_temp))
    
    if isolated:
        print(f"⚠️  {len(isolated)} nœuds isolés détectés")
        if remove_isolates:
            G_temp.remove_nodes_from(isolated)
            print(f"   → Retirés pour l'analyse")
    
    # Appliquer Louvain
    partition = nx.community.louvain_communities(
        G_temp, 
        weight='weight', 
        resolution=resolution, 
        seed=42
    )
    
    # Format {community_id: [list_of_nodes]}
    communities_dict = {comm_id: list(nodes) for comm_id, nodes in enumerate(partition)}
    
    # Calculer métriques
    modularity = nx.community.modularity(G_temp, partition, weight='weight')
    community_sizes = [len(comm) for comm in partition]
    
    # Statistiques sur les tailles
    stats = {
        'min_size': min(community_sizes),
        'max_size': max(community_sizes),
        'mean_size': statistics.mean(community_sizes),
        'median_size': statistics.median(community_sizes),
        'stdev_size': statistics.stdev(community_sizes) if len(community_sizes) > 1 else 0
    }
    
    # Affichage avec interprétation
    print(f"✅ {len(partition)} communautés détectées (résolution={resolution})")
    print(f"📈 Modularité: {modularity:.4f}", end="")
    
    # Interprétation de la modularité
    if modularity < 0.3:
        print(" → ⚠️  Structure communautaire faible")
    elif modularity < 0.7:
        print(" → ✅ Structure communautaire modérée")
    else:
        print(" → 🎯 Structure communautaire forte")
    
    # Affichage des statistiques
    print(f"📊 Statistiques des tailles de communautés:")
    print(f"   Min: {stats['min_size']}, Max: {stats['max_size']}")
    print(f"   Moyenne: {stats['mean_size']:.1f}, Médiane: {stats['median_size']:.1f}")
    print(f"   Écart-type: {stats['stdev_size']:.1f}")
    
    return {
        'communities': communities_dict,      # Format principal: {community_id: [nodes]}
        'modularity': modularity,
        'n_communities': len(partition),
        'community_sizes': community_sizes,
        'statistics': stats,
        'isolated_nodes': isolated if not remove_isolates else [],
        'resolution': resolution
    }