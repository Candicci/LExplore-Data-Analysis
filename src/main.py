import numpy as np
import pandas as pd
from data_preprocessing import correlation_matrix
from graph_networks import build_graph, detect_communities_louvain, analyze_graph_structure
from visualization import visualize_network, visualize_communities, visualize_corr_matrix
from hubs_analysis import export_community_analysis, analyze_community_hubs

def main():
    """
    Fonction de test
    """

    correlation_matrix = correlation_matrix()
    
    # 1. Construire le graphe COMPLET
    G_complete = build_graph(correlation_matrix)
    
    # 2. Trouver le seuil optimal
    optimal_threshold = find_optimal_threshold(G_complete)
    
    # 3. Appliquer le seuil optimal pour obtenir le graphe final
    G_final = filter_graph(G_complete, optimal_threshold)
    
    print(f"\n🎉 Test réussi!")
    print(f"📊 Graphe final : {G_final.number_of_nodes()} nœuds, {G_final.number_of_edges()} arêtes")

if __name__ == "__main__":
    main()