import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import matplotlib.cm as cm
import seaborn as sns
from collections import defaultdict
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# PIPELINE COMPLET
# ============================================================================

def run_complete_analysis(otus_path='../data/otus_data.csv',
                         taxa_path='../data/taxa_data.csv',
                         threshold=None,
                         target_density=0.05,
                         interactive=True,
                         n_communities_default=10):
    """
    Pipeline complet d'analyse.
    
    Args:
        interactive: Si True, demande à l'utilisateur le nombre de communautés
        n_communities_default: Nombre par défaut si interactive=False
    """
    print("\n" + "="*80)
    print("ANALYSE COMPLÈTE DU RÉSEAU MICROBIEN")
    print("="*80)
    
    # 1. Preprocessing
    genus_df = load_and_preprocess_data(otus_path, taxa_path)
    correlation_matrix = compute_correlation_matrix(genus_df)
    
    # 2. Construction graphe
    G_complete = build_graph(correlation_matrix, threshold=0)
    
    if threshold is None:
        threshold = find_optimal_threshold(G_complete, target_density)
    
    G = filter_graph(G_complete, threshold)
    
    if G.number_of_edges() == 0:
        print("⚠️  ERREUR: Graphe vide. Réduisez le seuil.")
        return None
    
    # 3. Communautés
    partition, modularity = detect_communities_louvain(G)
    
    print(f"\n📊 {len(set(partition.values()))} communautés détectées")
    
    # 4. Demander à l'utilisateur
    if interactive:
        n_communities_viz = ask_user_for_communities()
    else:
        n_communities_viz = n_communities_default
    
    # 5. Ponts faibles et hubs
    weak_ties_df = identify_weak_ties(G, partition, top_n=50)
    hubs_df = identify_hub_connectors(G, partition)
    
   
    return {
        'graph': G,
        'partition': partition,
        'modularity': modularity,
        'weak_ties': weak_ties_df,
        'hubs': hubs_df
    }

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Fonction principale."""
    
    results = run_complete_analysis(
        otus_path='../data/otus_data.csv',
        taxa_path='../data/taxa_data.csv',
        target_density=0.05,
        interactive=True  # interaction l'utilisateur
    )
    
    return results

if __name__ == "__main__":
    main()