import pandas as pd
import seaborn as sns
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt



### DATA VISUALIZATION - HEATMAP OF THE CORRELATION MATRIX ###

def visualize_corr_matrix(): 
# Sélectionner un sous-ensemble de la matrice (ex: 50 premiers genres) car elle est trop large (taille de (2000x2000))
    subset_size = 50
    correlation_matrix = correlation_matrix()
    correlation_subset = correlation_matrix.iloc[:subset_size, :subset_size]

# Créer la heatmap pour le sous-ensemble
    plt.figure(figsize=(14, 12))
    heatmap = sns.heatmap(correlation_subset,
                      cmap='RdBu_r',
                      center=0,
                      vmin=-1,
                      vmax=1,
                      square=True,
                      annot=False,  # Met False pour éviter d'écrire le chiffre dans chaque cellule (illisible)
                      xticklabels=1, # Affiche tous les labels de l'axe X
                      yticklabels=1) # Affiche tous les labels de l'axe Y

# Faire pivoter les labels de l'axe X pour une meilleure lisibilité
    plt.xticks(rotation=90, ha='center')
    plt.yticks(rotation=0)

    plt.title(f'Correlation Matrix (Top {subset_size} Genera)', fontsize=16, pad=20)
    plt.tight_layout()
    plt.show()

####################################################################################

def visualize_network_graph(G, title="Réseau bactérien"):
    """
    Visualise le graphe G en réseau (sans communautés)
    """
    plt.figure(figsize=(12, 10))
    
    # Déterminer la taille des nœuds par degré
    degrees = dict(G.degree())
    node_sizes = [300 + 100 * degrees[node] for node in G.nodes()]
    
    # Layout pour la visualisation
    pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
    
    # Dessiner le graphe
    nx.draw_networkx_nodes(G, pos,
                          node_color='lightblue',
                          node_size=node_sizes,
                          alpha=0.8)
    
    # Dessiner les arêtes
    edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
    nx.draw_networkx_edges(G, pos, 
                          width=[2 * weight for weight in edge_weights],
                          alpha=0.5,
                          edge_color='gray')
    
    # Dessiner les labels
    nx.draw_networkx_labels(G, pos, 
                           font_size=8,
                           font_weight='bold')
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.show()

####################################################################################

def visualize_communities(G, partition, modularity):
    """
    Visualise le réseau avec les communautés détectées par Louvain
    """
    plt.figure(figsize=(12, 10))
    
    # Couleurs par communauté
    communities = list(set(partition.values()))
    cmap = cm.get_cmap('tab20', len(communities))
    node_colors = [partition[node] for node in G.nodes()]
    
    # Taille des nœuds par degré
    degrees = dict(G.degree())
    node_sizes = [300 + 100 * degrees[node] for node in G.nodes()]
    
    # Layout pour la visualisation
    pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
    
    # Dessiner le graphe avec couleurs par communauté
    nx.draw_networkx_nodes(G, pos, 
                          node_color=node_colors,
                          node_size=node_sizes,
                          cmap=cmap,
                          alpha=0.8)
    
    # Dessiner les arêtes
    edge_weights = [G[u][v]['weight'] for u, v in G.edges()]
    nx.draw_networkx_edges(G, pos, 
                          width=[2 * weight for weight in edge_weights],
                          alpha=0.5,
                          edge_color='gray')
    
    # Dessiner les labels
    nx.draw_networkx_labels(G, pos, 
                           font_size=8,
                           font_weight='bold')
    
    plt.title(f"Réseau bactérien - Communautés (Modularité: {modularity:.3f})", 
              fontsize=16, fontweight='bold')
    plt.axis('off')
    
    # Légende pour les communautés
    sm = plt.cm.ScalarMappable(cmap=cmap, 
                             norm=plt.Normalize(vmin=min(communities), 
                                              vmax=max(communities)))
    sm._A = []
    cbar = plt.colorbar(sm, shrink=0.7)
    cbar.set_label('Communauté', fontweight='bold')
    
    plt.tight_layout()
    plt.show() 
    


    