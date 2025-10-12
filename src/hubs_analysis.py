import pandas as pd
import numpy as np
import networkx as nx
from collections import defaultdict

def compute_graph_metrics(G):
    """Calcule les métriques de base du graphe."""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    max_edges = n_nodes * (n_nodes - 1) / 2
    density = n_edges / max_edges if max_edges > 0 else 0
    
    degrees = dict(G.degree())
    betweenness = nx.betweenness_centrality(G, weight='weight')
    clustering = nx.clustering(G, weight='weight')
    
    return {
        'n_nodes': n_nodes,
        'n_edges': n_edges,
        'density': density,
        'mean_degree': np.mean(list(degrees.values())),
        'max_degree': max(degrees.values()),
        'mean_betweenness': np.mean(list(betweenness.values())),
        'mean_clustering': np.mean(list(clustering.values())),
        'n_components': nx.number_connected_components(G)
    }

def compute_community_metrics(G, partition):
    """Calcule les métriques par communauté."""
    community_metrics = {}
    
    for comm_id in set(partition.values()):
        nodes_in_comm = [node for node in G.nodes() if partition[node] == comm_id]
        subgraph = G.subgraph(nodes_in_comm)
        
        if len(nodes_in_comm) > 0:
            degrees = dict(subgraph.degree())
            internal_edges = subgraph.number_of_edges()
            possible_internal_edges = len(nodes_in_comm) * (len(nodes_in_comm) - 1) / 2
            internal_density = internal_edges / possible_internal_edges if possible_internal_edges > 0 else 0
            
            community_metrics[comm_id] = {
                'size': len(nodes_in_comm),
                'internal_edges': internal_edges,
                'internal_density': internal_density,
                'mean_degree': np.mean(list(degrees.values())),
                'hub_node': max(degrees.items(), key=lambda x: x[1])[0] if degrees else None
            }
    
    return community_metrics

def compute_mean_correlation(G):
    """Calcule la corrélation moyenne dans le graphe."""
    correlations = [data['weight'] for _, _, data in G.edges(data=True)]
    return np.mean(correlations) if correlations else 0

def find_strongest_connections(G, top_n=10):
    """Trouve les connexions les plus fortes."""
    edges_with_weights = [(u, v, data['weight']) for u, v, data in G.edges(data=True)]
    sorted_edges = sorted(edges_with_weights, key=lambda x: x[2], reverse=True)
    return sorted_edges[:top_n]