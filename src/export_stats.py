import pandas as pd
import os

def ensure_results_dir():
    """Vérifie que le dossier results existe, le crée si nécessaire."""
    results_dir = "results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        print(f"📁 Dossier 'results' créé")
    return results_dir

def export_community_analysis(G, partition):
    """Exporte une analyse complète des communautés dans le dossier results/."""
    output_dir = ensure_results_dir()
    
    # 1. Export des métriques par communauté
    community_data = []
    for comm_id in set(partition.values()):
        nodes_in_comm = [node for node in G.nodes() if partition[node] == comm_id]
        
        for node in nodes_in_comm:
            # Trouver la connexion la plus forte
            strongest_partner = None
            strongest_weight = 0
            for neighbor in G.neighbors(node):
                weight = G[node][neighbor]['weight']
                if weight > strongest_weight:
                    strongest_partner = neighbor
                    strongest_weight = weight
            
            # Conversion en pourcentage arrondi
            correlation_percent = round(strongest_weight * 100) if strongest_weight > 0 else 0
            
            community_data.append({
                'Community_ID': comm_id,
                'Genus': node,
                'Degree': G.degree(node),
                'Strongest_Partner': strongest_partner,
                'Correlation_Strength_Percent': correlation_percent,
                'Partner_Community': partition.get(strongest_partner, 'External') if strongest_partner else None
            })
    
    df_communities = pd.DataFrame(community_data)
    
    # 2. Export des connexions les plus fortes
    edges_data = []
    for u, v, data in G.edges(data=True):
        # Conversion en pourcentage arrondi
        correlation_percent = round(data['weight'] * 100)
        
        edges_data.append({
            'Genus_A': u,
            'Genus_B': v,
            'Correlation_Percent': correlation_percent,
            'Community_A': partition[u],
            'Community_B': partition[v],
            'Same_Community': partition[u] == partition[v]
        })
    
    df_edges = pd.DataFrame(edges_data).sort_values('Correlation_Percent', ascending=False)
    
    # Sauvegarde dans le dossier results
    community_file = os.path.join(output_dir, "community_analysis.csv")
    edges_file = os.path.join(output_dir, "top_connections.csv")
    
    df_communities.to_csv(community_file, index=False, encoding='utf-8-sig')
    df_edges.to_csv(edges_file, index=False, encoding='utf-8-sig')
    
    print(f"✅ Données exportées dans le dossier 'results':")
    print(f"   📊 {community_file}")
    print(f"   🔗 {edges_file}")
    
    return df_communities, df_edges

def export_graph_statistics(G, partition, metrics):
    """Exporte les statistiques générales du graphe dans le dossier results/."""
    output_dir = ensure_results_dir()
    
    # Conversion de la corrélation moyenne en %
    mean_corr_percent = round(metrics.get('mean_correlation', 0) * 100)
    
    stats_data = {
        'Metric': [
            'Number of Nodes', 'Number of Edges', 'Graph Density', 
            'Mean Degree', 'Max Degree', 'Modularity', 
            'Number of Communities', 'Mean Correlation Percent'
        ],
        'Value': [
            metrics['n_nodes'], 
            metrics['n_edges'], 
            round(metrics['density'], 4),
            round(metrics['mean_degree'], 2),
            metrics['max_degree'],
            round(metrics.get('modularity', 0), 4), 
            len(set(partition.values())),
            f"{mean_corr_percent}%"
        ]
    }
    
    df_stats = pd.DataFrame(stats_data)
    stats_file = os.path.join(output_dir, "graph_statistics.csv")
    df_stats.to_csv(stats_file, index=False, encoding='utf-8-sig')
    
    print(f"   📈 {stats_file}")
    return df_stats

def export_community_tables(G, partition, user_threshold):
    """Exporte des tables par communauté avec formatage avancé."""
    output_dir = ensure_results_dir()
    filename = f"community_tables_seuil_{user_threshold}.csv"
    filepath = os.path.join(output_dir, filename)
    
    # Calculer les degrés
    degrees = dict(G.degree())
    all_tables_data = []
    
    # Renommer les communautés pour plus de clarté
    community_names = {}
    for i, comm_id in enumerate(sorted(set(partition.values()))):
        community_names[comm_id] = f"Comm_{i+1}"
    
    for comm_id in sorted(set(partition.values())):
        comm_name = community_names[comm_id]
        nodes_in_comm = [node for node in G.nodes() if partition[node] == comm_id]
        
        print(f"🔍 Analyse de {comm_name}: {len(nodes_in_comm)} nœuds")
        
        comm_data = []
        for node in nodes_in_comm:
            strongest_connection = None
            strongest_weight = 0
            
            for neighbor in G.neighbors(node):
                weight = G[node][neighbor]['weight']
                if weight > strongest_weight:
                    strongest_connection = neighbor
                    strongest_weight = weight
            
            if strongest_connection:
                # Conversion en pourcentage arrondi
                correlation_percent = round(strongest_weight * 100)
                
                comm_data.append({
                    'Genre': node,
                    'Degre_Total': degrees[node],
                    'Partenaire_Plus_Correlé': strongest_connection,
                    'Coefficient_Correlation_Percent': f"{correlation_percent}%"
                })
        
        # Trier par degré décroissant
        comm_data.sort(key=lambda x: x['Degre_Total'], reverse=True)
        
        # En-tête de table
        all_tables_data.append({
            'Genre': f"=== COMMUNAUTÉ {comm_name} ===",
            'Degre_Total': f"({len(comm_data)} genres)",
            'Partenaire_Plus_Correlé': '',
            'Coefficient_Correlation_Percent': ''
        })
        
        # Données triées
        for row in comm_data:
            all_tables_data.append(row)
        
        # Ligne vide entre tables
        all_tables_data.append({
            'Genre': '', 'Degre_Total': '', 'Partenaire_Plus_Correlé': '', 'Coefficient_Correlation_Percent': ''
        })
    
    # Export CSV
    df_export = pd.DataFrame(all_tables_data)
    df_export.to_csv(filepath, index=False, encoding='utf-8-sig')
    
    print(f"✅ Tables par communauté exportées:")
    print(f"   📋 {filepath}")
    
    return df_export

def export_complete_analysis(G, partition, metrics, user_threshold):
    """Export complet de toutes les analyses dans le dossier results/."""
    print(f"\n" + "="*60)
    print("EXPORT COMPLET DES RÉSULTATS")
    print("="*60)
    
    # 1. Statistiques générales
    export_graph_statistics(G, partition, metrics)
    
    # 2. Analyse détaillée des communautés
    export_community_analysis(G, partition)
    
    # 3. Tables formatées par communauté
    export_community_tables(G, partition, user_threshold)
    
    print(f"\n🎉 Tous les résultats ont été exportés dans le dossier 'results/'")