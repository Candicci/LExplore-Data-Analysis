import pandas as pd
import os 
from datetime import datetime
import networkx as nx
from collections import Counter
from louvain_graph import G
from louvain_graph import partition
from louvain_graph import partition_renamed
from louvain_graph import user_threshold_percent


def export_community_top_connections(G, partition, partition_renamed, user_threshold_percent):
    """
    Exporte un CSV avec une table par communauté
    """
    print(f"\n" + "="*60)
    print("EXPORT DES TOP CONNEXIONS PAR COMMUNAUTÉ")
    print("="*60)
    
    # Créer un dossier pour les résultats
    results_dir = "analysis_results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        print(f"📁 Dossier créé : {results_dir}")
    
    # Nom du fichier avec chemin complet
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"community_tables_seuil_{user_threshold_percent}_{timestamp}.csv"
    filepath = os.path.join(results_dir, filename)
    
    # Calculer les degrés
    degrees = dict(G.degree())
    all_tables_data = []
    
    for comm_name in sorted(set(partition_renamed.values())):
        # Trouver l'ID original
        original_comm_id = next(orig_id for node, orig_id in partition.items() 
                               if partition_renamed.get(node) == comm_name)
        
        nodes_in_comm = [node for node in G.nodes() 
                        if partition[node] == original_comm_id]
        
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
                comm_data.append({
                    'Genre': node,
                    'Degre_Total': degrees[node],
                    'Partenaire_Plus_Correlé': strongest_connection,
                    'Coefficient_Correlation': round(strongest_weight, 3)
                })
        
        # Trier par degré décroissant
        comm_data.sort(key=lambda x: x['Degre_Total'], reverse=True)
        
        # En-tête de table
        all_tables_data.append({
            'Genre': f"=== COMMUNAUTÉ {comm_name} ===",
            'Degre_Total': f"({len(comm_data)} genres)",
            'Partenaire_Plus_Correlé': '',
            'Coefficient_Correlation': ''
        })
        
        # Données triées
        for row in comm_data:
            all_tables_data.append(row)
        
        # Ligne vide entre tables
        all_tables_data.append({
            'Genre': '', 'Degre_Total': '', 'Partenaire_Plus_Correlé': '', 'Coefficient_Correlation': ''
        })
    
    # Export CSV
    df_export = pd.DataFrame(all_tables_data)
    df_export.to_csv(filepath, index=False, encoding='utf-8-sig')
    
    print(f"✅ Fichier exporté : {filepath}")
    print(f"📋 {len(set(partition_renamed.values()))} tables créées")
    print(f"📂 Emplacement : {os.path.abspath(filepath)}")
    
    return df_export

def analyze_community_hubs(G, partition, partition_renamed):
    """
    Analyse des hubs principaux
    """
    print(f"\n" + "="*60)
    print("ANALYSE DES HUBS ET LEURS PARTENAIRES PRIVILÉGIÉS")
    print("="*60)
    
    for comm_name in sorted(set(partition_renamed.values())):
        original_comm_id = next(orig_id for node, orig_id in partition.items() 
                               if partition_renamed.get(node) == comm_name)
        
        nodes_in_comm = [node for node in G.nodes() 
                        if partition[node] == original_comm_id]
        
        degrees = dict(G.degree(nodes_in_comm))
        top_hubs = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:5]
        
        print(f"\n🏆 **{comm_name}** - Top 5 hubs:")
        
        for hub, degree in top_hubs:
            strongest_partner = None
            strongest_weight = 0
            
            for neighbor in G.neighbors(hub):
                weight = G[hub][neighbor]['weight']
                if weight > strongest_weight:
                    strongest_partner = neighbor
                    strongest_weight = weight
            
            partner_comm = partition_renamed.get(strongest_partner, 'Autre')
            connection_type = "INTERNE" if partner_comm == comm_name else "EXTERNE"
            
            print(f"   🔹 {hub} (degré: {degree})")
            print(f"      → Partenaire: {strongest_partner} [{connection_type}]")
            print(f"      → Corrélation: {strongest_weight:.3f}")

print("\n" + "="*60)
print("EXPORT DES STATISTIQUES")
print("="*60)
# 1. Export du fichier CSV avec tables par communauté
df_tables = export_community_top_connections(
    G, partition, partition_renamed, 
    user_threshold_percent
)

# 2. Analyse détaillée des hubs (affichage console)
analyze_community_hubs(G, partition, partition_renamed)