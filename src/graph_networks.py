import pandas as pd
import numpy as np
import networkx as nx
from data_preprocessing import get_correlation_matrix
import matplotlib.pyplot as plt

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
    # Vérifier si le genus existe 
    if genus_name not in G.nodes():
        matching = [n for n in G.nodes() if n.lower() == genus_name.lower()]
        
        if not matching:
            print(f"❌ Genus '{genus_name}' unfound.")
            return None
        else:
            genus_name = matching[0]
    
    # Récupérer les voisins et leurs poids
    neighbors = list(G.neighbors(genus_name))
    
    if not neighbors:
        print(f"⚠️  '{genus_name}' n'a aucune connexion (nœud isolé)")
        return None
    
    # Calculer les métriques avec les voisins associés
    correlations = [(n, G[genus_name][n]['weight']) for n in neighbors]
    mean_corr = np.mean([c for _, c in correlations])
    
    # Trouver les voisins avec corrélation max et min
    max_neighbor, max_corr = max(correlations, key=lambda x: x[1])
    min_neighbor, min_corr = min(correlations, key=lambda x: x[1])
    
    metrics = {
        'genus': genus_name,
        'degree': len(neighbors),
        'strength': sum(c for _, c in correlations),
        'mean_correlation': mean_corr,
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
    corr_matrix = correlation_matrix.values
    n = len(corr_matrix)
    
    # 1. Matrice triangulaire supérieure pour éviter les doublons (A-B same as B-A)
    triu_mask = np.triu(np.ones((n, n), dtype=bool), 1)
    
    # 2. Masque de valeur selon le signe
    if sign == 'positive':
        value_mask = corr_matrix > min_threshold
    else:
        value_mask = corr_matrix < -min_threshold
    
    
    rows, cols = np.where(triu_mask & value_mask) # récupération des données
    correlations = corr_matrix[rows, cols]  
    
    # 5. Construction du graphe
    G = nx.Graph()
    genera = correlation_matrix.index.tolist()
    G.add_nodes_from(genera)
    
    # 6. Ajout des arêtes avec information complète
    edges = []
    for i, j, corr in zip(rows, cols, correlations):
        edges.append((
            genera[i], genera[j],
            {
                'weight': abs(corr),        # Pour NetworkX
                'original_corr': corr,      # ← SIGNÉ pour analyse
                'type': 'positive' if corr > 0 else 'negative'
            }
        ))
    
    G.add_edges_from(edges)
    print(f"✅ Graphe {sign}: {len(genera)} nœuds, {len(edges)} arêtes")
    return G


def filter_graph(G, threshold):
    """
    Applique un seuil à un graphe existant, retourne un nouveau graphe filtré sur la base d'un seuil de corrélation
    """
    G_filtered = nx.Graph()
    
   # Copie seulement les arêtes qui passent le seuil
    edges_to_keep = [(u, v, d) for u, v, d in G.edges(data=True) if d['weight'] >= threshold]
    G_filtered.add_edges_from([(u, v, d) for u, v, d in edges_to_keep])    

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


def plot_top_genera(G, top_n=20, metric='degree'):
    """
    Barplot horizontal des top N genera selon une métrique
    
    Args:
        G: networkx.Graph
        top_n: nombre de top genera à afficher
        metric: 'degree' (nombre de connexions) ou 'strength' (poids total)
    
    Returns:
        DataFrame avec les top genera
    """
    top_n = int(top_n)
    
    if metric == 'degree':
        # Calculer les degrés
        genera_metrics = [(node, deg) for node, deg in G.degree()]
        ylabel = 'Degré (nombre de connexions)'
        title = f'Top {top_n} Genera par Nombre de Connexions'
        color_base = 'steelblue'
        
    elif metric == 'strength':
        # Calculer les strengths (somme des poids)
        genera_metrics = []
        for node in G.nodes():
            neighbors = list(G.neighbors(node))
            if neighbors:
                strength = sum(G[node][neighbor]['weight'] for neighbor in neighbors)
            else:
                strength = 0
            genera_metrics.append((node, strength))
        ylabel = 'Strength (poids total)'
        title = f'Top {top_n} Genera par Poids Total dans le Réseau'
        color_base = 'darkorange'
    
    else:
        raise ValueError("metric doit être 'degree' ou 'strength'")
    
    # Trier et prendre les top N
    genera_metrics.sort(key=lambda x: x[1], reverse=True)
    top_genera = genera_metrics[:top_n]
    
    # Créer DataFrame
    df = pd.DataFrame(top_genera, columns=['genus', metric])
    
    # Visualisation
    fig, ax = plt.subplots(figsize=(12, max(8, top_n * 0.4)))
    
    # Gradient de couleurs
    values = df[metric].values
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(values)))
    
    bars = ax.barh(df['genus'], df[metric], color=colors, edgecolor='black', linewidth=1.5)
    
    # Ajouter les valeurs à la fin des barres
    for i, (bar, value) in enumerate(zip(bars, values)):
        if metric == 'degree':
            ax.text(value + max(values) * 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{int(value)}', va='center', fontweight='bold', fontsize=9)
        else:
            ax.text(value + max(values) * 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{value:.1f}', va='center', fontweight='bold', fontsize=9)
    
    # Labels et titre
    ax.set_xlabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_ylabel('Genus', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Inverser l'ordre Y pour avoir le #1 en haut
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.show()
    
    # Affichage textuel
    print(f"\n{'='*80}")
    print(f"🏆 TOP {top_n} GENERA PAR {metric.upper()}")
    print(f"{'='*80}")
    for i, (genus, value) in enumerate(top_genera, 1):
        if metric == 'degree':
            print(f"{i:2d}. {genus:40s} │ {int(value)} connexions")
        else:
            print(f"{i:2d}. {genus:40s} │ strength = {value:.3f}")
    print(f"{'='*80}\n")
    
    return df


def plot_correlation_distribution(G, ax=None):
    """
    Crée un histogramme de la distribution des corrélations (poids des arêtes)
    
    Args:
        G: networkx.Graph
        ax: matplotlib axis (optionnel, pour subplots)
    
    Returns:
        None (affiche le graphique)
    """
    weights = [data['weight'] for _, _, data in G.edges(data=True)]
    
    # Créer figure si pas de subplot
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
        standalone = True
    else:
        standalone = False
    
    # Histogramme
    n, bins, patches = ax.hist(weights, bins=50, color='coral', edgecolor='black', alpha=0.7)
    
    # Colorer selon les seuils biologiques (faible/modéré/fort)
    for i, patch in enumerate(patches):
        bin_center = (bins[i] + bins[i+1]) / 2
        if bin_center < 0.3:
            patch.set_facecolor('#e74c3c')  # Rouge (faible)
        elif bin_center < 0.5:
            patch.set_facecolor('#f39c12')  # Orange (modéré)
        elif bin_center < 0.7:
            patch.set_facecolor('#f1c40f')  # Jaune (fort)
        else:
            patch.set_facecolor('#2ecc71')  # Vert (très fort)
    
    # Statistiques
    mean_corr = np.mean(weights)
    median_corr = np.median(weights)
    
    # Lignes verticales
    ax.axvline(mean_corr, color='red', linestyle='--', linewidth=2, label=f'Moyenne: {mean_corr:.3f}')
    ax.axvline(median_corr, color='blue', linestyle='--', linewidth=2, label=f'Médiane: {median_corr:.3f}')
    
    # Lignes pour les seuils biologiques
    ax.axvline(0.3, color='gray', linestyle=':', linewidth=1.5, alpha=0.5, label='Seuil modéré (0.3)')
    ax.axvline(0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.5, label='Seuil fort (0.5)')
    
    # Labels et titre
    ax.set_xlabel('Corrélation (poids des arêtes)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Fréquence', fontsize=12, fontweight='bold')
    ax.set_title('Distribution des corrélations conservées', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Annotations
    ax.text(0.02, 0.98, 
            f'Max: {max(weights):.3f}\nMin: {min(weights):.3f}\nÉcart-type: {np.std(weights):.3f}\nN arêtes: {len(weights)}',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    if standalone:
        plt.tight_layout()
        plt.show()


def visualize_subgraph(G, n_nodes, selection='degree', layout='spring', highlight_genus=None):
    """
    Visualise un sous-graphe avec N nœuds sélectionnés
    
    Args:
        G: networkx.Graph
        n_nodes: nombre de nœuds à visualiser
        selection: 'degree' (par défaut), 'strength', 'main_component', ou 'random'
        layout: 'spring', 'circular', 'kamada_kawai'
        highlight_genus: nom d'un genus à mettre en évidence (optionnel)
    
    Returns:
        Sous-graphe visualisé
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    
    n_nodes = int(n_nodes)  
    
    # Sélection des nœuds selon la stratégie
    if selection == 'degree':
        # Top N par degré
        node_degrees = [(node, G.degree(node)) for node in G.nodes()]
        node_degrees.sort(key=lambda x: x[1], reverse=True)
        selected_nodes = [node for node, _ in node_degrees[:n_nodes]]
        selection_desc = f"Top {n_nodes} par degré"
        
    elif selection == 'strength':
        # Top N par strength
        node_strengths = []
        for node in G.nodes():
            neighbors = list(G.neighbors(node))
            if neighbors:
                strength = sum(G[node][neighbor]['weight'] for neighbor in neighbors)
            else:
                strength = 0
            node_strengths.append((node, strength))
        node_strengths.sort(key=lambda x: x[1], reverse=True)
        selected_nodes = [node for node, _ in node_strengths[:n_nodes]]
        selection_desc = f"Top {n_nodes} par strength"
        
    else:
        raise ValueError("selection doit être 'degree', 'strength', 'main_component' ou 'random'")
    
    # Créer le sous-graphe
    G_sub = G.subgraph(selected_nodes).copy()
    
    print(f"\n{'='*80}")
    print(f"🔍 SOUS-GRAPHE: {selection_desc}")
    print(f"{'='*80}")
    print(f"Nœuds: {G_sub.number_of_nodes()}")
    print(f"Arêtes: {G_sub.number_of_edges()}")
    print(f"Composantes connexes: {nx.number_connected_components(G_sub)}")
    
    # CALCUL DES SEUILS RELATIFS
    degrees = [G_sub.degree(node) for node in G_sub.nodes()]
    
    # Éviter les erreurs si pas assez de nœuds
    if len(degrees) >= 4:  # Au moins 4 nœuds pour des percentiles significatifs
        p75 = np.percentile(degrees, 75)  # 25% les plus connectés
        p50 = np.percentile(degrees, 50)  # Médiane
        p25 = np.percentile(degrees, 25)  # 25% les moins connectés
    else:
        # Fallback pour petits sous-graphes
        sorted_degrees = sorted(degrees)
        p25 = sorted_degrees[0] if len(sorted_degrees) > 0 else 0
        p50 = sorted_degrees[len(sorted_degrees)//2] if len(sorted_degrees) > 0 else 0
        p75 = sorted_degrees[-1] if len(sorted_degrees) > 0 else 0
    
    print(f"📊 Distribution des degrés: min={min(degrees) if degrees else 0}, max={max(degrees) if degrees else 0}")
    print(f"📈 Percentiles: 25%={p25:.1f}, 50%={p50:.1f}, 75%={p75:.1f}")
    print(f"{'='*80}\n")
    
    # Calculer le layout
    if layout == 'spring':
        pos = nx.spring_layout(G_sub, k=1/np.sqrt(G_sub.number_of_nodes()), iterations=50, seed=42)
    elif layout == 'circular':
        pos = nx.circular_layout(G_sub)
    elif layout == 'kamada_kawai':
        pos = nx.kamada_kawai_layout(G_sub)
    else:
        pos = nx.spring_layout(G_sub, seed=42)
    
    # Préparer les couleurs et tailles des nœuds (AVEC SEUILS RELATIFS)
    node_colors = []
    node_sizes = []
    
    for node in G_sub.nodes():
        degree = G_sub.degree(node)
        
        # Seuils relatifs adaptatifs
        if degree >= p75:
            node_colors.append('#2ecc71')  # Vert = top 25%
        elif degree >= p50:
            node_colors.append('#f1c40f')  # Jaune = 25%-50%
        elif degree >= p25:
            node_colors.append('#f39c12')  # Orange = 50%-75%
        else:
            node_colors.append('#e74c3c')  # Rouge = bottom 25%
        
        # Taille proportionnelle au degré (relative)
        max_deg = max(degrees) if degrees else 1
        min_deg = min(degrees) if degrees else 0
        if max_deg > min_deg:
            # Normalisation entre 200 et 800
            normalized_size = 200 + (degree - min_deg) / (max_deg - min_deg) * 600
        else:
            normalized_size = 500  # Taille par défaut si tous égaux
        node_sizes.append(normalized_size)
    
    # Highlight un genus spécifique si demandé
    if highlight_genus and highlight_genus in G_sub.nodes():
        highlight_idx = list(G_sub.nodes()).index(highlight_genus)
        node_colors[highlight_idx] = '#9b59b6'  # Violet
        node_sizes[highlight_idx] = 1000  # Très gros
    
    # Poids des arêtes pour la visualisation
    edge_weights = [G_sub[u][v]['weight'] for u, v in G_sub.edges()]
    edge_widths = [w * 3 for w in edge_weights]  # Multiplier pour visibilité
    
    # Couleurs des arêtes selon le poids (garder les seuils fixes car biologiques)
    edge_colors = []
    for w in edge_weights:
        if w >= 0.7:
            edge_colors.append('#2ecc71')  # Vert (forte corrélation)
        elif w >= 0.5:
            edge_colors.append('#f1c40f')  # Jaune
        elif w >= 0.3:
            edge_colors.append('#f39c12')  # Orange
        else:
            edge_colors.append('#e74c3c')  # Rouge
    
    # Visualisation
    fig, ax = plt.subplots(figsize=(16, 16))
    
    # Dessiner les arêtes
    nx.draw_networkx_edges(G_sub, pos, 
                          width=edge_widths,
                          edge_color=edge_colors,
                          alpha=0.4,
                          ax=ax)
    
    # Dessiner les nœuds
    nx.draw_networkx_nodes(G_sub, pos,
                          node_color=node_colors,
                          node_size=node_sizes,
                          edgecolors='black',
                          linewidths=2,
                          alpha=0.9,
                          ax=ax)
    
    # Labels (seulement si pas trop de nœuds)
    if G_sub.number_of_nodes() <= 50:
        nx.draw_networkx_labels(G_sub, pos,
                               font_size=8,
                               font_weight='bold',
                               font_color='black',
                               ax=ax)
    elif highlight_genus and highlight_genus in G_sub.nodes():
        # Afficher seulement le label du genus highlighté
        labels = {highlight_genus: highlight_genus}
        nx.draw_networkx_labels(G_sub, pos,
                               labels=labels,
                               font_size=12,
                               font_weight='bold',
                               font_color='purple',
                               ax=ax)
    
    # Titre et légende
    ax.set_title(f"Sous-graphe: {selection_desc}\n{G_sub.number_of_nodes()} nœuds, {G_sub.number_of_edges()} arêtes",
                fontsize=16, fontweight='bold', pad=20)
    
    # LÉGENDE CORRIGÉE (avec les percentiles réels)
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ecc71', 
               markersize=10, label=f'Top 25% (≥{p75:.1f})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#f1c40f',
               markersize=10, label=f'25-50% ({p50:.1f}-{p75:.1f})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#f39c12',
               markersize=10, label=f'50-75% ({p25:.1f}-{p50:.1f})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c', 
               markersize=10, label=f'Bottom 25% (<{p25:.1f})'),
    ]
    
    if highlight_genus and highlight_genus in G_sub.nodes():
        legend_elements.append(
            Line2D([0], [0], marker='o', color='w', markerfacecolor='#9b59b6', 
                   markersize=15, label=f'Highlighté: {highlight_genus}')
        )
    
    ax.legend(handles=legend_elements, loc='upper left', fontsize=10, framealpha=0.9)
    
    ax.axis('off')
    plt.tight_layout()
    plt.show()
    
    return G_sub



def create_contracted_graph(G, communities_dict, min_corr_threshold):
    """
    Crée le graphe contracté où chaque communauté devient un super-nœud
    
    Args:
        G: networkx.Graph original filtered graph
        communities_dict: dict {community_id: [list_of_genera]}
        min_corr_threshold: threshold above which we consider that the correlations are strong enough to build an edge between 2 communities
    Returns:
        G_contracted: new graph wherein each node = one community
    """
    
    # ========================================================================
    # ÉTAPE 1 : CRÉER LA CORRESPONDANCE genus → community_id
    # ========================================================================
    # On a communities_dict = {0: ['GenusA', 'GenusB'], 1: ['GenusC', 'GenusD'], ...}
    # On veut l'inverse : {'GenusA': 0, 'GenusB': 0, 'GenusC': 1, ...}
    
    genus_to_community = {}
    for comm_id, genera_list in communities_dict.items():
        for genus in genera_list:
            genus_to_community[genus] = comm_id
    
    # Exemple : {'GenusA': 0, 'GenusB': 0, 'GenusC': 1, 'GenusD': 1}
    
    # ========================================================================
    # ÉTAPE 2 : CRÉER LE GRAPHE CONTRACTÉ (VIDE AU DÉPART)
    # ========================================================================
    G_contracted = nx.Graph()
    
    # Ajouter les super-nœuds (un par communauté)
    for comm_id, genera_list in communities_dict.items():
        G_contracted.add_node(
            comm_id,  # ID du nœud = ID de la communauté
            size=len(genera_list),  # Taille = nombre de genera dans cette communauté
            genera=genera_list,     # Liste des genera (pour référence)
            label=f"Com_{comm_id}"  # Label pour l'affichage
        )
    
    # À ce stade : G_contracted a des nœuds mais 0 arêtes
    # Exemple : Nœud 0 (size=150, genera=['GenusA', 'GenusB', ...])
    #           Nœud 1 (size=80, genera=['GenusC', 'GenusD', ...])
    
    # ========================================================================
    # ÉTAPE 3 : CALCULER LES ARÊTES INTER-COMMUNAUTÉS
    # ========================================================================
    # On doit parcourir TOUTES les arêtes du graphe original
    # et voir si elles relient deux communautés différentes
    
    # Dictionnaire pour stocker les connexions inter-communautés
    # Clé : (comm_id1, comm_id2), Valeur : liste des corrélations
    inter_community_edges = {}
    
    # Parcourir toutes les arêtes du graphe original
    for genus1, genus2, data in G.edges(data=True):
        # Trouver à quelle communauté appartient chaque genus
        comm1 = genus_to_community.get(genus1)
        comm2 = genus_to_community.get(genus2)
        
        # Si les deux genus sont dans des communautés DIFFÉRENTES
        if comm1 is not None and comm2 is not None and comm1 != comm2:
            if data['weight'] >= min_corr_threshold:
                edge_key = tuple(sorted([comm1, comm2]))
                    # Créer une clé unique (ordre canonique pour éviter doublons)
                    # Exemple : (0, 1) au lieu de (1, 0)
        
                    # Ajouter la corrélation à la liste
                if edge_key not in inter_community_edges:
                    inter_community_edges[edge_key] = []
                    
                inter_community_edges[edge_key].append(data['weight'])
    
    # À ce stade : inter_community_edges = {(0, 1): [0.7, 0.5, 0.6], (0, 2): [0.4], ...}
    # Signifie : Entre Com0 et Com1, il y a 3 arêtes avec corrélations 0.7, 0.5, 0.6
    
    # ========================================================================
    # ÉTAPE 4 : CALCULER LE POIDS DE CHAQUE ARÊTE INTER-COMMUNAUTÉS
    # ========================================================================
    for (comm1, comm2), correlations in inter_community_edges.items():
        # correlations = liste de toutes les corrélations entre comm1 et comm2
    
        # Poids = MOYENNE des corrélations
        weight = np.mean(correlations)
        # Exemple : [0.7, 0.5, 0.6] → 0.6
      
        # Ajouter l'arête au graphe contracté
        G_contracted.add_edge(
            comm1, comm2,
            weight=weight,
            n_connections=len(correlations),  # Nombre de connexions (toujours stocké)
            correlations=correlations,         # Liste complète (pour analyse)
            mean_corr=np.mean(correlations),   # Moyenne (toujours stockée)
            max_corr=max(correlations),        # Max (toujours stockée)
            min_corr=min(correlations)         # Min (toujours stockée)
        )
    
    # ========================================================================
    # ÉTAPE 5 : AFFICHER LES STATISTIQUES
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"🏗️  GRAPHE CONTRACTÉ CRÉÉ")
    print(f"{'='*80}")
    print(f"Nombre de communautés (super-nœuds): {G_contracted.number_of_nodes()}")
    print(f"Nombre de connexions inter-communautés: {G_contracted.number_of_edges()}")
    print(f"\n📊 Tailles des communautés:")
    
    # Afficher les tailles de communautés triées
    sizes = [(comm_id, data['size']) for comm_id, data in G_contracted.nodes(data=True)]
    sizes.sort(key=lambda x: x[1], reverse=True)
    
    for comm_id, size in sizes[:10]:  # Top 10
        print(f"   Communauté {comm_id}: {size} genera")
    
    if len(sizes) > 10:
        print(f"   ... et {len(sizes) - 10} autres communautés")
    
    print(f"{'='*80}\n")
    
    return G_contracted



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



def visualize_communities(G_contracted, communities_dict, min_edge_weight=0):
    """
    Visualise le graphe contracté avec communautés comme super-nœuds
    
    Args:
        G_contracted: graphe contracté créé par create_contracted_graph()
        communities_dict: dict {community_id: [list_of_genera]}
        min_edge_weight: seuil minimal pour afficher les arêtes inter-communautés
    
    Returns:
        None (affiche le graphique)
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    import matplotlib.cm as cm
    
    # ========================================================================
    # ÉTAPE 1 : FILTRER LES ARÊTES SELON LE SEUIL
    # ========================================================================
    # Si l'utilisateur veut seulement voir les connexions fortes
    if min_edge_weight > 0:
        edges_to_remove = []
        for u, v, data in G_contracted.edges(data=True):
            if data['weight'] < min_edge_weight:
                edges_to_remove.append((u, v))
        
        G_display = G_contracted.copy()
        G_display.remove_edges_from(edges_to_remove)
        print(f"⚠️  {len(edges_to_remove)} arêtes filtrées (poids < {min_edge_weight})")
    else:
        G_display = G_contracted
    
    # ========================================================================
    # ÉTAPE 2 : CALCULER LES POSITIONS DES SUPER-NŒUDS
    # ========================================================================
    # Utiliser spring layout pour espacer naturellement les communautés
    pos = nx.spring_layout(G_display, k=2, iterations=50, seed=42)
    # pos = {0: (x, y), 1: (x, y), ...}
    
    # ========================================================================
    # ÉTAPE 3 : GÉNÉRER LES COULEURS (UNE PAR COMMUNAUTÉ)
    # ========================================================================
    n_communities = G_display.number_of_nodes()
    
    # Utiliser une palette de couleurs
    if n_communities <= 10:
        colors = plt.cm.tab10(range(n_communities))
    elif n_communities <= 20:
        colors = plt.cm.tab20(range(n_communities))
    else:
        colors = plt.cm.rainbow(np.linspace(0, 1, n_communities))
    
    # Créer un mapping {comm_id: couleur}
    node_colors = {}
    for i, comm_id in enumerate(G_display.nodes()):
        node_colors[comm_id] = colors[i]
    
    # ========================================================================
    # ÉTAPE 4 : CALCULER LES TAILLES DES NŒUDS (PROPORTIONNELLES)
    # ========================================================================
    # Taille ∝ nombre de genera dans la communauté
    sizes = [G_display.nodes[node]['size'] for node in G_display.nodes()]
    
    # Normaliser pour la visualisation (entre 500 et 5000 pixels)
    max_size = max(sizes)
    min_size = min(sizes)
    
    node_sizes = []
    for size in sizes:
        if max_size == min_size:
            normalized = 2000
        else:
            normalized = 500 + (size - min_size) / (max_size - min_size) * 4500
        node_sizes.append(normalized)
    
    # ========================================================================
    # ÉTAPE 5 : DESSINER LE GRAPHE
    # ========================================================================
    fig, ax = plt.subplots(figsize=(18, 18))
    
    # -------- Dessiner les ARÊTES (lignes entre communautés) --------
    edge_weights = [data['weight'] for u, v, data in G_display.edges(data=True)]
    
    if edge_weights:
        max_weight = max(edge_weights)
        min_weight = min(edge_weights)
        
        # Normaliser les épaisseurs (entre 0.5 et 10)
        edge_widths = []
        for w in edge_weights:
            if max_weight == min_weight:
                width = 5
            else:
                width = 0.5 + (w - min_weight) / (max_weight - min_weight) * 9.5
            edge_widths.append(width)
        
        # Couleur des arêtes selon le poids
        edge_colors = []
        for w in edge_weights:
            # Normaliser entre 0 et 1 pour la colormap
            if max_weight == min_weight:
                norm_w = 0.5
            else:
                norm_w = (w - min_weight) / (max_weight - min_weight)
            edge_colors.append(plt.cm.YlOrRd(norm_w))  # Jaune → Orange → Rouge
        
        nx.draw_networkx_edges(G_display, pos,
                              width=edge_widths,
                              edge_color=edge_colors,
                              alpha=0.6,
                              ax=ax)
    
    # -------- Dessiner les NŒUDS (communautés) --------
    for i, node in enumerate(G_display.nodes()):
        x, y = pos[node]
        color = node_colors[node]
        size = node_sizes[i]
        
        # Dessiner un cercle
        circle = Circle((x, y), radius=np.sqrt(size)/100, 
                       color=color, ec='black', linewidth=3, alpha=0.8, zorder=2)
        ax.add_patch(circle)
        
        # Ajouter le label (ID de la communauté)
        ax.text(x, y, f"{node}", 
               fontsize=14, fontweight='bold', 
               ha='center', va='center', color='white', zorder=3)
        
        # Ajouter la taille (nombre de genera) en dessous
        ax.text(x, y - np.sqrt(size)/80, f"({G_display.nodes[node]['size']})", 
               fontsize=10, ha='center', va='top', color='black', zorder=3)
    
    # ========================================================================
    # ÉTAPE 6 : TITRE, LÉGENDE ET MISE EN FORME
    # ========================================================================
    ax.set_title(f"Graphe des Communautés (Louvain)\n{n_communities} communautés détectées",
                fontsize=18, fontweight='bold', pad=20)
    
    # Légende avec les 5 plus grosses communautés
    top_communities = sorted(G_display.nodes(data=True), 
                            key=lambda x: x[1]['size'], reverse=True)[:5]
    
    legend_text = "🏆 Top 5 communautés:\n"
    for comm_id, data in top_communities:
        legend_text += f"Com {comm_id}: {data['size']} genera\n"
    
    ax.text(0.02, 0.98, legend_text,
           transform=ax.transAxes, fontsize=11, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Statistiques sur les arêtes
    if G_display.number_of_edges() > 0:
        stats_text = f"🔗 Connexions inter-communautés:\n"
        stats_text += f"Total: {G_display.number_of_edges()}\n"
        if min_edge_weight > 0:
            stats_text += f"Affichées (≥ {min_edge_weight}): {G_display.number_of_edges()}"
        
        ax.text(0.02, 0.02, stats_text,
               transform=ax.transAxes, fontsize=11, verticalalignment='bottom',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    ax.axis('off')
    ax.set_xlim([min(x for x, y in pos.values()) - 0.2, 
                 max(x for x, y in pos.values()) + 0.2])
    ax.set_ylim([min(y for x, y in pos.values()) - 0.2, 
                 max(y for x, y in pos.values()) + 0.2])
    
    plt.tight_layout()
    plt.show()
    
    # ========================================================================
    # ÉTAPE 7 : AFFICHER LES TOP CONNEXIONS INTER-COMMUNAUTÉS
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"🔗 TOP 10 CONNEXIONS INTER-COMMUNAUTÉS (weak ties)")
    print(f"{'='*80}")
    
    # Trier les arêtes par poids décroissant
    edges_sorted = sorted(G_display.edges(data=True), 
                         key=lambda x: x[2]['weight'], reverse=True)
    
    for i, (comm1, comm2, data) in enumerate(edges_sorted[:10], 1):
        size1 = G_display.nodes[comm1]['size']
        size2 = G_display.nodes[comm2]['size']
        print(f"{i:2d}. Com {comm1} ({size1} gen) ←→ Com {comm2} ({size2} gen) | "
              f"Poids: {data['weight']:.3f} | "
              f"{data['n_connections']} connexions | "
              f"Corr moy: {data['mean_corr']:.3f}")
    
    print(f"{'='*80}\n")



def main():
    threshold_to_filter_graph = float(input("Entrez le seuil en-deça duquel vous estimez que les corrélations sont trop faibles: "))
    #number_genera = input("Entrez le nombre de genres les + forts que vous voulez voir dans le graphe: ")
    top_genera = input("En faisant un échantillon (sous-graphe), entrez le top n de genres que vous souhaitez visualiser: ")

    correlation_matrix = get_correlation_matrix()
    graph = build_graph(correlation_matrix,threshold_to_filter_graph, sign='positive')
    #plot_top_genera(graph, int(number_genera), "degree")
    #plot_correlation_distribution(graph)
    #visualize_graph_statistics(graph)


    opt_threshold = find_optimal_threshold(graph, target_density=0.01)
    G_pos_filtered = filter_graph(graph, opt_threshold)
    
    results = detect_communities_louvain(G_pos_filtered, resolution=1.0, remove_isolates=True)  
    communities_dict = results['communities']
    min_corr_for_edges = float(input("Seuil minimal de corrélation pour les arêtes inter-communautés (ex: 0.3): "))
    G_contracted = create_contracted_graph(G_pos_filtered, communities_dict, min_corr_for_edges)
    
    min_edge_display = float(input("Seuil minimal pour afficher les arêtes (0 = toutes): ") or "0")
    visualize_communities(G_contracted, communities_dict, min_edge_weight=min_edge_display)
    

    # === ÉTAPE 5 : VISUALISATION D'UN SOUS-GRAPHE (OPTIONNEL) ===
    print("\n" + "="*80)
    print("ÉTAPE 5 : Visualisation d'un sous-graphe")
    print("="*80)
    
    visualize_subgraph_option = input("Voulez-vous visualiser un sous-graphe ? (o/n): ")
    if visualize_subgraph_option.lower() == 'o':
        top_genera = input("Nombre de genres à afficher dans le sous-graphe (ex: 30): ")
        highlight = input("Genre à mettre en évidence (optionnel, appuyez sur Entrée pour passer): ")
        
        visualize_subgraph(
            G_pos_filtered,  # Utiliser le graphe filtré, pas l'original
            top_genera, 
            selection='degree',
            layout='spring',
            highlight_genus=highlight if highlight else None
        )
    
    # === ÉTAPE 6 : ANALYSE D'UN GENRE SPÉCIFIQUE (OPTIONNEL) ===
        genus_query = input("\nVoulez-vous analyser un genre spécifique ? (o/n): ")
        if genus_query.lower() == 'o':
            genus_name = input("Nom du genre : ")
            get_genus_metrics(G_pos_filtered, genus_name)


if __name__ == "__main__":
    main()








