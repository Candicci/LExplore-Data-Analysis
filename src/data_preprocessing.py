import pandas as pd
import seaborn as sns
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

#### DATA CLEANING ####

# 1. Upload both files
otus_df = pd.read_csv('../data/otus_data.csv', index_col=0)
taxa_df = pd.read_csv('../data/taxa_data.csv', index_col=0)

# 2. Clean the raw matrix by handling the NA values and converting into integers the values
otus_df = otus_df.fillna(0).astype(int)

# 3. Clean the column to have a cleaner, more readable name for the Genus 
taxa_df['Genus'] = taxa_df['Genus'].str.replace('g__', '')

# 4. Make sure the indices are aligned so that we only keep the OTUs present in both tables
# even though we can see that the first column is the same for both tables, but the file is too long to predict that's it's the same for the rest of them
#otherwise said, we ensure that the df_filtered contains the same OTUs (in the same order) => prerequisite for groupby application
common_otus = otus_df.index.intersection(taxa_df.index)
otus_df_filtered = otus_df.loc[common_otus]
taxa_df_filtered = taxa_df.loc[common_otus]

# 5. Group the OTUs under the same genus 
genus_df = otus_df_filtered.groupby(taxa_df_filtered['Genus']).sum()

print("Size of the raw abundance matrix :", otus_df.shape)
print("Size of the new matric aggregated by Genus :", genus_df.shape)


# Aperçu des valeurs uniques dans 'Genus' après le nettoyage de base
#print("Valeurs uniques dans 'Genus':")
#print(taxa_df_filtered['Genus'].unique()[:50])  # Affiche les 50 premières
#print(f"\nNombre d'OTUs avec un genre non défini : {(taxa_df_filtered['Genus'] == '').sum()}")


#### DATA NORMALIZATION ####

# 1°) Obtain the proportions (integers)
sum_per_sample = genus_df.sum(axis=0) # total frequency per column
genus_normalized_df = genus_df / sum_per_sample #vectorized operation to divide each entry by the total

# 2°) Apply the centered log ratio on them proportions

# function to apply the CLR transformation (assuming that 1 column = 1 sample)
def clr_transform(df):
    """
    Applique la transformation CLR à un vecteur 1D (une colonne de données).
    Gère les zéros avec un pseudo-count.
    """
    pseudo_count = 1e-10
    df_modified = df.copy()
  
    zero_mask = df_modified < 1e-12 # detect the null values
    
    # apply the pseudo count to the null values only 
    df_modified[zero_mask] = df_modified[zero_mask] + pseudo_count

    # 
    geometric_mean = np.exp(np.log(df_modified).mean(axis=0))

    clr_df = np.log(df_modified / geometric_mean)
    return clr_df 

    
genus_clr_df = clr_transform(genus_normalized_df.T).T  # Transposed to act on the columns

correlation_matrix = genus_clr_df.T.corr(method='spearman')
print(correlation_matrix.head())


### DATA VISUALIZATION - HEATMAP OF THE CORRELATION MATRIX ###

# Sélectionner un sous-ensemble de la matrice (ex: 50 premiers genres) car elle est trop large (taille de (2000x2000))
subset_size = 50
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

### GRAPH TO ESTABLISH COMMUNITIES BETWEEN THE GENERA FROM THE CORRELATION MATRIX ###
