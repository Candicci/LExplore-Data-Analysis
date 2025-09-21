import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

# 1. Upload both files
otus_df = pd.read_csv('../data/otus_data.csv', index_col=0)
taxa_df = pd.read_csv('../data/taxa_data.csv', index_col=0)

# 2. Clean the raw matrix by handling the NA values and converting into integers the values
otus_df = otus_df.fillna(0).astype(int)

# 3. Clean the column to have a cleaner, more readable name for the Genus 
taxa_df['Genus'] = taxa_df['Genus'].str.replace('g__', '')

# 4. Make sure the indices are aligned so that we only keep the OTUs present in both tables
common_otus = otus_df.index.intersection(taxa_df.index)
otus_df_filtered = otus_df.loc[common_otus]
taxa_df_filtered = taxa_df.loc[common_otus]

# 5. Group the OTUs under the same genus 
genus_df = otus_df_filtered.groupby(taxa_df_filtered['Genus']).sum()

print("Size of the raw abundance matrix :", otus_df.shape)
print("Size of the new matric aggregated by Genus :", genus_df.shape)