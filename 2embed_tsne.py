#!/home/odeth/miniforge/envs/esm3/bin/python
#!/home/alejandro/miniconda3/envs/esm3/bin/python
# %% [markdown]
# In this notebook we will see how to embed a batch of sequences using ESM C, as well as explore its different layers

# %%
"""
Description:
Genera embeddings de proteínas con el modelo ESM-3 y realiza reducción de dimensionalidad
usando t-SNE en diferentes capas de la red.  
Clasifica enzimas en distintos tipos (euTr, euHy, baTr, baHy, arTr, arHy, unknown) y
visualiza sus distribuciones.  

Además, agrupa específicamente las transferasas en 3 clusters mediante K-means,
exportando resultados en TSV y FASTA para posteriores análisis.

Usage:
    python embedding_tsne_clustering.py proteins.csv

Input:
    - CSV con columnas: name, sequence, activity

Output:
    - Archivo .pt con embeddings generados
    - Gráficas t-SNE coloreadas por tipo de enzima
    - Archivo .tsv con coordenadas y clusters de transferasas
    - Archivo .fasta con secuencias de transferasas etiquetadas por cluster
"""
## imports
import sys
import os
import torch
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE  # Cambiado de PCA a TSNE
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import silhouette_score

# Data manipulation and visualization imports
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import socket

# ESM-specific imports
from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig, LogitsOutput

# %%
# Define model n config
EMBEDDING_CONFIG = LogitsConfig(sequence=True, return_embeddings=True, return_hidden_states=True)
model = ESMC.from_pretrained("esmc_300m").to("cpu")  # or "cpu" or "cuda"
# protein_csv_path = "/home/odeth/esm3/proteins.csv"
protein_csv_path = "/home/odeth/esm3/combined_proteins_abe.csv"
embeddings_out = protein_csv_path.replace('csv', 'pt')

# %%
# funciones de ayuda para embeddings
def embed_sequence(model: ESMC, sequence: str) -> LogitsOutput:
    protein = ESMProtein(sequence=sequence)
    protein_tensor = model.encode(protein)
    output = model.logits(protein_tensor, EMBEDDING_CONFIG)
    return output

def batch_embed(model: ESMC, inputs):
    return [embed_sequence(model, seq) for seq in inputs]

# %%
# read sequences from a csv file
amy_path = protein_csv_path
df = pd.read_csv(amy_path)
df = df[["name", "sequence", "activity"]]

# %%
# Hacer los embedding de todas las secuencias
if not os.path.isfile(embeddings_out):
    outputs = batch_embed(model, df["sequence"].tolist())
    all_mean_embeddings = [
        torch.mean(output.hidden_states, dim=-2).squeeze() for output in outputs
    ]
    torch.save(all_mean_embeddings, embeddings_out)
else:
    print(f"Loaded {embeddings_out}")
    all_mean_embeddings = torch.load(embeddings_out, map_location=torch.device('cpu'))

print("embedding shape [num_layers, hidden_size]:", all_mean_embeddings[0].shape)



# Assign enzyme type for coloring
def classify(row):
    name = row["name"].lower()
    if name.startswith("eutr"):
        return "euTr"
    elif name.startswith("euhy"):
        return "euHy"
    elif name.startswith("batr"):
        return "baTr"
    elif name.startswith("bahy"):
        return "baHy"
    elif name.startswith("artr"):
        return "arTr"
    elif name.startswith("arhy"):
        return "arHy"
    else:
        return "unknown"

df["enzyme_type"] = df.apply(classify, axis=1)

# Color palette
palette = {
    "euTr": "green",
    "euHy": "pink",
    "baTr": "blue",
    "baHy": "red",
    "arHy": "purple",
    "arTr": "orange",
    "unknown": "gray",
}

# %% [markdown]
# Probar los embeddings de distintas layers usando t-SNE

# %
N_KMEANS_CLUSTERS = 5

# %%
# funcion para graficar los embeddings con t-SNE
def plot_embeddings_at_layer(all_mean_embeddings: torch.Tensor, layer_idx: int):
    layer_idx = 13
    stacked_mean_embeddings = torch.stack(
        [embedding[layer_idx, :].cpu().float() for embedding in all_mean_embeddings]
    ).cpu().numpy()

    # Usar t-SNE en lugar de PCA
    tsne = TSNE(n_components=3, perplexity=30, random_state=42)
    projected_mean_embeddings = tsne.fit_transform(stacked_mean_embeddings)

    kmeans = KMeans(n_clusters=N_KMEANS_CLUSTERS, random_state=0).fit(projected_mean_embeddings)
    rand_index = adjusted_rand_score(df["activity"], kmeans.labels_)

# ================================= graphs ======================================
    
    plt.figure(figsize=(6, 6))
    sns.scatterplot(
        x=projected_mean_embeddings[:, 0],
        y=projected_mean_embeddings[:, 1],
        hue=df["enzyme_type"],
        palette=palette,
    )
    plt.title(
        f"t-SNE of mean embeddings at layer {layer_idx}. \nk = {N_KMEANS_CLUSTERS}"
    )
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.show()

    plt.figure(figsize=(6, 6))
    sns.scatterplot(
        x=projected_mean_embeddings[:, 1],
        y=projected_mean_embeddings[:, 2],
        hue=df["enzyme_type"],
        palette=palette,
    )
    plt.title(
        f"t-SNE of mean embeddings at layer {layer_idx}. \nk = {N_KMEANS_CLUSTERS}"
    )
    plt.xlabel("t-SNE 2")
    plt.ylabel("t-SNE 3")
    plt.show()


def get_members(df, all_mean_embeddings: torch.Tensor, layer_idx: int):
    df = df.copy()

    # Stack embeddings
    stacked_mean_embeddings = torch.stack(
        [embedding[layer_idx, :].cpu().float() for embedding in all_mean_embeddings]
    ).cpu().numpy()

    # Perform t-SNE
    tsne = TSNE(n_components=3, perplexity=30, random_state=42)
    projected_embeddings = tsne.fit_transform(stacked_mean_embeddings)

    # Assign to full DataFrame
    df['tsne_comp1'] = projected_embeddings[:, 0]
    df['tsne_comp2'] = projected_embeddings[:, 1]
    df['tsne_comp3'] = projected_embeddings[:, 2]

    # Then filter
    df_t = df[df['activity'] == 'T'].copy()

    # Perform K-means clustering with dimensions 2 and 3
    tsne_coords_t_2d = df_t[['tsne_comp2', 'tsne_comp3']].values
    n_clusters_t = 3  # Hay 3 grupos segun la inspeccion visual
    kmeans = KMeans(n_clusters=n_clusters_t, random_state=42, n_init=10)

    # Add KMeans group to the DataFrame
    df_t['cluster_id'] = kmeans.fit_predict(tsne_coords_t_2d)
    print(df_t.columns)

    # Print results
    for name, row in df_t.iterrows():
        print(f"{row['cluster_id']}\t{row['name']}")
    # sys.exit()

    plt.figure(figsize=(6, 6))
    sns.scatterplot(
        x=df_t["tsne_comp2"],
        y=df_t["tsne_comp3"],
        hue=df_t["cluster_id"],
    )
    plt.title(
        f"t-SNE of mean embeddings at layer {layer_idx}. \k = {N_KMEANS_CLUSTERS}"
    ) 
    plt.xlabel("t-SNE 2")
    plt.ylabel("t-SNE 3")
    plt.show()
    return df_t
# %%
# graficar los t-SNE para las distintas layers
# plot_embeddings_at_layer(all_mean_embeddings, layer_idx=13)

# Agrupar las transferasas en 3 grupos, mostrar y salvar:
transferases= get_members(df,all_mean_embeddings, layer_idx=13)

save_df = transferases.loc[:, ['name', 'cluster_id', 'tsne_comp1', 'tsne_comp2', 'tsne_comp3']]
save_df.to_csv(f"{amy_path.replace('proteins.csv','clustered_transferases.tsv')}", sep="\t")

with open(f"{amy_path.replace('proteins.csv','transferase_by_cluster.fasta')}", 'w') as f:
    for i,row in transferases.iterrows():
        f.write(f">{row['name']}_{row['cluster_id']}\n{row['sequence']}\n")

# %% [markdown]
# We see how t-SNE separates structural classes at layer 10. Experiment with perplexity (e.g., 20-40) for your 500 proteins.