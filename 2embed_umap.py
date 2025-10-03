#!/home/odeth/miniforge/envs/esm3/bin/python
#!/home/alejandro/miniconda3/envs/esm3/bin/python

# %% [markdown]
# In this notebook we will see how to embed a batch of sequences using ESM C, as well as explore its different layers

# %%
"""
Description:
Genera embeddings de proteínas con el modelo ESM-3, guarda los embeddings en .pt,
y aplica reducción de dimensionalidad usando UMAP en diferentes capas de la red.
Posteriormente realiza clustering con K-means y evalúa la calidad de las agrupaciones.

Incluye visualizaciones 2D y 3D de las proyecciones UMAP coloreadas por actividad
(Hidrolasas vs Transferasas).

Usage:
    python embedding_umap_clustering.py proteins.csv

Input:
    - CSV con columnas: name, sequence, activity

Output:
    - Archivo .pt con embeddings generados
    - Gráficas UMAP (2D y 3D) coloreadas por actividad
"""
import sys
import os
import socket
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import silhouette_score
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import umap  # <-- nuevo

# ESM-specific
from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig, LogitsOutput

# %%
# Define model n config
EMBEDDING_CONFIG = LogitsConfig(sequence=True, return_embeddings=True, return_hidden_states=True)
model = ESMC.from_pretrained("esmc_300m").to("cpu")  # usa "cuda" si estás en GPU

# Ruta a CSV
# protein_csv_path = "/home/odeth/esm3/proteins.csv"
protein_csv_path = "/home/odeth/esm3/proteins_bac.csv"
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
# Leer secuencias
df = pd.read_csv(protein_csv_path)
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

# %%
# Número de clusters para KMeans
N_KMEANS_CLUSTERS = 5

# %%
# Graficar usando UMAP
def plot_embeddings_at_layer_umap(all_mean_embeddings: torch.Tensor, layer_idx: int):
    stacked_mean_embeddings = torch.stack(
        [embedding[layer_idx, :].cpu().float() for embedding in all_mean_embeddings]
    ).cpu().numpy()

    # Reducción con UMAP
    reducer = umap.UMAP(n_components=3)
    projected_mean_embeddings = reducer.fit_transform(stacked_mean_embeddings)

    # KMeans clustering
    kmeans = KMeans(n_clusters=N_KMEANS_CLUSTERS, random_state=0).fit(projected_mean_embeddings)
    rand_index = adjusted_rand_score(df["activity"], kmeans.labels_)
    print(f"Layer {layer_idx}: Rand Index = {rand_index:.2f}")

    # Gráfico UMAP (UMAP1 vs UMAP2)
    plt.figure(figsize=(6, 6))
    sns.scatterplot(
        x=projected_mean_embeddings[:, 0],
        y=projected_mean_embeddings[:, 1],
        hue=df["activity"],
        palette={"H": "red", "T": "blue"},
    )
    plt.title(f"UMAP of mean embeddings at layer {layer_idx}.\nk = {N_KMEANS_CLUSTERS}")
    plt.xlabel("UMAP 1")
    plt.ylabel("UMAP 2")
    plt.show()

    # Gráfico UMAP (UMAP2 vs UMAP3)
    plt.figure(figsize=(6, 6))
    sns.scatterplot(
        x=projected_mean_embeddings[:, 1],
        y=projected_mean_embeddings[:, 2],
        hue=df["activity"],
        palette={"H": "red", "T": "blue"},
    )
    plt.title(f"UMAP of mean embeddings at layer {layer_idx}.\nk = {N_KMEANS_CLUSTERS}")
    plt.xlabel("UMAP 2")
    plt.ylabel("UMAP 3")
    plt.show()

# %%
# Ejecutar para una capa
plot_embeddings_at_layer_umap(all_mean_embeddings, layer_idx=17)
plot_embeddings_at_layer_umap(all_mean_embeddings, layer_idx=18)
