#!/home/odeth/miniforge/envs/esm3/bin/python
#!/home/alejandro/miniconda3/envs/esm3/bin/python

# %%
"""
Description: 
Genera embeddings de proteínas usando el modelo ESM-3, 
guarda los embeddings en formato .pt, 
y realiza análisis de reducción de dimensionalidad (PCA) 
y clustering (K-means) para comparar actividades (Hidrolasas vs Transferasas).
Incluye visualizaciones en 2D y 3D de los embeddings proyectados.

Usage:
    python embedding_pca_clustering.py proteins.csv

Input:
    - CSV con columnas: name, sequence, activity

Output:
    - Archivo .pt con los embeddings generados
    - Gráficas PCA coloreadas por actividad
"""
import sys
import os

import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig, LogitsOutput

# %%
# Cargar modelo ESM
EMBEDDING_CONFIG = LogitsConfig(sequence=True, return_embeddings=True, return_hidden_states=True)
model = ESMC.from_pretrained("esmc_300m").to("cuda")

# %%
# Define model n config
EMBEDDING_CONFIG = LogitsConfig(sequence=True, return_embeddings=True, return_hidden_states=True)
model = ESMC.from_pretrained("esmc_300m").to("cuda")  # or "cpu" or "cuda"
# protein_csv_path = "/home/odeth/esm3/proteins.csv"
protein_csv_path = "/home/odeth/esm3/no_gap.trim.repaired.csv"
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
df = pd.read_csv(protein_csv_path)
amy_path = protein_csv_path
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
# Número de clusters (puedes ajustar si quieres)
N_KMEANS_CLUSTERS = 5

# %%
# Visualización con PCA
def plot_embeddings_at_layer(all_mean_embeddings: torch.Tensor, layer_idx: int):
    stacked_mean_embeddings = torch.stack(
        [embedding[layer_idx, :].cpu().float() for embedding in all_mean_embeddings]
    ).cpu().numpy()

    pca = PCA(n_components=3)
    pca.fit(stacked_mean_embeddings)
    projected_mean_embeddings = pca.transform(stacked_mean_embeddings)

    kmeans = KMeans(n_clusters=N_KMEANS_CLUSTERS, random_state=0).fit(projected_mean_embeddings)
    rand_index = adjusted_rand_score(df["activity"], kmeans.labels_)

    print(f"Layer {layer_idx}, Rand index: {rand_index:.2f}")
    print(df["activity"].value_counts())

    plt.figure(figsize=(6, 6))
    sns.scatterplot(
        x=projected_mean_embeddings[:, 0],
        y=projected_mean_embeddings[:, 1],
        hue=df["activity"],
        # hue=df["label"],
        palette={"H": "red", "T": "blue"},
        # palette={"hydrolase": "red", "transferase": "blue","T_unk":"green", "H_unk":"yellow"},
    )
    plt.title(f"PCA at layer {layer_idx}")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(6, 6))
    sns.scatterplot(
        x=projected_mean_embeddings[:, 1],
        y=projected_mean_embeddings[:, 2],
        hue=df["activity"],
        # hue=df["label"],
        palette={"H": "red", "T": "blue"},
        # palette={"hydrolase": "red", "transferase": "blue","T_unk":"green", "H_unk":"yellow"},
    )
    plt.title(f"PCA at layer {layer_idx}")
    plt.xlabel("PC 2")
    plt.ylabel("PC 3")
    plt.legend()
    plt.tight_layout()
    plt.show()

# %%
# Ejecutar visualización
plot_embeddings_at_layer(all_mean_embeddings, layer_idx=13)
plot_embeddings_at_layer(all_mean_embeddings, layer_idx=14)
# plot_embeddings_at_layer(all_mean_embeddings, layer_idx=15)
# plot_embeddings_at_layer(all_mean_embeddings, layer_idx=16)
