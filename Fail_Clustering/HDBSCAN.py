import hdbscan
from sklearn.decomposition import PCA
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spacy
import json
import re
import unicodedata
import matplotlib.cm as cm

nlp = spacy.load("en_core_web_sm")

with open("data/trained_models/pythia28_dpo_humanv1.json") as f:
    data = json.load(f)

df = pd.DataFrame({
    "conversation": list(data.keys()),
    "response": list(data.values())
})

df_sample = df

def clean_text(text):
    text = unicodedata.normalize('NFKD', text)
    text = text.lower()
    text = re.sub(r'\b\d+\b', '', text)
    text = re.sub(r'[^\w\s\']', ' ', text)
    contractions = {
        "don't": "do not", "can't": "cannot", "won't": "will not",
        "n't": " not", "'re": " are", "'s": " is", "'d": " would",
        "'ll": " will", "'t": " not", "'ve": " have", "'m": " am"
    }
    for contraction, expansion in contractions.items():
        text = text.replace(contraction, expansion)
    text = text.replace("'", "")
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df_sample["cleaned_response"] = df_sample["response"].apply(clean_text)

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(df_sample['cleaned_response'].tolist(), show_progress_bar=True)
print('got sentence embeddings')

# Reduce dimensions
pca_pre = PCA(n_components=0.7)
embeddings_reduced = pca_pre.fit_transform(embeddings)
print(f"Reduced to {embeddings_reduced.shape[1]} components ({pca_pre.explained_variance_ratio_.sum():.2%} variance)")

# HDBSCAN
# metric='euclidean'
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=15,       # minimum points to form a cluster
    min_samples=5,             # controls how conservative noise labeling is (lower = less noise)
    metric='euclidean',
    cluster_selection_method='eom',  # 'eom' (default) or 'leaf' for finer-grained clusters
    prediction_data=True   
)
clusterer.fit(embeddings_reduced)
cluster_labels = clusterer.labels_

soft_scores = hdbscan.all_points_membership_vectors(clusterer)
confidence = soft_scores.max(axis=1)

# 2D projection for visualization only
pca_2d = PCA(n_components=2)
coords_2d = pca_2d.fit_transform(embeddings_reduced)
x, y = coords_2d[:, 0], coords_2d[:, 1]

n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
n_noise = np.sum(cluster_labels == -1)
print(f"Estimated no. of clusters: {n_clusters}")
print(f"Estimated no. of noise points: {n_noise} ({n_noise/len(cluster_labels):.1%})")

# Coloring
unique_clusters = sorted(set(cluster_labels[cluster_labels != -1]))
palette = cm.tab20.colors
color_map = {label: palette[i % len(palette)] for i, label in enumerate(unique_clusters)}
color_map[-1] = (0.7, 0.7, 0.7)
colors = [color_map[label] for label in cluster_labels]

# Plot — scale point size by soft membership confidence so noise fades out visually
sizes = np.where(cluster_labels == -1, 5, 15 * confidence + 5)

fig, ax = plt.subplots(figsize=(12, 8))
scatter = ax.scatter(x, y, c=colors, s=sizes, alpha=0.6, linewidths=0)

# Annotate cluster centers
for label in unique_clusters:
    mask = cluster_labels == label
    cx, cy = x[mask].mean(), y[mask].mean()
    ax.annotate(str(label), (cx, cy), fontsize=7, ha='center', color='black',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.5))

ax.set_title(f"HDBSCAN Clusters (n={n_clusters} clusters, {n_noise} noise points)")
plt.tight_layout()
plt.savefig("hdbscan_clusters_human.png", dpi=300, bbox_inches="tight")
plt.show()