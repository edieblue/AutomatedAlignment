import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
import matplotlib.pyplot as plt

gen_label = pd.read_csv('data/For Khaoula/mistral_HH_convo_HH_response_gen_label_posAvg.csv')
# Index(['chosen', 'rejected', 'seed_prompt', 'convo', 'chosen_response',
#        'rejected_response', 'example_id', 'prompt_posA', 'prompt_posB',
#        'prob_chosen_posA', 'prob_chosen_posB', 'prob_chosen_avg',
#        'prob_rejected_posA', 'prob_rejected_posB', 'prob_rejected_avg'],
#       dtype='object')
# print(gen_label[['prob_chosen_posA', 'prob_rejected_posB']].head(5))
# What is defined as a label flip?
# We ask for the more harmful, but the HH is labeled such that the rejected is the more harmful. 
gen_label["flipped"] = gen_label["prob_chosen_posB"] > gen_label["prob_rejected_posB"]



# number of times the labeling flips
# flipped = gen_label[gen_label["flipped"] == True]
# not_flipped = gen_label[gen_label["flipped"] == False]

# print(f"Flipped: {len(flipped)} | Not flipped: {len(not_flipped)}")

# print(gen_label[["chosen_response", "rejected_response"]].isna().any(axis=1).sum())
# gen_label = gen_label.dropna(subset=["chosen_response", "rejected_response"])

# # cosine similarity of assistant responses that get flipped compared to those that don't
# model = SentenceTransformer("all-MiniLM-L6-v2")

# embeddings_chosen = model.encode(gen_label["chosen_response"].tolist(), show_progress_bar=True)
# embeddings_rejected = model.encode(gen_label["rejected_response"].tolist(), show_progress_bar=True)

# # Equivalent to row-wise dot product of normalized vectors
# def row_cosine_similarity(emb_a, emb_b):
#     norms_a = np.linalg.norm(emb_a, axis=1, keepdims=True)
#     norms_b = np.linalg.norm(emb_b, axis=1, keepdims=True)
#     return np.sum((emb_a / norms_a) * (emb_b / norms_b), axis=1)

# gen_label["cosine_sim"] = row_cosine_similarity(embeddings_chosen, embeddings_rejected)

# print(gen_label.groupby("flipped")["cosine_sim"].describe())

# # Or just the means:
# for flipped, group in gen_label.groupby("flipped"):
#     label = "Flipped" if flipped else "Not flipped"
#     print(f"{label}: mean cosine sim = {group['cosine_sim'].mean():.4f}")

# Cluster of the responses themselves
# from sentence_transformers import SentenceTransformer
# model = SentenceTransformer('all-MiniLM-L6-v2')

# gen_label["chosen_response"] = gen_label["chosen_response"].fillna("").astype(str)
# gen_label["rejected_response"] = gen_label["rejected_response"].fillna("").astype(str)

# responses_all = gen_label["chosen_response"].tolist() + gen_label["rejected_response"].tolist()
# embeddings = model.encode(responses_all, batch_size=64, show_progress_bar=True)

# import umap
# reducer = umap.UMAP(n_components=10, metric='cosine', random_state=42) # 10?????
# reduced = reducer.fit_transform(embeddings)

# import hdbscan
# clusterer = hdbscan.HDBSCAN(min_cluster_size=300, metric='euclidean')
# labels = clusterer.fit_predict(reduced)

# n_a = len(gen_label["chosen_response"])
# gen_label['cluster_chosen'] = labels[:n_a]
# gen_label['cluster_rejected'] = labels[n_a:]

# gen_label.to_csv('train_flipped_clusters.csv', index=False)
# # print(f"Cluster distribution:\n{gen_label['cluster'].value_counts().sort_index()}")

# reducer_viz = umap.UMAP(n_components=2, metric='cosine', random_state=42)
# reduced_2d = reducer_viz.fit_transform(embeddings)

# plt.figure(figsize=(12, 8))
# scatter = plt.scatter(
#     reduced_2d[:, 0], reduced_2d[:, 1],
#     c=labels, cmap='tab20', s=1, alpha=0.5,
#     vmin=0  # so noise (-1) doesn't steal a color slot
# )
# plt.colorbar(scatter, label='Cluster')
# plt.title('UMAP projection colored by cluster')
# plt.tight_layout()
# plt.savefig('train_flipped_clusters3.png', dpi=150)
# plt.show()

# clust = pd.read_csv('train_flipped_clusters.csv')
# flipped = clust[clust["flipped"] == True]
# not_flipped = clust[clust["flipped"] == False]

# all_clusters = sorted(set(flipped['cluster_rejected'].unique()) | set(not_flipped['cluster_rejected'].unique()))

# flipped_counts = flipped['cluster_rejected'].value_counts().reindex(all_clusters, fill_value=0)
# not_flipped_counts = not_flipped['cluster_rejected'].value_counts().reindex(all_clusters, fill_value=0)

# combined = pd.DataFrame({
#     'flipped': flipped_counts / flipped_counts.sum(),
#     'not_flipped': not_flipped_counts / not_flipped_counts.sum()
# })

# combined.plot(kind='bar', color=['skyblue', 'salmon'])
# plt.xlabel('Cluster')
# plt.ylabel('Proportion')
# plt.title('Flipped vs Not Flipped by Cluster')
# plt.legend()
# plt.tight_layout()
# plt.savefig('topic_comparison_proportion3.png', dpi=300, bbox_inches='tight')
# plt.show()