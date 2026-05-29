import pandas as pd
import json
# import tensorflow as tf
# import tensorflow_hub as hub
from sentence_transformers import SentenceTransformer
import random
import umap
import hdbscan
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from itertools import product
import spacy

print(umap.__version__)
random.seed(42)
nlp = spacy.load("en_core_web_sm")

with open("data/trained_models/pythia28_dpo_humanv1.json") as f:
    data = json.load(f)

df = pd.DataFrame({
    "conversation": list(data.keys()),
    "response": list(data.values())
})


def split_sentences(text):
    doc = nlp(text)
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]

df_sample = df.sample(n=4000, random_state=42)

# df["sentences"] = df["response"].apply(split_sentences)
# sentence_df = df[["sentences"]].explode("sentences").reset_index(names="response_idx")
# sentence_df.columns = ["response_idx", "sentence"]

# model = SentenceTransformer('all-MiniLM-L6-v2')
# embeddings = model.encode(sentence_df['sentence'].tolist(), show_progress_bar=True)
# embeddings_sample = model.encode(df_sample['sentence'].tolist(), show_progress_bar=True)

# Trying suggestion from Claude
# Embed at response level, not sentence level
model = SentenceTransformer('all-mpnet-base-v2')
embeddings = model.encode(df_sample['response'].tolist(), show_progress_bar=True)

def generate_clusters(message_embeddings, n_neighbors, n_components, min_cluster_size, random_state = None):

    umap_embeddings = (umap.UMAP(n_neighbors=n_neighbors, 
                                n_components=n_components, 
                                metric='cosine', 
                                random_state=random_state)
                            .fit_transform(message_embeddings))

    clusters = hdbscan.HDBSCAN(min_cluster_size = min_cluster_size,
                               metric='euclidean', 
                               cluster_selection_method='eom',
                               gen_min_span_tree=True).fit(umap_embeddings)

    return clusters

def grid_search_clusters(embeddings, n_neighbors_range, n_components_range, min_cluster_size_range, random_state=42):
    results = []
    
    for n_neighbors, n_components, min_cluster_size in product(
        n_neighbors_range, n_components_range, min_cluster_size_range
    ):
        clusters = generate_clusters(
            embeddings, n_neighbors, n_components, min_cluster_size, random_state
        )
        
        labels = clusters.labels_
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        noise_ratio = (labels == -1).sum() / len(labels)
        
        # HDBSCAN computes this internally — higher is better (range: -1 to 1)
        score = clusters.relative_validity_
        
        results.append({
            'n_neighbors': n_neighbors,
            'n_components': n_components,
            'min_cluster_size': min_cluster_size,
            'n_clusters': n_clusters,
            'noise_ratio': noise_ratio,
            'dbcv_score': score
        })
    
    return pd.DataFrame(results).sort_values('dbcv_score', ascending=False)

def plot_clusters(embeddings, clusters, random_state=42):
    # 2D UMAP just for visualization
    # n_neighbors and n_components is independent from the clustering itself, just the best settings for this 2D visualization
    umap_2d = umap.UMAP(n_neighbors=30, n_components=2, metric='cosine', random_state=random_state).fit_transform(embeddings)
    
    labels = clusters.labels_
    unique_labels = sorted(set(labels))
    n_clusters = len([l for l in unique_labels if l != -1])
    
    # Color map: noise points grey, clusters colored
    colors = cm.tab20(np.linspace(0, 1, n_clusters))
    color_map = {label: colors[i] for i, label in enumerate([l for l in unique_labels if l != -1])}
    color_map[-1] = [0.7, 0.7, 0.7, 0.3]  # grey + transparent for noise
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot noise first so clusters render on top
    noise_mask = labels == -1
    if noise_mask.any():
        ax.scatter(umap_2d[noise_mask, 0], umap_2d[noise_mask, 1],
                   c=[color_map[-1]], s=8, label='Noise', zorder=1)
    
    for label in unique_labels:
        if label == -1:
            continue
        mask = labels == label
        ax.scatter(umap_2d[mask, 0], umap_2d[mask, 1],
                   c=[color_map[label]], s=15, label=f'Cluster {label} (n={mask.sum()})',
                   zorder=2, alpha=0.8)
        
        # Annotate cluster center
        cx, cy = umap_2d[mask, 0].mean(), umap_2d[mask, 1].mean()
        ax.annotate(str(label), (cx, cy), fontsize=11, fontweight='bold',
                    ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.6))
    
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=9)
    ax.set_title(f'HDBSCAN Clusters ({n_clusters} clusters, '
                 f'{noise_mask.sum()} noise points)', fontsize=13)
    ax.set_xlabel('UMAP 1')
    ax.set_ylabel('UMAP 2')
    plt.tight_layout()
    plt.savefig('clusters_tuesday.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("Saved to clusters.png")

# results = grid_search_clusters(
#     embeddings_sample,
#     n_neighbors_range=[10, 15, 30],
#     n_components_range=[5, 10, 15, 20],
#     min_cluster_size_range=[5, 8, 10, 15, 25]
# )

# Trying suggestion from Claude
# results = grid_search_clusters(
#     embeddings,
#     n_neighbors_range=[30, 50, 75],
#     n_components_range=[5, 10, 15, 20],
#     min_cluster_size_range=[3, 5, 8, 10, 15]
# )

# print(results.head(10))
# good_results = results[
#     (results['noise_ratio'] < 0.3) &  
#     (results['n_clusters'] >= 5) &   
#     (results['n_clusters'] <= 50) 
# ]
# print(good_results.head(10))

# best = good_results.iloc[0]
# final_clusters = generate_clusters(
#     embeddings_sample,
#     n_neighbors=int(best['n_neighbors']),
#     n_components=int(best['n_components']),
#     min_cluster_size=int(best['min_cluster_size']),
#     random_state=42
# )

final_clusters = generate_clusters(
    embeddings,
    n_neighbors=75,
    n_components=5,
    min_cluster_size=5,
    random_state=42
)
plot_clusters(embeddings, final_clusters)


# clusters = generate_clusters(embeddings, n_neighbors=30, n_components=15, min_cluster_size=10, random_state=42)
# plot_clusters(embeddings, clusters)
# df['cluster_label'] = clusters.labels_
# df.to_csv('clusters_human_responses.csv', index=False)

# umap_2d_sample = umap.UMAP(n_neighbors=15, n_components=2, metric='cosine', random_state=42).fit_transform(embeddings_sample)

# plt.figure(figsize=(10, 7))
# plt.scatter(umap_2d_sample[:, 0], umap_2d_sample[:, 1], s=5, alpha=0.5)
# plt.title("UMAP 2D projection of response embeddings sample n=1000")
# plt.savefig("umap_2d_sample.png", dpi=150)

# umap_2d = umap.UMAP(n_neighbors=15, n_components=2, metric='cosine', random_state=42).fit_transform(embeddings)

# plt.figure(figsize=(10, 7))
# plt.scatter(umap_2d[:, 0], umap_2d[:, 1], s=5, alpha=0.5)
# plt.title("UMAP 2D projection of response embeddings")
# plt.savefig("umap_2d.png", dpi=150)


#     n_neighbors  n_components  min_cluster_size  n_clusters  noise_ratio  dbcv_score
# 62           30            15                10           6     0.003509    0.951881
# 27           15             5                15           7     0.004679    0.947880
# 44           15            20                10           9     0.003509    0.947355
# 43           15            20                 8           9     0.002573    0.945658
# 45           15            20                15           7     0.004913    0.944768
# 39           15            15                15           7     0.004445    0.944217
# 38           15            15                10          10     0.004679    0.944050
# 28           15             5                25           5     0.005264    0.936812
# 66           30            20                 5          14     0.012282    0.936764
# 40           15            15                25           5     0.005147    0.935445

# def score_clusters(clusters, prob_threshold = 0.05):
#     """
#     Returns the label count and cost of a given cluster supplied from running hdbscan
#     """
    
#     cluster_labels = clusters.labels_
#     label_count = len(np.unique(cluster_labels))
#     total_num = len(clusters.labels_)
#     cost = (np.count_nonzero(clusters.probabilities_ < prob_threshold)/total_num)
    
#     return label_count, cost

# def random_search(embeddings, space, num_evals):
#     """
#     Randomly search hyperparameter space and limited number of times 
#     and return a summary of the results
#     """
    
#     results = []
    
#     for i in range(num_evals):
#         n_neighbors = random.choice(space['n_neighbors'])
#         n_components = random.choice(space['n_components'])
#         min_cluster_size = random.choice(space['min_cluster_size'])
        
#         clusters = generate_clusters(embeddings, 
#                                      n_neighbors = n_neighbors, 
#                                      n_components = n_components, 
#                                      min_cluster_size = min_cluster_size, 
#                                      random_state = 42)
    
#         label_count, cost = score_clusters(clusters, prob_threshold = 0.05)
                
#         results.append([i, n_neighbors, n_components, min_cluster_size, 
#                         label_count, cost])
    
#     result_df = pd.DataFrame(results, columns=['run_id', 'n_neighbors', 'n_components', 
#                                                'min_cluster_size', 'label_count', 'cost'])
    
#     return result_df.sort_values(by='cost')

# space = {'n_neighbors': range(12, 16), 
#         'n_components': range(3, 7), 
#         'min_cluster_size': range(2, 16), 
#         'random_state': 42}

# random_use = random_search(embeddings, space, 100)

# pd.set_option('display.max_columns', None)
# pd.set_option('display.width', None)

# print(random_use.head(50))
# print(f"\nBest run: {random_use.iloc[0].to_dict()}")