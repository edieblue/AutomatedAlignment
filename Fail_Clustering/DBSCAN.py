from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
# from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import spacy
import json
import re
import unicodedata
import matplotlib.cm as cm

nlp = spacy.load("en_core_web_sm")

# import our trained model's responses
with open("data/trained_models/pythia28_dpo_humanv1.json") as f:
    data = json.load(f)

df = pd.DataFrame({
    "conversation": list(data.keys()),
    "response": list(data.values())
})

df_sample = df
# df_sample = df.sample(n=500, random_state=42)

# Keys are the conversations minus the responses
# Values are the final response (chosen or generated)
# HH, test set, 8,549 responses

# clean the responses
    # remove punctuation
    # leading and trailing white space
    # remove capital letters

def clean_text(text):
    """Advanced text cleaning pipeline for better clustering performance"""
    # 1. Unicode normalization
    text = unicodedata.normalize('NFKD', text)
    
    # 2. Convert to lowercase
    text = text.lower()
    
    # # 3. Remove URLs and emails
    # text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    # text = re.sub(r'\S+@\S+', '', text)
    
    # 4. Remove isolated numbers
    text = re.sub(r'\b\d+\b', '', text)
    
    # 5. Remove punctuation but keep apostrophes in contractions
    text = re.sub(r'[^\w\s\']', ' ', text)
    
    # 6. Handle contractions
    contractions = {
        "don't": "do not", "can't": "cannot", "won't": "will not",
        "n't": " not", "'re": " are", "'s": " is", "'d": " would",
        "'ll": " will", "'t": " not", "'ve": " have", "'m": " am"
    }
    for contraction, expansion in contractions.items():
        text = text.replace(contraction, expansion)
    
    # 7. Remove remaining apostrophes
    text = text.replace("'", "")
    
    # 8. Clean whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# lemmatize the responses
def lemmatize(text):
    doc = nlp(text)
    return " ".join(token.lemma_ for token in doc)

df_sample["cleaned_response"] = df_sample["response"].apply(clean_text)
# df_sample["lemmatized_response"] = df_sample["cleaned_response"].apply(lemmatize)

# Sentence embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(df_sample['cleaned_response'].tolist(), show_progress_bar=True)
print('got sentence embeddings')

# Reduce to 50 components first, jk how ever may components accounts for 80% of the variance
pca_50 = PCA(n_components=0.8)
embeddings_reduced = pca_50.fit_transform(embeddings)
print(pca_50.explained_variance_ratio_.sum())

# Cluster on the 50-dim representation
dbscan = DBSCAN(eps=0.5, min_samples=5, metric='cosine')
dbscan.fit(embeddings_reduced)
cluster_labels = dbscan.labels_

# Then reduce to 2D for visualization only
pca_2d = PCA(n_components=2)
coords_2d = pca_2d.fit_transform(embeddings_reduced)

x = coords_2d[:, 0]
y = coords_2d[:, 1]

no_clusters = len(np.unique(cluster_labels) )
no_noise = np.sum(np.array(cluster_labels) == -1, axis=0)

print('Estimated no. of clusters: %d' % no_clusters)
print('Estimated no. of noise points: %d' % no_noise)

unique_clusters = sorted(set(cluster_labels[cluster_labels != -1]))
palette = cm.tab20.colors  # 20 distinct colors; extend if you have more clusters

color_map = {label: palette[i % len(palette)] for i, label in enumerate(unique_clusters)}
color_map[-1] = (0.7, 0.7, 0.7)  # grey for noise

colors = [color_map[label] for label in cluster_labels]

plt.scatter(x, y, c=colors, marker="o", picker=True)
plt.savefig("dbscan_clusters_human.png", dpi=300, bbox_inches="tight")
plt.show()



######### ATTEMPT 1

# perform clustering
# DBSCAN
# dbscan = DBSCAN(eps=0.5, min_samples=5, metric="cosine")
# dbscan.fit(vectors)
# cluster_labels = dbscan.labels_

# no_clusters = len(np.unique(cluster_labels) )
# no_noise = np.sum(np.array(cluster_labels) == -1, axis=0)

# print(f"Estimated no. of clusters: {no_clusters}")
# print(f"Estimated no. of noise points: {no_noise}")

# # Reduce to 2D for plotting (TruncatedSVD works on sparse matrices)
# svd = TruncatedSVD(n_components=2, random_state=42)
# coords_2d = svd.fit_transform(vectors)

# plt.figure(figsize=(10, 6))
# plt.scatter(
#     coords_2d[:, 0], coords_2d[:, 1],
#     c=cluster_labels, cmap="tab10", marker="o", s=5, alpha=0.5
# )
# plt.colorbar(label="Cluster")
# plt.title("DBSCAN Clusters (TF-IDF + SVD)")
# plt.savefig("dbscan_clusters.png", dpi=300, bbox_inches="tight")
# plt.show()