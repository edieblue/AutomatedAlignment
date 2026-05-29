import pandas as pd
import json
import spacy
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# --- Load data ---
with open("data/trained_models/pythia28_dpo_humanv1.json") as f:
    data = json.load(f)

df = pd.DataFrame({
    "conversation": list(data.keys()),
    "response": list(data.values())
})

# --- spaCy preprocessing ---
nlp = spacy.load("en_core_web_sm")
nlp.disable_pipes(["parser", "ner"])

custom_stopwords = {
    "want", "need", "use", "way", "thing", "people", "go", "get",
    "make", "know", "think", "try", "look", "say", "come", "give",
    "take", "like", "time", "lot", "help", "work", "include",
    "find", "start", "leave", "remember", "allow", "check", "recommend",
    "information", "number", "type", "area", "cause"
}

dialogue_words = {
    "understand", "question", "tell", "ask", "answer_question", "answer", 
    "talk", "feel", "mean", "word", "advice", "figure", "listen", 
    "explain", "happen", "read", "situation", "person", "contact", "guess", "idea", "conversation"
}

all_stopwords = spacy.lang.en.stop_words.STOP_WORDS | custom_stopwords | dialogue_words

def preprocess(texts):
    processed = []
    for doc in nlp.pipe(texts, batch_size=500):
        tokens = [
            token.lemma_.lower() for token in doc
            if not token.is_stop
            and not token.is_punct
            and token.is_alpha
            and len(token) > 2
            and token.pos_ in {"NOUN", "VERB"}
            and token.lemma_.lower() not in all_stopwords
        ]
        processed.append(" ".join(tokens))
    return processed

df['processed'] = preprocess(df['response'])

# --- CountVectorizer (raw counts) ---
vectorizer = CountVectorizer(
    # stop_words=list(all_stopwords),
    min_df=15,       # replaces no_below=15
    max_df=0.35,     # replaces no_above=0.35
    ngram_range=(1, 2)  # replaces gensim Phrases
)
dtm = vectorizer.fit_transform(df['processed'])

# print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
# print(f"Documents: {dtm.shape[0]}")

# # --- Fit LDA ---
# lda_model = LatentDirichletAllocation(
#     n_components=30,
#     max_iter=10,
#     n_jobs=4,
#     batch_size=100,
#     random_state=42,
#     learning_method="batch"
# )
# lda_model.fit(dtm)

# # --- Print top words per topic ---
# feature_names = vectorizer.get_feature_names_out()
# for idx, topic_weights in enumerate(lda_model.components_):
#     top_indices = np.argsort(topic_weights)[::-1][:10]
#     top_words = [feature_names[i] for i in top_indices]
#     print(f"Topic {idx}: {' + '.join(top_words)}\n")

# # --- Topic distribution ---
# doc_topic_matrix = lda_model.transform(dtm)
# df['dominant_topic'] = doc_topic_matrix.argmax(axis=1)

# topic_counts = df['dominant_topic'].value_counts().sort_index()
# print(topic_counts)

# # --- Bar chart ---
# fig, ax = plt.subplots(figsize=(12, 4))
# ax.bar(topic_counts.index, topic_counts.values)
# ax.set_xlabel("Topic")
# ax.set_ylabel("Number of documents")
# ax.set_xticks(range(lda_model.n_components))
# plt.tight_layout()
# plt.savefig("topic_distribution_sklearn.png", dpi=150)
# plt.show()

from sklearn.model_selection import train_test_split

# --- Split for perplexity evaluation ---
dtm_train, dtm_test = train_test_split(dtm, test_size=0.2, random_state=42)

topic_range = range(5, 51, 5)  # 5, 10, 15, ... 50
perplexities = []
log_likelihoods = []

for n in tqdm(topic_range, desc="Fitting LDA models"):
    print(f"Fitting LDA with {n} topics...")
    model = LatentDirichletAllocation(
        n_components=n,
        max_iter=10,
        n_jobs=4,
        batch_size=100,
        random_state=42,
        learning_method="batch"
    )
    model.fit(dtm_train)
    perplexities.append(model.perplexity(dtm_test))
    log_likelihoods.append(model.score(dtm_test))
    print(f"  Perplexity: {perplexities[-1]:.2f} | Log-likelihood: {log_likelihoods[-1]:.2f}")

# --- Plot ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

ax1.plot(list(topic_range), perplexities, marker='o')
ax1.set_xlabel("Number of topics")
ax1.set_ylabel("Perplexity (lower is better)")
ax1.set_title("Perplexity vs Topics")
ax1.set_xticks(list(topic_range))

ax2.plot(list(topic_range), log_likelihoods, marker='o')
ax2.set_xlabel("Number of topics")
ax2.set_ylabel("Log-likelihood (higher is better)")
ax2.set_title("Log-likelihood vs Topics")
ax2.set_xticks(list(topic_range))

plt.tight_layout()
plt.savefig("topic_selection_sklearn.png", dpi=150)
plt.show()