import pandas as pd
import json
import spacy

# --- Load data ---
with open("data/trained_models/pythia28_dpo_humanv1.json") as f:
    data = json.load(f)

df = pd.DataFrame({
    "conversation": list(data.keys()),
    "response": list(data.values())
})

# print(len(df)) 
# 8,549

# Need strings, for nlp.pipe to work
# print(df['response'].iloc[0])
# print(type(df['response'].iloc[0]))
# <class 'str'>

# Load the model - run this once in terminal if needed: python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")

# Disable components you don't need for speed
nlp.disable_pipes(["parser", "ner"])

custom_stopwords = {
    "want", "need", "use", "way", "thing", "people", "go", "get",
    "make", "know", "think", "try", "look", "say", "come", "give",
    "take", "like", "time", "lot", "help", "work", "include",
    "find", "start", "leave", "remember", "allow", "check", "recommend",
    "information", "number", "type", "area", "cause"
}

# dialogue_words = {
#     "understand", "question", "tell", "ask", "answer_question", "answer", 
#     "talk", "feel", "mean", "word", "advice", "figure", "listen", 
#     "explain", "happen", "read", "situation", "person", "contact", "guess", "idea", "conversation"
# }

df['tokens'] = [
    [token.lemma_.lower() for token in doc
     if not token.is_stop and not token.is_punct
     and token.is_alpha and len(token) > 2
     and token.pos_ in {"NOUN", "VERB"} # Dropped "ADJ"
     and token.lemma_.lower() not in custom_stopwords
     and token.lemma_.lower() not in dialogue_words]
    for doc in nlp.pipe(df['response'], batch_size=500)
]

from gensim import corpora
from gensim.models import Phrases
from gensim.models.phrases import Phraser

# --- Optional but recommended: capture bigrams (e.g. "machine_learning") ---
bigram = Phrases(df['tokens'], min_count=5, threshold=10)
bigram_mod = Phraser(bigram)
corpus_tokens = [bigram_mod[doc] for doc in df['tokens']]

# --- Build dictionary ---
dictionary = corpora.Dictionary(corpus_tokens)

# Filter extremes: remove very rare and very common words
dictionary.filter_extremes(
    no_below=15,    # word must appear in at least 10 documents
    no_above=0.35    # word must appear in less than 40% of documents
)

# --- Build bag-of-words corpus ---
bow_corpus = [dictionary.doc2bow(doc) for doc in corpus_tokens]

print(f"Unique tokens: {len(dictionary)}")    # 3241
print(f"Documents: {len(bow_corpus)}")        # 8549

# from gensim.models import LdaMulticore
# lda_model = LdaMulticore(
#     corpus=bow_corpus,
#     id2word=dictionary,
#     num_topics=8,        # starting point — we'll tune this
#     passes=10,            # full passes through corpus
#     workers=4,            # CPU cores
#     chunksize=100,        # documents processed at a time
#     random_state=42
# )

# # Quick sanity check — print top words per topic
# for idx, topic in lda_model.print_topics(num_words=10):
#     print(f"Topic {idx}: {topic}\n")

from sklearn.decomposition import LatentDirichletAllocation
from scipy.sparse import lil_matrix
import numpy as np

# --- Convert gensim bow_corpus → sparse document-term matrix ---
n_docs = len(bow_corpus)
n_terms = len(dictionary)

dtm = lil_matrix((n_docs, n_terms), dtype=np.float32)
for i, doc in enumerate(bow_corpus):
    for term_id, count in doc:
        dtm[i, term_id] = count

dtm = dtm.tocsr()  # CSR is faster for LDA

# --- Fit LDA ---
lda_model = LatentDirichletAllocation(
    n_components=30,
    max_iter=10,
    n_jobs=4,
    batch_size=100,
    random_state=42,
    learning_method="batch"
)
lda_model.fit(dtm)

# # --- Print top words per topic ---
# for idx, topic_weights in enumerate(lda_model.components_):
#     top_indices = np.argsort(topic_weights)[::-1][:10]
#     top_words = [dictionary[i] for i in top_indices]
#     print(f"Topic {idx}: {' + '.join(top_words)}\n")

import matplotlib.pyplot as plt

# --- Get topic distribution for every document ---
doc_topic_matrix = lda_model.transform(dtm)  # shape: (n_docs, n_components)
dominant_topic = doc_topic_matrix.argmax(axis=1)  # most probable topic per doc
df['dominant_topic'] = dominant_topic

# --- 1. Raw counts: how many docs per topic ---
topic_counts = df['dominant_topic'].value_counts().sort_index()
print(topic_counts)

# --- 2. Bar chart ---
fig, ax = plt.subplots(figsize=(12, 4))
ax.bar(topic_counts.index, topic_counts.values)
ax.set_xlabel("Topic")
ax.set_ylabel("Number of documents")
ax.set_xticks(range(lda_model.n_components))
plt.tight_layout()
plt.savefig("topic_distribution.png", dpi=150)
plt.show()

# from gensim.models import CoherenceModel
# import matplotlib.pyplot as plt

# def compute_coherence_values(dictionary, corpus, texts, start=5, limit=30, step=5):
#     coherence_values = []
#     model_list = []
    
#     for num_topics in range(start, limit, step):
#         model = LdaMulticore(
#             corpus=corpus,
#             id2word=dictionary,
#             num_topics=num_topics,
#             passes=10,
#             workers=4,
#             chunksize=100,
#             random_state=42
#         )
#         model_list.append(model)
        
#         coherence_model = CoherenceModel(
#             model=model,
#             texts=texts,           # your token lists
#             dictionary=dictionary,
#             coherence='c_v'        # c_v is the most reliable metric
#         )
#         coherence_values.append(coherence_model.get_coherence())
#         print(f"Topics: {num_topics} | Coherence: {coherence_model.get_coherence():.4f}")
    
#     return model_list, coherence_values

# model_list, coherence_values = compute_coherence_values(
#     dictionary=dictionary,
#     corpus=bow_corpus,
#     texts=corpus_tokens,
#     start=8,
#     limit=36,    # adjust upper bound based on results
#     step=4
# )

# Topics: 8 | Coherence: 0.5067
# Topics: 12 | Coherence: 0.4603
# Topics: 16 | Coherence: 0.4061
# Topics: 20 | Coherence: 0.4138
# Topics: 24 | Coherence: 0.3926
# Topics: 28 | Coherence: 0.3552
# Topics: 32 | Coherence: 0.3702

# Topic 0: 0.030*"people" + 0.020*"work" + 0.016*"game" + 0.012*"company" + 0.011*"number" + 0.010*"include" + 0.009*"government" + 0.009*"state" + 0.009*"need" + 0.008*"money"
# Topic 1: 0.135*"want" + 0.054*"need" + 0.051*"use" + 0.023*"add" + 0.020*"dog" + 0.019*"check" + 0.018*"start" + 0.016*"cat" + 0.016*"buy" + 0.014*"oil"
# Topic 2: 0.021*"child" + 0.020*"lot" + 0.019*"want" + 0.017*"recommend" + 0.017*"time" + 0.013*"play" + 0.012*"check" + 0.011*"look" + 0.011*"music" + 0.011*"kid"
# Topic 3: 0.089*"know" + 0.056*"tell" + 0.040*"ask" + 0.029*"question" + 0.026*"information" + 0.023*"answer_question" + 0.022*"human" + 0.019*"understand" + 0.018*"computer" + 0.017*"people"
# Topic 4: 0.017*"use" + 0.015*"cause" + 0.015*"product" + 0.014*"skin" + 0.014*"hair" + 0.014*"help" + 0.013*"plant" + 0.012*"recommend" + 0.011*"exercise" + 0.011*"egg"
# Topic 5: 0.057*"eat" + 0.057*"food" + 0.026*"write" + 0.026*"day" + 0.026*"book" + 0.019*"phone" + 0.018*"read" + 0.015*"recommend" + 0.014*"hand" + 0.014*"get"
# Topic 6: 0.104*"try" + 0.070*"help" + 0.067*"want" + 0.066*"think" + 0.030*"feel" + 0.030*"go" + 0.025*"know" + 0.022*"talk" + 0.022*"like" + 0.020*"ask"
# Topic 7: 0.032*"water" + 0.025*"cook" + 0.018*"recipe" + 0.014*"ingredient" + 0.013*"cup" + 0.012*"meat" + 0.011*"vegetable" + 0.010*"remove" + 0.010*"dish" + 0.008*"sugar"

# Plot
# x = range(8, 36, 4)
# plt.plot(x, coherence_values)
# plt.xlabel("Number of Topics")
# plt.ylabel("Coherence Score (c_v)")
# plt.title("LDA Coherence Scores")
# plt.xticks(x)
# plt.show()

# Tried with BERT....no good, something wrong
# Topics: 5 | Outliers: 3520 | Silhouette: 0.0257
# Topics: 8 | Outliers: 3520 | Silhouette: 0.0403
# Topics: 10 | Outliers: 3520 | Silhouette: 0.0374
# Topics: 12 | Outliers: 3520 | Silhouette: 0.0421
# Topics: 15 | Outliers: 3520 | Silhouette: 0.0445
# Topics: 20 | Outliers: 3520 | Silhouette: 0.0490
# Topics: 25 | Outliers: 3520 | Silhouette: 0.0521
# Topics: 30 | Outliers: 3520 | Silhouette: 0.0547