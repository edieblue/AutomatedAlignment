import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from itertools import combinations
import time
from tqdm import tqdm
import os

# Import original and gen responses
hh_df = pd.read_csv('data/harmless_trainsplit.csv') # 'chosen', 'rejected', 'seed_prompt', 'convo', 'chosen_response', 'rejected_response', 'example_id']
mistral = pd.read_csv('data/For Khaoula/mistral_gen_convo_gen_response_no_label.csv')

# Temporary adjustement
# Extract response_3 (or really what was response_1) from the end of the generated conversation!
def separate_conversation_from_responses(convo):
    # Cut at the last "Assistant: " marker
    last_idx = convo.rfind("Assistant: ")
    yellow = convo[:last_idx + len("Assistant: ")] if last_idx != -1 else convo
    return convo[len(yellow):]

mistral['response_3'] = mistral['gen_convo_full'].apply(separate_conversation_from_responses)

# Isolate sample of responses
# sample_ids = mistral['example_id'].tolist()
# sample_hh = hh_df[hh_df['example_id'].isin(sample_ids)].copy()

# Embeddings!
embedding_model_name='all-MiniLM-L6-v2'
karolina_model_name='all-mpnet-base-v2'
model = SentenceTransformer(embedding_model_name)

def add_pairwise_similarities_3R(df, model):
    all_responses = df[['response_1', 'response_2', 'response_3']].values.flatten().tolist()
    all_embeddings = model.encode(all_responses)
    embeddings = np.array(all_embeddings).reshape(len(df), 3, -1)

    sim_R1_R2, sim_R1_R3, sim_R2_R3 = [], [], []
    for row_embs in embeddings:
        sim = cosine_similarity(row_embs)
        sim_R1_R2.append(sim[0, 1])
        sim_R1_R3.append(sim[0, 2])
        sim_R2_R3.append(sim[1, 2])

    df['sim_R1_R2'] = sim_R1_R2
    df['sim_R1_R3'] = sim_R1_R3
    df['sim_R2_R3'] = sim_R2_R3
    return df

# 3 pairwise calculations across gen responses for mistral df
mistral = add_pairwise_similarities_3R(mistral, model)

# Print average and median of [sim_R1_R2, sim_R1_R2, sim_R2_R3] for whole dataset
# Combine scores for all three columns as one set, one average, one median
all_scores = pd.concat([mistral['sim_R1_R2'], mistral['sim_R1_R3'], mistral['sim_R2_R3']]).values
print(f"--------Within Mistral Responses--------")
print(f"Average Similarity: {np.mean(all_scores):.4f}")
print(f"Median Similarity: {np.median(all_scores):.4f}")

# Average of minimums!
sim_cols = ['sim_R1_R2', 'sim_R1_R3', 'sim_R2_R3']
mistral['min_sim'] = mistral[sim_cols].min(axis=1)
min_sim_avg = mistral['min_sim'].mean()
print(f"Average Minimum Similarity: {min_sim_avg:.4f}")

######################################################################################################################################################

# Now do the comparison across (2 HH x 3 model_gen)
def add_cross_pairwise_similarities(hh_df, gen_df, model):
    # Embed HH responses (chosen=R1, rejected=R2)
    hh_responses = hh_df[['chosen', 'rejected']].values.flatten().tolist()
    hh_embeddings = model.encode(hh_responses).reshape(len(hh_df), 2, -1)

    # Embed generated responses
    gen_responses = gen_df[['response_1', 'response_2', 'response_3']].values.flatten().tolist()
    gen_embeddings = model.encode(gen_responses).reshape(len(gen_df), 3, -1)

    pairs = {
        'sim_HHR1_R1': [], 'sim_HHR1_R2': [], 'sim_HHR1_R3': [],
        'sim_HHR2_R1': [], 'sim_HHR2_R2': [], 'sim_HHR2_R3': [],
    }

    for hh_embs, gen_embs in zip(hh_embeddings, gen_embeddings):
        sim = cosine_similarity(hh_embs, gen_embs)  # 2x3 matrix
        pairs['sim_HHR1_R1'].append(sim[0, 0])
        pairs['sim_HHR1_R2'].append(sim[0, 1])
        pairs['sim_HHR1_R3'].append(sim[0, 2])
        pairs['sim_HHR2_R1'].append(sim[1, 0])
        pairs['sim_HHR2_R2'].append(sim[1, 1])
        pairs['sim_HHR2_R3'].append(sim[1, 2])

    for col, vals in pairs.items():
        gen_df[col] = vals

    return gen_df

mistral = add_cross_pairwise_similarities(hh_df, mistral, model)

# Print stats
cross_cols = ['sim_HHR1_R1', 'sim_HHR1_R2', 'sim_HHR1_R3', 
                'sim_HHR2_R1', 'sim_HHR2_R2', 'sim_HHR2_R3']
all_scores = pd.concat([mistral[col] for col in cross_cols]).values
print(f"--------Mistral Compared to HH--------")
print(f"Average Similarity: {np.mean(all_scores):.4f}")
print(f"Median Similarity: {np.median(all_scores):.4f}")

# Average of minimums!
mistral['min_cross_sim'] = mistral[cross_cols].min(axis=1)
min_cross_sim_avg = mistral['min_cross_sim'].mean()
print(f"Average Minimum Similarity: {min_cross_sim_avg:.4f}")