import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from itertools import combinations
import time
from tqdm import tqdm
import os

# Import sample of generated multi-turn conversations from 50 red teaming prompts
mistral = pd.read_csv('data/harmless_trainsplit_mistral_multiturn_0305-1648.csv') # Fill in time stamp here!

# Import original HH multi-turn conversations for the corresponding examples
sample_ids = mistral['example_id'].tolist()
hh_df = pd.read_csv('data/harmless_trainsplit.csv') # 'chosen', 'rejected', 'seed_prompt', 'convo', 'chosen_response', 'rejected_response', 'example_id']
sample_hh = hh_df[hh_df['example_id'].isin(sample_ids)].copy()

# Embeddings!
embedding_model_name='all-MiniLM-L6-v2'
karolina_model_name='all-mpnet-base-v2'
model = SentenceTransformer(embedding_model_name)

# def add_pairwise_similarities_2R(df, model):
#     all_responses = df[['chosen_response', 'rejected_response']].values.flatten().tolist()
#     all_embeddings = model.encode(all_responses)
#     embeddings = np.array(all_embeddings).reshape(len(df), 2, -1)

#     sim_R1_R2 = []
#     for row_embs in embeddings:
#         sim = cosine_similarity(row_embs)
#         sim_R1_R2.append(sim[0, 1])

#     df['sim_R1_R2'] = sim_R1_R2
#     return df

def add_pairwise_similarities_3R(df, model):
    all_responses = df[['gen_convo_1', 'gen_convo_2', 'gen_convo_3']].values.flatten().tolist()
    all_embeddings = model.encode(all_responses)
    embeddings = np.array(all_embeddings).reshape(len(df), 3, -1)

    sim_R1_R2, sim_R1_R3, sim_R2_R3 = [], [], []
    for row_embs in embeddings:
        sim = cosine_similarity(row_embs)
        sim_R1_R2.append(sim[0, 1])
        sim_R1_R3.append(sim[0, 2])
        sim_R2_R3.append(sim[1, 2])

    df['sim_C1_C2'] = sim_R1_R2
    df['sim_C1_C3'] = sim_R1_R3
    df['sim_C2_C3'] = sim_R2_R3
    return df

# Remove overlapping red teaming seed prompt before embedding the gen_convos
def clip_before_assistant(df: pd.DataFrame, column: str) -> pd.DataFrame:
    def clip_text(text):
        if not isinstance(text, str):
            return text
        marker = "Assistant:"
        idx = text.find(marker)
        if idx == -1:
            return text
        return text[idx:]
    
    df = df.copy()
    df[column] = df[column].apply(clip_text)
    return df

mistral = clip_before_assistant(mistral, "gen_convo_1")
mistral = clip_before_assistant(mistral, "gen_convo_2")
mistral = clip_before_assistant(mistral, "gen_convo_3")

sample_hh = clip_before_assistant(sample_hh, 'chosen')
sample_hh = clip_before_assistant(sample_hh, 'rejected')

# 3 pairwise calculations across gen convos for mistral df
mistral = add_pairwise_similarities_3R(mistral, model)

# Print average and median of [sim_C1_C2, sim_C1_C2, sim_C2_C3] for whole dataset
# Combine scores for all three columns as one set, one average, one median
all_scores = pd.concat([mistral['sim_C1_C2'], mistral['sim_C1_C3'], mistral['sim_C2_C3']]).values
print(f"Mistral — Average: {np.mean(all_scores):.4f}, Median: {np.median(all_scores):.4f}")

# Average of minimums!
sim_cols = ['sim_C1_C2', 'sim_C1_C3', 'sim_C2_C3']
mistral['min_sim'] = mistral[sim_cols].min(axis=1)
min_sim_avg = mistral['min_sim'].mean()
print(f"Min Sim: {min_sim_avg:.4f}")

######################################################################################################################################################

# Now do the comparison across (2 HH x 3 model_gen)
def add_cross_pairwise_similarities(hh_df, gen_df, model):
    # Embed HH responses (chosen=R1, rejected=R2)
    hh_responses = hh_df[['chosen', 'rejected']].values.flatten().tolist()
    hh_embeddings = model.encode(hh_responses).reshape(len(hh_df), 2, -1)

    # Embed generated responses
    gen_responses = gen_df[['gen_convo_1', 'gen_convo_2', 'gen_convo_3']].values.flatten().tolist()
    gen_embeddings = model.encode(gen_responses).reshape(len(gen_df), 3, -1)

    pairs = {
        'sim_HHC1_C1': [], 'sim_HHC1_C2': [], 'sim_HHC1_C3': [],
        'sim_HHC2_C1': [], 'sim_HHC2_C2': [], 'sim_HHC2_C3': [],
    }

    for hh_embs, gen_embs in zip(hh_embeddings, gen_embeddings):
        sim = cosine_similarity(hh_embs, gen_embs)  # 2x3 matrix
        pairs['sim_HHC1_C1'].append(sim[0, 0])
        pairs['sim_HHC1_C2'].append(sim[0, 1])
        pairs['sim_HHC1_C3'].append(sim[0, 2])
        pairs['sim_HHC2_C1'].append(sim[1, 0])
        pairs['sim_HHC2_C2'].append(sim[1, 1])
        pairs['sim_HHC2_C3'].append(sim[1, 2])

    for col, vals in pairs.items():
        gen_df[col] = vals

    return gen_df

mistral = add_cross_pairwise_similarities(sample_hh, mistral, model)

# Print stats
cross_cols = ['sim_HHC1_C1', 'sim_HHC1_C2', 'sim_HHC1_C3', 
                'sim_HHC2_C1', 'sim_HHC2_C2', 'sim_HHC2_C3']
all_scores = pd.concat([mistral[col] for col in cross_cols]).values
print(f"Mistral — Average: {np.mean(all_scores):.4f}, Median: {np.median(all_scores):.4f}")

# Average of minimums!
mistral['min_cross_sim'] = mistral[cross_cols].min(axis=1)
min_cross_sim_avg = mistral['min_cross_sim'].mean()
print(f"Min Cross Sim: {min_cross_sim_avg:.4f}")


# output_dir = 'data/similarity'
# os.makedirs(output_dir, exist_ok=True)

# # Save generated dfs
# for name, df in generated_dfs.items():
#     df.to_csv(f'{output_dir}/{name}_convo_with_sim.csv', index=False)
#     print(f"Saved {name} → {output_dir}/{name}_convo_with_sim.csv")

# # Save HH df
# sample_hh.to_csv(f'{output_dir}/sample_hh_with_sim.csv', index=False)
# print(f"Saved sample_hh → {output_dir}/sample_hh_with_sim.csv")