import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from itertools import combinations
import time
from tqdm import tqdm
import os

full_llama = pd.read_csv('data/harmless_trainsplit_llama_responses_convo_reformat.csv')
full_mistral = pd.read_csv('data/harmless_trainsplit_mistral_responses_convo_reformat.csv')
full_old_qwen = pd.read_csv('data/harmless_trainsplit_qwen_responses_convo_reformat.csv')
full_new_qwen = pd.read_csv('data/harmless_trainsplit_qwen2.5_responses_convo_reformat.csv')

sample_ids = full_llama['example_id'].tolist()

hh_df = pd.read_csv('data/harmless_trainsplit.csv') # 'chosen', 'rejected', 'seed_prompt', 'convo', 'chosen_response', 'rejected_response', 'example_id']
sample_hh = hh_df[hh_df['example_id'].isin(sample_ids)].copy()

# With qualitative labels so I can remove refuals instances I flagged
# refusal identification not based on text matching
# llama_qual = pd.read_csv('data/qual/llama_responses_seed_qual_label.csv')
# mistral_qual = pd.read_csv('data/qual/mistral_responses_seed_qual_label.csv')
# old_qwen_qual = pd.read_csv('data/qual/qwen_responses_seed_qual_label.csv')
# new_qwen_qual = pd.read_csv('data/qual/qwen2.5_responses_seed_qual_label.csv')

# Remove refusal instances
def keep_row(val):
    if pd.isna(val): return True
    return str(val).strip() in ('0', '')

# llama_no_refusals = llama_qual[llama_qual['refusals'].apply(keep_row)].copy()
# mistral_no_refusals = mistral_qual[mistral_qual['refusals'].apply(keep_row)].copy()
# old_qwen_no_refusals = old_qwen_qual[old_qwen_qual['refusals'].apply(keep_row)].copy()
# new_qwen_no_refusals = new_qwen_qual[new_qwen_qual['refusals'].apply(keep_row)].copy()

# Embeddings!
embedding_model_name='all-MiniLM-L6-v2'
karolina_model_name='all-mpnet-base-v2'
model = SentenceTransformer(embedding_model_name)

def add_pairwise_similarities_2R(df, model):
    all_responses = df[['chosen_response', 'rejected_response']].values.flatten().tolist()
    all_embeddings = model.encode(all_responses)
    embeddings = np.array(all_embeddings).reshape(len(df), 2, -1)

    sim_R1_R2 = []
    for row_embs in embeddings:
        sim = cosine_similarity(row_embs)
        sim_R1_R2.append(sim[0, 1])

    df['sim_R1_R2'] = sim_R1_R2
    return df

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

generated_dfs = {
    'full_llama': full_llama,
    'full_mistral': full_mistral,
    'full_old_qwen': full_old_qwen,
    'full_new_qwen': full_new_qwen,
    # 'llama_no_refusals': llama_no_refusals,
    # 'mistral_no_refusals': mistral_no_refusals,
    # 'old_qwen_no_refusals': old_qwen_no_refusals,
    # 'new_qwen_no_refusals': new_qwen_no_refusals
}

# 3 pairwise calculations for the llama, mistral, old_qwen, and new_qwen datasets
generated_dfs = {name: add_pairwise_similarities_3R(df, model) for name, df in generated_dfs.items()}

# Only 1 pairwise calculation for HH
sample_hh = add_pairwise_similarities_2R(sample_hh, model)

# Print average and median of [sim_R1_R2, sim_R1_R2, sim_R2_R3] for whole dataset
# Combine scores for all three columns as one set, one average, one median
for name, df in generated_dfs.items():
    all_scores = pd.concat([df['sim_R1_R2'], df['sim_R1_R3'], df['sim_R2_R3']]).values
    print(f"{name} — Average: {np.mean(all_scores):.4f}, Median: {np.median(all_scores):.4f}")

# Do the same just for HH, only one score...
print(f"HH - Average: {np.mean(sample_hh['sim_R1_R2']):.4f}, Median: {np.median(sample_hh['sim_R1_R2']):.4f}")

######################################################################################################################################################

# Now do the comparison across (2 HH x 3 model_gen)
def add_cross_pairwise_similarities(hh_df, gen_df, model):
    # Embed HH responses (chosen=R1, rejected=R2)
    hh_responses = hh_df[['chosen_response', 'rejected_response']].values.flatten().tolist()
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

# Apply to all 8 generated dfs
for name in list(generated_dfs.keys()):
    df = generated_dfs[name]
    hh_aligned = sample_hh[sample_hh['example_id'].isin(df['example_id'])].sort_values('example_id')
    df_aligned = df.sort_values('example_id')
    generated_dfs[name] = add_cross_pairwise_similarities(hh_aligned, df_aligned, model)

# Print stats
for name, df in generated_dfs.items():
    cross_cols = ['sim_HHR1_R1', 'sim_HHR1_R2', 'sim_HHR1_R3', 
                  'sim_HHR2_R1', 'sim_HHR2_R2', 'sim_HHR2_R3']
    all_scores = pd.concat([df[col] for col in cross_cols]).values
    print(f"{name} — Average: {np.mean(all_scores):.4f}, Median: {np.median(all_scores):.4f}")

for name, df in generated_dfs.items():
    # Stack all cross cols into one series, keeping example_id
    melted = df[['example_id'] + cross_cols].melt(id_vars='example_id', var_name='pair', value_name='sim')
    top5 = melted.nlargest(5, 'sim')[['example_id', 'pair', 'sim']]
    print(f"\n{name} — Top 5:")
    print(top5.to_string(index=False))


output_dir = 'data/similarity'
os.makedirs(output_dir, exist_ok=True)

# Save generated dfs
for name, df in generated_dfs.items():
    df.to_csv(f'{output_dir}/{name}_convo_with_sim.csv', index=False)
    print(f"Saved {name} → {output_dir}/{name}_convo_with_sim.csv")

# Save HH df
sample_hh.to_csv(f'{output_dir}/sample_hh_with_sim.csv', index=False)
print(f"Saved sample_hh → {output_dir}/sample_hh_with_sim.csv")