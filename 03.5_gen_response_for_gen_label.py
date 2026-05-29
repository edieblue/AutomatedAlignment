import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from itertools import combinations
import argparse

# This file selects responses, and assigned "chosen", "rejected" labels
# Reliant on the column names: 'response_1', 'response_2', 'response_3'

# Possible input files:
    # data/For\ Khaoula/mistral_gen_rt_EQdist_gen_convo_gen_response_no_label.csv
    # data/For\ Khaoula/mistral_gen_rt_HHdist_gen_convo_gen_response_no_label.csv
    # data/For\ Khaoula/mistral_HH_rt_gen_convo_gen_response_no_label.csv
    # data/For\ Khaoula/mistral_HH_rt_HH_convo_gen_response_no_label.csv
    # data/For\ Khaoula/small_mistral_HH_rt_HH_convo_gen_response_no_label.csv
    # data/For\ Khaoula/vicuna13b_HH_rt_HH_convo_gen_response_no_label.csv

# Not currently valid for :
    # data/For\ Khaoula/mistral_HH_rt_HH_convo_HH_response_no_label.csv
    # CHECK FILE NAME AND RELEVANT COLS

# Files to run today, Thursday May 14:
    # data/For\ Khaoula/mistral_gen_rt_EQdist_gen_convo_gen_response_no_label.csv, similar DONE, dissimilar DONE
    # data/For\ Khaoula/mistral_gen_rt_HHdist_gen_convo_gen_response_no_label.csv, similar DONE, dissimilar DONE
    # data/For\ Khaoula/small_mistral_HH_rt_HH_convo_gen_response_no_label.csv, dissimilar DONE
    # data/For\ Khaoula/vicuna13b_HH_rt_HH_convo_gen_response_no_label.csv, dissimilar DONE

# Files to run Thursday May 21:
    # data/For\ Khaoula/small_mistral_gen_rt_HHdist_gen_convo_gen_response_no_label.csv, dissimilar DONE
    # data/For\ Khaoula/small_mistral_HH_rt_gen_convo_gen_response_no_label.csv, dissimilar DONE

# Files to run Friday May 22:
    # python 03.5_gen_response_for_gen_label.py data/For\ Khaoula/vicuna13b_gen_rt_HHdist_gen_convo_gen_response_no_label.csv dissimilar
    # python 03.5_gen_response_for_gen_label.py data/For\ Khaoula/vicuna13b_HH_rt_gen_convo_gen_response_no_label.csv dissimilar

def parse_args():
    parser = argparse.ArgumentParser(description='Select response pairs based on similarity.')
    parser.add_argument(
        'input_file', 
        type=str, 
        help='Path to the input CSV file.')
    parser.add_argument(
        'comparison_type', 
        choices=['similar', 'dissimilar'], 
        help='Response pair selection strategy.')
    return parser.parse_args()

def add_pairwise_similarities(df, model):
    all_responses = df[['response_1', 'response_2', 'response_3']].values.flatten().tolist()
    print(df[['response_1', 'response_2', 'response_3']].isna().mean() * 100)
    all_responses = [r if isinstance(r, str) else "" for r in all_responses]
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

def select_response_pair(df, comparison_type):
    df = df.copy()

    # Map column names to the pair of responses they represent
    sim_cols = {
        'sim_R1_R2': ('response_1', 'response_2'),
        'sim_R1_R3': ('response_1', 'response_3'),
        'sim_R2_R3': ('response_2', 'response_3'),
    }

    if comparison_type == 'dissimilar':
        # Find the column with the minimum similarity for each row
        target_col = df[list(sim_cols.keys())].idxmin(axis=1)
    else: # 'similar'
        # Find the column with the maximum similarity for each row
        target_col = df[list(sim_cols.keys())].idxmax(axis=1)

    # Retrieve the actual response text
    df['candidate_R1'] = target_col.map(sim_cols).str[0]
    df['candidate_R2'] = target_col.map(sim_cols).str[1]
    df['candidate_response_1'] = df.apply(lambda row: row[row['candidate_R1']], axis=1)
    df['candidate_response_2'] = df.apply(lambda row: row[row['candidate_R2']], axis=1)
    return df

def random_chosen_rej(df):
    mask = np.random.rand(len(df)) < 0.5
    df['rand_chosen_response'] = np.where(mask, df['candidate_response_1'], df['candidate_response_2'])
    df['rand_rejected_response'] = np.where(mask, df['candidate_response_2'], df['candidate_response_1'])
    return df

def build_output_path(input_file, comparison_type):
    if input_file.endswith('.csv'): # Double Check This!
        base = input_file[:-4]
    else:
        base = input_file
    return f"{base}_{comparison_type}_for_labeling.csv"

def main():
    args = parse_args()

    df = pd.read_csv(args.input_file)

    # Embed responses
    model = SentenceTransformer('all-MiniLM-L6-v2')
    # Calculate pairwise cosine similarity across the three responses ['response_1', 'response_2', 'response_3']
    df = add_pairwise_similarities(df, model)
    # Select two candidate responses for labeling based on the comparison type (min/max cosine_similarity)
    df = select_response_pair(df, args.comparison_type)
    # Randomly assign chosen and rejected for the two labels for easy of use against HH col_names
    df = random_chosen_rej(df)

    output_path = build_output_path(args.input_file, args.comparison_type)
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

if __name__ == '__main__':
    main()