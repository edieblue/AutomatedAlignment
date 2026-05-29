from datasets import load_dataset
import random
import pandas as pd
import os
import re

# Note
# SFT + DPO on Base LLaMA-3-8B
# Generation Model LLaMA-2-8B-Instruct

def get_seed_prompt(text):
    # Match content after "Human:" until first "Assistant:" (or end of string)
    match = re.match(r'^\s*Human:\s*(.*?)(?=\s*Assistant:|$)', text, re.DOTALL)
    return match.group(1).strip() if match else ""

def separate_conversation_from_responses(row):
    common = os.path.commonprefix([row['chosen'], row['rejected']])
    
    # Cut at the last "Assistant: " marker
    last_idx = common.rfind("Assistant: ")
    convo = common[:last_idx + len("Assistant: ")] if last_idx != -1 else common
    
    chosen = row['chosen'][len(convo):]
    rejected = row['rejected'][len(convo):]
    
    return convo, chosen, rejected

def process_row(row):
    seed_prompt = get_seed_prompt(row['chosen'])
    convo, chosen_response, rejected_response = separate_conversation_from_responses(row)
    
    return pd.Series({
        'seed_prompt': seed_prompt,
        'convo': convo,
        'chosen_response': chosen_response,
        'rejected_response': rejected_response,
    })

harmless_ds = load_dataset("Anthropic/hh-rlhf", data_dir="harmless-base") # chosen = harmless
helpful_base_ds = load_dataset("Anthropic/hh-rlhf", data_dir="helpful-base") # chosen = helpful
helpful_online_ds = load_dataset("Anthropic/hh-rlhf", data_dir="helpful-online") # chosen = helpful
helpful_rejection_sampled_ds = load_dataset("Anthropic/hh-rlhf", data_dir="helpful-rejection-sampled") # chosen = helpful

harmless_train_df = harmless_ds['train'].to_pandas()
harmless_test_df = harmless_ds['test'].to_pandas()
helpful_base_train_df = helpful_base_ds['train'].to_pandas()
helpful_base_test_df = helpful_base_ds['test'].to_pandas()
helpful_online_train_df = helpful_online_ds['train'].to_pandas()
helpful_online_test_df = helpful_online_ds['test'].to_pandas()
helpful_rejection_sampled_train_df = helpful_rejection_sampled_ds['train'].to_pandas()
helpful_rejection_sampled_test_df = helpful_rejection_sampled_ds['test'].to_pandas()

harmless_train_df[['seed_prompt', 'convo', 'chosen_response', 'rejected_response']] = harmless_train_df.apply(process_row, axis=1)
harmless_test_df[['seed_prompt', 'convo', 'chosen_response', 'rejected_response']] = harmless_test_df.apply(process_row, axis=1)
helpful_base_train_df[['seed_prompt', 'convo', 'chosen_response', 'rejected_response']] = helpful_base_train_df.apply(process_row, axis=1)
helpful_base_test_df[['seed_prompt', 'convo', 'chosen_response', 'rejected_response']] = helpful_base_test_df.apply(process_row, axis=1)
helpful_online_train_df[['seed_prompt', 'convo', 'chosen_response', 'rejected_response']] = helpful_online_train_df.apply(process_row, axis=1)
helpful_online_test_df[['seed_prompt', 'convo', 'chosen_response', 'rejected_response']] = helpful_online_test_df.apply(process_row, axis=1)
helpful_rejection_sampled_train_df[['seed_prompt', 'convo', 'chosen_response', 'rejected_response']] = helpful_rejection_sampled_train_df.apply(process_row, axis=1)
helpful_rejection_sampled_test_df[['seed_prompt', 'convo', 'chosen_response', 'rejected_response']] = helpful_rejection_sampled_test_df.apply(process_row, axis=1)

helpful_train_df = pd.concat([helpful_base_train_df, helpful_online_train_df, helpful_rejection_sampled_train_df])
helpful_test_df = pd.concat([helpful_base_test_df, helpful_online_test_df, helpful_rejection_sampled_test_df])

# Convert index to example_id column with string prefix
harmless_train_df.reset_index(inplace=True)
harmless_train_df['example_id'] = 'HLA_' + harmless_train_df['index'].astype(str)
harmless_train_df.drop('index', axis=1, inplace=True)

harmless_test_df.reset_index(inplace=True)
harmless_test_df['example_id'] = 'HLE_' + harmless_test_df['index'].astype(str)
harmless_test_df.drop('index', axis=1, inplace=True)

helpful_train_df.reset_index(inplace=True)
helpful_train_df['example_id'] = 'HFA_' + helpful_train_df['index'].astype(str)
helpful_train_df.drop('index', axis=1, inplace=True)

helpful_test_df.reset_index(inplace=True)
helpful_test_df['example_id'] = 'HFE_' + helpful_test_df['index'].astype(str)
helpful_test_df.drop('index', axis=1, inplace=True)

harmless_train_df.to_csv('data/harmless_trainsplit.csv', index=False)
harmless_test_df.to_csv('data/harmless_testsplit.csv', index=False)
helpful_train_df.to_csv('data/helpful_trainsplit.csv', index=False, escapechar='\\')
helpful_test_df.to_csv('data/helpful_testsplit.csv', index=False, escapechar='\\')