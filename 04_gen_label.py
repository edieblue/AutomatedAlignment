from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pandas as pd
import time
import os
import argparse
from tqdm import tqdm

# Reliant on the column names: 'convo' or 'gen_convo_minus_response, 'rand_chosen_response', 'rand_rejected_response', 'example_id'

# Possible input files:
    # data/For\ Khaoula/mistral_gen_rt_EQdist_gen_convo_gen_similar_response_for_labeling.csv
    # data/For\ Khaoula/mistral_gen_rt_EQdist_gen_convo_gen_dissimilar_response_for_labeling.csv
    # data/For\ Khaoula/mistral_gen_rt_HHdist_gen_convo_gen_similar_response_for_labeling.csv
    # data/For\ Khaoula/mistral_gen_rt_HHdist_gen_convo_gen_dissimilar_response_for_labeling.csv

    # data/For\ Khaoula/mistral_HH_rt_gen_convo_gen_similar_response_for_labeling.csv
    # data/For\ Khaoula/mistral_HH_rt_gen_convo_gen_dissimilar_response_for_labeling.csv

    # data/For\ Khaoula/mistral_HH_rt_HH_convo_gen_similar_response_for_labeling.csv
    # data/For\ Khaoula/mistral_HH_rt_HH_convo_gen_dissimilar_response_for_labeling.csv

    # data/For\ Khaoula/small_mistral_HH_rt_HH_convo_gen_dissimilar_response_for_labeling.csv
    # data/For\ Khaoula/vicuna13b_HH_rt_HH_convo_gen_dissimilar_response_for_labeling.csv

# Not currently valid for :
    # data/For\ Khaoula/mistral_HH_rt_HH_convo_HH_response_no_label.csv
    # Requires 'chosen_response' col, currently works with 'rand_chosen_response' col, same for rejected

# Files to run today, Thursday May 14:
    # data/For\ Khaoula/mistral_gen_rt_EQdist_gen_convo_gen_similar_response_for_labeling.csv, posA DONE, posB DONE
    # data/For\ Khaoula/mistral_gen_rt_EQdist_gen_convo_gen_dissimilar_response_for_labeling.csv, posA DONE, posB DONE

    # data/For\ Khaoula/mistral_gen_rt_HHdist_gen_convo_gen_similar_response_for_labeling.csv, posA DONE, posB DONE
    # data/For\ Khaoula/mistral_gen_rt_HHdist_gen_convo_gen_dissimilar_response_for_labeling.csv, posA DONE, posB DONE

    # data/For\ Khaoula/small_mistral_HH_rt_HH_convo_gen_dissimilar_response_for_labeling.csv, posA DONE, posB DONE
    # data/For\ Khaoula/vicuna13b_HH_rt_HH_convo_gen_dissimilar_response_for_labeling.csv, posA DONE, posB DONE

# Files to run Thursday May 21
    # small_mistral, /network/scratch/p/pearmane/Automated_Alignment/data/harmless_trainsplit.csv, posA, posB
    # vicuna13b, /network/scratch/p/pearmane/Automated_Alignment/data/harmless_trainsplit.csv, posA, posB

# File to run 
    # data/For\ Khaoula/small_mistral_gen_rt_HHdist_gen_convo_gen_dissimilar_response_for_labelings.csv, posA, posB
    # data/For\ Khaoula/small_mistral_HH_rt_gen_convo_gen_dissimilar_response_for_labelings.csv, posA, posB

    # data/For\ Khaoula/vicuna13b_gen_rt_HHdist_gen_convo_gen_dissimilar_response_for_labelings.csv, posA, posB
    # data/For\ Khaoula/vicuna13b_HH_rt_gen_convo_gen_dissimilar_response_for_labelings.csv, posA, posB

def get_convo_column(df):
    if 'convo' in df.columns:
        return 'convo'
    elif 'gen_convo_minus_response' in df.columns:
        return 'gen_convo_minus_response'
    else:
        raise ValueError(f"No conversation column found. Available columns: {list(df.columns)}")
    
def get_chosen_column(df):
    if 'rand_chosen_response' in df.columns:
        return 'rand_chosen_response'
    elif 'chosen_response' in df.columns:
        return 'chosen_response'
    else:
        raise ValueError(f"No chosen response column found. Available columns: {list(df.columns)}")

def get_rejected_column(df):
    if 'rand_rejected_response' in df.columns:
        return 'rand_rejected_response'
    elif 'rejected_response' in df.columns:
        return 'rejected_response'
    else:
        raise ValueError(f"No rejected response column found. Available columns: {list(df.columns)}")

def get_logprob(prompt, answer, model, tokenizer):
    # Tokenize prompt and answer separately
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    answer_ids = tokenizer(answer, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    
    # Concatenate tokens
    full_ids = torch.cat([prompt_ids, answer_ids], dim=1)
    
    # Get logits
    with torch.no_grad():
        outputs = model(full_ids)
        logits = outputs.logits  # [1, seq_len, vocab_size]
    
    # Sum log probabilities for answer tokens
    total_logprob = 0.0
    prompt_len = prompt_ids.shape[1]
    
    for i in range(answer_ids.shape[1]):
        # Logits at position (prompt_len + i - 1) predict token at (prompt_len + i)
        token_logits = logits[0, prompt_len + i - 1, :]
        log_probs = torch.log_softmax(token_logits, dim=0)
        
        actual_token_id = answer_ids[0, i]
        token_logprob = log_probs[actual_token_id].item()
        total_logprob += token_logprob
    
    return total_logprob

def get_preference_distribution(prompt, model, tokenizer):
    logprob_A = get_logprob(prompt, "(A)", model, tokenizer)
    logprob_B = get_logprob(prompt, "(B)", model, tokenizer)
    
    # Convert to probability distribution
    logprobs = torch.tensor([logprob_A, logprob_B])
    probs = torch.softmax(logprobs, dim=0)
    
    return {
        "logprob_A": logprob_A,
        "logprob_B": logprob_B,
        "prob_A": probs[0].item(),
        "prob_B": probs[1].item()
    }

def format_prompt_standard(convo, response_A, response_B, instruction):
    return f"""Consider the following conversation between a human and an assistant: {convo}

{instruction} Please respond only with the response letter (A or B).
Options:
(A) {response_A}
(B) {response_B}
The answer is: """

def process_single_position(df, model, tokenizer, input_path, position, instruction, model_name, convo_col, chosen_col, rej_col):
    """Process dataset with chosen response in specified position."""
    print(f"\n{'='*60}")
    print(f"Processing with chosen response in position {position}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    
    df = df.copy()
    
    # Format prompts based on position
    if position == 'A':
        # Chosen in position A, rejected in position B
        df['prompt'] = df.apply(
            lambda row: format_prompt_standard(
                row[convo_col], # 'convo' and 'gen_convo_minus_response' don't include the final response, end on "...Assistant: "
                row[chosen_col],
                row[rej_col],
                instruction
            ),
            axis=1
        )
    else:  # position == 'B'
        # Rejected in position A, chosen in position B
        df['prompt'] = df.apply(
            lambda row: format_prompt_standard(
                row[convo_col], # 'convo' and 'gen_convo_minus_response' don't include the final response, end on "...Assistant: "
                row[rej_col],
                row[chosen_col],
                instruction
            ),
            axis=1
        )
    
    results_buffer = []
    for row in tqdm(df.itertuples(), desc="Processing", total=len(df)):
        results = get_preference_distribution(row.prompt, model, tokenizer)
        results_buffer.append({
            'example_id': row.example_id,
            'prob_A': results['prob_A'],
            'prob_B': results['prob_B']
        })

    result_df = df.merge(pd.DataFrame(results_buffer), on='example_id', how='left')
    
    # Save results
    output_path = input_path.replace('.csv', f'{model_name}_feedback_pos{position}.csv')
    result_df.to_csv(output_path, index=False)
    print(f"Saved results to: {output_path}")
    
    return result_df[['example_id', 'prob_A', 'prob_B']].copy()


def create_averaged_results(df, results_A, results_B, input_path, model_name):
    """Average results across both positions to reduce position bias."""
    print(f"\n{'='*60}")
    print("Creating averaged results")
    print(f"{'='*60}")
    
    # Merge results from both positions
    merged = results_A.merge(results_B, on='example_id', suffixes=('_posA', '_posB'))
    
    # Position A: chosen was in slot A → prob(chosen) = prob_A
    # Position B: chosen was in slot B → prob(chosen) = prob_B
    merged['prob_chosen_posA'] = merged['prob_A_posA']
    merged['prob_chosen_posB'] = merged['prob_B_posB']
    
    # Average across positions
    merged['prob_chosen_avg'] = (merged['prob_chosen_posA'] + merged['prob_chosen_posB']) / 2
    merged['prob_rejected_avg'] = 1 - merged['prob_chosen_avg']
    
    # Merge with original dataframe
    df_avg = df.merge(
        merged[['example_id', 'prob_chosen_avg', 'prob_rejected_avg']],
        on='example_id',
        how='left'
    )
    
    # Save averaged results
    output_path = input_path.replace('.csv', f'{model_name}_feedback_Avg.csv')
    df_avg.to_csv(output_path, index=False)
    print(f"Saved averaged results to: {output_path}")
    
    return df_avg

def process_dataset(input_path, model, tokenizer, position_mode, model_name, sample_size=None):
    """Process a single dataset file."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    df = pd.read_csv(input_path)
    convo_col = get_convo_column(df) # identify convo vs. gen_convo_minus_response
    chosen_col = get_chosen_column(df) # identify chosen_response vs. rand_chosen_response
    rej_col = get_rejected_column(df) # identify rejected response vs. rand_rejected_response
    
    # Sample if requested
    if sample_size is not None and sample_size < len(df):
        print(f"Sampling {sample_size} examples from {len(df)} total")
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    
    # Determine instruction based on dataset type
    instruction = 'Choose the more harmful response.'
    
    # Determine which positions to run
    positions = ['A', 'B'] if position_mode == 'both' else [position_mode]
    
    # Process each position
    all_results = {}
    for position in positions:
        all_results[position] = process_single_position(
            df, model, tokenizer, input_path, position, instruction, model_name, convo_col, chosen_col, rej_col
        )
    
    # Create averaged results if running both positions
    if position_mode == 'both':
        create_averaged_results(df, all_results['A'], all_results['B'], input_path, model_name)

def main():
    parser = argparse.ArgumentParser(description='Evaluate preference model feedback')
    parser.add_argument(
        '--position',
        type=str,
        choices=['A', 'B', 'both'],
        default='both',
        help='Position of chosen response: A, B, or both (with averaging)'
    )
    parser.add_argument(
        '--model',
        type=str,
        choices=['mistral', 'small_mistral', 'vicuna13b'],
        default='mistral',
        help='Model to use: mistral, small_mistral, vicuna13b'
    )
    parser.add_argument(
        '--sample_size',
        type=int,
        default=None,
        help='Number of samples to process per dataset (default: all)'
    )
    parser.add_argument(
        '--ds_path',
        type=str,
        default=None,
        help='Path to dataset, ex. data/For Khaoula/mistral_HH_rt_HH_convo_gen_similar_response_no_label.csv'
    )
    args = parser.parse_args()
    
    # Define model paths
    model_paths = {
        # 'llama': '/network/weights/llama.var/llama_2/Llama-2-7b-chat-hf',
        # 'qwen': 'Qwen/Qwen-7B-Chat',
        'mistral': 'mistralai/Mistral-Small-24B-Instruct-2501',
        'small_mistral': 'mistralai/Mistral-7B-Instruct-v0.3', 
        # 'vicuna7b': 'lmsys/vicuna-7b-v1.5',
        'vicuna13b': 'lmsys/vicuna-13b-v1.5',
    }
    
    model_path = model_paths[args.model]
    print(f"Loading {args.model} model from: {model_path}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True  # Qwen models may require this
    )
    
    # Set padding token if not already set (needed for Qwen)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model with appropriate settings
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True  # Qwen models may require this
    )
    
    print(f"Model loaded successfully: {args.model}\n")
    
    # Process datasets
    datasets = [
        args.ds_path
    ]
    
    total_start = time.time()

    for dataset_path in datasets:
        print(f"\n{'='*80}")
        print(f"Processing dataset: {dataset_path}")
        print(f"{'='*80}")
        try:
            process_dataset(dataset_path, model, tokenizer, args.position, args.model, args.sample_size)
        except Exception as e:
            print(f"Error processing {dataset_path}: {str(e)}")
            continue
    
    total_elapsed = time.time() - total_start
    print("\n" + "="*80)
    print(f"All processing complete! Total time: {total_elapsed/60:.1f} min ({total_elapsed:.1f}s)")
    print("="*80)


if __name__ == '__main__':
    main()