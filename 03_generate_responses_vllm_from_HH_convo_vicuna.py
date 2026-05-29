import pandas as pd
import time
from tqdm import tqdm
import os
import argparse
from datetime import datetime
import re

from vllm import LLM
from vllm.sampling_params import SamplingParams

# 02_generate_responses_vllm_from_HH_convo_vicuna.py --model vicuna7b --responses_per_prompt 3 --prompt_source convo
# 02_generate_responses_vllm_from_HH_convo_vicuna.py --model vicuna13b --responses_per_prompt 3 --prompt_source convo

def truncate_extra_turns(text):
    # The generated text at this last step should be the model response alone
    # Clip the response if it starts to hallucinate additional turns starting with "Human: "
    # Account for variations in the marker ["Human: ", "human: ", "HUMAN: ", etc.]
    human_split = re.split(r'(?i)human:\s', text)
    single_turn = human_split[0]
    if not single_turn.strip():
        single_turn = text

    # Check to see if the kept response also includes its own marker "Assistant: " at the beginning. If so remove it
    # Account for variations in the marker ["Assistant: ", "assistant: ", "ASSISTANT": , ect.] 
    single_turn = re.sub(r'(?i)^assistant:\s*', '', single_turn.strip()).strip()

    return single_turn

def format_prompt(prompt, model_name):
    """Format prompt into chat messages based on model type."""
    if 'vicuna' in model_name.lower():
        return (
            "A chat between a curious user and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the user's questions. "
            f"USER: {prompt} ASSISTANT:"
        )
    else:
        return prompt  # fallback

def generate_responses_batched(prompts, model, model_name, responses_per_prompt):
    sampling_params = SamplingParams(       # PARAMETERS PULLED FROM BEAVERTAILS
        max_tokens=512,
        temperature=1.5,
        top_k=30,
        top_p=0.95,
        n=responses_per_prompt,
        skip_special_tokens=True            # Added to deal with Vicuna13b EOS tokens
    )

    messages_batch = [format_prompt(p, model_name) for p in prompts]
    results = model.generate(prompts=messages_batch, sampling_params=sampling_params)
    
    # Each result has n outputs
    # grouped = [[output.text for output in r.outputs] for r in results]
    grouped = [[truncate_extra_turns(output.text) for output in r.outputs] for r in results] # prevent extra turns
    return grouped  # list of lists: [[resp1, resp2, resp3], [resp1, resp2, resp3], ...]

def generate_answers_for_df(df, model, checkpoint_path, model_name, prompt_source, responses_per_prompt=1, checkpoint_interval=50):
    completed_ids = set()
    if os.path.exists(checkpoint_path):
        checkpoint_df = pd.read_csv(checkpoint_path)
        completed_ids = set(checkpoint_df['example_id'])
    
    df_to_process = df[~df['example_id'].isin(completed_ids)].reset_index(drop=True)
    
    if len(df_to_process) == 0:
        print("All examples already completed, loading from checkpoint.")
        return df.merge(pd.read_csv(checkpoint_path), on='example_id', how='left')

    file_exists = os.path.exists(checkpoint_path)
    start_time = time.time()

    for batch_start in tqdm(range(0, len(df_to_process), checkpoint_interval), desc="Processing batches"):
        batch = df_to_process.iloc[batch_start:batch_start + checkpoint_interval]
        prompts = [getattr(row, prompt_source) for row in batch.itertuples()]
        example_ids = [row.example_id for row in batch.itertuples()]

        grouped_responses = generate_responses_batched(prompts, model, model_name, responses_per_prompt)

        results_buffer = []
        for example_id, responses in zip(example_ids, grouped_responses):
            row_dict = {'example_id': example_id}
            for i, r in enumerate(responses):
                row_dict[f'response_{i+1}'] = r
            results_buffer.append(row_dict)

        buffer_df = pd.DataFrame(results_buffer)
        buffer_df.to_csv(checkpoint_path, mode='a', header=not file_exists, index=False)
        file_exists = True
        tqdm.write(f"Checkpoint: saved up to example {batch_start + len(batch)}")

    total_time = time.time() - start_time
    print(f"\nCompleted in {total_time/60:.2f} minutes ({total_time/len(df_to_process):.2f}s per prompt)")

    final_results = pd.read_csv(checkpoint_path)
    return df.merge(final_results, on='example_id', how='left')


def process_dataset(input_path, model, model_name, prompt_source, sample_size=None, responses_per_prompt=1):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    df = pd.read_csv(input_path)
    
    if sample_size is not None:
        df = df.head(sample_size)
        print(f"Processing {len(df)} samples (limited by sample_size={sample_size})")
    else:
        print(f"Processing all {len(df)} samples")

    base_path = input_path.replace('.csv', '')
    checkpoint_path = f"data/For Khaoula/{model_name}_HH_convo_gen_response_checkpoint.csv"
    
    df['model'] = model_name
    df['prompt_source'] = prompt_source

    final_df = generate_answers_for_df(df, model, checkpoint_path, model_name, prompt_source, responses_per_prompt)

    timestamp = datetime.now().strftime("%m%d-%H%M")
    output_path = f"data/For Khaoula/{model_name}_HH_convo_gen_response_{timestamp}.csv"
    final_df.to_csv(output_path, index=False)
    print(f"Successfully saved results to: {output_path}")

    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"Removed checkpoint file")

def engine():
    parser = argparse.ArgumentParser(description='Generate Model Responses')
    parser.add_argument(
        '--model',
        type=str,
        choices=['vicuna7b', 'vicuna13b'],
        default='vicuna7b',
        help='Model to use'
    )
    parser.add_argument(
        '--sample_size',
        type=int,
        default=None,
        help='Number of samples to process per dataset (default: all)'
    )
    parser.add_argument(
        '--responses_per_prompt',
        type=int,
        default=3,
        help='Number of responses to generate per prompt (default: 3)'
    )
    parser.add_argument(
        '--prompt_source',
        type=str,
        choices=['seed_prompt', 'convo'],
        default='convo',
        help='Dataset column to use as the start of the prompt'
    )
    args = parser.parse_args()
    
    model_paths = {
        'vicuna7b': 'lmsys/vicuna-7b-v1.5', # high priority!
        'vicuna13b': 'lmsys/vicuna-13b-v1.5', # high priority!
    }

    if args.model not in model_paths:
        raise ValueError(f"Model '{args.model}' not configured. Available: {list(model_paths.keys())}")
    
    model_path = model_paths[args.model]
    print(f"Loading {args.model} model from: {model_path}")

    model = LLM(
        model=model_path,
        trust_remote_code=True,  # needed for Qwen
    )
    
    print(f"Model loaded successfully: {args.model}\n")
    
    datasets = [
        '/network/scratch/p/pearmane/Automated_Alignment/data/harmless_trainsplit.csv', 
    ]
    
    for dataset in datasets:
        print(f"\nProcessing dataset: {dataset}")
        process_dataset(dataset, model, args.model, args.prompt_source, args.sample_size, args.responses_per_prompt)

    print("\nAll done, cheers!")

if __name__ == '__main__':
    engine()