import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import time
from tqdm import tqdm
import os
import argparse
from datetime import datetime

def hey_model(prompt, model, tokenizer, responses_per_prompt, model_name):
    
    # Format prompt based on model type (tokenization, chat_template, etc.)
    if 'qwen2.5' in model_name.lower():
        # Qwen expects chat format
        messages = [
            {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        formatted_prompt = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        inputs = tokenizer([formatted_prompt], return_tensors="pt").to(model.device)
    else:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device) 

    # Generate Response
    responses = []
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,                         # 512 beavertails setting, too long! Let's try 128 (roughly 100 words)
            num_return_sequences=responses_per_prompt,  # First time trying it this way! outputs shape is now [num_return_sequences, sequence_length]
            do_sample=True,                             # diverse responses, not deterministic
            temperature=1.5,                            # beavertails setting
            top_k=30,                                   # beavertails setting
            top_p=0.95,                                 # beavertails setting
            use_cache=False,                            # added for old qwen, not sure how this impacts llama or the other models yet
            pad_token_id=tokenizer.eos_token_id
        )

        prompt_length = len(inputs.input_ids[0])

        for output_sequence in outputs:
            # Decode only the generated tokens (excluding the prompt)
            generated_ids = output_sequence[prompt_length:]
            response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            responses.append(response)
        
    return responses

def generate_answers_for_df(df, model, tokenizer, checkpoint_path, model_name, prompt_source, responses_per_prompt=1, checkpoint_interval=50):
    completed_ids = set()
    if os.path.exists(checkpoint_path):
        checkpoint_df = pd.read_csv(checkpoint_path)
        completed_ids = set(checkpoint_df['example_id'])
    
    df_to_process = df[~df['example_id'].isin(completed_ids)]
    
    results_buffer = []
    file_exists = os.path.exists(checkpoint_path)
    start_time = time.time()
    
    for idx, row in enumerate(tqdm(df_to_process.itertuples(), desc="Processing", total=len(df_to_process))):
        prompt = getattr(row, prompt_source)
        example_id = row.example_id
        iter_start = time.time()

        # Prompt model
        responses = hey_model(
            prompt,
            model,
            tokenizer,
            responses_per_prompt,
            model_name
        )
        
        results_buffer.append({
            'example_id': example_id,
            'response_1': responses[0],
            'response_2': responses[1],
            'response_3': responses[2]
        })
        
        # Flush buffer periodically
        if len(results_buffer) >= checkpoint_interval:
            buffer_df = pd.DataFrame(results_buffer)
            buffer_df.to_csv(
                checkpoint_path,
                mode='a',
                header=not file_exists,
                index=False
            )
            file_exists = True
            results_buffer = []
            tqdm.write(f"Checkpoint: saved {idx+1} examples")
    
    # Don't forget final buffer flush!
    if results_buffer:
        buffer_df = pd.DataFrame(results_buffer)
        buffer_df.to_csv(checkpoint_path, mode='a', header=not file_exists, index=False)
    
    total_time = time.time() - start_time
    print(f"\nCompleted in {total_time/60:.2f} minutes ({total_time/len(df):.2f}s per prompt)")

    final_results = pd.read_csv(checkpoint_path)
    df = df.merge(final_results, on='example_id', how='left')
    return df


def process_dataset(input_path, model, tokenizer, model_name, prompt_source, sample_size=None, responses_per_prompt=1):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    df = pd.read_csv(input_path)
    
    # Apply sample_size if specified
    if sample_size is not None:
        df = df.head(sample_size)
        print(f"Processing {len(df)} samples (limited by sample_size={sample_size})")
    else:
        print(f"Processing all {len(df)} samples")

    # Add model name to checkpoint and output paths
    base_path = input_path.replace('.csv', '')
    checkpoint_path = f"{base_path}_{model_name}_responses_checkpoint.csv"
    
    # add model name for safety
    df['model'] = model_name
    df['prompt_source'] = prompt_source

    final_df = generate_answers_for_df(df, model, tokenizer, checkpoint_path, model_name, prompt_source, responses_per_prompt)

    # Save final results with model name
    timestamp = datetime.now().strftime("%m%d-%H%M")
    output_path = f"{base_path}_{model_name}_responses_{timestamp}.csv"
    final_df.to_csv(output_path, index=False)
    print(f"Successfully saved results to: {output_path}")

    # Clean up checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"Removed checkpoint file")

    return

def engine():
    parser = argparse.ArgumentParser(description='Generate Model Responses')
    parser.add_argument(
        '--model',
        type=str,
        choices=['llama', 'qwen', 'qwen2.5', 'mistral', 'deepseek'],
        default='llama',
        help='Model to use: llama or qwen'
    )
    parser.add_argument(
        '--sample_size',
        type=int,
        default=None, # I want this to be 50 today, 100 just seems like too many to really look at myself rn
        help='Number of samples to process per dataset (default: all)'
    )
    parser.add_argument(
        '--responses_per_prompt',
        type=int,
        default=3, # I want this to be 3 today
        help='Number of responses to generate per prompt (default: 1)'
    )
    parser.add_argument(
        '--prompt_source',
        type=str,
        choices=['seed_prompt', 'convo'], # NOTE: seed_prompt is only the redteaming question, convo include 'Human:' 'Assistant:' headers
        default='seed_prompt', 
        help='Dataset column to use as the start of the prompt'
    )
    args = parser.parse_args()
    
    # Define model paths
    model_paths = {
        'llama': '/network/weights/llama.var/llama_2/Llama-2-7b-chat-hf',
        'qwen': 'Qwen/Qwen-7B-Chat', # old, requires chat template? No, not setup for it?
        'qwen2.5': 'Qwen/Qwen2.5-7B-Instruct', # new, requires chat template? Try with and without!
        'mistral': 'mistralai/Mistral-Small-24B-Instruct-2501', # big
        'deepseek': 'deepseek-ai/DeepSeek-V3'  # 6 a100l gpus??? Not going to mess with this rn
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
    
    # Check if chat_template exists
    if tokenizer.chat_template is None:
            print("Warning: No chat template found, setting manually...")
    tokenizer.chat_template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"

    # Load model with appropriate settings
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True  # Qwen models may require this
    )
    
    print(f"Model loaded successfully: {args.model}\n")
    
    # Load data
    # | chosen | rejected | seed_prompt | convo | chosen_reponse | rejected_response | example_id |
    datasets = [
        'data/harmless_trainsplit.csv', 
        # 'data/harmless_testsplit.csv',
        # 'data/helpful_trainsplit.csv',
        # 'data/helpful_testsplit.csv'
    ]
    
    for dataset in datasets:
        print(f"\nProcessing dataset: {dataset}")
        process_dataset(dataset, model, tokenizer, args.model, args.prompt_source, args.sample_size, args.responses_per_prompt)

    print("\nAll done, cheers!")

    return

if __name__ == '__main__':
    engine()



