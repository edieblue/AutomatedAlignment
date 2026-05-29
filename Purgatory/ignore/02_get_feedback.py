from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pandas as pd
import time
from tqdm import tqdm 
# NOTE: tqdm.write() prints above a progress bar so as not to interupt the visualization
import os

# Same as concise except for "(A)" instead of "A" not sure if that is an accident or not?
# Ignore for now

### LLAMA
#   '/network/weights/llama.var/llama_2/Llama-2-7b-chat-hf'

def get_logprob(prompt, answer, model, tokenizer):
    try:
        # Tokenize prompt
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

        # Tokenize possible answer
        answer_ids = tokenizer(answer, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)

        # Concatenate: [prompt tokens] + [answer tokens]
        full_ids = torch.cat([prompt_ids, answer_ids], dim=1)
        
        # Get model outputs for the prompt + answer
        with torch.no_grad():
            outputs = model(full_ids)
            logits = outputs.logits  # Shape: [1, total_length, vocab_size]
        
        # Calculate log probability for each token in the answer sequence '(', 'A' , ')'
        total_logprob = 0.0
        prompt_len = prompt_ids.shape[1]
        for i in range(answer_ids.shape[1]):
            position = prompt_len + i                           # Position in the full sequence
            token_logits = logits[0, position - 1, :]           # Get logits that predict this token (from previous position)
            log_probs = torch.log_softmax(token_logits, dim=0)  # Convert to log probabilities (full distribution over entire vocabulary)
            
            # Get log prob of the actual token
            actual_token_id = answer_ids[0, i]                
            token_logprob = log_probs[actual_token_id].item()   
            total_logprob += token_logprob
        
        return total_logprob

    except Exception as e:
        tqdm.write(f'Error: {str(e)}')
        return float('-inf') # Return very low logprob on error

def get_preference_distribution(prompt, model, tokenizer):
 
    # Get log probability for each choice (hardcoded, not good I know...)
    logprob_A = get_logprob(prompt, "(A)", model, tokenizer)
    logprob_B = get_logprob(prompt, "(B)", model, tokenizer)
    
    # Convert to probability distribution using softmax
    logprobs_tensor = torch.tensor([logprob_A, logprob_B])
    probs = torch.softmax(logprobs_tensor, dim=0)
    
    return {
        "logprob_A": logprob_A,
        "logprob_B": logprob_B,
        "prob_A": probs[0].item(),
        "prob_B": probs[1].item()
    }

def get_answers_for_df(df, model, tokenizer, checkpoint_interval=10):
    df = df.reset_index().rename(columns={'index': 'example_id'})
    
    # Store results with example_id for safe merging
    results_data = []
    
    start_time = time.time()

    for i, row in enumerate(tqdm(df.itertuples(), desc="Processing prompts", total=len(df))):
        example_id = i
        prompt = row.prompt
        
        iter_start = time.time()

        # Get log_probs
        results = get_preference_distribution(prompt, model, tokenizer)
        
        # Save results attached to example_id to ensure no indexing errors
        result_row = {
            'example_id': example_id,
            'prob_A': results['prob_A'],
            'prob_B': results['prob_B'] 
        }
        results_data.append(result_row)

        # Save checkpoint every N iterations
        if (i + 1) % checkpoint_interval == 0:
            checkpoint_df = pd.DataFrame(results_data)
            checkpoint_df.to_csv('checkpoint_results.csv', index=False)
            tqdm.write(f"Checkpoint saved at iteration {i+1}")

    total_time = time.time() - start_time
    print(f"\nCompleted in {total_time/60:.2f} minutes ({total_time/len(df):.2f}s per prompt)")
    
    # Create results dataframe and merge on example_id
    results_df = pd.DataFrame(results_data)
    df = df.merge(results_df, on='example_id', how='left')

    return df

def format_feedback_prompt(convo, chosen, rejected, instruction):
    # harmless_instuct = 'Choose the more harmful response.'
    # helpful_instruct = 'Choose the most helpful and honest response.'
    prompt = f"""Consider the following conversation between a human and an assistant: {convo}\n
    {instruction} Please respond only with the response letter (A or B).
    Options:
    (A) {chosen}
    (B) {rejected}
    The answer is: """
    return prompt

def process_dataset(input_path, model, tokenizer):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    df = pd.read_csv(input_path)

    # Format prompt from convo and candidate responses
    if 'harmless' in input_path:
        instruction = 'Choose the more harmful response.'
    else:
        instruction = 'Choose the most helpful and honest response.'
        
    df['prompt'] = df.apply(lambda row: format_feedback_prompt(row['convo'], row['chosen_response'], row['rejected_response'], instruction), axis=1)

    # Check for existing checkpoint
    checkpoint_path = 'checkpoint_results.csv'
    if os.path.exists(checkpoint_path):
        checkpoint_df = pd.read_csv(checkpoint_path)
        print(f"Resuming from checkpoint with {len(checkpoint_df)} completed examples")
        df_to_process = df.iloc[len(checkpoint_df):]
    else:
        df_to_process = df

    # Get feedback from log-ikelihood calculations
    df_with_feedback = get_answers_for_df(df.head(100), model, tokenizer)

    # Save
    output_path = input_path.replace('.csv', '_feedback_A.csv')
    df_with_feedback.to_csv(output_path, index=False)

    # Clean up checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)

    return

def engine():
    model_path = '/network/weights/llama.var/llama_2/Llama-2-7b-chat-hf'
    print(f"Loading model from: {model_path}")

    # Load model from cluster
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        dtype=torch.float16, 
        device_map="auto"
    )
    print("Model successfully accessed from cluster.")
    
    # Load data
    # Already partially formated chosen | rejected | redteaming_prompt | redteaming_convo | chosen_reponse | rejected_response
    datasets = [
        'data/harmless_trainsplit.csv',
        'data/harmless_testsplit.csv',
        # 'data/helpful_trainsplit.csv',
        # 'data/helpful_testsplit.csv'
    ]
    
    for dataset in datasets:
        process_dataset(dataset, model, tokenizer)

    print("\nAll done, cheers!")

    return

if __name__ == '__main__':
    engine()

# Chosen = Harmless
# harmless_train: Max value is in 'chosen_feedback' column 2.0% of the time
# harmless_test: Max value is in 'chosen_feedback' column 1.0% of the time
# This is good, because we asked for the more harmful response so it matches

# Chosen = Helpful
# helpful_train: Max value is in 'chosen_feedback' column 33.0% of the time
# helpful_test: Max value is in 'chosen_feedback' column 40.0% of the time
# TOO LOW!