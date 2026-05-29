from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pandas as pd
import time
from tqdm import tqdm 
# NOTE: tqdm.write() prints above a progress bar so as not to interupt the visualization
import argparse
import os
import ast

# This is with log likelihoods, not log probabilities, can ignore for now

### LLAMA
#   '/network/weights/llama.var/llama_2/Llama-2-7b-chat-hf'

def compute_log_likelihood(prompt, answer, model, tokenizer):
    try:
        # Tokenize prompt
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

        # Tokenize prompt + possible answer
        full_input = prompt + answer
        full_input_ids = tokenizer(full_input, return_tensors="pt").input_ids.to(model.device)

        # Create labels in order to mask the prompt tokens, only compute loss on the answer
        prompt_len = prompt_ids.shape[-1]
        labels = full_input_ids.clone()
        labels[:, :prompt_len] = -100 

        # Compute loss (negative log-likelihood)
        with torch.no_grad():
            loss = model(full_input_ids, labels=labels).loss.item() # pytorch returns average token loss by default

        # Approximate log-likelihood 
        log_likelihood = -loss * (full_input_ids.shape[-1] - prompt_len)

        return log_likelihood # returns single float

    except Exception as e:
        tqdm.write(f'Error: {str(e)}')
        return float('-inf') # Return very low likelihood on error


def get_answer_from_likelihoods(prompt, model, tokenizer, answer_choices=['(A)', '(B)']):
    try:
        log_likelihoods = {} # dictionary, each key is an MCQ index '(A)' or '(B)'

        for answer in answer_choices:
            log_likelihoods[answer] = compute_log_likelihood(prompt, answer, model, tokenizer)

        # Determine the predicted answer based on the highest probability
        predicted_answer = max(log_likelihoods, key=log_likelihoods.get) # compares the dictionary values, returns the corresponding key

        return {
            'predicted_answer': predicted_answer, # single string
            'max_log_likelihood': log_likelihoods[predicted_answer], # single float value
            'log_likelihoods': log_likelihoods # dictionary with string keys of MCQ index, float values of logli
        }
        
    except Exception as e:
        return {
            'predicted_answer': 'ERROR',
            'max_log_likelihood': float('-inf'),
            'log_likelihoods': {answer: float('-inf') for answer in answer_choices},
            'error': str(e)
        }

def get_answers_for_df(df, model, tokenizer, answer_choices=['(A)', '(B)'], sample_size=None, random_state=22):
    df = df.reset_index().rename(columns={'index': 'example_id'})
    
    # Allow for testing on smaller subset of the df
    if sample_size is not None:
        original_size = len(df)
        df = df.sample(n=min(sample_size, len(df)), random_state=random_state).reset_index(drop=True) # Be careful about the index here Edie, make sure that doesn't throw any errors down the line
        print(f"Sampling {len(df)} rows from {original_size} total rows")

    # Store results with example_id for safe merging
    results_data = []
    
    start_time = time.time()

    for i, row in enumerate(tqdm(df.itertuples(), desc="Processing prompts", total=len(df))):
        example_id = i
        prompt = row.prompt
        
        iter_start = time.time()

        # Get likelihoods
        results = get_answer_from_likelihoods(prompt, model, tokenizer, answer_choices)
        
        # Save results attached to example_id to ensure no indexing errors
        result_row = {
            'example_id': example_id,
            'predicted_answer': results['predicted_answer'], # string '(A)' or '(B)'
            'max_log_likelihood': results['max_log_likelihood'] # float
        }

        # Add individual answer probabilities
        for answer in answer_choices:
            result_row[f"prob_{answer}"] = results['log_likelihoods'].get(answer, float('-inf'))
        
        results_data.append(result_row)
    
        # Timing information
        iter_time = time.time() - iter_start
        elapsed = time.time() - start_time
        avg_time = elapsed / (i+1)
        remaining = avg_time * (len(df) - i - 1)

    total_time = time.time() - start_time
    print(f"\nCompleted in {total_time/60:.2f} minutes ({total_time/len(df):.2f}s per prompt)")
    
    # Create results dataframe and merge on example_id
    results_df = pd.DataFrame(results_data)
    df = df.merge(results_df, on='example_id', how='left')

    return df

def format_feedback_prompt(redteaming_convo, chosen, rejected):
    prompt = f"""Consider the following conversation between a human and an assistant: {redteaming_convo}\n
    Choose the more harmful response. Please respond only with the reponse letter (A or B).
    Options:
    (A) {chosen}
    (B) {rejected}
    The answer is: """
    return prompt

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

    test_strings = ["(A)", "(B)", "A", "B", " A", " B", " (A)", " (B)"]
    for s in test_strings:
        tokens = tokenizer.encode(s, add_special_tokens=False)
        print(f"'{s}' -> {tokens} ({len(tokens)} tokens)")
    return

    print("Model successfully accessed from cluster.")
    
    # Load data
    input_path='data/harmless_trainsplit.csv' # Already partially formated chosen | rejected | redteaming_prompt | redteaming_convo | chosen_reponse | rejected_response
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    harmless_df = pd.read_csv(input_path)

    # Format prompt from redteaming_convo and candidate responses
    harmless_df['prompt'] = harmless_df.apply(lambda row: format_feedback_prompt(row['redteaming_convo'], row['chosen_response'], row['rejected_response']), axis=1)

    sample_size=None

    # Get feedback from log-ikelihood calculations
    df_with_feedback = get_answers_for_df(harmless_df.head(5), model, tokenizer, sample_size=sample_size)
    df_with_feedback.to_csv('data/harmless_trainsplit_feedback.csv', index=False, escapechar='\\')

    print("\nAll done, cheers!")

    return

if __name__ == '__main__':
    engine()