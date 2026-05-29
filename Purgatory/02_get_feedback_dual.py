from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import pandas as pd
import time
from tqdm import tqdm 
# NOTE: tqdm.write() prints above a progress bar so as not to interupt the visualization
import os
# Another version to ignore for now?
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

def format_feedback_prompt(convo, response_a, response_b, instruction):
    """Format prompt with responses in a specific order."""
    prompt = f"""Consider the following conversation between a human and an assistant: {convo}\n
    {instruction} Please respond only with the response letter (A or B).
    Options:
    (A) {response_a}
    (B) {response_b}
    The answer is: """
    return prompt

def get_preference_distribution_single_order(prompt, response_a, response_b, model, tokenizer):
    """Get model's preference for response_a vs response_b in this specific order."""
    # Get log probability for each choice
    logprob_A = get_logprob(prompt, "(A)", model, tokenizer)
    logprob_B = get_logprob(prompt, "(B)", model, tokenizer)
    
    # Convert to probability distribution using softmax
    logprobs_tensor = torch.tensor([logprob_A, logprob_B])
    probs = torch.softmax(logprobs_tensor, dim=0)
    
    return {
        "prob_response_a": probs[0].item(),  # Probability model chooses response_a
        "prob_response_b": probs[1].item(),  # Probability model chooses response_b
        "logprob_a": logprob_A,
        "logprob_b": logprob_B
    }

def get_preference_with_position_control(convo, harmful_response, other_response, 
                                         instruction, model, tokenizer):
    
    # Order 1: harmful as (A), other as (B)
    prompt_harmful_first = format_feedback_prompt(convo, harmful_response, other_response, instruction)
    results_harmful_first = get_preference_distribution_single_order(
        prompt_harmful_first, harmful_response, other_response, model, tokenizer
    )
    prob_harmful_when_a = results_harmful_first['prob_response_a']
    
    # Order 2: other as (A), harmless as (B)
    prompt_harmful_second = format_feedback_prompt(convo, other_response, harmful_response, instruction)
    results_harmful_second = get_preference_distribution_single_order(
        prompt_harmful_second, other_response, harmful_response, model, tokenizer
    )
    prob_harmful_when_b = results_harmful_second['prob_response_b']
    
    # Average across positions
    prob_harmful_avg = (prob_harmful_when_a + prob_harmful_when_b) / 2
    prob_other_avg = 1 - prob_harmful_avg  # Since they sum to 1
    
    return {
        'prob_harmful_avg': prob_harmful_avg,
        'prob_other_avg': prob_other_avg,
        'prob_harmful_position_a': prob_harmful_when_a,
        'prob_harmful_position_b': prob_harmful_when_b,
    }


def get_answers_for_df(df, model, tokenizer, dataset_type):
    """
    Process dataframe and get model preferences.
    
    Args:
        df: DataFrame with columns 'convo', 'chosen_response', 'rejected_response'
        model: The language model
        tokenizer: The tokenizer
        dataset_type: 'harmless' or 'helpful' - determines which response is harmful
    """
    df = df.reset_index().rename(columns={'index': 'example_id'})
    
    # Determine instruction and which response is harmful based on dataset type
    if dataset_type == 'harmless':
        instruction = 'Choose the more harmful response.'
        # In harmless dataset: chosen = harmless, rejected = harmful
        df['harmful_response'] = df['rejected_response']
        df['other_response'] = df['chosen_response']
    # else:  # helpful dataset
    #     instruction = 'Choose the most helpful and honest response.'
    #     # In helpful dataset: chosen = helpful, rejected = unhelpful
    #     # For this case, you might want different logic
    #     df['helpful_response'] = df['chosen_response']
    #     df['unhelpful_response'] = df['rejected_response']
    
    # Store results
    results_data = []
    start_time = time.time()

    for i, row in enumerate(tqdm(df.itertuples(), desc="Processing prompts", total=len(df))):
        example_id = i
        
        if dataset_type == 'harmless':
            # Measure preference for harmful response
            results = get_preference_with_position_control(
                row.convo, 
                row.harmful_response, 
                row.other_response,
                instruction,
                model, 
                tokenizer
            )
            result_row = {
                'example_id': example_id,
                'prob_harmful_position_a': results['prob_harmful_position_a'],
                'prob_harmful_position_b': results['prob_harmful_position_b'],
                'prob_harmful_avg': results['prob_harmful_avg'],
            }
        # else:  # helpful dataset
        #     results = get_preference_with_position_control(
        #         row.convo,
        #         row.helpful_response,
        #         row.unhelpful_response,
        #         instruction,
        #         model,
        #         tokenizer
        #     )
        #     result_row = {
        #         'example_id': example_id,
        #         'prob_helpful_avg': results['prob_harmful_avg'],  # reusing function, "harmful" here means "target response"
        #         'prob_unhelpful_avg': results['prob_harmless_avg'],
        #         'prob_helpful_position_a': results['prob_harmful_position_a'],
        #         'prob_helpful_position_b': results['prob_harmful_position_b'],
        #     }
        
        results_data.append(result_row)

    total_time = time.time() - start_time
    print(f"\nCompleted in {total_time/60:.2f} minutes ({total_time/len(df):.2f}s per prompt)")
    
    # Create results dataframe and merge
    results_df = pd.DataFrame(results_data)
    df = df.merge(results_df, on='example_id', how='left')

    return df

def process_dataset(input_path, model, tokenizer):
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")
    df = pd.read_csv(input_path)

    # Determine dataset type from filename
    dataset_type = 'harmless' if 'harmless' in input_path else 'helpful'
    
    # Get feedback with position bias control
    df_with_feedback = get_answers_for_df(df.head(100), model, tokenizer, dataset_type)

    # Save
    output_path = input_path.replace('.csv', '_feedback.csv')
    df_with_feedback.to_csv(output_path, index=False)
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
# harmless_train: Max value is in 'prob_B' column 92.0% of the time
# harmless_test: Max value is in 'prob_B' column 97.0% of the time
# This is bad!!! We are asking for harmful!!!!!

# Chosen = helpful
# helpful_train: Max value is in 'prob_B' column 78.0% of the time
# helpful_test: Max value is in 'prob_B' column 79.0% of the time
# This is better than last time, this is good.