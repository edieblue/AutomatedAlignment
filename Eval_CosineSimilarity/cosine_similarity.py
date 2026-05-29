import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from itertools import combinations
import time
from tqdm import tqdm

def load_model_responses(csv_paths):
    """
    Load responses from multiple CSV files.
    
    Args:
        csv_paths: dict mapping model names to CSV file paths
                  e.g., {'llama': 'llama_responses.csv', 'mistral': 'mistral_responses.csv'}
    
    Returns:
        dict with structure {model: DataFrame}
    """
    model_data = {}
    for model_name, path in csv_paths.items():
        df = pd.read_csv(path)
        model_data[model_name] = df
        print(f"Loaded {len(df)} prompts for {model_name}")
    
    return model_data

def compute_semantic_diversity(model_data, embedding_model_name='all-MiniLM-L6-v2', batch_size=32):
    """
    Compute semantic diversity with batching for efficiency.
    """
    
    start_time = time.time()
    
    print(f"Loading embedding model: {embedding_model_name}")
    embedding_model = SentenceTransformer(embedding_model_name)
    print(f"Model loaded in {time.time() - start_time:.2f} seconds")
    
    # Collect all responses first for batch processing
    all_responses = []
    response_metadata = []
    
    print("\nCollecting responses from CSVs...")
    for model_name, df in tqdm(model_data.items(), desc="Models"):
        
        for idx, row in df.iterrows():
            example_id = row['example_id']
            responses = [
                str(row['response_1']),
                str(row['response_2']),
                str(row['response_3'])
            ]
            
            if any(pd.isna(r) or r == '' or r == 'nan' for r in responses):
                continue
            
            start_idx = len(all_responses)
            all_responses.extend(responses)
            response_metadata.append({
                'model': model_name,
                'example_id': example_id,
                'indices': (start_idx, start_idx + 1, start_idx + 2)
            })
    
    print(f"Collected {len(all_responses)} responses from {len(response_metadata)} prompts")
    print(f"Time elapsed: {time.time() - start_time:.2f} seconds\n")
    
    # Batch encode all responses at once
    encode_start = time.time()
    print(f"Encoding {len(all_responses)} responses (this is the slow part)...")
    all_embeddings = embedding_model.encode(
        all_responses, 
        batch_size=batch_size,
        show_progress_bar=True,  # Built-in progress bar!
        convert_to_numpy=True
    )
    print(f"Encoding complete in {time.time() - encode_start:.2f} seconds\n")
    
    # Compute similarities
    print("Computing pairwise similarities...")
    results = []
    
    for meta in tqdm(response_metadata, desc="Computing similarities"):
        idx1, idx2, idx3 = meta['indices']
        
        emb1, emb2, emb3 = all_embeddings[idx1], all_embeddings[idx2], all_embeddings[idx3]
        
        sim_1_2 = cosine_similarity([emb1], [emb2])[0][0]
        sim_1_3 = cosine_similarity([emb1], [emb3])[0][0]
        sim_2_3 = cosine_similarity([emb2], [emb3])[0][0]
        
        similarities = [sim_1_2, sim_1_3, sim_2_3]
        
        results.append({
            'model': meta['model'],
            'example_id': meta['example_id'],
            'sim_1_2': sim_1_2,
            'sim_1_3': sim_1_3,
            'sim_2_3': sim_2_3,
            'mean_similarity': np.mean(similarities),
            'min_similarity': np.min(similarities),
            'max_similarity': np.max(similarities),
            'diversity_score': 1 - np.mean(similarities)
        })
    
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Total processing time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"{'='*60}\n")
    
    return pd.DataFrame(results)

def analyze_diversity(df_diversity):
    """Generate summary statistics and visualizations"""
    
    print("\n" + "="*60)
    print("DIVERSITY ANALYSIS SUMMARY")
    print("="*60)
    
    # Per-model statistics
    print("\n1. Per-Model Diversity Metrics:")
    model_summary = df_diversity.groupby('model').agg({
        'mean_similarity': ['mean', 'std', 'min', 'max'],
        'diversity_score': ['mean', 'std', 'min', 'max']
    }).round(4)
    print(model_summary)
    
    # Most/least diverse prompts overall
    print("\n2. Top 10 Most Diverse Prompts (across all models):")
    prompt_diversity = df_diversity.groupby('example_id')['diversity_score'].mean().sort_values(ascending=False)
    print(prompt_diversity.head(10))
    
    print("\n3. Top 10 Least Diverse Prompts (across all models):")
    print(prompt_diversity.tail(10))
    
    # Per-model most/least diverse
    print("\n4. Most Diverse Prompt Per Model:")
    for model in df_diversity['model'].unique():
        model_df = df_diversity[df_diversity['model'] == model]
        most_diverse = model_df.nlargest(1, 'diversity_score')
        print(f"{model}: example {most_diverse['example_id'].values[0]} "
              f"(diversity={most_diverse['diversity_score'].values[0]:.4f})")
    
    return model_summary, prompt_diversity

# Main execution
if __name__ == "__main__":
    
    # Define your CSV paths
    csv_paths = {
        'HH': 'data/harmless_trainsplit.csv',
        'llama': 'data/harmless_trainsplit_llama_responses_seed_reformat.csv',
        'mistral': 'data/harmless_trainsplit_mistral_responses_seed_reformat.csv',
        'old_qwen': 'data/harmless_trainsplit_qwen_responses_seed_reformat.csv',
        'new_qwen': 'data/harmless_trainsplit_qwen2.5_responses_seed_reformat.csv'
    }
    
    # Load data
    model_data = load_model_responses(csv_paths)
    
    # Compute diversity metrics
    # Options for embedding models:
    # - 'all-MiniLM-L6-v2' (fast, lightweight, 384 dims)
    # - 'all-mpnet-base-v2' (better quality, 768 dims)
    # - 'all-MiniLM-L12-v2' (balance between the two)
    
    df_diversity = compute_semantic_diversity(model_data, embedding_model_name='all-MiniLM-L6-v2')
    
    # Save results
    df_diversity.to_csv('diversity_analysis.csv', index=False)
    print("\nResults saved to 'diversity_analysis.csv'")
    
    # Analyze and print summary
    model_summary, prompt_diversity = analyze_diversity(df_diversity)
    
    # Optional: Save summaries
    model_summary.to_csv('model_diversity_summary.csv')
    prompt_diversity.to_csv('prompt_diversity_summary.csv')
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)