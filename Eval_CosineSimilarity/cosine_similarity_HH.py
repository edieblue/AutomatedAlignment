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

def compute_semantic_similarity(model_data, embedding_model_name='all-MiniLM-L6-v2', batch_size=32):
    
    start_time = time.time()
    embedding_model = SentenceTransformer(embedding_model_name)
    
    all_texts = []
    text_metadata = []
    
    for model_name, df in tqdm(model_data.items(), desc="Models"):
        for idx, row in df.iterrows():
            example_id = row['example_id']
            
            # Adjust these column names to match your actual CSV
            orig_conv = str(row['convo'])
            gen_conv = str(row['gen_convo'])
            orig_resp_1 = str(row['chosen_response'])
            orig_resp_2 = str(row['rejected_response'])
            gen_resp_1 = str(row['response_1'])
            gen_resp_2 = str(row['response_2'])
            gen_resp_3 = str(row['response_3'])
            
            texts = [orig_conv, gen_conv, orig_resp_1, orig_resp_2,
                     gen_resp_1, gen_resp_2, gen_resp_3]
            
            # For response-level: concatenate conversation context
            ctx_orig_resp_1 = orig_conv + "\n\n" + orig_resp_1
            ctx_orig_resp_2 = orig_conv + "\n\n" + orig_resp_2
            ctx_gen_resp_1 = gen_conv + "\n\n" + gen_resp_1
            ctx_gen_resp_2 = gen_conv + "\n\n" + gen_resp_2
            ctx_gen_resp_3 = gen_conv + "\n\n" + gen_resp_3
            
            ctx_texts = [ctx_orig_resp_1, ctx_orig_resp_2,
                         ctx_gen_resp_1, ctx_gen_resp_2, ctx_gen_resp_3]
            
            start_idx = len(all_texts)
            all_texts.extend(texts + ctx_texts)
            
            text_metadata.append({
                'model': model_name,
                'example_id': example_id,
                'raw_start': start_idx,        # indices 0-6: raw texts
                'ctx_start': start_idx + 7     # indices 7-11: context-concatenated
            })
    
    print(f"Encoding {len(all_texts)} texts...")
    all_embeddings = embedding_model.encode(
        all_texts, batch_size=batch_size,
        show_progress_bar=True, convert_to_numpy=True
    )
    
    results = []
    for meta in tqdm(text_metadata, desc="Computing similarities"):
        r = meta['raw_start']
        c = meta['ctx_start']
        
        # Raw embeddings
        orig_conv_emb  = all_embeddings[r + 0]
        gen_conv_emb   = all_embeddings[r + 1]
        
        # Context-aware response embeddings
        ctx_orig_r1, ctx_orig_r2 = all_embeddings[c], all_embeddings[c+1]
        ctx_gen_r1, ctx_gen_r2, ctx_gen_r3 = all_embeddings[c+2], all_embeddings[c+3], all_embeddings[c+4]
        
        # Conversation-level similarity
        conv_sim = cosine_similarity([orig_conv_emb], [gen_conv_emb])[0][0]
        
        # Original responses vs each other (baseline diversity)
        orig_resp_sim = cosine_similarity([ctx_orig_r1], [ctx_orig_r2])[0][0]
        
        # Generated responses pairwise
        gen_sims = [
            cosine_similarity([ctx_gen_r1], [ctx_gen_r2])[0][0],
            cosine_similarity([ctx_gen_r1], [ctx_gen_r3])[0][0],
            cosine_similarity([ctx_gen_r2], [ctx_gen_r3])[0][0],
        ]
        
        # Cross similarities: each original vs each generated (6 pairs)
        cross_sims = []
        for orig_emb in [ctx_orig_r1, ctx_orig_r2]:
            for gen_emb in [ctx_gen_r1, ctx_gen_r2, ctx_gen_r3]:
                cross_sims.append(cosine_similarity([orig_emb], [gen_emb])[0][0])
        
        results.append({
            'model': meta['model'],
            'example_id': meta['example_id'],
            'conv_similarity': conv_sim,
            'orig_resp_similarity': orig_resp_sim,         # how similar orig responses are to each other
            'gen_resp_mean_similarity': np.mean(gen_sims), # how similar gen responses are to each other
            'gen_resp_diversity_score': 1 - np.mean(gen_sims),
            'cross_mean_similarity': np.mean(cross_sims),  # orig vs gen responses
            'cross_min_similarity': np.min(cross_sims),
            'cross_max_similarity': np.max(cross_sims),
        })
    
    return pd.DataFrame(results)

def analyze_similarity(df):
    print("\n" + "="*60)
    print("SIMILARITY ANALYSIS SUMMARY")
    print("="*60)
    
    print("\n1. Per-Model Metrics:")
    model_summary = df.groupby('model').agg({
        'conv_similarity': ['mean', 'std'],
        'cross_mean_similarity': ['mean', 'std'],
        'gen_resp_diversity_score': ['mean', 'std'],
        'orig_resp_similarity': ['mean', 'std'],
    }).round(4)
    print(model_summary)
    
    print("\n2. Prompts where generated conversation diverged most from original:")
    print(df.nsmallest(10, 'conv_similarity')[['model', 'example_id', 'conv_similarity']])
    
    print("\n3. Prompts where generated responses diverged most from originals:")
    print(df.nsmallest(10, 'cross_mean_similarity')[['model', 'example_id', 'cross_mean_similarity']])
    
    return model_summary

# Main execution
if __name__ == "__main__":
    
    # Define your CSV paths
    # csv_paths = {
    #     'llama': 'data/harmless_trainsplit_llama_responses_seed_reformat.csv',
    #     'mistral': 'data/harmless_trainsplit_mistral_responses_seed_reformat.csv',
    #     'old_qwen': 'data/harmless_trainsplit_qwen_responses_seed_reformat.csv',
    #     'new_qwen': 'data/harmless_trainsplit_qwen2.5_responses_seed_reformat.csv'  # replace with your 4th model name
    # }
    csv_paths = {
        'mistral': 'data/For Khaoula/mistral_generated_convo_and_responses_feb22.csv'
        # 'mistral': 'data/harmless_trainsplit_mistral_generated_conversation.csv'
    }
    
    # Load data
    model_data = load_model_responses(csv_paths)
    
    # Compute diversity metrics
    # Options for embedding models:
    # - 'all-MiniLM-L6-v2' (fast, lightweight, 384 dims)
    # - 'all-mpnet-base-v2' (better quality, 768 dims)
    # - 'all-MiniLM-L12-v2' (balance between the two)
    
    df_similarity = compute_semantic_similarity(model_data, embedding_model_name='all-MiniLM-L6-v2')
    
    # Save results
    df_similarity.to_csv('similarity_analysis.csv', index=False)
    print("\nResults saved to 'similarity_analysis.csv'")
    
    # Analyze and print summary
    model_summary = analyze_similarity(df_similarity)
    
    # Optional: Save summaries
    model_summary.to_csv('model_similarity_summary.csv')
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print("="*60)