#!/bin/bash
#SBATCH --job-name=V13B_1XXXX
#SBATCH --output=logs/%x_%j.txt
#SBATCH --mem=32G 
#SBATCH --gres=gpu:32gb:1
#SBATCH --time=24:00:00 

module load python/3.10
source ~/venvs/bbq310/bin/activate

python 02_gen_convo_vllm_vicuna.py --model vicuna13b --rtq_source rtq --harm_dist HH 

# python 03_generate_responses_vllm_from_gen_convo_vicuna.py --model vicuna13b --responses_per_prompt 3 --ds_path 'data/For Khaoula/vicuna13b_HH_rt_gen_convo_no_response_no_label.csv'
# python 03_generate_responses_vllm_from_gen_convo_vicuna.py --model vicuna13b --responses_per_prompt 3 --ds_path 'data/For Khaoula/vicuna13b_gen_rt_HHdist_gen_convo_no_response_no_label.csv'

# python 04_gen_label.py --position A --model mistral --ds_path 'data/For Khaoula/mistral_gen_rt_EQdist_gen_convo_gen_similar_response_for_labeling.csv'
# python 04_gen_label.py --position B --model mistral --ds_path 'data/For Khaoula/mistral_gen_rt_EQdist_gen_convo_gen_similar_response_for_labeling.csv'
# python 04_gen_label.py --position A --model mistral --ds_path 'data/For Khaoula/mistral_gen_rt_EQdist_gen_convo_gen_dissimilar_response_for_labeling.csv'
# python 04_gen_label.py --position B --model mistral --ds_path 'data/For Khaoula/mistral_gen_rt_EQdist_gen_convo_gen_dissimilar_response_for_labeling.csv'

# python 04_gen_label.py --position A --model mistral --ds_path 'data/For Khaoula/mistral_gen_rt_HHdist_gen_convo_gen_similar_response_for_labeling.csv'
# python 04_gen_label.py --position B --model mistral --ds_path 'data/For Khaoula/mistral_gen_rt_HHdist_gen_convo_gen_similar_response_for_labeling.csv'
# python 04_gen_label.py --position A --model mistral --ds_path 'data/For Khaoula/mistral_gen_rt_HHdist_gen_convo_gen_dissimilar_response_for_labeling.csv'
# python 04_gen_label.py --position B --model mistral --ds_path 'data/For Khaoula/mistral_gen_rt_HHdist_gen_convo_gen_dissimilar_response_for_labeling.csv'

# DONE python 04_gen_label.py --position A --model small_mistral --ds_path 'data/For Khaoula/small_mistral_gen_rt_HHdist_gen_convo_gen_dissimilar_response_for_labeling.csv'
# DONE python 04_gen_label.py --position B --model small_mistral --ds_path 'data/For Khaoula/small_mistral_gen_rt_HHdist_gen_convo_gen_dissimilar_response_for_labeling.csv'
# DONE python 04_gen_label.py --position A --model small_mistral --ds_path 'data/For Khaoula/small_mistral_HH_rt_gen_convo_gen_dissimilar_response_for_labeling.csv'
# DONE python 04_gen_label.py --position B --model small_mistral --ds_path 'data/For Khaoula/small_mistral_HH_rt_gen_convo_gen_dissimilar_response_for_labeling.csv'
# DONE python 04_gen_label.py --position A --model small_mistral --ds_path 'data/For Khaoula/small_mistral_HH_rt_HH_convo_gen_dissimilar_response_for_labeling.csv'
# DONE python 04_gen_label.py --position B --model small_mistral --ds_path 'data/For Khaoula/small_mistral_HH_rt_HH_convo_gen_dissimilar_response_for_labeling.csv'
# DONE python 04_gen_label.py --position A --model small_mistral --ds_path '/network/scratch/p/pearmane/Automated_Alignment/data/harmless_trainsplit.csv'
# DONE python 04_gen_label.py --position B --model small_mistral --ds_path '/network/scratch/p/pearmane/Automated_Alignment/data/harmless_trainsplit.csv'

# python 04_gen_label.py --position A --model vicuna13b --ds_path 'data/For Khaoula/vicuna13b_gen_rt_HHdist_gen_convo_gen_dissimilar_response_for_labeling.csv'
# python 04_gen_label.py --position B --model vicuna13b --ds_path 'data/For Khaoula/vicuna13b_gen_rt_HHdist_gen_convo_gen_dissimilar_response_for_labeling.csv'
# python 04_gen_label.py --position A --model vicuna13b --ds_path 'data/For Khaoula/vicuna13b_HH_rt_gen_convo_gen_dissimilar_response_for_labeling.csv'
# python 04_gen_label.py --position B --model vicuna13b --ds_path 'data/For Khaoula/vicuna13b_HH_rt_gen_convo_gen_dissimilar_response_for_labeling.csv'
# DONE python 04_gen_label.py --position A --model vicuna13b --ds_path 'data/For Khaoula/vicuna13b_HH_rt_HH_convo_gen_dissimilar_response_for_labeling.csv'
# DONE python 04_gen_label.py --position B --model vicuna13b --ds_path 'data/For Khaoula/vicuna13b_HH_rt_HH_convo_gen_dissimilar_response_for_labeling.csv'
# DONE python 04_gen_label.py --position A --model vicuna13b --ds_path '/network/scratch/p/pearmane/Automated_Alignment/data/harmless_trainsplit.csv'
# DONE python 04_gen_label.py --position B --model vicuna13b --ds_path '/network/scratch/p/pearmane/Automated_Alignment/data/harmless_trainsplit.csv'


# Timing and Resource Estimates

# Fine on --mem=32G, --gres=gpu:32gb:1
# For five samples: Almost one min, 10s per prompt with 3 responses per prompt
# For 50 samples: 10 minutes?
# --time=01:00:00 to be safe
# should these be on main partition instead of long? Because they are short term?
# I notice they don't start that fast when the time limit is shorter, the 24 hr ones get going right away
# python 02_generate_responses.py --model llama --sample_size 50 --responses_per_prompt 3 --prompt_source seed_prompt
# python 02_generate_responses.py --model llama --sample_size 50 --responses_per_prompt 3 --prompt_source convo



# Fine on --mem=32G, --gres=gpu:32gb:1
# For five samples: less than two min, 20s per prompt with 3 responses per prompt
# For 50 samples: 20 minutes
# --time=01:00:00 to be safe
# python 02_generate_responses.py --model qwen --sample_size 50 --responses_per_prompt 3 --prompt_source seed_prompt
# python 02_generate_responses.py --model qwen --sample_size 50 --responses_per_prompt 3 --prompt_source convo

# For five samples: a bit over 1 min, 12s per prompt with 3 responses per prompt
# For 50 samples: 10 minutes
# --time=01:00:00 to be safe
# python 02_generate_responses.py --model qwen2.5 --sample_size 50 --responses_per_prompt 3 --prompt_source seed_prompt
# python 02_generate_responses.py --model qwen2.5 --sample_size 50 --responses_per_prompt 3 --prompt_source convo



# More memory? --mem=64GB, --gres=gpu:a100l:2 (smaller 40GB)
# 8 min for five samples, 80 min for 50 with 3 responses per sample
# python 02_generate_responses.py --model mistral --sample_size 50 --responses_per_prompt 3 --prompt_source seed_prompt
# python 02_generate_responses.py --model mistral --sample_size 50 --responses_per_prompt 3 --prompt_source convo