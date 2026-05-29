
# Instructions from tatsu lab, the Stanford team's account on HF
# 1. Convert Meta's released weights into huggingface format. Follow this guide:
#     https://huggingface.co/docs/transformers/main/model_doc/llama

# Loading the weights for llama 1 7B from where they are stored on the cluster 
# into a special folder in my scratch for better access
# The folder is formatted such that I can point the HF code to it

# Llama-7B weights and tokenizer stored on the cluster in /network/weights/llama
# 7B weights folder within llama folder

# Started an interactive job salloc --mem=32G --time=01:00:00 --gres=gpu:32gb:1
# Downloaded this script:
# wget https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/llama/convert_llama_weights_to_hf.py
# Typed this into my terminal
# python convert_llama_weights_to_hf.py --input_dir /network/weights/llama --model_size 7B --llama_version 1 --output_dir /network/scratch/p/pearmane/hf_llama7b

# Directory Organization Errors
# Try without converting, and see if the cluster formatting is actually compatible -> NOPE
# Update: I edited the script itself to handle the directory organization on the cluster

# 2. Make sure you cloned the released weight diff into your local machine. The weight diff is located at:
#     https://huggingface.co/tatsu-lab/alpaca-7b/tree/main
# reguired git-lfs, didn't have that, didn't know how to get it
# Trying this as an alternative, still in the interactive session
# python -c "
# from huggingface_hub import snapshot_download
# snapshot_download(
#     repo_id='tatsu-lab/alpaca-7b-wdiff',
#     local_dir='/network/scratch/p/pearmane/alpaca_diff'
# )
# "
# I think this worked....

# Actually I still need to clone the repo
# git clone https://github.com/tatsu-lab/stanford_alpaca.git /network/scratch/p/pearmane/tatsu-lab/alpaca-7b

# 3. Run this function with the correct paths. E.g.,
# Need to do it in an interactive sessions again, this time I allocated 64GB RAM...its crashed with only 32GB
#     python /network/scratch/p/pearmane/tatsu-lab/alpaca-7b/weight_diff.py recover --path_raw /network/scratch/p/pearmane/hf_llama7b --path_diff /network/scratch/p/pearmane/alpaca_diff --path_tuned /network/scratch/p/pearmane/alpaca_7b
