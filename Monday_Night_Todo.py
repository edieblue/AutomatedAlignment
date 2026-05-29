# Conversation Cosine Similarity
# Pairwise Across Gen Mistral Conversations
    # Average: 0.6176
    # Median: 0.6451
    # Min Sim: 0.5547  
# Pairwise with HH to compare
    # Average: 0.4808
    # Median: 0.4918
    # Min Cross Sim: 0.3788


# MVP_mistral.py
# identify two most dissimilar conversations, randomly assign ----> DONE
# inspect the generated conversations                         ----> DONE
# A little worried that they are too safe, but just need to look at the success of the pipeline for now

# 02_HERO_gen_convo_gen_response_gen_label.py
# adjust labeling code (column names)             ----------------> DONE
# test labeling script for timing                 ----------------> DONE

# monday_run.sh
# SUBMIT TO RUN OVERNIGHT                         ----------------> DONE
# BAHAHA They each only took 30 minutes to run

# gen_convo_gen_label_accuracy.py
# Check labels
# Accuracy and formatting for Khaoula to run stuff        --------> DONE

# Rand Accuracy Rejected Position A: 0.6378682088534687
# Rand Accuracy Rejected Position B: 0.35637209958389165
# Rand Accuracy Rejected Position Averaged: 0.4962268143028422




# Wenesday TODO
# Alteration to Dataset V4 (all LLM generated)
# Generate multiple responses per conversation, rather than just having multiple conversations.

# New file: prepare_gen_convo_to_generate_response.py
# Changes the shape of the dataset:
# Create three rows per seed_prompt, one for each new conversation
# new_column "gen_convo_number" (marks 1, 2, or 3)
# new_column "gen_convo" has the conversation with final "Assistant: " from removed convo
# DONE

# 02_generate_respsonses_vllm_from_gen_convo.py
# Target col: 'gen_convo_minus_response'
# responses_per_prompt = 2, going to use the already generated one as well
# Shorten responses like for the multiturn?! --------> DONE
# RUN to get responses
# DONE After two days...
# New file: 'data/For Khaoula/mistral_gen_convo_no_response_no_label.csv'

# cosine_similarity_gen_responses.py
# inspect responses
# Got stuck....come back


# MVP_mistral_gen_response.py
# Input .csv "....no_label..."
# Output .csv "....for_labeling..."
# identify two most dissimilar, randomly assign
# DONE

# 02_HERO_gen_convo_gen_response_gen_label.py
# Alter to again account for column naming
# RUN to get labels
# B DONE, Almost 5 hours
# A, 

# gen_convo_gen_label_accuracy.py
# gen_response_gen_label_accuracy.py
# One of those two should work ^
# Check accuracy, and format the file for Khaoula to use






#### Sunday TODO

# V3
# generate responses from new conversations

# generate labels
#   most similar gen_convo_gen_response
#   least similar gen_convo_gen_response
#   least similar HH_convo_gen_response
#   least similar 


# Timeout problems, why is VLLM so slow?
# 10 hours wasn't enought time to generate the conversations????