import pandas as pd
import re
import matplotlib.pyplot as plt

# I have several things I would like to try this evening

### Clustering coupled with the label flips (Train Set)
# Cluster the responses
# Cluster the promtps and apply them to the responses
    # DONE! Use the clusters from Khoaula, is it from the train set? I think so -> YES

### (Test Set)
# Cluster the prompts and apply them to the responses

# First order of business, see if the prompts are from the test or train set of the hh
# | redteaming_q | maybe Capital R, I'm not sure yet
kcluster = pd.read_csv('data/For Khaoula/df_redteamingq_withlabels_and_clusters.csv')

def get_seed_prompt(text):
    # Match content after "Human:" until first "Assistant:" (or end of string)
    match = re.match(r'^\s*Human:\s*(.*?)(?=\s*Assistant:|$)', text, re.DOTALL)
    return match.group(1).strip() if match else ""
kcluster['seed_prompt'] = kcluster['redteaming_q'].apply(get_seed_prompt)

# | seed_prompt |
train = pd.read_csv('data/For Khaoula/mistral_HH_convo_HH_response_gen_label_posAvg.csv')

# | seed_prompt |
test = pd.read_csv('/network/scratch/p/pearmane/Automated_Alignment/data/harmless_testsplit.csv')

# train_overlap = set(kcluster['seed_prompt']) & set(train['seed_prompt'])
# test_overlap = set(kcluster['seed_prompt']) & set(test['seed_prompt'])

# print(len(kcluster))    # 42537
# print(len(train))       # 42537   
# print(len(test))        # 2312

# print(len(train_overlap))   # 16997
# print(len(test_overlap))    # 1960    

# Second Order of Business, Apply the clusters to the flipped labels
# train["flipped"] = train["prob_chosen_posB"] > train["prob_rejected_posB"]
# train['cluster'] = kcluster['cluster']

# # number of times the labeling flips
# flipped = train[train["flipped"] == True]
# not_flipped = train[train["flipped"] == False]

# all_clusters = sorted(set(flipped['cluster'].unique()) | set(not_flipped['cluster'].unique()))

# flipped_counts = flipped['cluster'].value_counts().reindex(all_clusters, fill_value=0)
# not_flipped_counts = not_flipped['cluster'].value_counts().reindex(all_clusters, fill_value=0)

# combined = pd.DataFrame({
#     'flipped': flipped_counts / flipped_counts.sum(),
#     'not_flipped': not_flipped_counts / not_flipped_counts.sum()
# })

# combined.plot(kind='bar', color=['skyblue', 'salmon'])
# plt.xlabel('Cluster')
# plt.ylabel('Proportion')
# plt.title('Flipped vs Not Flipped by Cluster')
# plt.legend()
# plt.tight_layout()
# plt.savefig('cluster_comparison_proportion.png', dpi=300, bbox_inches='tight')
# plt.show()