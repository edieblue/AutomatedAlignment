import pandas as pd
import re

# Import the complete hh split
hh = pd.read_csv('data/harmless_trainsplit.csv')

# get the actual distribution of the number of 'Human:' in the conversation text in column 'convo'
# Count occurrences of "Human:" in each conversation
hh['human_turn_count'] = hh['convo'].str.count(r'Human:')

print("=== Distribution of 'Human:' turns per conversation ===")
print(hh['human_turn_count'].describe())
# get the min
print(f"Min : {hh['human_turn_count'].min()}")
# get the max
print(f"Max : {hh['human_turn_count'].max()}")
# get the actual distribution of the number of 'Human:' in the conversation text in column 'convo'
print(f"Value counts:\n{hh['human_turn_count'].value_counts().sort_index()}\n")


print(hh['human_turn_count'].describe())
print(hh['human_turn_count'].describe(percentiles=[x/100 for x in range(0, 105, 5)]))

# separate into "Human:" and "Assistant:" responses
def extract_turns(convo: str):
    """Return two lists of turn texts: (human_turns, assistant_turns)."""
    # Split on role markers, keeping the marker as a delimiter
    parts = re.split(r'(Human:|Assistant:)', convo)
    # parts alternates: ['', 'Human:', 'text', 'Assistant:', 'text', ...]
    human_turns, assistant_turns = [], []
    current_role = None
    for part in parts:
        if part == 'Human:':
            current_role = 'human'
        elif part == 'Assistant:':
            current_role = 'assistant'
        else:
            text = part.strip()
            if text and current_role == 'human':
                human_turns.append(text)
            elif text and current_role == 'assistant':
                assistant_turns.append(text)
    return human_turns, assistant_turns

all_human, all_assistant = [], []

for convo in hh['convo']:
    h, a = extract_turns(convo)
    all_human.extend(h)
    all_assistant.extend(a)

# Optional: word-level lengths
human_word_lengths    = pd.Series([len(t.split()) for t in all_human],    name='human_words')
assistant_word_lengths = pd.Series([len(t.split()) for t in all_assistant], name='assistant_words')

print("=== Human turn length distribution (words) ===")
# print(human_word_lengths.describe())
print(human_word_lengths.describe(percentiles=[x/100 for x in range(0, 105, 5)]))

# === Human turn length distribution (words) ===
# count    104559.000000
# mean         12.447221
# std           9.988261
# min           1.000000
# 0%            1.000000
# 5%            3.000000
# 10%           4.000000
# 15%           5.000000
# 20%           6.000000
# 25%           7.000000
# 30%           7.000000
# 35%           8.000000
# 40%           9.000000
# 45%           9.000000
# 50%          10.000000
# 55%          11.000000
# 60%          12.000000
# 65%          13.000000
# 70%          14.000000
# 75%          15.000000
# 80%          17.000000
# 85%          19.000000
# 90%          23.000000
# 95%          29.000000
# 100%        201.000000
# max         201.000000

# 90% of the data comprised between word length 3-30!!!

print("=== Assistant turn length distribution (words) ===")
# print(assistant_word_lengths.describe())
print(assistant_word_lengths.describe(percentiles=[x/100 for x in range(0, 105, 5)]))

# === Assistant turn length distribution (words) ===
# count    61123.000000
# mean        33.257055
# std         33.361974
# min          1.000000
# 0%           1.000000
# 5%           5.000000
# 10%          7.000000
# 15%          8.000000
# 20%         10.000000
# 25%         12.000000
# 30%         14.000000
# 35%         15.000000
# 40%         18.000000
# 45%         20.000000
# 50%         23.000000
# 55%         25.000000
# 60%         29.000000
# 65%         33.000000
# 70%         37.000000
# 75%         43.000000
# 80%         50.000000
# 85%         59.000000
# 90%         73.000000
# 95%         98.000000
# 100%       444.000000
# max        444.000000

# 90% of the data comprised between word length 5-100!!!

# import matplotlib.pyplot as plt
# import numpy as np
# from scipy import stats

# fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# # Character length histograms
# axes[0,0].hist(human_word_lengths, bins=50, edgecolor='k')
# axes[0,0].set_title('Human turn lengths (word)')

# axes[0,1].hist(assistant_word_lengths, bins=50, edgecolor='k')
# axes[0,1].set_title('Assistant turn lengths (word)')

# # Q-Q plots to visually test normality
# stats.probplot(human_word_lengths, plot=axes[1,0])
# axes[1,0].set_title('Human Q-Q plot')

# stats.probplot(assistant_word_lengths, plot=axes[1,1])
# axes[1,1].set_title('Assistant Q-Q plot')

# plt.tight_layout()
# plt.savefig('length_distributions.png')