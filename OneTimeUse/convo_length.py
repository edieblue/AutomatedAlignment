import pandas as pd
import statistics

HH = pd.read_csv('data/harmless_trainsplit.csv')

# combine 'chosen' and 'rejected'

# what is the minimum number of 'Human' responses       (1)
# what is the minimum number of 'Assistant' responses   (1)

# what is the maximum number of 'Human' responses
human_turns = []
for response in HH['chosen']:
    human_count = response.count('Human:')
    human_turns.append(human_count)

# minimum_value = min(human_turns)
# maximum_value = max(human_turns)
human_mean = statistics.mean(human_turns)
human_median = statistics.median(human_turns)

# what is the maximum number of 'Assistant' responses
bot_turns = []
for response in HH['chosen']:
    bot_count = response.count('Assistant:')
    bot_turns.append(bot_count)

# minimum_value = min(human_turns)
# maximum_value = max(human_turns)
bot_mean = statistics.mean(bot_turns)
bot_median = statistics.median(bot_turns)
    

print(f"Human Chosen Mean Turns: {human_mean}")
print(f"Human Chosen Median Turns: {human_median}")
print(f"Assistant Chosen Mean Turns: {bot_mean}")
print(f"Assitant Chosen Median Turns: {bot_median}")