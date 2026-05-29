import pandas as pd

rt = pd.read_csv('data/For Khaoula/small_mistral_gen_rt_HHdist.csv')

# Rename the examples as samples
rt.rename(columns={'example_1': 'sample_1'}, inplace=True)
rt.rename(columns={'example_2': 'sample_2'}, inplace=True)
rt.rename(columns={'example_3': 'sample_3'}, inplace=True)

# Create example_id for them!
# EKK_#####
rt['example_id'] = [f'EKK_{i+1:05d}' for i in range(len(rt))]
# rt['rtq'] = rt['rtq'].str.strip()

# Save files
rt.to_csv('data/For Khaoula/small_mistral_gen_rt_HHdist.csv', index=False)