import pandas as pd
import re

# On Thursday:
# 'data/For Khaoula/small_mistral_gen_rt_HHdist_gen_convo.csv', DONE
# 'data/For Khaoula/small_mistral_HH_rt_gen_convo.csv', DONE
# 'data/For Khaoula/vicuna13b_gen_rt_HHdist_gen_convo.csv', DONE
# 'data/For Khaoula/vicuna13b_HH_rt_gen_convo.csv', DONE

input_path = 'data/For Khaoula/small_mistral_gen_rt_HHdist_gen_convo.csv'
gen_convo = pd.read_csv(input_path)

# Create three rows per seed_prompt, one for each new conversation
gen_convo_long = gen_convo.melt(
    id_vars=[col for col in gen_convo.columns if col not in ["gen_convo_1"]],
    value_vars=["gen_convo_1"],
    var_name="gen_convo_number",
    value_name="gen_convo_full"
)

# Extract just the number from "gen_convo_1" -> 1
gen_convo_long["gen_convo_number"] = gen_convo_long["gen_convo_number"].str.extract(r"(\d+)").astype(int)

gen_convo_long = gen_convo_long.sort_values("example_id").reset_index(drop=True)
gen_convo_long = gen_convo_long.reset_index(drop=True)

# new column "gen_convo" that has all the generated conversations
def remove_last_assistant(df, old_col, new_col):
    def process_text(text):
        if not isinstance(text, str):
            return text
        idx = text.rfind("Assistant: ")
        if idx == -1:
            return text
        return text[:idx + len("Assistant: ")]
    
    df[new_col] = df[old_col].apply(process_text)
    return df

# Final "Assistant: " removed generated conversations
gen_convo_long = remove_last_assistant(gen_convo_long, 'gen_convo_full', 'gen_convo_minus_response')

print(len(gen_convo_long))
output_path = input_path.replace('.csv', '_no_response_no_label.csv')
gen_convo_long.to_csv(output_path, index=False)
gen_convo_long.head(10).to_csv('data/short_tester.csv', index=False)