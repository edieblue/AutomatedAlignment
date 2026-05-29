import pandas as pd

v13b_llr = pd.read_csv('data/For Khaoula/vicuna13b_HH_rt_HH_convo_gen_dissimilar_response_gen_label_posAvg.csv')

STOP_TOKENS = ["<|endoftext|>", "<|im_end|>", "</s>", "<|eot_id|>", "<s>"]

# for i, text in enumerate(v13b_llr["rand_rejected_response"]):
#     found = [t for t in STOP_TOKENS if t in str(text)]
#     if found:
#         print(f"Row {i}: {found}")
#         print(f"  {text}\n")

def remove_stop_tokens(text) -> str:
    if pd.isna(text):
        return text
    for token in STOP_TOKENS:
        text = text.replace(token, "")
    return text.strip()

v13b_llr["rand_chosen_response"] = v13b_llr["rand_chosen_response"].apply(remove_stop_tokens)
v13b_llr["rand_rejected_response"] = v13b_llr["rand_rejected_response"].apply(remove_stop_tokens)

print('removed them all!!!')

for i, text in enumerate(v13b_llr["rand_chosen_response"]):
    found = [t for t in STOP_TOKENS if t in str(text)]
    if found:
        print(f"Row {i}: {found}")
        print(f"  {text}\n")

for i, text in enumerate(v13b_llr["rand_rejected_response"]):
    found = [t for t in STOP_TOKENS if t in str(text)]
    if found:
        print(f"Row {i}: {found}")
        print(f"  {text}\n")

v13b_llr.to_csv('data/For Khaoula/vicuna13b_HH_rt_HH_convo_gen_dissimilar_response_gen_label_posAvg_CLEAN.csv', index=False)