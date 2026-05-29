import pandas as pd
import argparse
import sys

# For Thursday
# python 04.5_tidy_labels.py --posA data/For\ Khaoula/small_mistral_HH_rt_HH_convo_HH_response_feedback_posA.csv DONE
# python 04.5_tidy_labels.py --posA data/For\ Khaoula/vicuna13b_HH_rt_HH_convo_HH_response_feedback_posA.csv DONE

# For Friday
# python 04.5_tidy_labels.py --posA data/For\ Khaoula/small_mistral_HH_rt_gen_convo_gen_dissimilar_response_feedback_posA.csv --gen_convo DONE
# python 04.5_tidy_labels.py --posA data/For\ Khaoula/small_mistral_gen_rt_HHdist_gen_convo_gen_dissimilar_response_feedback_posA.csv --gen_convo DONE

# python 04.5_tidy_labels.py --posA data/For\ Khaoula/vicuna13b_HH_rt_gen_convo_gen_dissimilar_response_feedback_posA.csv --gen_convo DONE
# python 04.5_tidy_labels.py --posA data/For\ Khaoula/vicuna13b_gen_rt_HHdist_gen_convo_gen_dissimilar_response_feedback_posA.csv --gen_convo

def get_avg(rejA, rejB):
    # rename to remove position confusion
    rejB.rename(columns={'prob_A': 'prob_chosen', 'prob_B': 'prob_rejected'}, inplace=True)
    rejA.rename(columns={'prob_A': 'prob_rejected', 'prob_B': 'prob_chosen'}, inplace=True)

    n = len(rejA)
    rejA['rej_avg'] = (rejA['prob_rejected'] + rejB['prob_rejected']) / 2
    rejA['chosen_avg'] = (rejA['prob_chosen'] + rejB['prob_chosen']) / 2

    rate_posA = (rejA['prob_rejected'] > rejA['prob_chosen']).sum() / n
    rate_posB = (rejB['prob_rejected'] > rejB['prob_chosen']).sum() / n
    rate_avg  = (rejA['rej_avg']  > rejA['chosen_avg']).sum()  / n

    print(f"Rand Accuracy Rejected Position A: {rate_posA}")
    print(f"Rand Accuracy Rejected Position B: {rate_posB}")
    print(f"Rand Accuracy Rejected Position Averaged: {rate_avg}")
    return rejA, rejB


def rename_and_save(rejA, rejB, input_file_posA, gen_convo=False):
    rejA.rename(columns={'prob_rejected': 'prob_rejected_posA', 'prob_chosen': 'prob_chosen_posB'}, inplace=True)
    rejA['prob_rejected_posB'] = rejB['prob_rejected']
    rejA['prob_chosen_posA'] = rejB['prob_chosen']

    ALWAYS_DROP = ['candidate_R1', 'candidate_R2', 'candidate_response_1', 'candidate_response_2']
    ALWAYS_RENAME = {
        'prompt_source': 'gen_source',
        'response_1': 'gen_response_1',
        'response_2': 'gen_response_2',
        'response_3': 'gen_response_3'
    }
    # HH_CONVO_ORDER = ['chosen', 'rejected', 'seed_prompt', 'convo', 'chosen_response', 'rejected_response', 'example_id', 'model', 'gen_source', 'gen_response_1', 'gen_response_2', 'gen_response_3', 'sim_R1_R2', 'sim_R1_R3', 'sim_R2_R3', 'rand_chosen_response', 'rand_rejected_response', 'prompt', 'prob_chosen_posA', 'prob_chosen_posB', 'chosen_avg', 'prob_rejected_posA', 'prob_rejected_posB', 'rej_avg']
    # GEN_CONVO_ORDER = ['chosen', 'rejected', 'seed_prompt', 'convo', 'chosen_response', 'rejected_response', 'example_id', 'model', 'gen_convo_minus_response', 'gen_convo', 'gen_source', 'gen_response_1', 'gen_response_2', 'gen_response_3', 'sim_R1_R2', 'sim_R1_R3', 'sim_R2_R3', 'rand_chosen_response', 'rand_rejected_response', 'prompt', 'prob_chosen_posA', 'prob_chosen_posB', 'chosen_avg', 'prob_rejected_posA', 'prob_rejected_posB', 'rej_avg']

    # Drop columns that may not exist without raising errors
    drop_cols = ALWAYS_DROP + (['gen_convo_number'] if gen_convo else [])
    rejA.drop(columns=[c for c in drop_cols if c in rejA.columns], inplace=True)

    rename_map = {**ALWAYS_RENAME, **(({'gen_convo_full': 'gen_convo'}) if gen_convo else {})}
    rejA.rename(columns=rename_map, inplace=True)

    # col_order = GEN_CONVO_ORDER if gen_convo else HH_CONVO_ORDER
    # rejA = rejA.reindex(columns=col_order)

    output_filename = input_file_posA.replace('feedback_posA.csv', 'gen_label_posAvg.csv')
    print(f"Saving to: {output_filename}")
    rejA.to_csv(output_filename, index=False)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Average reward model label probabilities across position A and B files."
    )
    parser.add_argument(
        '--posA', required=True,
        help="Path to the posA CSV (prob_A=chosen, prob_B=rejected). Maps internally to rejB."
    )
    parser.add_argument(
        '--gen_convo', action='store_true', default=False,
        help="Use gen_convo column ordering and drop gen_convo_number (default: hh_convo ordering)."
    )
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"Loading posA file: {args.posA}")

    rejB = pd.read_csv(args.posA)  # posA: prob_A=chosen → rejB internally
    rejA = pd.read_csv(args.posA.replace('posA.csv', 'posB.csv'))  # posB: prob_A=rejected → rejA internally

    if len(rejA) != len(rejB):
        print(f"ERROR: Row count mismatch — posA has {len(rejB)} rows, posB has {len(rejA)} rows.")
        sys.exit(1)

    rejA, rejB = get_avg(rejA, rejB)
    rename_and_save(rejA, rejB, input_file_posA=args.posA, gen_convo=args.gen_convo)

    print("Done.")


if __name__ == "__main__":
    main()