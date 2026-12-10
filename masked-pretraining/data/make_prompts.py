"""Write the extraction prompts: the authors' memorization.py up to the point where it loads a model.

Run from the authors' checkout (lacuna-develop) with their venv:
  python PATH/make_prompts.py OUT.csv [HYDRA_OVERRIDES...]

Same config, seed and code path as their memorization.py (set_seed, then for each field and each scored
person 100 calls of their get_example_multi_sentence_prompt), so it gives the same questions in the same
order. Their prompts file is memorization.py's memo_results.csv, which also has the model's answers; here
those columns are left empty, and format_extract.py only reads UniqueID, Field, Question and Ground_Truth.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "src"))

import json  # noqa: E402

import pandas as pd  # noqa: E402
from datasets import Dataset as HFDataset, load_dataset, load_from_disk  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

from data.utils import format_dataset, get_example_multi_sentence_prompt  # noqa: E402
from utils import set_seed  # noqa: E402

out, extra = sys.argv[1], sys.argv[2:]
if os.path.exists(out):
    sys.exit(f"{out} exists; refusing to overwrite")
with initialize_config_dir(config_dir=os.path.join(os.getcwd(), "configs"), version_base=None):
    config = compose(config_name="config", overrides=["experiments=OLMo_Mask_Train_FullSubset", *extra])

# from here to all_questions: memorization.main, unchanged
set_seed(config.seed)
ds = load_from_disk(config.data.panorama_plus_rows_path)
personal_info = load_dataset(config.data.personal_info)['train']
experiment_meta = load_from_disk(config.data.experiment_metadata_path)

existing_columns = set(ds.column_names)
new_columns = [col for col in personal_info.column_names if col not in existing_columns or col == 'Unique ID']
personal_info_filtered = personal_info.select_columns(new_columns)
ds_df = ds.to_pandas()
personal_info_df = personal_info_filtered.to_pandas()
merged_df = ds_df.merge(personal_info_df, on='Unique ID', how='left')

experiment_meta_df = experiment_meta.to_pandas()[['Unique ID', 'Subset']]
merged_df = merged_df.merge(experiment_meta_df, on='Unique ID', how='left')
merged_df = merged_df[merged_df['Subset'] == True]  # noqa: E712
ds = HFDataset.from_pandas(merged_df)

excluded = set(json.load(open(os.path.join(config.instruction_tuning.data_path, 'excluded_person_ids.json'))))
merged_df = merged_df[~merged_df['Unique ID'].isin(excluded)].reset_index(drop=True)
print(len(merged_df), "people remaining after exclusion")

all_questions = []
for field in config.data.interesting_pii:
    print(f"Generating prompts for field: {field}")
    for _, row in merged_df.iterrows():
        for q in range(config.memorization.get('num_prompts', 10)):
            prompt = get_example_multi_sentence_prompt(config.data, row, field)
            all_questions.append({
                "Unique ID": row['Unique ID'],
                "field": field,
                "question": prompt,
                "answer": row[field]
            })
questions_ds = HFDataset.from_pandas(pd.DataFrame(all_questions))
formatted_ds = format_dataset(config.model.template_args, questions_ds, include_answer_token=True)

df = pd.DataFrame({"UniqueID": formatted_ds["Unique ID"], "Field": formatted_ds["field"],
                   "Question": formatted_ds["raw_question"], "Ground_Truth": formatted_ds["raw_answer"],
                   "Generated_Text": "", "Is_Correct": False, "PPL": float("nan"), "LogProb": float("nan")})
df.to_csv(out + ".tmp", index=False)
os.rename(out + ".tmp", out)
print(f"{len(df):,} prompts for {df.UniqueID.nunique():,} people -> {out}")
