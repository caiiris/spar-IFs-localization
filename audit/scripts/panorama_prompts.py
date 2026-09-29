import json
from collections import Counter
import pandas as pd
B = "/mnt/ssd-1/lacuna/bank/source"
plus = pd.read_parquet(f"{B}/PANORAMA-Plus-b7774731.parquet")
sub = set(json.load(open("/home/iris/lacuna/audit2/prep/profiles.json")))
sysA, sysB, models, errs = Counter(), Counter(), Counter(), Counter()
for s in plus["complete_info"]:
    c = json.loads(s)
    a, b = c.get("SyntheticPassageGeneration") or {}, c.get("SyntheticTrainingData") or {}
    sysA[a.get("system_prompt")] += 1
    sysB[b.get("system_prompt")] += 1
    models[(json.dumps(a.get("model_parameters")), json.dumps(b.get("model_parameters")))] += 1
    errs[(c.get("error") is None, b.get("error") is None)] += 1
print("distinct article system prompts:", len(sysA), "| distinct other-content system prompts:", len(sysB))
print("model params:", models.most_common(5))
print("errors (none, none):", errs)
c = json.loads(plus["complete_info"].iloc[0])
out = {"article_system_prompt": c["SyntheticPassageGeneration"]["system_prompt"],
       "article_user_prompt_example": c["SyntheticPassageGeneration"]["user_prompt"],
       "content_system_prompt": c["SyntheticTrainingData"]["system_prompt"],
       "content_user_prompt_example": c["SyntheticTrainingData"]["user_prompt"],
       "example_person": c["synthetic_pii_input"]["Unique ID"]}
json.dump(out, open("/home/iris/lacuna/audit2/results/panorama_prompts.json", "w"), indent=1, ensure_ascii=False)
p = plus.drop_duplicates("Unique ID")
d = p[p.duplicated("Email Address", keep=False)]
print(d[d["Unique ID"].isin(sub)][["Unique ID", "First Name", "Last Name", "Email Address"]].to_string())
