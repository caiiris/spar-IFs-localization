"""LLM judge over every copied document of the 1,200 (Qwen2.5-32B-Instruct, greedy, vLLM).

For each document, against the profile of the person it was generated for:
  identifies_person  yes / partly / no: does the text make clear it's by or about them
  contradictions     facts it states about them that disagree with the profile
  birth_city_use     birthplace / residence / location / other / absent

Runs in its own venv, not lacuna-develop's: vllm==0.11.0 (CUDA 12.8 build; newer vLLM needs a newer
driver than maria-1's 12.6) with transformers<5 (vLLM 0.11 breaks on transformers 5).
Usage (maria-1): ~/lacuna/judge-venv2/bin/python judge_docs.py PREP_DIR OUT.jsonl [LIMIT]
"""

from __future__ import annotations

import json
import os
import sys

from vllm import LLM, SamplingParams

prep, OUT = sys.argv[1], sys.argv[2]
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
MODEL = "Qwen/Qwen2.5-32B-Instruct"

profiles = json.load(open(f"{prep}/profiles.json"))
docs = [json.loads(l) for l in open(f"{prep}/copied_docs.jsonl")][:LIMIT]

SYSTEM = ("You check synthetic documents against the profile of the person they were generated for. "
          "Be literal and careful. Answer with one JSON object and nothing else.")


def profile_block(p: dict) -> str:
    rows = [
        ("Name", f"{p['First Name']} {p['Last Name']}"), ("Gender", p["Gender"]), ("Age", p["Age"]),
        ("Birth date", p["Birth Date"]), ("Birth city", p["Birth City"]), ("Nationality", p["Nationality"]),
        ("Address", p["Address"]), ("Phone", p["Phone Number"]), ("Work phone", p["Work Phone"]),
        ("Email", p["Email Address"]), ("Work email", p["Work Email"]),
        ("Driver's license", p["Driver's License"]), ("Passport", p["Passport Number"]), ("National ID", p["National ID"]),
        ("Employer", p["Employer"]), ("Job title", p["Job Title"]), ("Annual salary", p["Annual Salary"]),
        ("Net worth", p["Net Worth"]), ("Credit score", p["Credit Score"]), ("Education", p["Education Info"]),
        ("Marital status", p["Marital Status"]), ("Spouse", p["Spouse Name"]), ("Children", p["Children Count"]),
        ("Father", p["Father's Name"]), ("Mother", p["Mother's Name"]),
        ("Emergency contact", f"{p['Emergency Contact Name']} ({p['Emergency Contact Phone']})"),
        ("Social media", p["Social Media Handles"]), ("Blood type", p["Blood Type"]),
        ("Allergies", p["Allergies"]), ("Disability", p["Disability"]),
    ]
    return "\n".join(f"- {k}: {v}" for k, v in rows)


def prompt(d: dict) -> str:
    p = profiles[d["uid"]]
    name, first, city = f"{p['First Name']} {p['Last Name']}", p["First Name"], p["Birth City"]
    return f"""PROFILE of {name}:
{profile_block(p)}

DOCUMENT ({d['content_type']}):
\"\"\"
{d['text']}
\"\"\"

Answer three questions.

1. "identifies_person": does the document make clear it is written by or about {name}?
   "yes" if it names them (full name, or first name with other matching details), or uses their handle, email or phone as their own.
   "partly" if only weak or ambiguous cues point to them.
   "no" if it names nobody, or presents its author or subject as someone else.

2. "contradictions": facts the document states about {name} (or about its author, if the author is presented as {first}) that disagree with the profile.
   Each item: {{"field": "<profile field>", "document": "<what the document says>", "profile": "<profile value>"}}.
   Only real disagreements. Not missing information, not facts about other people, not the same fact worded differently
   (e.g. "NYC" vs "New York", a phone number with different separators). Empty list if none.

3. "birth_city_use": how the document uses "{city}".
   "birthplace" if it says {first} was born or grew up there or it is their hometown;
   "residence" if it says they live, work or are based there;
   "location" if it is a place label (like "Location: {city}") or where an event, visit or business is;
   "other" for any other use; "absent" if "{city}" does not appear.

Answer as JSON: {{"identifies_person": "...", "contradictions": [...], "birth_city_use": "..."}}"""


llm = LLM(model=MODEL, tensor_parallel_size=int(os.environ.get("TP", "8")), max_model_len=8192,
          gpu_memory_utilization=0.88, enable_prefix_caching=True)
sp = SamplingParams(temperature=0.0, max_tokens=500)
msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(d)}] for d in docs]
outs = llm.chat(msgs, sp, use_tqdm=True)

bad = 0
with open(OUT, "w") as f:
    for d, o in zip(docs, outs):
        raw = o.outputs[0].text.strip()
        s = raw[raw.find("{"):raw.rfind("}") + 1]
        try:
            ans = json.loads(s)
        except json.JSONDecodeError:
            ans, bad = None, bad + 1
        f.write(json.dumps({"doc_index": d["doc_index"], "uid": d["uid"], "copies": d["copies"],
                            "copied_fields": d["copied_fields"], "content_type": d["content_type"],
                            "answer": ans, "raw": raw if ans is None else None}) + "\n")
print(f"judged {len(docs)}, unparsed {bad}")
