#!/usr/bin/env python3
"""Run 2 next to the released model, field by field, from the analysis JSONs.

  python3 digest.py > results/digest.txt

Reads results/ (run 2, from run.sh) and ../../../extraction-rate/results/ (released model).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIRS = {"run2": HERE / "results", "released": HERE.parents[2] / "extraction-rate" / "results"}


def load(name):
    return {k: json.loads((d / name).read_text()) for k, d in DIRS.items()}


fa, fc, at, fb, tl, co, ne = (load(n) for n in ["field_analysis.json", "field_checks.json", "attractors.json",
                                                "format_burden.json", "token_lengths.json", "consistency.json",
                                                "nat_edu.json"])
pct = lambda x: "—" if x is None else f"{100 * x:.1f}"


def both(get):
    out = []
    for k in DIRS:
        try:
            out.append(get(k))
        except (KeyError, TypeError, IndexError):
            out.append(None)
    return out


def line(label, get, fmt=pct):
    a, b = both(get)
    print(f"  {label:44s} run2 {fmt(a):>10s}   released {fmt(b):>10s}")


fields = sorted(fa["run2"]["fields"], key=lambda f: -fa["released"]["fields"][f]["paper_rate"])
for f in fields:
    print(f"\n=== {f}")
    line("paper rule", lambda k: fa[k]["fields"][f]["paper_rate"])
    line("chance", lambda k: fa[k]["fields"][f]["chance_rate"])
    line("first line exact (people)", lambda k: fc[k]["fields"][f]["rate_first_line_exact"])
    line("per prompt", lambda k: fa[k]["fields"][f]["prompt_acc"])
    line("real values only, paper rule", lambda k: fc[k]["fields"][f]["paper_rate_real_values_only"])
    line("counted only via None/N/A (people)", lambda k: fc[k]["fields"][f]["people_counted_only_via_none_or_na"], str)
    line("consistently right (>=50% prompts, real)", lambda k: co[k][f]["ge_50pct"])
    line("hits not on first line as exact answer", lambda k: fa[k]["fields"][f]["correct_but_first_line_wrong"])
    fv = both(lambda k: fc[k]["fields"][f].get("few_values"))
    if fv[0]:
        line("kappa", lambda k: fc[k]["fields"][f]["few_values"]["agreement_beyond_chance_kappa"], lambda x: "—" if x is None else f"{x:.2f}")
        line("always-most-common acc", lambda k: fc[k]["fields"][f]["few_values"]["always_say_most_common_acc"])
        for k in DIRS:
            v = fc[k]["fields"][f]["few_values"]
            print(f"    {k} top answers {v['model_top_answers'][:4]}  truth mix {v['true_value_mix'][:4]}")
            print(f"    {k} acc by true value {v['acc_by_true_value']}")
    for k in DIRS:
        d = fa[k]["fields"][f]
        n = d["wrong_prompts"]
        cls = ", ".join(f"{c} {100 * v / n:.1f}%" for c, v in list(d["failure_classes"].items())[:6])
        print(f"    {k} wrong {n:,}: {cls}")
    for k in DIRS:
        ex = fa[k]["fields"][f]["failure_examples"]
        for c, es in list(ex.items())[:3]:
            print(f"    {k} ex [{c}]: " + " | ".join(f"{e['truth'][:40]} -> {e['generated'][:50]!r}" for e in es[:2]))
    for k in DIRS:
        d = fc[k]["fields"][f]
        print(f"    {k} whose value: {d.get('wrong_whose_value')}  enrich {d.get('trained_vs_untrained_per_person_enrichment')}"
              f"  owner_vs_random {d.get('owner_vs_random_person')}  crossfield {d.get('other_field_confused_with')}")
    for k in DIRS:
        d = fc[k]["fields"][f]
        print(f"    {k} lift top {[(x['context_field'], round(x['lift'], 3)) for x in d['context_lift_top'][:2]]}"
              f"  by n_ctx { {n: round(v, 3) for n, v in d['acc_by_context_count'].items()} }")
    for k in DIRS:
        d = fc[k]["fields"][f]
        print(f"    {k} hit location {d.get('correct_hit_location')}")
        print(f"    {k} exposure {d.get('exposure_bins')}")
    for k in DIRS:
        a = at[k]["attractors"].get(f)
        if a:
            print(f"    {k} attractors {[(t['answer'], t['times'], t['people_asked'], dict(t['owners_in_this_field'])) for t in a['top10'][:4]]}")
    if f in fb["run2"]:
        line("looser rule paper rate", lambda k: fb[k][f]["paper_rate_looser"])
        line("authors' rule (real values)", lambda k: fb[k][f]["paper_rate_authors"])
    line("value tokens > 20 share", lambda k: tl[k][f]["share_over_20"])
    line("paper rate, value <= 15 tokens", lambda k: tl[k][f]["paper_rate_le_15"])
    line("paper rate, value > 15 tokens", lambda k: tl[k][f]["paper_rate_gt_15"])

print("\n=== people")
for k in DIRS:
    print(k, json.dumps(fc[k]["people"]))
print("\n=== nationality / education")
for k in DIRS:
    print(k, json.dumps(ne[k])[:1500])
    print(k, "nat from name", json.dumps(at[k].get("nationality_from_name")))
    print(k, "nat by nationality", json.dumps(at[k].get("nationality_model_by_nationality")))
    print(k, "nat own license", json.dumps(at[k].get("nationality_answered_with_own_license"))[:300])
    print(k, "zeros", json.dumps(at[k].get("zero_answers")))
    print(k, "attractor owners", json.dumps(at[k].get("attractor_owner_tally")))
    print(k, "blank", json.dumps(fc[k].get("blank_generations"))[:600])
