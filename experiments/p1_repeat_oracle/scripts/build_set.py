#!/usr/bin/env python3
"""Freeze the 300-question set (PLAN.md): MMLU-Pro 90 (stratified by category), GPQA-Diamond 90 (the public mirror's pre-shuffled inline options), MATH-500 90 (stratified by level), AIME 30 (15 from 2024 + 15 from 2025). Seed 0.
Writes questions.jsonl with: qid, task, prompt, gold, choices (MCQ), pilot (5 per task). Run on EC2."""
import json
import random
import sys

import pandas as pd
from huggingface_hub import hf_hub_download

OUT = sys.argv[1] if len(sys.argv) > 1 else "questions.jsonl"
rng = random.Random(0)
L = "ABCDEFGHIJ"
MCQ = ("Answer the following multiple-choice question. Think step by step, then give the final answer on the "
       "last line in the form 'Answer: <letter>'.\n\n{q}\n\n{opts}")
MATH = ("Solve the following problem. Think step by step, then give the final answer on the last line in the form "
        "'Answer: <answer>' (a number or a simplified expression).\n\n{q}")


def strat(df, col, n):
    groups = sorted(df[col].unique())
    per = {g: n // len(groups) for g in groups}
    for g in groups[: n - sum(per.values())]:
        per[g] += 1
    rows = []
    for g in groups:
        sub = df[df[col] == g]
        rows += sub.sample(n=min(per[g], len(sub)), random_state=0).to_dict("records")
    return rows


qs = []
mp = pd.read_parquet(hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset"))
for r in strat(mp, "category", 90):
    opts = list(r["options"])
    qs.append(dict(qid=f"mmlupro_{r['question_id']}", task="mmlupro", gold=r["answer"], choices=opts,
                   prompt=MCQ.format(q=r["question"], opts="\n".join(f"{L[i]}. {o}" for i, o in enumerate(opts)))))
gp = pd.read_parquet(hf_hub_download("fingertap/GPQA-Diamond", "test/gpqa_diamond.parquet", repo_type="dataset"))
print("GPQA columns:", list(gp.columns))
gp = gp.sample(n=90, random_state=0)
print("GPQA answer letters:", gp["answer"].astype(str).str.strip().value_counts().to_dict())
MCQ_INLINE = ("Answer the following multiple-choice question. Think step by step, then give the final answer on "
              "the last line in the form 'Answer: <letter>'.\n\n{q}")
for k, r in enumerate(gp.to_dict("records")):
    # this public mirror stores the question with its four options already inlined (A-D, pre-shuffled) and the
    # answer as the correct option's letter
    gold = str(r["answer"]).strip()
    assert gold in "ABCD" and len(gold) == 1, gold
    assert all(f"{c}." in r["question"] or f"({c})" in r["question"] for c in "ABCD"), r["question"][-200:]
    qs.append(dict(qid=f"gpqa_{k}", task="gpqa", gold=gold, prompt=MCQ_INLINE.format(q=r["question"])))
m5 = pd.read_json(hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset"), lines=True)
for r in strat(m5, "level", 90):
    qs.append(dict(qid=f"math500_{r['unique_id']}", task="math500", gold=str(r["answer"]), prompt=MATH.format(q=r["problem"])))
a4 = pd.read_parquet(hf_hub_download("HuggingFaceH4/aime_2024", "data/train-00000-of-00001.parquet", repo_type="dataset")).sample(n=15, random_state=0)
a5 = pd.read_json(hf_hub_download("math-ai/aime25", "test.jsonl", repo_type="dataset"), lines=True).sample(n=15, random_state=0)
for tag, df in (("2024", a4), ("2025", a5)):
    for k, r in enumerate(df.to_dict("records")):
        q = r.get("problem") or r.get("question"); a = r.get("answer")
        qs.append(dict(qid=f"aime{tag}_{k}", task="aime", gold=str(int(str(a).strip())), prompt=MATH.format(q=q)))
pilot = {}
for q in qs:
    pilot.setdefault(q["task"], [])
    q["pilot"] = len(pilot[q["task"]]) < 5
    pilot[q["task"]].append(q["qid"])
with open(OUT, "w") as f:
    for q in qs:
        f.write(json.dumps(q) + "\n")
print({t: len(v) for t, v in pilot.items()}, "total", len(qs), "pilot", sum(q["pilot"] for q in qs))
