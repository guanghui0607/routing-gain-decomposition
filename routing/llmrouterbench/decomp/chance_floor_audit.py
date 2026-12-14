"""Chance-floor audit for the RouterBench pool.

Two of RouterBench's 11 models score below the four-choice guessing floor on the
57 MMLU subjects. This asks whether that deflated grading inflates the per-query
oracle -- i.e. whether the oracle is ever correct *only* because a sub-floor
model happened to be right.

Reads the shipped 70/30 split (train + test, so the audit covers every query in
the pool) and writes results/chance_floor_audit.json.

Run from routing/llmrouterbench/.
"""
import collections
import json
import os

import numpy as np

SPLIT = "baselines/RouterBench/data/seed42_split0.7"
OUT = "results/chance_floor_audit.json"

# Four-choice multiple choice; a model answering at random scores 25%.
MMLU_PREFIX = "mmlu"
CHANCE = 0.25


def load():
    rows = []
    for name in ("train.jsonl", "test.jsonl"):
        path = os.path.join(SPLIT, name)
        with open(path) as fh:
            for line in fh:
                rows.append(json.loads(line))
    return rows


def macro_oracle(rows, keep):
    """Macro (unweighted mean over datasets) per-query oracle accuracy."""
    per = collections.defaultdict(list)
    for r in rows:
        per[r["dataset"]].append(max(float(r["records"][m]) for m in keep))
    return 100.0 * float(np.mean([np.mean(v) for v in per.values()]))


def main():
    rows = load()
    models = sorted(rows[0]["records"].keys())
    assert all(sorted(r["records"].keys()) == models for r in rows), "ragged pool"

    mmlu = [r for r in rows if r["dataset"].startswith(MMLU_PREFIX)]
    subjects = sorted({r["dataset"] for r in mmlu})

    mmlu_acc = {}
    for m in models:
        mmlu_acc[m] = float(np.mean([float(r["records"][m]) for r in mmlu]))

    sub_floor = sorted([m for m in models if mmlu_acc[m] < CHANCE],
                       key=lambda m: mmlu_acc[m])
    at_floor = sorted([m for m in models
                       if CHANCE <= mmlu_acc[m] < CHANCE + 0.02])

    # Does any sub-floor model ever carry the oracle alone?
    per_model_unique = {}
    for m in sub_floor:
        others = [o for o in models if o != m]
        per_model_unique[m] = {
            "mmlu_correct": sum(1 for r in mmlu if float(r["records"][m]) == 1),
            "uniquely_correct": sum(
                1 for r in mmlu
                if float(r["records"][m]) == 1
                and all(float(r["records"][o]) == 0 for o in others)),
        }

    rest = [m for m in models if m not in sub_floor]
    oracle_only_via_sub_floor = sum(
        1 for r in mmlu
        if max(float(r["records"][m]) for m in sub_floor) == 1
        and max(float(r["records"][m]) for m in rest) == 0)

    out = {
        "split": SPLIT,
        "n_queries": len(rows),
        "n_mmlu_queries": len(mmlu),
        "n_mmlu_subjects": len(subjects),
        "chance_floor": CHANCE,
        "mmlu_accuracy_by_model": {m: round(mmlu_acc[m], 4) for m in models},
        "below_chance_floor": sub_floor,
        "at_chance_floor": at_floor,
        "sub_floor_oracle_contribution": per_model_unique,
        "mmlu_queries_oracle_only_via_sub_floor": oracle_only_via_sub_floor,
        "pool_macro_oracle_all_models": round(macro_oracle(rows, models), 2),
        "pool_macro_oracle_drop_sub_floor": round(macro_oracle(rows, rest), 2),
    }
    out["oracle_delta_pp"] = round(
        out["pool_macro_oracle_drop_sub_floor"]
        - out["pool_macro_oracle_all_models"], 2)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)

    print(f"MMLU: {len(mmlu)} queries, {len(subjects)} subjects, "
          f"floor {CHANCE:.0%}")
    for m in models:
        flag = "  <-- BELOW FLOOR" if m in sub_floor else (
            "  <-- at floor" if m in at_floor else "")
        print(f"  {m:<34s} {100 * mmlu_acc[m]:5.1f}%{flag}")
    for m, d in per_model_unique.items():
        print(f"{m}: correct {d['mmlu_correct']}, "
              f"uniquely correct {d['uniquely_correct']}")
    print(f"oracle correct ONLY via a sub-floor model: "
          f"{oracle_only_via_sub_floor} / {len(mmlu)}")
    print(f"pool macro oracle {out['pool_macro_oracle_all_models']} -> "
          f"{out['pool_macro_oracle_drop_sub_floor']} "
          f"({out['oracle_delta_pp']:+.2f}pp)")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
