#!/usr/bin/env python3
"""Convert the LLMRouterBench (LRB) frontier pool to our jsonl format.

Historical note: this directory is named ``AvengersPro`` because the pool was
first assembled to reproduce the Avengers-Pro baseline. The data are the
LLMRouterBench frontier release (arXiv:2601.07206), *not* the Avengers paper's
own cache. The paper calls this pool **LRB**.

Pool: the 13 frontier models below on 10 subsets where all 13 ran, complete
table only (a query is kept only if every model has both score and cost).
Costs are the real USD figures in the release, not synthesised.

Source: HuggingFace ``NPULH/LLMRouterBench`` (identical tarball is mirrored at
``NPULH/OpenRouterBench``), file ``bench-release.tar.gz``, revision
0e5af1b84bf7, sha256
b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1 (1.28 GB).

    python3 -c "from huggingface_hub import hf_hub_download as d; \
print(d('NPULH/LLMRouterBench','bench-release.tar.gz',repo_type='dataset'))"
    tar xzf bench-release.tar.gz -C /tmp/lrb_src   # -> /tmp/lrb_src/bench-release

Set LRB_SRC to point at the extracted ``bench-release`` directory.

KNOWN SNAPSHOT DRIFT (read before comparing to the shipped jsonl). The public
Dec-2025 tarball is one model-run short on two subsets relative to the snapshot
the paper's committed tables were built from:

  * ``swe-bench/verified`` has ``qwen3-235b-a22b-thinking`` (no ``-2507``
    suffix); we map it to ``qwen3-235b-a22b-thinking-2507``.
  * ``tau2/test`` has no ``gpt-5-chat`` directory at all. This script therefore
    reconstructs 12 of 13 models on tau2 (278 queries, 2.2% of the pool) and
    writes them with ``gpt-5-chat`` absent; downstream code that requires a
    complete table should either drop tau2 or use the shipped jsonl.

Everything else reproduces: see ``verify`` mode below, which reports per-dataset
score/cost agreement against the shipped split.

Usage:
    LRB_SRC=... python3 convert.py verify           # compare to shipped split
    LRB_SRC=... LRB_OUT=/tmp/lrb_rebuild python3 convert.py   # write elsewhere
    LRB_SRC=... python3 convert.py --force          # overwrite shipped split

Verified 2026-07-29 against the shipped split: 12446/12448 queries recovered,
161520 compared (query, model) cells with 6 score and 12 cost mismatches
(0.004%/0.007%). Effect on headline quantities: per-model macro accuracy moves
<=0.013pp, best-single +0.007pp, oracle +0.013pp. The one large-looking
difference (gpt-5-chat 47.06 -> 52.30) is entirely the missing tau2 subset
leaving the macro average -- gpt-5-chat scores 0.00 on tau2 in the shipped
table, and 47.06 is the 10-dataset macro versus 52.29 over the other nine.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("LRB_SRC", "/tmp/lrb_src/bench-release"))
SHIPPED = HERE / "data" / "seed42_split0.7"
OUT_DIR = Path(os.environ.get("LRB_OUT", str(SHIPPED)))
OUT_TRAIN = OUT_DIR / "train.jsonl"
OUT_TEST = OUT_DIR / "test.jsonl"
VERIFY_TRAIN = SHIPPED / "train.jsonl"
VERIFY_TEST = SHIPPED / "test.jsonl"

MODELS = [
    "claude-sonnet-4",
    "deepseek-r1-0528",
    "deepseek-v3-0324",
    "deepseek-v3.1-terminus",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "glm-4.6",
    "gpt-5",
    "gpt-5-chat",
    "intern-s1",
    "kimi-k2-0905",
    "qwen3-235b-a22b-2507",
    "qwen3-235b-a22b-thinking-2507",
]

# (our dataset label, subdirectory under SRC). The label is what appears in the
# jsonl "dataset" field and is the unit of macro-averaging in the paper.
SUBSETS = [
    ("aime", "aime/hybrid"),
    ("arenahard", "arenahard"),
    ("gpqa", "gpqa/test"),
    ("hle", "hle/test"),
    ("livecodebench", "livecodebench/test"),
    ("livemathbench", "livemathbench/test"),
    ("mmlupro", "mmlupro/test_3000"),
    ("simpleqa", "simpleqa/test"),
    ("swe-bench", "swe-bench/verified"),
    ("tau2", "tau2/test"),
]

# Model directories that differ in name between subsets of the public release.
DIR_ALIASES = {"qwen3-235b-a22b-thinking-2507": ["qwen3-235b-a22b-thinking"]}

SEED = 42
SPLIT = 0.7


def model_dir(sub_dir, model):
    for name in [model] + DIR_ALIASES.get(model, []):
        p = sub_dir / name
        if p.is_dir():
            return p
    return None


def find_json(p):
    for f in sorted(p.iterdir()):
        if f.suffix == ".json":
            return f
    return None


def load_records():
    """-> list of {query, dataset, index, records, usages}, source order."""
    all_records = []
    for label, rel in SUBSETS:
        sub_dir = SRC / rel
        if not sub_dir.is_dir():
            raise SystemExit(f"missing source subset {sub_dir}")
        by_index, present = {}, []
        for m in MODELS:
            p = model_dir(sub_dir, m)
            if p is None:
                print(f"  ! {label}: no directory for {m} in this snapshot")
                continue
            present.append(m)
            jf = find_json(p)
            if jf is None:
                raise SystemExit(f"no json under {p}")
            with jf.open() as fh:
                d = json.load(fh)
            for r in d["records"]:
                by_index.setdefault(r["index"], {})[m] = (
                    r.get("score"),
                    r.get("cost"),
                    # the LRB pool stores the *templated* prompt as the query
                    # (unlike the OpenRouterBench slice, which stores
                    # origin_query); dataset instruction templates are part of
                    # the routed input -- see the paper's prompt-normalisation
                    # ablation
                    r.get("prompt") or r.get("origin_query", ""),
                )
        kept = 0
        for idx in sorted(by_index.keys()):
            row = by_index[idx]
            records, usages = {}, {}
            for m in present:
                if m not in row:
                    continue
                sc, co, _ = row[m]
                if sc is None or co is None:
                    continue
                records[m] = float(sc)
                usages[m] = {"cost": float(co)}
            # complete table over the models this snapshot has for the subset
            if len(records) < len(present):
                continue
            query = ""
            for m in present:
                if m in row and row[m][2]:
                    query = row[m][2]
                    break
            all_records.append({
                "query": query,
                "dataset": label,
                "index": int(idx),
                "records": records,
                "usages": usages,
            })
            kept += 1
        print(f"  {label:15s} {kept:5d} queries x {len(present)} models")
    return all_records


def split(all_records):
    """70/30 within each dataset, numpy default_rng(42) -- same recipe as the
    other converters in this tree."""
    rng = np.random.default_rng(SEED)
    by_ds = {}
    for i, r in enumerate(all_records):
        by_ds.setdefault(r["dataset"], []).append(i)
    train_idx, test_idx = [], []
    for ds, idxs in by_ds.items():
        rng.shuffle(idxs)
        cut = int(len(idxs) * SPLIT)
        train_idx.extend(idxs[:cut])
        test_idx.extend(idxs[cut:])
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def write(all_records, train_idx, test_idx):
    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    for out, idxs in [(OUT_TRAIN, train_idx), (OUT_TEST, test_idx)]:
        with out.open("w") as f:
            for i in idxs:
                f.write(json.dumps(all_records[i]) + "\n")
        print(f"[+] wrote {out} ({len(idxs)} rows)")


def verify(all_records):
    """Compare rebuilt (dataset, query) -> scores/costs against the shipped
    split, per dataset. Reports coverage and cell agreement."""
    shipped = {}
    for f in (VERIFY_TRAIN, VERIFY_TEST):
        if not f.exists():
            raise SystemExit(f"nothing to verify against: {f} missing")
        for l in f.open():
            r = json.loads(l)
            shipped[(r["dataset"], r["query"])] = r
    rebuilt = {(r["dataset"], r["query"]): r for r in all_records}

    datasets = sorted({k[0] for k in shipped} | {k[0] for k in rebuilt})
    print(f"\n{'dataset':15s} {'shipped':>8s} {'rebuilt':>8s} {'matched':>8s} "
          f"{'score!=':>8s} {'cost!=':>8s}")
    tot = dict(sh=0, rb=0, mt=0, sd=0, cd=0)
    for ds in datasets:
        sh = [k for k in shipped if k[0] == ds]
        rb = [k for k in rebuilt if k[0] == ds]
        both = set(sh) & set(rb)
        sd = cd = 0
        for k in both:
            a, b = shipped[k], rebuilt[k]
            for m in set(a["records"]) & set(b["records"]):
                if abs(a["records"][m] - b["records"][m]) > 1e-9:
                    sd += 1
                if abs(a["usages"][m]["cost"] - b["usages"][m]["cost"]) > 1e-9:
                    cd += 1
        print(f"{ds:15s} {len(sh):8d} {len(rb):8d} {len(both):8d} {sd:8d} {cd:8d}")
        tot["sh"] += len(sh); tot["rb"] += len(rb); tot["mt"] += len(both)
        tot["sd"] += sd; tot["cd"] += cd
    print(f"{'TOTAL':15s} {tot['sh']:8d} {tot['rb']:8d} {tot['mt']:8d} "
          f"{tot['sd']:8d} {tot['cd']:8d}")


def main():
    print(f"Loading from {SRC}...")
    all_records = load_records()
    print(f"\nTotal queries: {len(all_records)}")
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        verify(all_records)
        return
    train_idx, test_idx = split(all_records)
    write(all_records, train_idx, test_idx)


if __name__ == "__main__":
    main()
