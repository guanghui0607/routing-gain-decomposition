#!/usr/bin/env python3
"""Flatten R2-Bench (huggingface.co/datasets/JiaqiXue/R2-Bench) into a score
matrix for the between/within-task decomposition.

- 10 models x 30,968 queries, LLM-judge correctness_score in [0,1].
- BUDGET CHOICE: the 4000-token-budget files (largest budget available for
  ALL 10 models; GLM-4.5-Air/GLM-4.6/Qwen2.5-Math-1.5B have no 8000 file),
  i.e. the near-unconstrained regime closest to standard routing.
- TASK LABELS: the judge CSVs carry no dataset column, but the R2-Bench `key`
  field joins 1:1 onto the CARROT/SPROUT train split (verified 30,968/30,968
  overlap) — R2-Bench reuses the SPROUT query pool. Task label = SPROUT
  `dataset` field via key join (MATH/all/test merged into MATH/all).
- COST: no per-model price sheet is recoverable for the full pool
  (Qwen3-0.6B and the Qwen2.5-Math models have no OpenRouter listing;
  the R2-Router release's model_cost.json covers a different pool) ->
  lambda=0 accuracy-only decomposition.
- SPLIT: our seed42 70/30 query-level split (their 18,580/3,097/9,291 split
  file is not released; the decomposition uses train only for no-peek
  model selection, so the exact split is not load-bearing).
"""
import numpy as np, pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPROUT = HERE.parent / 'sprout'

MODELS = [
    'Qwen_Qwen2.5-Math-1.5B-Instruct', 'Qwen_Qwen2.5-Math-7B-Instruct',
    'Qwen_Qwen3-0.6B', 'Qwen_Qwen3-235B-A22B-Instruct-2507',
    'Qwen_Qwen3-30B-A3B-Instruct-2507', 'Qwen_Qwen3-Next-80B-A3B-Instruct',
    'meta-llama_Llama-3.1-70B-Instruct', 'meta-llama_Llama-3.2-3B-Instruct',
    'zai-org_GLM-4.5-Air', 'zai-org_GLM-4.6',
]

if __name__ == '__main__':
    # key -> task from SPROUT train parquet
    import pyarrow.parquet as pq
    k2d = {}
    for f in sorted(SPROUT.glob('train-*.parquet')):
        df = pq.read_table(f, columns=['key', 'dataset']).to_pandas()
        for k, d in zip(df['key'], df['dataset']):
            k2d[k] = 'lighteval/MATH/all' if d == 'lighteval/MATH/all/test' else d

    import json as _json, re as _re

    def _score_from_raw(raw):
        # GLM 4000-budget files carry no correctness_score column; the score
        # lives inside the judge_raw JSON. NO silent fallback: unparsable rows
        # become NaN and are counted/reported, never zero-filled here.
        if not isinstance(raw, str):
            return np.nan
        try:
            return float(_json.loads(raw)['correctness_score'])
        except Exception:
            m = _re.search(r'"correctness_score"\s*:\s*([0-9.]+)', raw)
            return float(m.group(1)) if m else np.nan

    base = None
    S = {}
    for m in MODELS:
        f = HERE / 'raw' / f'{m}__4000_judge.csv'
        head = pd.read_csv(f, nrows=0).columns
        if 'correctness_score' in head:
            df = pd.read_csv(f, usecols=['key', 'correctness_score'])
        else:
            df = pd.read_csv(f, usecols=['key', 'judge_raw'])
            df['correctness_score'] = df['judge_raw'].map(_score_from_raw)
            nbad = df['correctness_score'].isna().sum()
            print(f'  {m}: parsed score from judge_raw, {nbad} unparsable rows')
            df = df[['key', 'correctness_score']]
        df = df.drop_duplicates('key').set_index('key')['correctness_score']
        S[m] = df
        base = df.index if base is None else base.intersection(df.index)
    keys = sorted(base)
    N = len(keys)
    C = np.full((N, len(MODELS)), np.nan)
    for j, m in enumerate(MODELS):
        C[:, j] = S[m].reindex(keys).to_numpy()
    ds = np.array([k2d.get(k, 'UNKNOWN') for k in keys])
    assert (ds != 'UNKNOWN').all(), 'key join to SPROUT failed'
    print('N =', N, 'M =', len(MODELS), 'nan frac:', np.isnan(C).mean().round(4),
          'tasks:', len(set(ds)))

    rng = np.random.RandomState(42)
    idx = rng.permutation(N)
    ntr = int(0.7 * N)
    tr, te = idx[:ntr], idx[ntr:]
    np.savez_compressed(HERE / 'r2bench_matrix.npz',
                        models=np.array(MODELS),
                        tr_score=C[tr], tr_ds=ds[tr],
                        te_score=C[te], te_ds=ds[te])
    print('wrote', HERE / 'r2bench_matrix.npz',
          f'(train {len(tr)}, test {len(te)})')
