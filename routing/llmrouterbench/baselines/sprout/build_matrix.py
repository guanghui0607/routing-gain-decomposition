#!/usr/bin/env python3
"""Flatten CARROT/SPROUT (huggingface.co/datasets/CARROT-LLM-Routing/SPROUT)
into score/cost matrices for the between/within-task decomposition.

Output: sprout_matrix.npz with
  models      : list[str] (13 model column names)
  {tr,va,te}_score : (N, 13) fractional LLM-judge scores in [0,1]
  {tr,va,te}_cost  : (N, 13) per-(query,model) $ cost =
                     in_tok*p_in/1e6 + out_tok*p_out/1e6
  {tr,va,te}_ds    : (N,) task labels (SPROUT `dataset` field;
                     lighteval/MATH/all/test merged into lighteval/MATH/all)
  {tr,va,te}_len   : (N,) prompt char lengths

Splits are SPROUT's OFFICIAL train/validation/test parquet splits.

PRICE SHEET: Table 2 of CARROT paper (arXiv 2502.03261v2, "Models in SPROUT
dataset and their API prices according to token counts", $/1M tokens),
fetched 2026-07-25. o3-mini responses are not present in the released
parquet (13 model columns), so its price row is unused.
"""
import numpy as np, pyarrow.parquet as pq
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ($ per 1M input tokens, $ per 1M output tokens) — CARROT paper Tab. 2
PRICES = {
    'aws-claude-3-5-sonnet-v1':                   (3.0, 15.0),
    'aws-titan-text-premier-v1':                  (0.5, 1.5),
    'openai-gpt-4o':                              (2.5, 10.0),
    'openai-gpt-4o-mini':                         (0.15, 0.6),
    'wxai-granite-3-2b-instruct-8k-max-tokens':   (0.1, 0.1),
    'wxai-granite-3-8b-instruct-8k-max-tokens':   (0.2, 0.2),
    'wxai-llama-3-1-70b-instruct':                (0.9, 0.9),
    'wxai-llama-3-1-8b-instruct':                 (0.2, 0.2),
    'wxai-llama-3-2-1b-instruct':                 (0.06, 0.06),
    'wxai-llama-3-2-3b-instruct':                 (0.06, 0.06),
    'wxai-llama-3-3-70b-instruct':                (0.9, 0.9),
    'wxai-llama-3-405b-instruct':                 (3.5, 3.5),
    'wxai-mixtral-8x7b-instruct-v01':             (0.6, 0.6),
}
MODELS = sorted(PRICES)

def load_split(files):
    import pandas as pd
    dfs = [pq.read_table(f).to_pandas() for f in files]
    df = pd.concat(dfs, ignore_index=True)
    N = len(df)
    S = np.full((N, len(MODELS)), np.nan)
    Q = np.full((N, len(MODELS)), np.nan)
    for j, m in enumerate(MODELS):
        p_in, p_out = PRICES[m]
        col = df[m]
        S[:, j] = col.apply(lambda r: r['score'] if r is not None else np.nan)
        Q[:, j] = col.apply(lambda r: (r['num_input_tokens'] * p_in +
                                       r['num_output_tokens'] * p_out) / 1e6
                            if r is not None else np.nan)
    ds = df['dataset'].replace({'lighteval/MATH/all/test': 'lighteval/MATH/all'}).to_numpy()
    ln = df['prompt'].str.len().to_numpy()
    key = df['key'].to_numpy()
    return S, Q, ds, ln, key

if __name__ == '__main__':
    out = {}
    for tag, files in [
        ('tr', sorted(HERE.glob('train-*.parquet'))),
        ('va', sorted(HERE.glob('validation-*.parquet'))),
        ('te', sorted(HERE.glob('test-*.parquet')))]:
        S, Q, ds, ln, key = load_split(files)
        out[f'{tag}_score'], out[f'{tag}_cost'] = S, Q
        out[f'{tag}_ds'], out[f'{tag}_len'], out[f'{tag}_key'] = ds, ln, key
        print(tag, S.shape, 'nan-scores:', np.isnan(S).mean().round(4),
              'tasks:', len(set(ds)))
    np.savez_compressed(HERE / 'sprout_matrix.npz', models=np.array(MODELS), **out)
    print('wrote', HERE / 'sprout_matrix.npz')
