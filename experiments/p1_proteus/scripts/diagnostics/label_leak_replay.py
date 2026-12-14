"""Test: does Eq. 2 scored with TRUE outcomes (P := Y) reproduce PROTEUS Table 2 on RouterBench 0-shot?
s_i = p_i + mu*b_i - (1-mu)^gamma * c_i ; b_i = per-model TRAIN accuracy; c_i normalized model cost.
Split = our query_split(n, seed): 70/15/15 random rows (paper states 70/15/15, no seed)."""
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download
df = pd.read_pickle(hf_hub_download("withmartian/routerbench", "routerbench_0shot.pkl", repo_type="dataset"))
models = [c for c in df.columns if c + "|total_cost" in df.columns]
Y = df[models].astype(float).values
Cq = df[[m + "|total_cost" for m in models]].astype(float).values
n = len(Y)
def split(seed):
    p = np.random.RandomState(seed).permutation(n); a, b = int(round(.7 * n)), int(round(.85 * n))
    return np.sort(p[:a]), np.sort(p[b:])
paper = {"Economy": (88.8, 0.20), "Balanced": (90.4, 0.29), "Premium": (91.3, 0.50), "Table2 mean": (90.1, 0.33), "Oracle": (91.4, 0.39)}
print("paper:", paper)
for seed in (1001, 1002, 1003):
    tr, te = split(seed)
    Yt = np.nan_to_num(Y[te]); C = np.nanmean(Cq[tr], 0)            # model-level train-mean $ per query
    b = np.nanmean(Y[tr], 0)
    # oracle: per query, best score; tie -> cheapest (model-level cost) and per-query actual cost
    best = Yt.max(1, keepdims=True); cand = Yt >= best - 1e-12
    pick = np.where(cand, C[None, :], np.inf).argmin(1)
    print(f"seed {seed}: oracle {100*Yt.max(1).mean():.1f}% cost(model-mean) ${1000*C[pick].mean():.2f}/1K "
          f"cost(per-query) ${1000*np.nanmean(Cq[te][np.arange(len(te)), pick]):.2f}/1K | GPT-4 {100*Yt[:, models.index('gpt-4-1106-preview')].mean():.1f}%")
    for norm in ("minmax", "raw$"):
        c = (C - C.min()) / (C.max() - C.min()) if norm == "minmax" else C
        for gamma in (2, 3, 8):
            rows = []
            for mu in np.linspace(0, 1, 21):
                s = Yt + mu * b[None, :] - (1 - mu) ** gamma * c[None, :]
                k = s.argmax(1)
                rows.append((mu, 100 * Yt[np.arange(len(te)), k].mean(), 1000 * C[k].mean()))
            sel = [r for r in rows if 0.15 <= r[2] <= 0.6]
            print(f"  P:=Y {norm:6s} g={gamma}: " + "; ".join(f"mu {m:.2f}->{a:.1f}%/${c:.2f}" for m, a, c in (sel or rows)[:6]))
