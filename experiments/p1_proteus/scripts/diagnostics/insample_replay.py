import sys, numpy as np, torch, pandas as pd, importlib.util
sys.path.insert(0, "experiments/p1_proteus/scripts")
from huggingface_hub import hf_hub_download
spec = importlib.util.spec_from_file_location("pa", "experiments/p1_proteus/scripts/proteus_aligned.py"); PA = importlib.util.module_from_spec(spec); spec.loader.exec_module(PA)
c = torch.load(sys.argv[1], weights_only=False); P = torch.sigmoid(c["logits"]).numpy() if c["logits"].ndim == 2 else c["logits"].numpy()
df = pd.read_pickle(hf_hub_download("withmartian/routerbench", "routerbench_0shot.pkl", repo_type="dataset"))
models = [m for m in df.columns if m + "|total_cost" in df.columns]
Y = np.nan_to_num(df[models].astype(float).values); Cq = df[[m + "|total_cost" for m in models]].astype(float).values
ti, vi, te = PA.query_split(len(Y), 1001); assert np.array_equal(np.sort(c["train"]), np.sort(ti))
C = np.nanmean(Cq[ti], 0); b = Y[ti].mean(0); cn = (C - C.min()) / (C.max() - C.min())
for name, R in (("TRAIN rows (in-sample)", ti), ("TEST rows", te)):
    p = P[R]; y = Y[R]
    print(f"== {name}: n={len(R)} argmax-p acc {100*y[np.arange(len(R)), p.argmax(1)].mean():.1f}% | oracle {100*y.max(1).mean():.1f}% | GPT-4 {100*y[:, models.index('gpt-4-1106-preview')].mean():.1f}%")
    rows = []
    for mu in np.linspace(0, 1, 11):
        k = (p + mu * b[None] - (1 - mu) ** 3 * cn[None]).argmax(1)
        rows.append((mu, 100 * y[np.arange(len(R)), k].mean(), 1000 * C[k].mean()))
    print("   " + "; ".join(f"mu {m:.1f}: {a:.1f}% ${cc:.2f}" for m, a, cc in rows))
    print(f"   corr(mu, acc) {np.corrcoef([r[0] for r in rows], [r[1] for r in rows])[0,1]:+.3f}")
