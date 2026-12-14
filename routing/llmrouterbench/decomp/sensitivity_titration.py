#!/usr/bin/env python3
"""SENSITIVITY TITRATION: calibrate the MI/probe instrument by planting
synthetic WITHIN-task signals of known, varied strength into the real LRB
data and measuring the recovery curve.

Reviewer ask (R3 rounds 4-6, sharpest form): the merged-pseudo-task positive
control recovers only ~20% of a maximally visible planted signal (+4.8pp of
23.3pp room), so "~0% recovered" cannot by itself exclude a several-pp latent
signal -- the instrument is uncalibrated.  R1 (round 4, W1) adds: all positive
controls are population-level plants; none is a per-query signal planted as a
function of EMBEDDING DIRECTIONS at realistic base rates.

This script answers both with a titration curve:

  PLANT (per seed): within each task draw a random direction w in the MiniLM
  embedding space, split the task's queries at the train-median projection
  into two sides (a per-query, embedding-visible, ~50/50 rule -- exactly the
  kind of signal the paper claims is absent).  Let m_top / m_alt be the
  task's train-best and second-best models.  For a nested random fraction
  p of the task's queries (u_i < p, so smaller plants are subsets), override
  correctness so the winning model FOLLOWS the rule:
      side 0: score(m_top)=1, score(m_alt)=0
      side 1: score(m_top)=0, score(m_alt)=1
  All other models and all non-planted queries keep their real labels.

  TRUE PLANTED GAIN g(p): macro gain of the per-(task,side) train-argmax
  policy over the per-task train-argmax policy, evaluated on the planted
  test split -- the oracle-visible pp above the task policy if the plant
  were perfectly recovered (i.e. what a decoder that knows the side gets).

  MEASURED RECOVERY d(p): the paper's two instruments, unchanged --
    (a) within-task kNN k=50 routing gain over the task policy
        (recipe of knn_within_task_audit.py / positive control), minus the
        same instrument's reading on the REAL data (p=0);
    (b) the Table-2 conditional-MI lower bound I(phi; M*|T)
        (recipe of mi_within_between.py: cheapest-correct M*, 5-fold
        cross-fit logistic CE, task-size-weighted), plus the exactly
        computable available information I(S; M*|T) that the plant injects
        into M* (plug-in, per task) as the denominator.

  DETECTION: paired dataset-clustered bootstrap (B=2000 over the 10 LRB
  datasets, the paper's headline clustering unit) of d(p); a plant is
  DETECTED when the 95% CI of d(p) excludes 0.  The detection threshold is
  the smallest true gain g(p) detected in all 3 seeds; efficiency is
  d(p)/g(p); the exclusion bound is Z = (upper 95% of the real-data
  reading) / (conservative small-signal efficiency).

p grid: {1.0,...,0.05} per the design, plus 0.02 and 0.01 to bracket the
minimum detectable effect from below.  3 plant seeds.  LRB seed-42 split,
MiniLM-384 -- the paper's canonical ruler.  Pure replay, zero API cost.
"""
import sys, json, time, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import Normalizer
from sklearn.neighbors import NearestNeighbors
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

OUT = H.parents[1] / "paper/aaai/pending_experiments/titration"
OUT.mkdir(parents=True, exist_ok=True)
P_GRID = [1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05, 0.02, 0.01]
SEEDS = [0, 1, 2]
K_NN = 50
B = 2000
LOG2 = np.log(2)

# ---------------- data (canonical LRB ruler) ----------------
tr = _load_jsonl(H / "baselines/AvengersPro/data/seed42_split0.7/train.jsonl")
te = _load_jsonl(H / "baselines/AvengersPro/data/seed42_split0.7/test.jsonl")
z = np.load(H / "router_data/supervised_pca96_seed42.p_te.npz", allow_pickle=True)
models = [str(m) for m in z['models']]; M = len(models)
rows = tr + te; ntr = len(tr); N = len(rows)
S, C, ds = _score_tables(rows, models); ds = np.array(ds)
S = np.nan_to_num(S, nan=0.0)                      # fractional scores (paper metric)
cost = np.where(np.isnan(C), 1e9, C)
emb = np.load(H / "../../routing_artifacts/ec2_minilm_384d.npy").astype(np.float32)
X = Normalizer('l2').fit_transform(emb[:N])
is_tr = np.zeros(N, bool); is_tr[:ntr] = True
tasks = sorted(set(ds))
tidx = {t: np.where(ds == t)[0] for t in tasks}

# per-task train-best pair (m_top, m_alt) on REAL train labels (fixed across p)
pair = {}
for t in tasks:
    m = tidx[t][is_tr[tidx[t]]]
    mu = S[m].mean(0)
    order = np.argsort(-mu)
    pair[t] = (int(order[0]), int(order[1]))

# per-task kNN neighbour lists (embedding-only -> p-independent, computed once)
nbrs = {}
for t in tasks:
    trr = tidx[t][is_tr[tidx[t]]]; tee = tidx[t][~is_tr[tidx[t]]]
    nn = NearestNeighbors(n_neighbors=min(K_NN, len(trr))).fit(X[trr])
    _, nb = nn.kneighbors(X[tee])
    nbrs[t] = (trr, tee, trr[nb])                  # (train rows, test rows, nbr row ids)

# ---------------- plant machinery ----------------
def make_plant(seed):
    """Per seed: side S_i (embedding-direction rule) and nested plant order u_i."""
    rng = np.random.RandomState(seed)
    side = np.zeros(N, int); u = rng.random_sample(N)
    for t in tasks:
        idx = tidx[t]
        w = rng.randn(X.shape[1])
        proj = X[idx] @ w
        thr = np.median(proj[is_tr[idx]])
        side[idx] = (proj > thr).astype(int)
    return side, u

def planted_scores(side, u, p):
    Sp = S.copy()
    if p <= 0:
        return Sp
    pl = u < p
    for t in tasks:
        top, alt = pair[t]
        for s, wtop in ((0, 1.0), (1, 0.0)):
            m = pl & (side == s) & (ds == t)
            Sp[m, top] = wtop; Sp[m, alt] = 1.0 - wtop
    return Sp

# ---------------- instruments (paper recipes, unchanged) ----------------
def policies(Sp, side):
    """Per-test-row picked scores for task policy / side-oracle / within-task kNN."""
    tsk = np.full(N, np.nan); sid = np.full(N, np.nan); knn = np.full(N, np.nan)
    for t in tasks:
        trr, tee, nb = nbrs[t]
        j_t = int(np.argmax(Sp[trr].mean(0)))
        tsk[tee] = Sp[tee, j_t]
        for s in (0, 1):
            mtr = trr[side[trr] == s]
            j_s = int(np.argmax(Sp[mtr].mean(0))) if len(mtr) else j_t
            m = tee[side[tee] == s]
            sid[m] = Sp[m, j_s]
        pick = Sp[nb].mean(1).argmax(1)            # kNN k=50 group-mean argmax
        knn[tee] = Sp[tee, pick]
    return tsk, sid, knn

def dsmeans(v):
    return np.array([np.nanmean(v[tidx[t]]) for t in tasks])

def macro(v):
    return 100 * dsmeans(v).mean()

def Hd(l, K):
    c = np.bincount(l, minlength=K).astype(float); pr = c / c.sum(); pr = pr[pr > 0]
    return -(pr * np.log(pr)).sum() / LOG2

def cross_fit_ce(Xa, y, K, nf=5, seed=0):
    if len(np.unique(y)) < 2 or len(y) < 2 * nf:
        return None
    mn = np.bincount(y).min(); ns = min(nf, mn if mn >= 2 else 2)
    if ns < 2:
        return None
    sk = StratifiedKFold(ns, shuffle=True, random_state=seed); out = []
    for a, b in sk.split(Xa, y):
        if len(np.unique(y[a])) < 2:
            continue
        cl = LogisticRegression(max_iter=2000, C=1.0).fit(Xa[a], y[a])
        P = cl.predict_proba(Xa[b])
        f = np.full((len(b), K), 1e-9)
        for j, cls in enumerate(cl.classes_):
            f[:, cls] = P[:, j]
        f /= f.sum(1, keepdims=True)
        out += (-np.log(f[np.arange(len(b)), y[b]] + 1e-12) / LOG2).tolist()
    return np.mean(out) if out else None

def mi_within(Sp, side):
    """Table-2 recipe: I(phi; M*|T) cross-fit lower bound + exact I(S; M*|T)."""
    corr = Sp >= 0.999
    has = corr.any(1)
    Mstar = np.where(corr, cost, 1e18).argmin(1)
    WI = []; HW = []; AV = []; WW = []
    for t in tasks:
        idx = np.where((ds == t) & has)[0]
        if len(idx) < 50:
            continue
        y = Mstar[idx]; uy = np.unique(y)
        if len(uy) < 2:
            WI.append(0.0); HW.append(0.0); AV.append(0.0); WW.append(len(idx)); continue
        rm = {v: i for i, v in enumerate(uy)}
        yr = np.array([rm[v] for v in y]); K = len(uy)
        Hh = Hd(yr, K)
        e = cross_fit_ce(X[idx], yr, K)
        if e is None:
            continue
        s = side[idx]                              # exact available info of the plant side
        Hc = sum((s == v).mean() * Hd(yr[s == v], K) for v in (0, 1) if (s == v).any())
        WI.append(max(0.0, Hh - e)); HW.append(Hh); AV.append(max(0.0, Hh - Hc)); WW.append(len(idx))
    W = np.array(WW, float)
    return (np.average(WI, weights=W), np.average(HW, weights=W), np.average(AV, weights=W))

# ---------------- baseline (real data, p=0) ----------------
t0 = time.time()
side0, _ = make_plant(0)                           # side var needed only for I_avail floor
tsk0, _, knn0 = policies(S, side0)
gain0 = macro(knn0) - macro(tsk0)
d_knn0 = dsmeans(knn0) - dsmeans(tsk0)             # per-dataset real gain (bootstrap unit)
rng_b = np.random.RandomState(42); D = len(tasks)
boot_idx = rng_b.randint(0, D, (B, D))
b0 = 100 * d_knn0[boot_idx].mean(1)
r_lo, r_hi = np.percentile(b0, [2.5, 97.5])
I0, H0, Iav0 = mi_within(S, side0)
print(f"REAL data: kNN within-task gain {gain0:+.2f}pp  95% CI [{r_lo:+.2f},{r_hi:+.2f}] "
      f"(dataset-clustered, B={B})")
print(f"REAL data: MI within {I0:.3f} bits of H={H0:.3f} -> {100*I0/H0:.1f}%   "
      f"(random-side I_avail floor {Iav0:.4f} bits)   [{time.time()-t0:.0f}s]\n")

# ---------------- titration ----------------
res = {"real": {"knn_gain_pp": gain0, "knn_gain_ci": [r_lo, r_hi],
                "mi_bits": I0, "H_bits": H0, "mi_pct": 100 * I0 / H0,
                "mi_avail_floor_bits": Iav0},
       "pairs": {t: (models[pair[t][0]], models[pair[t][1]]) for t in tasks},
       "grid": []}
hdr = (f"{'seed':>4}{'p':>6}{'true gain':>10}{'kNN delta':>10}{'95% CI':>17}"
       f"{'det':>4}{'eff':>7}{'MI bits':>9}{'MI avail':>9}{'MI eff':>7}")
print(hdr); print("-" * len(hdr))
for seed in SEEDS:
    side, u = make_plant(seed)
    for p in P_GRID:
        Sp = planted_scores(side, u, p)
        tskp, sidp, knnp = policies(Sp, side)
        g_true = macro(sidp) - macro(tskp)
        g_meas = macro(knnp) - macro(tskp)
        d = g_meas - gain0
        dp = dsmeans(knnp) - dsmeans(tskp)
        bd = 100 * (dp[boot_idx].mean(1) - d_knn0[boot_idx].mean(1))
        lo, hi = np.percentile(bd, [2.5, 97.5])
        det = bool(lo > 0)
        Ip, Hp, Iav = mi_within(Sp, side)
        eff = d / g_true if g_true > 1e-9 else np.nan
        mi_eff = (Ip - I0) / (Iav - Iav0) if Iav - Iav0 > 1e-6 else np.nan
        res["grid"].append(dict(seed=seed, p=p, true_gain_pp=g_true,
                                knn_gain_pp=g_meas, delta_pp=d, ci=[lo, hi],
                                detected=det, efficiency=eff,
                                mi_bits=Ip, mi_avail_bits=Iav, mi_eff=mi_eff))
        print(f"{seed:>4}{p:>6.2f}{g_true:>+10.2f}{d:>+10.2f}"
              f"  [{lo:>+6.2f},{hi:>+6.2f}]{'  *' if det else '   '}"
              f"{eff:>7.2f}{Ip:>9.3f}{Iav:>9.3f}{mi_eff:>7.2f}", flush=True)

# ---------------- threshold / efficiency / exclusion bound ----------------
G = res["grid"]
byp = {p: [g for g in G if g["p"] == p] for p in P_GRID}
det_all = {p: all(g["detected"] for g in byp[p]) for p in P_GRID}
tg = {p: np.mean([g["true_gain_pp"] for g in byp[p]]) for p in P_GRID}
mde = min((tg[p] for p in P_GRID if det_all[p]), default=None)
# smallest plant NOT detected in all seeds that lies below the MDE (bracketing)
below = max((tg[p] for p in P_GRID if not det_all[p] and tg[p] < (mde or 1e9)), default=None)
# small-signal efficiency: plants in the "several-pp latent signal" range the
# reviewer posits (2-8pp true gain; below ~2pp the plant itself is noise-level
# and the efficiency ratio is undefined-in-practice)
small = [g for g in G if 2.0 <= g["true_gain_pp"] <= 8.0]
eff_med = float(np.median([g["efficiency"] for g in small]))
eff_lo = float(np.min([g["efficiency"] for g in small]))
Z_med = r_hi / eff_med if eff_med > 0 else np.inf
Z_cons = r_hi / eff_lo if eff_lo > 0 else np.inf
res["summary"] = dict(mde_pp=mde, largest_undetected_pp=below,
                      eff_small_median=eff_med, eff_small_min=eff_lo,
                      real_upper95_pp=r_hi, Z_median_eff_pp=Z_med, Z_conservative_pp=Z_cons)
print(f"\nDetection threshold (all {len(SEEDS)} seeds): true gain <= {mde:.2f}pp"
      + (f"  (largest undetected below it: {below:.2f}pp)" if below else ""))
print(f"Small-signal efficiency (true gain <= 8pp): median {eff_med:.2f}, min {eff_lo:.2f}")
print(f"Real-data reading upper 95%: {r_hi:+.2f}pp")
print(f"EXCLUSION BOUND Z: latent embedding-visible within-task signal <= "
      f"{Z_med:.1f}pp (median eff) / <= {Z_cons:.1f}pp (conservative min eff)")
with open(OUT / "titration_results.json", "w") as f:
    json.dump(res, f, indent=1, default=float)
print(f"\nwrote {OUT/'titration_results.json'}   [{time.time()-t0:.0f}s total]")
