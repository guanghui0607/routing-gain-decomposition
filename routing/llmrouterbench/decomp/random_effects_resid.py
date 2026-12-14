#!/usr/bin/env python3
"""Crossed random-effects uncertainty on the within-task residual (reviewer
consensus item 7: "the uncertainty model ignores that the same datasets recur
across budgets").

The paper's decomposition CIs are a dataset-clustered bootstrap: they treat the
D datasets as the resampling unit and the B budgets as fixed. But the residual
is reported as a median over budgets, and the SAME datasets appear at every
budget, so budget-to-budget variation is not independent of dataset-to-dataset
variation. A one-axis bootstrap can therefore understate (or overstate) the
uncertainty on the grand mean residual.

This script fits the crossed two-way random-effects model on the per-(budget,
dataset) residual contribution

    y_{bd} = mu + a_b + c_d + e_{bd},   a_b ~ N(0, s2_a), c_d ~ N(0, s2_c)

where y_{bd} = acc_router(b,d) - acc_taskpol(b,d) in accuracy points, i.e. the
per-dataset term whose macro mean is the reported residual. mu is the quantity
of interest. Variance components come from the balanced two-way ANOVA
(Henderson/expected-mean-squares, exact for a balanced B x D grid):

    Var(mu_hat) = s2_a/B + s2_c/D + s2_e/(B*D)
                = (MS_A + MS_C - MS_E) / (B*D)

with Satterthwaite degrees of freedom for that linear combination of mean
squares. Balance is preserved because the gain>1pp filter drops whole budgets,
never individual datasets.

Reported alongside, on the same y matrix, so the three intervals are directly
comparable:
  (1) dataset-clustered bootstrap  -- what the paper currently reports
  (2) two-way cluster bootstrap    -- resample datasets AND budgets
  (3) crossed random effects       -- the parametric model above

Realized-cost accounting, same objective as cost_aware_decomp.py: macro
accuracy vs query-weighted $/query, per-task cost priced at lambda*(D*n_d/N),
router priced at a uniform lambda (it cannot see n_d).

Run on EC2 (all experiments run on EC2 per project rule).
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl  # noqa: E402

POOLS = [
    ('LRB', "baselines/AvengersPro/data/seed42_split0.7",
     "router_data/supervised_pca96_seed42.p_te.npz"),
    ('RB', "baselines/RouterBench/data/seed42_split0.7",
     "router_data/routerbench/supervised_seed42.p_te.npz"),
]
LAMS = np.geomspace(1e-3, 50, 40)
BOOT = 2000


def t_quantile(df, p=0.975):
    """Two-sided t critical value without scipy: bisection on the CDF via the
    incomplete beta function, itself by continued fraction. Falls back to
    scipy if available."""
    try:
        from scipy.stats import t as _t
        return float(_t.ppf(p, df))
    except Exception:
        pass

    def betacf(a, b, x, itmax=300, eps=3e-16):
        qab, qap, qam = a + b, a + 1.0, a - 1.0
        c, d = 1.0, 1.0 - qab * x / qap
        if abs(d) < 1e-300:
            d = 1e-300
        d = 1.0 / d
        h = d
        for m in range(1, itmax + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < 1e-300:
                d = 1e-300
            c = 1.0 + aa / c
            if abs(c) < 1e-300:
                c = 1e-300
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < 1e-300:
                d = 1e-300
            c = 1.0 + aa / c
            if abs(c) < 1e-300:
                c = 1e-300
            d = 1.0 / d
            de = d * c
            h *= de
            if abs(de - 1.0) < eps:
                break
        return h

    from math import lgamma, exp, log

    def betainc(a, b, x):
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        lbeta = lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log(1 - x)
        if x < (a + 1.0) / (a + b + 2.0):
            return exp(lbeta) * betacf(a, b, x) / a
        return 1.0 - exp(lbeta) * betacf(b, a, 1.0 - x) / b

    def cdf(tv):
        # P(T <= tv) for Student t with df degrees of freedom
        xx = df / (df + tv * tv)
        ib = betainc(df / 2.0, 0.5, xx)
        return 1.0 - 0.5 * ib if tv > 0 else 0.5 * ib

    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def crossed_re(Y):
    """Balanced two-way crossed random-effects CI on the grand mean of Y (B x D)."""
    B, D = Y.shape
    if B < 2 or D < 2:
        return None
    gm = Y.mean()
    rb = Y.mean(1)            # budget means
    rd = Y.mean(0)            # dataset means
    MS_A = D * ((rb - gm) ** 2).sum() / (B - 1)
    MS_C = B * ((rd - gm) ** 2).sum() / (D - 1)
    E = Y - rb[:, None] - rd[None, :] + gm
    MS_E = (E ** 2).sum() / ((B - 1) * (D - 1))
    s2_e = MS_E
    s2_a = (MS_A - MS_E) / D
    s2_c = (MS_C - MS_E) / B
    var_mu = (MS_A + MS_C - MS_E) / (B * D)
    num = MS_A + MS_C - MS_E
    den = (MS_A ** 2 / (B - 1) + MS_C ** 2 / (D - 1)
           + MS_E ** 2 / ((B - 1) * (D - 1)))
    df = num ** 2 / den if den > 0 else np.nan
    if var_mu <= 0 or not np.isfinite(df) or df <= 0:
        # negative variance estimate: the components are indistinguishable from
        # zero; fall back to the dataset-only SE, which is the conservative
        # reading here (reported explicitly, never silently).
        se = float(np.std(rd, ddof=1) / np.sqrt(D))
        return dict(mean=float(gm), se=se, df=float(D - 1),
                    lo=float(gm - t_quantile(D - 1) * se),
                    hi=float(gm + t_quantile(D - 1) * se),
                    s2_budget=float(max(s2_a, 0.0)), s2_dataset=float(max(s2_c, 0.0)),
                    s2_resid=float(s2_e), degenerate=True)
    se = float(np.sqrt(var_mu))
    tc = t_quantile(df)
    return dict(mean=float(gm), se=se, df=float(df),
                lo=float(gm - tc * se), hi=float(gm + tc * se),
                s2_budget=float(max(s2_a, 0.0)), s2_dataset=float(max(s2_c, 0.0)),
                s2_resid=float(s2_e), degenerate=False)


def boot_ci(Y, axes, rng, n=BOOT):
    """Nonparametric cluster bootstrap on the grand mean.
    axes='d' resamples datasets only; axes='bd' resamples both."""
    B, D = Y.shape
    out = []
    for _ in range(n):
        di = rng.randint(0, D, D)
        bi = rng.randint(0, B, B) if 'b' in axes else np.arange(B)
        out.append(Y[np.ix_(bi, di)].mean())
    a = np.array(out)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def run(name, base, bcef):
    tr = _load_jsonl(H / base / "train.jsonl")
    te = _load_jsonl(H / base / "test.jsonl")
    z = np.load(H / bcef, allow_pickle=True)
    models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0)
    P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models)
    ds = np.array(ds)
    str_, _, dtr = _score_tables(tr, models)
    Ctr = np.nan_to_num(str_, nan=0.0)
    dtr = np.array(dtr)
    N, M = C.shape
    uds = sorted(set(ds))
    D = len(uds)
    Cq = np.tile(cost, (N, 1))
    masks = {d: (ds == d) for d in uds}

    rows_r, rows_t, kept = [], [], []
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        rc = Cq[np.arange(N), rp].mean()
        ra = float(np.mean([C[masks[d], :][
            np.arange(masks[d].sum()), rp[masks[d]]].mean() for d in uds]) * 100)
        cand = [float(np.mean([C[masks[d], j].mean() for d in uds]) * 100)
                for j in range(M) if Cq[:, j].mean() <= rc + 1e-12]
        if not cand:
            continue
        if ra - max(cand) < 1.0:
            continue
        tk = np.zeros(N, dtype=int)
        for d in uds:
            mtr = dtr == d
            if not mtr.sum():
                continue
            w = D * masks[d].sum() / N
            tk[masks[d]] = int(np.argmax(
                [Ctr[mtr, j].mean() - lam * w * cost[j] for j in range(M)]))
        rows_r.append([C[masks[d], :][np.arange(masks[d].sum()),
                                      rp[masks[d]]].mean() * 100 for d in uds])
        rows_t.append([C[masks[d], :][np.arange(masks[d].sum()),
                                      tk[masks[d]]].mean() * 100 for d in uds])
        kept.append(float(lam))

    R, T = np.array(rows_r), np.array(rows_t)
    if len(R) < 2:
        print(f"\n===== {name}: too few qualifying budgets ({len(R)}) =====")
        return dict(pool=name, n_budgets=len(R))
    Y = R - T                                   # (B x D) per-cell residual
    B = Y.shape[0]
    assert Y.shape == (B, D), "grid is not balanced"

    rng = np.random.RandomState(42)
    re = crossed_re(Y)
    ci_d = boot_ci(Y, 'd', np.random.RandomState(42))
    ci_bd = boot_ci(Y, 'bd', np.random.RandomState(42))

    print(f"\n===== {name}: within-task residual, crossed random effects =====")
    print(f"  balanced grid: {B} budgets (gain>1pp) x {D} datasets = {B*D} cells")
    print(f"  grand mean residual                 {re['mean']:+.3f}pp")
    print(f"  variance components: budget {re['s2_budget']:.3f}  "
          f"dataset {re['s2_dataset']:.3f}  cell-resid {re['s2_resid']:.3f} (pp^2)")
    print(f"  (1) dataset-clustered bootstrap CI  "
          f"[{ci_d[0]:+.2f}, {ci_d[1]:+.2f}]   <- as reported in the paper")
    print(f"  (2) two-way cluster bootstrap CI    "
          f"[{ci_bd[0]:+.2f}, {ci_bd[1]:+.2f}]")
    print(f"  (3) crossed random-effects CI       "
          f"[{re['lo']:+.2f}, {re['hi']:+.2f}]  "
          f"(SE {re['se']:.3f}, Satterthwaite df {re['df']:.1f}"
          f"{', DEGENERATE fallback' if re['degenerate'] else ''})")
    widest = max([ci_d[1] - ci_d[0], ci_bd[1] - ci_bd[0], re['hi'] - re['lo']])
    print(f"  widest upper end: "
          f"{max(ci_d[1], ci_bd[1], re['hi']):+.2f}pp   (widest CI {widest:.2f}pp)")
    return dict(pool=name, n_budgets=B, n_datasets=D, mean=re['mean'],
                re=re, boot_dataset=ci_d, boot_twoway=ci_bd,
                upper_max=float(max(ci_d[1], ci_bd[1], re['hi'])),
                lams=kept)


def main():
    out = [run(*p) for p in POOLS]
    p = H / "results" / "random_effects_resid.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
