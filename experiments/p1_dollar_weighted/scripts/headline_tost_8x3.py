#!/usr/bin/env python3
"""Equivalence test on the 8-split x 3-head headline itself (a reviewer, condition iii).

The paper's delta* (decomp/headline_resid_tost.py, p1_hull_accounting) is computed on the
committed split. This script runs the same test on the multi-seed estimate the post-review makes primary.
The independent unit is the split (head seeds already averaged within split).

delta* = max(|lo90|, |hi90|) of a 90% interval, as in headline_resid_tost.py. Two
intervals are reported: a split-bootstrap percentile interval (B=2000, RandomState(42), the
committed convention), a t interval on 8 split means (df=7), and the Nadeau-Bengio
corrected t interval (overlapping splits; the one to quote). For margins of
0.5/1/2pp, TOST p = max of the two one-sided t-test p-values.

Input: results/symmetric_dollar_8x3.json (split_means for macro / macro_rhull).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

src = Path(sys.argv[1])
out = Path(sys.argv[2])
r = json.loads(src.read_text())
res = {}
for pool in r:
    for key in ('macro', 'macro_rhull'):
        m = np.array(r[pool][key]['split_means'], float)
        n = len(m)
        rng = np.random.RandomState(42)
        b = np.array([rng.choice(m, n).mean() for _ in range(2000)])
        lo_b, hi_b = np.percentile(b, [5, 95])
        se = m.std(ddof=1) / np.sqrt(n)
        tq = stats.t.ppf(0.95, n - 1)
        lo_t, hi_t = m.mean() - tq * se, m.mean() + tq * se
        # Nadeau-Bengio corrected repeated-holdout variance: the 8 splits share rows, so
        # var(mean) = s^2 (1/J + n_test/n_train), with the 70/30 ratio 0.3/0.7
        se_nb = m.std(ddof=1) * np.sqrt(1 / n + 0.3 / 0.7)
        lo_nb, hi_nb = m.mean() - tq * se_nb, m.mean() + tq * se_nb
        tost, tost_nb = {}, {}
        for d in (0.5, 1.0, 2.0):
            for SE, T in ((se, tost), (se_nb, tost_nb)):
                p_lo = 1 - stats.t.cdf((m.mean() + d) / SE, n - 1)
                p_hi = stats.t.cdf((m.mean() - d) / SE, n - 1)
                T[str(d)] = float(max(p_lo, p_hi))
        res[f"{pool}/{key}"] = dict(
            mean=float(m.mean()), n_splits=n,
            boot90=[float(lo_b), float(hi_b)],
            delta_star_boot=float(max(abs(lo_b), abs(hi_b))),
            t90=[float(lo_t), float(hi_t)],
            delta_star_t=float(max(abs(lo_t), abs(hi_t))),
            tost_p_t=tost,
            nb90=[float(lo_nb), float(hi_nb)],
            delta_star_nb=float(max(abs(lo_nb), abs(hi_nb))),
            tost_p_nb=tost_nb)
        x = res[f"{pool}/{key}"]
        print(f"{pool:4s} {key:12s} mean={x['mean']:+.2f}  boot90=[{lo_b:+.2f},{hi_b:+.2f}] "
              f"d*={x['delta_star_boot']:.2f}  t90=[{lo_t:+.2f},{hi_t:+.2f}] d*={x['delta_star_t']:.2f}  "
              f"TOST p (0.5/1/2pp) = " + "/".join(f"{tost[k]:.3f}" for k in tost)
              + f"  | NB90=[{lo_nb:+.2f},{hi_nb:+.2f}] d*={x['delta_star_nb']:.2f}  NB TOST p = "
              + "/".join(f"{tost_nb[k]:.3f}" for k in tost_nb))
out.write_text(json.dumps(res, indent=1))
print("wrote", out)
