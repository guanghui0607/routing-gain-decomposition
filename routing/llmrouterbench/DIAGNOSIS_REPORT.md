# routing_diagnosis — Tool Report & Verification

`diagnosis/routing_diagnosis.py` answers, for a **given workload + candidate model
pool**: *should you route at all, and if so, is a learned router worth
buying?* It measures three numbers, reads the cost–accuracy frontier both
ways, and issues one of three verdicts. This report documents what it
measures, how its effectiveness was verified, and its limitations.

## 1. What the tool does

**Input** (JSONL, one line per query): query text, per-model correctness
(0/1 or fractional), per-model cost (per-line or global `--costs` file),
optional task label. No router required — the tool builds its own reference
policies internally.

**Pipeline** (all CPU; MiniLM embedding computed internally):

| step | measure | question it answers |
|---|---|---|
| 0 | **length profile** | do queries exceed the encoder window? (guard + `--encoder BAAI/bge-m3` re-check path) |
| 1 | **ROOM** = per-query oracle − cost-matched best single, swept over 40 budgets | is there anything to win? |
| 2 | **VISIBILITY** = within-task cross-fit probe AUC (query → per-model correctness) | is the win boundary readable from the query? |
| 3 | **CHEAPNESS** = share of the router-reachable gain a 5-bin length rule captures | is the readable part just coarse tier matching? |
| 4 | **dual reading** | for each accuracy target: cheapest qualifying single vs. cheapest routed point |

**Verdict logic** — gated on *realizable* value, not oracle room:

- `DON'T ROUTE` — room < 5pp with no cost saving, **or** room exists but no
  routing strategy realizes ≥2pp accuracy or ≥1.5× cost saving or reaches
  any target no single model can.
- `ROUTE FOR COST` — realizable value exists but the query is within-task
  blind (visibility < 0.68) or the accuracy gain is marginal: capture the
  value with a task classifier / length rule; do **not** buy an encoder.
- `LEARNED ROUTER MAY PAY` — visibility ≥ 0.68 **and** material realizable
  gain: the win boundary is query-readable beyond coarse tiers (rare;
  verify with a pilot).

Guards: abstains to low-confidence below 300 queries (or <50/task);
truncation warning when >25% of queries exceed the encoder window; every
run prints the scope line (verdict is pool+workload-specific; visibility
lower-bounds what the probe extracts).

## 2. Verification

### Level 1 — regression on known regimes (`diagnosis/test_routing_diagnosis.py`)

Four constructions whose correct verdict is established by the paper's
experiments. All **PASS**:

| case | construction | expected | tool output |
|---|---|---|---|
| A | LRB frontier pool (13 models) | route for cost | ROUTE FOR COST (vis 0.62, 18.5× saving) |
| B | GSM8K+MATH-500 merged (8 models) | don't route | DON'T ROUTE (room +3.1pp) |
| C | simpleqa+livecodebench as one task | visibility fires | LEARNED ROUTER MAY PAY (vis 0.70, +7.1pp) |
| D | dominated 3-model pool | no encoder call | ROUTE FOR COST |

Case C matters: it proves the tool is not a machine that always says
"cheap" — on a workload with a genuinely query-visible win boundary it
escalates.

### Level 2 — verdict-blind validation (`diagnosis/validate_routing_diagnosis.py`)

Protocol per pool: split 50/50 into DIAG/EVAL. The tool sees **only DIAG**.
Ground truth is measured **independently on EVAL**: train a real
supervised router (per-model logistic head, 60/40 split) plus the cheap
policies (task classifier, length rule), sweep 40 budgets, and label the
true regime: `DONT_ROUTE` (median router gain <2pp and best cost saving
<1.5×), `ROUTE_CHEAP` (cheap policy captures ≥70% of the router's gain),
`ROUTE_LEARNED` (router beats cheap by >2pp).

13 pools, **none used to calibrate the tool's thresholds**: FusionBench
(20 models), ORB-mixed (17), EmbedLLM (112, no cost axis), and 5 random
6-model sub-pools each of LRB and FusionBench.

**Result (final): 13/13, accuracy 1.00**

```
                 pred: DONT_ROUTE  ROUTE_CHEAP  ROUTE_LEARNED
true DONT_ROUTE            1            0            0
true ROUTE_CHEAP           0           12            0
true ROUTE_LEARNED         0            0            0

per-class precision/recall = 1.00 / 1.00
expensive mistakes (pred=LEARNED when true is not): 0
```

### Fresh holdout — 6 sub-pools with unseen seeds

Because one Level-2 case initially missed and drove a fix (below), 6 new
random sub-pools (seeds never touched by any version of the logic) were
drawn afterwards as a clean holdout: **6/6 MATCH**.

### Threshold sensitivity

All verdicts re-issued over the grid VIS_BLIND_MAX ∈ {0.65, 0.68, 0.71} ×
ROOM_MIN ∈ {3, 5, 7}pp: **0/13 verdicts flip**. The calibration is not
knife-edge.

### Bugs found *by* the verification (and fixed)

1. **Realizable-value gate** (found by a small-sample CLI run): v1 gated on
   oracle room alone; a 600-query sample showed inflated visibility with
   nothing realizable → false "may pay". Fixed: verdict requires realized
   accuracy gain, cost saving, or reach.
2. **Reach value** (found by the one Level-2 MISS, FusionBench-sub3): the
   proxy router's *gain vs cost-matched single* was 0, yet routing reached
   accuracy targets (≥64) no single model could — the dual reading showed
   "routing mandatory" rows while the verdict said don't route. Fixed:
   routing that reaches otherwise-unreachable targets counts as realizable
   value. Post-fix: 13/13, and the fresh holdout confirms no overfit to
   that case.

## 3. Honest limitations

- **ROUTE_LEARNED support is 1 constructed case.** Real pools in our data
  never land in that regime (that is the paper's thesis), so the class's
  field precision is untested — by necessity. The expensive failure
  direction (recommending an encoder when cheap suffices) occurred 0 times
  across 19 verdicts.
- **Ground truth uses the same router *family*** (logistic head on
  embeddings) as the paper's proxy. A fundamentally different router class
  could in principle diverge — though the paper's audits (kNN, MLP/GBM,
  fine-tuned 1.5B/7B, published routers' own scores) found none that does.
- **Thresholds are heuristics** calibrated on our measured regimes; the
  measurements themselves (room/visibility/cheapness) are statistics of
  the user's own data and carry bootstrap CIs.
- **Verdicts are pool+workload pairs.** Changing the candidate pool changes
  the answer (LRB 13-model vs 3-model sub-pool give different numbers).

## 4. Usage

```bash
python3 diagnosis/routing_diagnosis.py workload.jsonl --costs costs.json
# long queries? follow the guard:
python3 diagnosis/routing_diagnosis.py workload.jsonl --costs costs.json --encoder BAAI/bge-m3
# machine-readable:
python3 diagnosis/routing_diagnosis.py workload.jsonl --costs costs.json --json out.json
```

Reproduce this report: `python3 diagnosis/test_routing_diagnosis.py` (Level 1) and
`python3 diagnosis/validate_routing_diagnosis.py` (Level 2; writes
`results/diagnosis_validation.json`).
