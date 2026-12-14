# Canonical scripts behind the paper's numbers

Every `.py` here backs a number in the paper or REPRODUCE.md — nothing
exploratory lives here.
The authoritative script→claim map is `reproduce/REPRODUCE.md`;
`reproduce/run_all.sh` runs the CPU-only subset end-to-end from this directory.

Scripts are grouped by the paper section they back. Run them from THIS
directory (`python3 <group>/<script>.py`); each script resolves data paths
relative to this directory, so the working directory does not matter, but the
committed data must be in place.

- `pareto_macro.py` — the shared library: official macro-AvgAcc scorer +
  data loaders, imported by most scripts. Top-level so every group reaches it.
- `decomp/` — the between-/within-task decomposition (Prop. 1): cost-aware
  and metric-robust variants, share CIs, partition/sub-pool/LOTO/specialist
  robustness, positive controls (§4–5, Apps. B, T–V, AA, AB).
- `mi/` — the conditional-MI measurement (Prop. 2 / Tab. 1) and its
  controls: encoder/estimator robustness, shuffle controls, truncation,
  near-optimal targets, imbalance/anomaly/bad-case probes (App. D, W, X).
- `routers/` — faithful baseline reimplementations (Avengers-Pro, ProxRouter,
  IRT, Shnitzer), the length rule and budget tables, significance protocols,
  fine-tuning/data-scaling, two-stage and LLM-as-router probes (Tabs. 2–4,
  Apps. C, G, Y, Z).
- `verify/` — the answer-side story (§5.4/C3): information emergence,
  same-pool query baseline, gold-free verify-and-defer and its honest
  significance (Apps. E, N, O).
- `diagnosis/` — the deployable pre-deployment CLI (`routing_diagnosis.py`)
  with its regression tests and verdict-blind validation
  (see `DIAGNOSIS_REPORT.md`).
- `infra/` — exporters and hardware benches: latency, prefill-activation
  dumps, figure/deck data exporters.

Data and outputs:

- `results/` — committed expected outputs (`*_results.txt`, validation
  JSONs, the paid-API cache `llm_as_router_picks.npy`). These hold the
  exact numbers the paper reports; re-running a script writes here.
- `baselines/` — benchmark data per pool (RouterBench, FusionBench,
  EmbedLLM, Shnitzer, AvengersPro, OpenRouterBench-*). Large; not all
  git-tracked — see `reproduce/DATA.md`.
- `router_data/` — LLMRouterBench score matrices, cached embeddings, and
  sweep outputs used by the scripts.
- `refs/` — saved HTML of the two published papers used to verify
  Table-11 numbers offline.
- `trunc_audit_results/` — cached outputs (JSON) of the GPU truncation audit.
- `diagnosis_test_data/` — regenerable fixtures for
  `diagnosis/test_routing_diagnosis.py` (gitignored).

Note: the papers' `Source:` lines cite bare script names (e.g.
`subpool_decomp.py`); filenames are unique, so `<group>/` is found by name.
