# p1_head_seed_noise — is the residual's *sign* stable under head re-seeding?

Run 2026-07-29. Paper 1 (AAAI-27), claim **C2**.

## The question

C2's evidence is a **sign count** across train/test re-draws. That argument only
carries information if the residual's sign is stable for reasons other than
training noise. So: hold the split completely fixed (the committed 70/30 split)
and vary *only* the head's random seed. If the sign flips, the sign count is
measuring optimizer noise, not split-to-split stability.

Seed controls, in one integer: torch init, dropout masks, mini-batch order, and
the 15% validation carve-out (`RandomState(seed).permutation`). The split, the
features, the PCA basis, the $\lambda$ grid and the comparators are all frozen.

## Protocol

- **split** the committed 70/30 split, unchanged, both pools.
- **features** the shipped caches (multiview PCA-96 for LRB, raw MiniLM-384 for
  RB) — no refit, so the projection is frozen too.
- **router** `multisplit_headline.train_head`, the committed recipe (MLP 256×2,
  dropout 0.1, AdamW lr 2e-4 wd 1e-5, batch 256, ≤80 epochs, val_frac 0.15,
  early-stop patience 6, best-val restore), seeds $0..7$.
- **estimator** `multisplit_headline.decompose`, i.e. `cost_aware_decomp.py`
  verbatim — verified to reproduce the published Table 2 row when fed the
  committed `p_te` (see `../README.md`).
- **statistic** median over qualifying cells of `router − per-task policy`.

## Results

**LRB** — 8 head seeds, fixed committed split:

| seed | within-resid | gain | share |
|---|---|---|---|
| 0 | $+1.203$ | $+11.20$ | $89.1\%$ |
| 1 | $+0.295$ | $+10.28$ | $97.1\%$ |
| 2 | $+0.208$ | $+9.77$ | $98.0\%$ |
| 3 | $+0.415$ | $+10.42$ | $96.0\%$ |
| 4 | $-0.043$ | $+9.85$ | $100.4\%$ |
| 5 | $+0.977$ | $+11.04$ | $91.2\%$ |
| 6 | $+1.316$ | $+11.36$ | $88.4\%$ |
| 7 | $+0.546$ | $+10.57$ | $94.9\%$ |

mean $+0.615$, **sd $0.495$pp**, range $[-0.043, +1.316]$, **1/8 negative**.
Published point estimate: $+1.71$pp.

**RB** — same, 8 head seeds:

mean $+0.640$, **sd $0.048$pp**, range $[+0.538, +0.680]$, **0/8 negative**.
Published point estimate: $+0.73$pp.

## Verdict

**Yes, seed-dependent — and on LRB it is decisive for C2's argument.**

- **LRB's sign is not seed-stable.** Re-seeding the head *on the same split*
  moves the residual over $[-0.04, +1.32]$pp (sd $0.50$pp) and flips it negative
  once in eight tries. So a negative LRB cell is not evidence about the split
  that produced it.
- **This is the same magnitude as the split-to-split spread.** The re-draw
  experiment (`../p1_an_headline_realign`) finds LRB redraws ranging
  $[-0.63, +1.32]$pp. Split variance and head-training noise are the same size
  on LRB, so the re-draws cannot be read as measuring split sensitivity at all —
  the two sources are not separable at this sample size.
- **Therefore "a true $+2$pp effect should read positive far more often" is
  indefensible.** Sign frequency here is a function of optimizer seed. Making
  that sentence rigorous would need a power analysis that models both the
  redraw correlation *and* this training noise; absent that, the sentence should
  be deleted.
- **RB behaves differently and is stable** (sd $0.048$pp, $10\times$ tighter,
  never negative). With $36093$ queries and $67$ datasets the head is far better
  determined. So the instability is an LRB small-pool property, not a universal
  one — worth stating rather than smoothing over.
- **The substantive claim is untouched.** Across all 16 fits the residual stays
  in $[-0.04, +1.32]$pp against $+15.6$/$+13.9$pp of within-task room. Seed noise
  moves the residual's *sign*, never its *order of magnitude*. C2's conclusion
  survives; C2's stated evidence does not.

Both pools also come in *below* their published point estimates (LRB $+0.62$ vs
$+1.71$; RB $+0.64$ vs $+0.73$). The published npz was trained on an EC2 GPU
(2026-04-23), and `torch.randperm(N, device='cuda')` draws from the CUDA
generator, so batch order — and therefore the fit — differs from CPU.

**Correction to an earlier version of this file**, which said the published
$+1.71$ "sits $2.2\sigma$ above this CPU seed distribution." That comparison is
not valid: device and seed are confounded (the CPU distribution is $n{=}8$ on a
different RNG stream), so there is no GPU seed distribution to place $+1.71$
within. What can be said without the $\sigma$ claim is weaker but still holds:
the CPU distribution's mean is $+0.62$pp against a published $+1.71$pp, so the
published headline is the *larger* residual — the direction that
**understates** the paper's own case, since a smaller residual is better for the
thesis. Quantifying the device effect would need the same seed sweep on a GPU,
which we did not run.

## Reproduce

```bash
cd routing/llmrouterbench/decomp
python3 ../../../experiments/p1_head_seed_noise/scripts/head_seed_noise.py
# ~5 min CPU (16 head fits); writes head_seed_noise.json
```

Must be run from `routing/llmrouterbench/decomp` — the script imports
`multisplit_headline` and `pareto_macro` by relative path. Same disclosed
CPU-local deviation as `../p1_an_headline_realign`; no model inference involved.

Inputs are pinned by sha256 in `../README.md`.
