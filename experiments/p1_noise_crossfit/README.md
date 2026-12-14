# p1_noise_crossfit — how much of the oracle room survives a cross-fitted denoiser?

Run 2026-10-24 on EC2 CPU worker `<instance-id>`. Answers a reviewer.

## The objection

App. E calls the k=5 mean-of-samples oracle "denoised" and reports that 86.8% of
the single-draw room survives it. That oracle is max over models of noisy means,
so it is biased up. The reviewer re-analysed the released samples with a
cross-fitted estimator (select each query's model on s draws, score it on the
other 5−s) and reported ~55% (s=2) and ~66% (s=4).

## Design

`scripts/noise_crossfit.py` on `resample_inputs.jsonl` and `samples.jsonl` (the resampled generations; not part of this release)
(3 models, GPQA + MMLU-Pro, 299 complete queries; one query dropped for an
incomplete cell). Room = oracle − best-per-dataset policy, query-weighted across
datasets, as in `analyze.py`. The task policy is cross-fitted with the same S/E
split as the oracle. Ties are averaged. Every one of the C(5,s) splits is averaged.
The 95% intervals come from a 2,000-draw query bootstrap stratified by dataset.

## Results (`results/noise_crossfit.json`)

| estimator | room pp | / fresh single draw (like-for-like) | / cached labels |
|---|---:|---:|---:|
| cached single draw (published labels) | 8.70 | | |
| fresh single draw (mean over 5 indices) | 12.17 | | |
| plug-in mean-of-5 (App. E) | 10.57 | **86.8%** [81, 97] | 121.5% [86, 175] |
| cross-fit s=1 | 4.75 | 39.0% [24, 52] | 54.6% [29, 87] |
| cross-fit s=2 | 6.69 | **54.9%** [41, 70] | 76.9% [47, 117] |
| cross-fit s=3 | 7.52 | 61.8% [47, 77] | 86.5% [55, 129] |
| cross-fit s=4 | 8.00 | **65.8%** [49, 83] | 92.1% [58, 137] |

The reviewer's numbers reproduce exactly: 55% [41–69] at s=2, 66% at s=4, and
87% for the plug-in, all against the fresh single draw.

## Reading

- The surviving share of room is bracketed between ~66% (cross-fit s=4, biased down)
  and ~87% (plug-in, biased up). The noise share is therefore ~13–34% at the
  point estimates. The paper's "~13%" is the lower end of that range.
- The resample used substituted model versions (sonnet-4.5 for sonnet-4, the
  DeepSeek-V3.1 base revision). This is why the fresh single-draw room (12.2pp)
  differs from the cached one (8.7pp). The like-for-like denominator is the fresh draw.
- This lands in the same range as the independent full-pool correction
  (`p1_room_corroboration`): requiring ≥2 correct models keeps 71% (LRB) and 62%
  (RB) of the matched-budget ROOM.
- The recovery numerator (~0pp) does not depend on how the room is denoised.
