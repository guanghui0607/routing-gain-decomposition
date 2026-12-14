# Where Does LLM Routing Gain Come From?

Code and router predictions for the paper

> **Where Does LLM Routing Gain Come From? A Recoverability Plateau in Query-Based Routing**
> Guanghui Wang\*, Peiyang He\*, Shun Ao, Xing Zhang, Yanwei Cui, Fangwei Han, Huiming Zhao,
> Zijun Fu, Bing Zhu, Ziyuan Li, Qucy Wei Qiu, Jae Oh Woo, Jianxiao Wang, Jie Song
> AAAI 2027 (\* equal contribution)

An LLM router sends each query to one model from a pool. A router can gain accuracy in two ways:
by sending each **task** to a suitable model, or by choosing a model for each **query** within a
task. This repository measures the two parts separately, at the router's own cost.

## Main result

On LLMRouterBench, averaged over 8 train/test splits and 3 router seeds, with every comparator at
the router's cost:

| The router compared with | Accuracy gain |
|---|---|
| the best single model it can afford | +9.28 pp |
| a cost-matched mix of models | +4.51 pp |
| the best model per task, chosen on training data | +0.19 pp (95% CI −1.18 to +1.56) |

Almost all of the gain is available to a lookup table that maps each task to one model. The same
holds on RouterBench (−0.21 pp), FusionBench (−2.78 pp) and SPROUT (−1.05 pp), and for fine-tuned
encoders up to 14B parameters, cross-encoders that read model descriptions, and ten open-source
routers, all of which stay within about one point of the per-task choice.

## Installation

```bash
git clone https://github.com/guanghui0607/routing-gain-decomposition.git
cd routing-gain-decomposition
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11 or later. `scikit-learn` is pinned to 1.5.x because K-means results change between
minor versions. `torch`, `transformers` and `sentence-transformers` are needed only by the
embedding and fine-tuning scripts, and `boto3` only by the scripts that call hosted models.

## Quick start

The evaluation package attached to the
[latest release](https://github.com/guanghui0607/routing-gain-decomposition/releases/latest)
reproduces the headline comparisons and all 16 rows of Table 2 from saved router outputs. It is
self-contained (code, score tables, features and predictions; about 150 MB), runs on a CPU and
needs only NumPy and SciPy:

```bash
curl -LO https://github.com/guanghui0607/routing-gain-decomposition/releases/latest/download/routing_evaluation.zip
unzip -q routing_evaluation.zip && cd routing_evaluation
python3 -m pip install numpy scipy
python3 experiments/p1_camera_ready_table/scripts/budget_thirds_8x3.py   # Table 2
python3 experiments/p1_camera_ready_table/scripts/comparator_gains.py    # +9.28 / +4.51 / +0.19 pp
```

The README inside the package also gives the commands for the comparisons on the original single
split (+1.58, +2.00 and +1.71 pp on LLMRouterBench).

## Repository layout

```
├── routing/llmrouterbench/   analysis code for the evaluation on one train/test split
│   ├── decomp/               between-task / per-query decomposition at equal cost
│   ├── mi/                   information probes
│   ├── routers/, baselines/  routers and benchmark converters
│   ├── supervised_router.py  training script of the main router
│   └── results/              expected outputs
├── experiments/              one folder per experiment: README, scripts, results
├── reproduce/                script-to-result map, data instructions, runners
├── scripts/                  benchmark preparation
├── requirements.txt
└── CITATION.cff
```

## Paper results and code

| Result in the paper | Where |
|---|---|
| Gain over the best single model, the mix and the per-task choice | `experiments/p1_camera_ready_table` (evaluation package); other routers in `experiments/p1_baseline_ladder` |
| Table 2: gain by benchmark and budget | `experiments/p1_camera_ready_table`, from the predictions in `p1_seed_split_hull` and `p1_trainfit_multiview` |
| Equivalence test, share of the gain, task partitions, cost weights | `experiments/p1_dollar_weighted` |
| Fine-tuned encoders and cross-encoders (Qwen2.5 1.5B / 7B / 14B) | `experiments/p1_ft_scale` |
| Open-source and published routers | `experiments/p1_open_routers`, `experiments/p1_published_routers_8x3` |
| PROTEUS reimplementation | `experiments/p1_proteus` |
| Repeated generations and oracle room | `experiments/p1_repeat_oracle`, `p1_repeat_oracle_lrb`, `p1_noise_crossfit` |
| Overlap check on OpenRouterBench, SPROUT | `experiments/p1_orb_pool_ablation`, `p1_sprout_gphi` |
| Information probes and other single-split analyses | `routing/llmrouterbench`, indexed in `reproduce/REPRODUCE.md` |

Each experiment folder has its own README with the commands and the result files. The
single-split analyses and how to run them are described in `reproduce/REPRODUCE.md`; they need the
benchmark tables to be rebuilt first (next section).

## Data

All inputs come from public benchmarks: RouterBench
([arXiv:2403.12031](https://arxiv.org/abs/2403.12031)), LLMRouterBench
([arXiv:2601.07206](https://arxiv.org/abs/2601.07206)), FusionBench
([arXiv:2507.10540](https://arxiv.org/abs/2507.10540)), EmbedLLM
([arXiv:2410.02223](https://arxiv.org/abs/2410.02223)), SPROUT and OpenRouterBench.

The git repository holds the code, the router predictions and the result files. The evaluation
package attached to the release adds the inputs that the main evaluation reads: the benchmark
score tables (task labels, grades and model costs), the original PCA-96 features of
LLMRouterBench, the MiniLM embeddings, and the predictions of the original single split.

Not included anywhere:

- benchmark question text; the graded files contain question ids, predictions and correctness;
- the seven encoder feature matrices behind the repeated-split router; the scripts in
  `experiments/p1_trainfit_multiview/scripts/` regenerate them from the public datasets;
- model checkpoints.

`reproduce/DATA.md` gives the steps to rebuild the remaining tables and embeddings from the public
datasets. The launch and monitoring scripts for the cloud machines on which the experiments ran
are not part of this release; experiment notes that mention `scripts/ec2/` or `run_ec2.sh` refer
to them.

## Security notes

- The evaluation package loads its arrays with pickle disabled.
- `scripts/prepare_routerbench.py` unpickles the public RouterBench file. It first checks the
  SHA-256 of `routerbench_0shot.pkl` at dataset revision `784021482c3f` and stops on a mismatch.
- `experiments/p1_trainfit_multiview/scripts/embed_components.py` enables custom model code only
  for `nomic-ai/nomic-embed-text-v1.5`, which requires it. Model revisions are not pinned; pin
  them if you rerun the encoders.
- Other training and analysis scripts under `experiments/` are research code. Some load NumPy
  files with pickle enabled or third-party models with `trust_remote_code`; run them only on
  inputs you trust.

## Terminology

The experiment notes were written while the work was in progress and use earlier names for three
quantities of the paper:

| In the notes | In the paper |
|---|---|
| within-task residual | per-query gain (router minus the best model per task) |
| task policy, `TPOL` | the best model per task, chosen on training data |
| mixing hull | cost-matched mix of models |

## Citation

```bibtex
@inproceedings{wang2027routinggain,
  title     = {Where Does LLM Routing Gain Come From? A Recoverability Plateau in Query-Based Routing},
  author    = {Wang, Guanghui and He, Peiyang and Ao, Shun and Zhang, Xing and Cui, Yanwei and
               Han, Fangwei and Zhao, Huiming and Fu, Zijun and Zhu, Bing and Li, Ziyuan and
               Qiu, Qucy Wei and Woo, Jae Oh and Wang, Jianxiao and Song, Jie},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

Released under the Apache License 2.0; see [`LICENSE`](LICENSE).
