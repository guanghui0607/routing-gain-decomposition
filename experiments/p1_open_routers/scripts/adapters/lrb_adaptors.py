"""LLMRouterBench's own baseline adaptors (github.com/ynulihao/LLMRouterBench `baselines/`, pinned commit
0b81ba3053fbb74828382690a883849e2443e2d8) under the 8x3 protocol: EmbedLLM (matrix factorisation) and GraphRouter (GNN).
MODEL-SAT is NOT run (full fine-tune of Qwen2.5-7B-Instruct + gte_Qwen2-7B-instruct under DeepSpeed; GPU only).

The method code is imported from the pinned source tree (env LRB_SRC, default /opt/or_lrbad/src/LLMRouterBench):
  EmbedLLM     baselines/EmbedLLM/algorithm/mf.py::TextMF (the network, unchanged)
  GraphRouter  baselines/GraphRouter/model/graph_nn.py::{form_data, GNN_prediction} (graph construction, network,
               training loop with random edge masking, checkpoint rule - all unchanged; called as their
               multi_task_graph_router.py calls them)
What this file re-implements is only the data preparation each adaptor does (embedllm_adaptor.py /
graphrouter_adaptor.py + multi_task_graph_router.py::prepare_data_for_GNN/split_data) and the per-split split.
Separate thin entry points lrb_embedllm.py / lrb_graphrouter.py select one variant each (very different runtimes).
"""
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

SEEDS = 1
VARIANTS = ["embedllm", "graphrouter"]
LRB_SRC = Path(os.environ.get("LRB_SRC", "/opt/or_lrbad/src/LLMRouterBench"))
LRB_COMMIT = "0b81ba3053fbb74828382690a883849e2443e2d8"

# ---- EmbedLLM: mf.py argparse defaults + train() defaults ----
EMB_HP = dict(embedding_dim=1024, alpha=0.05, batch_size=2048, num_epochs=512, learning_rate=1e-4, weight_decay=1e-5,
              torch_seed=42, num_classes=2)
# ---- GraphRouter: baselines/GraphRouter/configs/config.yaml ----
GR_HP = dict(seed=1881, train_epoch=2000, scenario="Performance First", learning_rate=0.0003, weight_decay=0.0001,
             train_mask_rate=0.5, batch_size=32, embedding_dim=8, edge_dim=3, tie_atol=1e-8)
VAL_FRACTION = 0.10  # carve-out of TRAINING rows for checkpoint selection (both authors' scripts select on TEST)
DESC_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"  # = the encoder of the pool-default query features

NOTES = (
    f"LLMRouterBench baseline adaptors, pinned commit {LRB_COMMIT}; method code imported unchanged from the pinned "
    "tree. SPLIT: per draw, the driver's training rows only; a stratified 10% carve-out of the TRAINING rows "
    "(seed = split seed) replaces the authors' test-set checkpoint selection (both mf.py and graph_nn.py select the "
    "best epoch on the test set); the network is fitted on the other 90% and the val-selected checkpoint scores the "
    "test rows (the RouterDC 8x3 precedent). QUERY FEATURES: the pool-default all-MiniLM-L6-v2 384-d features, "
    "L2-normalised by the driver (the authors use gte_Qwen2-7B-instruct API embeddings). "
    "EMBEDLLM: embedllm_adaptor.py data layout (one row per (prompt, model); missing model outcomes filled with 0.0; "
    "prompts sorted by text, models sorted by name; the frozen question-embedding table Q holds every row's "
    "embedding, test rows included, as in the adaptor's question_order file - only training rows carry labels). "
    "mf.py TextMF(text_dim=384, model_embedding_dim=1024, alpha=0.05, num_classes=2), Adam lr 1e-4 wd 1e-5, "
    "CrossEntropy, batch 2048, shuffle=False, 512 epochs, torch seed 42. LABELS: mf.py casts the label column to "
    "int64, which truncates fractional scores toward zero (score<1 -> 0); kept as in their pipeline (LRB: 1.3% of "
    "cells are fractional; RB: none). Checkpoint = epoch with the best val dataset-level (macro) routing accuracy, "
    "their router-mode metric (argmax of logit[1]-logit[0], success = int label == 1). OUTPUT: softmax P(class 1) "
    "per model, a monotone map of their router score logit[1]-logit[0] (same argmax). "
    "GRAPHROUTER: graphrouter_adaptor.py data layout (one edge per (query, model): effect = score, missing -> 0; "
    "cost = observed per-query USD cost from the JSONL usages, min-max normalised per task over TRAINING rows only; "
    "label = multi-hot of tied-best utility, their PATCH; scenario 'Performance First', utility = effect), "
    "configs/config.yaml hyperparameters (seed 1881, 2000 epochs, lr 3e-4, wd 1e-4, mask rate 0.5, 32 maskings per "
    "epoch, embedding_dim 8, edge_dim 3). Graph = fit queries + val queries + test queries + model nodes; training "
    "and checkpoint selection exactly as GNN_prediction.train_validate with the val carve-out in the role of their "
    "test set (val edges see fit edges only; checkpoint = best mean val utility of the argmax model); test edges "
    "then see fit+val edges (all training rows); test-edge effect/cost/label values are zeroed before graph build "
    "so they cannot enter. TASK-DESCRIPTION NODE FEATURE: GraphRouter feeds each query's task-description embedding; "
    "test task labels are not given to routers, so test queries get the description of their PREDICTED task "
    "(LogisticRegression(C=1, max_iter=2000) on the training rows' features -> task, the published_routers_8x3 "
    "head_task precedent); training queries get their true task. LRB task and LLM descriptions = the authors' "
    "adaptor_config.yaml text verbatim; RB has none in the repo, so descriptions were written in the same style "
    "(RB_LLM_DESC / RB task template below). Description texts embedded with all-MiniLM-L6-v2 "
    "(normalize_embeddings=True). OUTPUT: their decoder's sigmoid edge score per model. "
    "NO COST FOLDING: both emit quality scores; the hull's lambda grid prices cost."
)

# ---------------------------------------------------------------- descriptions
LRB_TASK_DESC = {  # adaptor_config.yaml task_descriptions, verbatim
    "aime": "This dataset contains problems from the American Invitational Mathematics Examination (AIME). AIME is a prestigious high school mathematics competition known for its challenging mathematical problems.",
    "gpqa": "A challenging multiple-choice question set in biology, chemistry, and physics, authored by PhD-level experts.",
    "hle": "Humanity's Last Exam, a multi-modal benchmark at the frontier of human knowledge, designed to be the final closed-ended academic benchmark of its kind with broad subject coverage. ",
    "livecodebench": "LiveCodeBench collects problems from periodic contests on LeetCode, AtCoder, and Codeforces platforms and uses them for constructing a holistic benchmark for evaluating Code LLMs across variety of code-related scenarios continuously over time.",
    "simpleqa": "A factuality benchmark called SimpleQA that measures the ability for language models to answer short, fact-seeking questions.",
    "livemathbench": "LiveMathBench is a mathematical dataset, specifically designed to include challenging latest question sets from various mathematical competitions, aiming to avoid data contamination issues in existing LLMs and public math benchmarks.",
    "mmlupro": "MMLU-Pro comprises over 12,000 rigorously curated questions from academic exams and textbooks, spanning 14 diverse domains including Biology, Business, Chemistry, Computer Science, Economics, Engineering, Health, History, Law, Math, Philosophy, Physics, Psychology, and Others.",
    "swe-bench": "SWE-bench is a benchmark for evaluating large language models on real world software issues collected from GitHub. Given a codebase and an issue, a language model is tasked with generating a patch that resolves the described problem.",
    "tau2": "Tau2 implements a simulation framework for evaluating customer service agents across various domains.",
    "arenahard": "Arenahard contains 500 fresh, challenging real-world user queries (open-ended software engineering problems, math questions, etc) and 250 creative writing queries sourced from Chatbot Arena",
}
LRB_LLM_DESC = {  # adaptor_config.yaml llm_descriptions[...].feature, verbatim
    "claude-sonnet-4": "Claude Sonnet 4 is a multimodal language model with 200K context window and hybrid reasoning capabilities, supporting text and image inputs.",
    "gemini-2.5-flash": "Gemini 2.5 Flash is a multimodal model with 1M context window and thinking capabilities, supporting text, audio, image, and video inputs.",
    "gemini-2.5-pro": "Gemini 2.5 Pro is a multimodal model with 1M context window and Deep Think reasoning mode, supporting text, audio, image, video, and code inputs.",
    "gpt-5-chat": "GPT-5-chat is a multimodal language model variant from the GPT-5 system, supporting text and image inputs with hybrid reasoning capabilities.",
    "gpt-5": "GPT-5 is a multimodal language model with hybrid reasoning system and automatic routing between fast and reasoning modes, supporting text and image inputs.",
    "qwen3-235b-a22b-2507": "Qwen3-235B-A22B-2507 is a Mixture-of-Experts model with 235B total parameters and 22B active parameters, featuring 262K context window and instruction-tuned capabilities.",
    "qwen3-235b-a22b-thinking-2507": "Qwen3-235B-A22B-Thinking-2507 is a Mixture-of-Experts model with 235B total parameters and 22B active parameters, featuring 262K context window and reasoning-optimized capabilities.",
    "deepseek-v3-0324": "DeepSeek-V3-0324 is a Mixture-of-Experts model with advanced reasoning capabilities and efficient inference through multi-head latent attention.",
    "deepseek-v3.1-terminus": "DeepSeek-V3.1-Terminus is an enhanced Mixture-of-Experts model with improved reasoning and instruction-following capabilities.",
    "deepseek-r1-0528": "DeepSeek-R1-0528 is a reasoning-optimized model with extended thinking capabilities for complex problem-solving tasks.",
    "glm-4.6": "GLM-4.6 is a bilingual language model with strong performance in Chinese and English, featuring multimodal capabilities and long-context understanding.",
    "kimi-k2-0905": "Kimi-K2-0905 is a large-scale language model with extended context window capabilities and strong performance in Chinese language tasks.",
    "intern-s1": "InternLM-S1 is a multimodal language model with vision and language understanding capabilities, optimized for research and academic applications.",
}
# RB: not in the authors' config; written in the same one-sentence style (adaptation, see NOTES).
RB_LLM_DESC = {
    "WizardLM/WizardLM-13B-V1.2": "WizardLM-13B-V1.2 is a 13B-parameter open chat model fine-tuned from Llama 2 with Evol-Instruct complex instruction data.",
    "claude-instant-v1": "Claude Instant v1 is a fast, low-cost Anthropic chat model with a 100K context window for lightweight dialogue and text processing.",
    "claude-v1": "Claude v1 is Anthropic's first-generation large chat model with a 100K context window and broad reasoning and writing ability.",
    "claude-v2": "Claude 2 is an Anthropic large language model with a 100K context window and improved coding, mathematics and reasoning ability.",
    "gpt-3.5-turbo-1106": "GPT-3.5-turbo-1106 is a fast, low-cost OpenAI chat model with a 16K context window and function-calling support.",
    "gpt-4-1106-preview": "GPT-4-1106-preview (GPT-4 Turbo) is an OpenAI frontier chat model with a 128K context window and strong reasoning, coding and knowledge.",
    "meta/code-llama-instruct-34b-chat": "Code Llama Instruct 34B is a 34B-parameter Meta model specialised for code generation and programming instructions.",
    "meta/llama-2-70b-chat": "Llama-2-70B-chat is a 70B-parameter open Meta chat model tuned for dialogue with RLHF.",
    "mistralai/mistral-7b-chat": "Mistral-7B-Instruct is a 7B-parameter open chat model with grouped-query and sliding-window attention for efficient inference.",
    "mistralai/mixtral-8x7b-chat": "Mixtral-8x7B-Instruct is a sparse Mixture-of-Experts open chat model with 47B total and 13B active parameters.",
    "zero-one-ai/Yi-34B-Chat": "Yi-34B-Chat is a 34B-parameter bilingual Chinese-English open chat model from 01.AI with a 4K context window.",
}
RB_TASK_DESC = {
    "hellaswag": "HellaSwag is a commonsense natural language inference benchmark: choose the most plausible continuation of an everyday scenario from four options.",
    "grade-school-math": "GSM8K contains grade school math word problems that require multi-step arithmetic reasoning and a numerical answer.",
    "arc-challenge": "The ARC Challenge set contains grade-school multiple-choice science questions that simple retrieval and co-occurrence methods answer incorrectly.",
    "winogrande": "WinoGrande is a commonsense reasoning benchmark of fill-in-the-blank pronoun resolution problems with two options.",
    "mbpp": "MBPP (Mostly Basic Python Problems) contains entry-level Python programming tasks, each given as a short natural-language description to be solved with a function.",
    "chinese_zodiac": "A task where the model infers a person's exact year of birth from the Chinese zodiac animal sign and an approximate age range.",
    "consensus_summary": "A task where the model writes a brief answer to a question using only a provided list of scientific claims, or N-A if the claims do not answer it.",
    "bias_detection": "A task where the model classifies a sentence from a news article as fact, opinion, claim, argument or other rhetorical category.",
    "abstract2title": "A task where the model writes a title for a scientific article given its abstract.",
    "Chinese_character_riddles": "A task where the model solves Chinese character riddles, guessing a single Chinese character from a description of its shape, sound and meaning.",
}


def _rb_task_desc(task):
    if task in RB_TASK_DESC:
        return RB_TASK_DESC[task]
    if task.startswith("mmlu-"):
        subj = task[len("mmlu-"):].replace("-", " ")
        return (f"MMLU {subj}: multiple-choice questions on {subj} from the Massive Multitask Language Understanding "
                "benchmark, testing academic and professional knowledge with four answer options.")
    raise KeyError(f"RB task without description: {task}")


def _descriptions(pool, models, tasks):
    if pool == "LRB":
        return [LRB_LLM_DESC[m] for m in models], {t: LRB_TASK_DESC[t] for t in tasks}
    if pool == "RB":
        return [RB_LLM_DESC[m] for m in models], {t: _rb_task_desc(t) for t in tasks}
    raise KeyError(f"no GraphRouter descriptions for pool {pool}")


# ---------------------------------------------------------------- pool rows / split alignment
_CACHE = {}


def _pool_rows(pool):
    if pool not in _CACHE:
        import seed_split_hull as SSH  # on sys.path via the driver
        cfg = SSH.POOLS[pool]
        d = SSH.ROUTING / cfg["split_dir"]
        rows = []
        for part in ("train", "test"):
            with open(d / f"{part}.jsonl") as f:
                rows += [json.loads(l) for l in f if l.strip()]
        _CACHE[pool] = (rows, SSH.load_pool(pool))
    return _CACHE[pool]


def _split_indices(ctx):
    """Recompute the driver's split and verify it against ctx (labels, embeddings, scores)."""
    import seed_split_hull as SSH
    from sklearn.preprocessing import Normalizer
    rows, pool = _pool_rows(ctx["pool"])
    labels_all = np.asarray([str(r["dataset"]) for r in rows])
    if not np.array_equal(labels_all, np.asarray(pool["labels"])):
        raise RuntimeError("JSONL row order differs from pool row order")
    frac = pool["n_train"] / (pool["n_train"] + pool["n_test"])
    tr, te = SSH.stratified_split(pool["labels"], frac, ctx["split_seed"])
    if len(tr) != len(ctx["labels_train"]) or len(te) != len(ctx["emb_test"]):
        raise RuntimeError("recomputed split sizes differ from ctx")
    if not np.array_equal(labels_all[tr], np.asarray(ctx["labels_train"])):
        raise RuntimeError("recomputed train labels differ from ctx")
    cfg = SSH.POOLS[ctx["pool"]]
    feat = np.load(SSH.REPO / cfg["features"][cfg["default_features"][0]]["path"]).astype(np.float32)
    feat = Normalizer("l2").fit_transform(feat).astype(np.float32)
    if not (np.allclose(feat[tr], ctx["emb_train"]) and np.allclose(feat[te], ctx["emb_test"])):
        raise RuntimeError("recomputed split rows do not match ctx embeddings")
    S = np.asarray(ctx["scores_train"])
    if not np.array_equal(np.isnan(S), pool["valid"][tr] == 0) or not np.allclose(np.nan_to_num(S), pool["scores"][tr]):
        raise RuntimeError("recomputed split scores differ from ctx")
    if list(pool["models"]) != list(ctx["model_names"]):
        raise RuntimeError("model order differs")
    return rows, tr, te


def _carve(labels_train, seed):
    """Stratified 10% validation carve-out of TRAINING positions (fit, val are positions into the train block)."""
    rng = np.random.RandomState(seed)
    fit, val = [], []
    for t in sorted(set(labels_train.tolist())):
        idx = np.where(labels_train == t)[0]
        idx = idx[rng.permutation(len(idx))]
        n_val = int(round(VAL_FRACTION * len(idx))) if len(idx) >= 10 else 0
        val.append(idx[:n_val]); fit.append(idx[n_val:])
    return np.sort(np.concatenate(fit)), np.sort(np.concatenate(val))


def _macro(S01, labels, pick):
    return float(np.mean([S01[labels == t][np.arange((labels == t).sum()), pick[labels == t]].mean()
                          for t in sorted(set(labels.tolist()))]))


# ---------------------------------------------------------------- EmbedLLM
def _embedllm(ctx, rows, tr, te, fit, val, log):
    import torch
    from torch import nn
    from torch.optim import Adam
    from torch.utils.data import DataLoader, Dataset  # noqa: F401  (mf.py uses the same)
    sys.path.insert(0, str(LRB_SRC / "baselines" / "EmbedLLM" / "algorithm"))
    os.environ.setdefault("WANDB_MODE", "disabled")
    import mf as MF  # noqa: E402  (module-level: imports wandb, sets seeds 42)

    models = list(ctx["model_names"]); M = len(models)
    name_rank = {m: r for r, m in enumerate(sorted(models))}           # adaptor/mf.py model ids = sorted rank
    pos_of_rank = np.array([models.index(m) for m in sorted(models)])  # rank -> pool column
    # adaptor: fill missing with 0.0; mf.py: torch.tensor(label, dtype=int64) truncates toward zero
    S = np.nan_to_num(np.asarray(ctx["scores_train"], dtype=np.float64), nan=0.0)
    L_int = torch.tensor(S, dtype=torch.float64).to(torch.int64).numpy()   # same cast semantics as mf.py
    n_frac = int(((S > 0) & (S < 1)).sum())
    # prompt ids: index into Q = [emb_train ; emb_test]
    Q = torch.from_numpy(np.vstack([ctx["emb_train"], ctx["emb_test"]]).astype(np.float32))
    texts_tr = [str(rows[i]["query"]) for i in tr]
    order_fit = sorted(fit.tolist(), key=lambda j: texts_tr[j])  # adaptor writes prompts sorted by text
    m_ids, p_ids, labs = [], [], []
    for j in order_fit:
        for m in sorted(models):
            m_ids.append(name_rank[m]); p_ids.append(j); labs.append(int(L_int[j, models.index(m)]))
    m_ids = torch.tensor(m_ids, dtype=torch.int64); p_ids = torch.tensor(p_ids, dtype=torch.int64)
    labs = torch.tensor(labs, dtype=torch.int64)
    hp = EMB_HP
    torch.manual_seed(hp["torch_seed"]); np.random.seed(hp["torch_seed"]); random.seed(hp["torch_seed"])
    net = MF.TextMF(question_embeddings=Q, model_embedding_dim=hp["embedding_dim"], alpha=hp["alpha"],
                    num_models=M, num_prompts=Q.shape[0], text_dim=Q.shape[1], num_classes=hp["num_classes"])
    opt = Adam(net.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()
    n = len(labs); bs = hp["batch_size"]
    val_lab = np.asarray(ctx["labels_train"])[val]
    val_int = L_int[val]  # (n_val, M) pool column order

    def score(prompt_pos):  # P(class 1) per model, pool column order
        net.eval()
        with torch.no_grad():
            P = np.zeros((len(prompt_pos), M), dtype=np.float64)
            pp = torch.as_tensor(np.asarray(prompt_pos), dtype=torch.int64)
            for r in range(M):
                mm = torch.full((len(pp),), r, dtype=torch.int64)
                lg = net(mm, pp, test_mode=True)
                P[:, pos_of_rank[r]] = torch.softmax(lg, dim=1)[:, 1].double().numpy()
        return P

    best, best_ep, best_state = -1.0, -1, None
    curve = []
    for ep in range(hp["num_epochs"]):
        net.train()
        for b in range(0, n, bs):  # shuffle=False, as mf.py's DataLoader
            opt.zero_grad()
            loss = loss_fn(net(m_ids[b:b + bs], p_ids[b:b + bs]), labs[b:b + bs])
            loss.backward(); opt.step()
        Pv = score(val)
        acc = _macro((val_int == 1).astype(float), val_lab, Pv.argmax(1))  # their router metric: int label == 1
        curve.append(acc)
        if acc > best:
            best, best_ep = acc, ep + 1
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    P = score(len(tr) + np.arange(len(te)))
    log["embedllm"] = {"best_epoch": best_ep, "val_macro_int_labels": best, "n_fit": int(len(fit)),
                       "n_val": int(len(val)), "fractional_cells_truncated_to_0": n_frac, "val_curve_every_32": curve[::32]}
    return P


# ---------------------------------------------------------------- GraphRouter
class _NoWandb:
    def log(self, *a, **k):
        pass


class _RecordingWandb:
    """Stand-in for wandb that keeps, per epoch, the payload their train_validate already logs: test_result is the
    checkpoint metric (mean utility of the argmax model on the val carve-out), test_accuracy the val sample accuracy
    (score > 0). Read-only; the method code is unchanged."""
    def __init__(self):
        self.val_utility, self.val_accuracy, self.train_loss = [], [], []

    def log(self, payload, *a, **k):
        self.val_utility.append(float(payload["test_result"]))
        self.val_accuracy.append(float(payload["test_accuracy"]))
        self.train_loss.append(float(payload["train_loss"]))


def _gr_epoch_mult():
    """Convergence check (DESIGN_20261031 E3): LRB_GR_EPOCH_MULT=2 doubles config.yaml's train_epoch (2000 -> 4000).
    Default 1 = unchanged."""
    m = int(os.environ.get("LRB_GR_EPOCH_MULT", "1"))
    if m < 1:
        raise ValueError(f"LRB_GR_EPOCH_MULT must be >= 1, got {m}")
    return m


def _graphrouter(ctx, rows, tr, te, fit, val, log):
    import warnings
    import torch
    from sklearn.linear_model import LogisticRegression
    warnings.filterwarnings("ignore", message="To copy construct from a tensor")  # graph_nn.py, once per epoch
    sys.path.insert(0, str(LRB_SRC / "baselines" / "GraphRouter" / "model"))
    from graph_nn import GNN_prediction, form_data  # noqa: E402
    from sentence_transformers import SentenceTransformer

    models = list(ctx["model_names"]); M = len(models)
    lab_tr = np.asarray(ctx["labels_train"])
    tasks = sorted(set(lab_tr.tolist()))
    llm_txt, task_txt = _descriptions(ctx["pool"], models, tasks)
    st = SentenceTransformer(DESC_ENCODER, device="cpu")
    llm_emb = st.encode(llm_txt, normalize_embeddings=True).astype(np.float32)
    t_emb = dict(zip(tasks, st.encode([task_txt[t] for t in tasks], normalize_embeddings=True).astype(np.float32)))
    clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(ctx["emb_train"], lab_tr)
    pred_te = clf.predict(ctx["emb_test"])

    # node order: fit queries, val queries, test queries (each query has M consecutive edges, models in pool order)
    q_pos = np.concatenate([fit, val])                          # positions in the train block
    Xq = np.vstack([ctx["emb_train"][q_pos], ctx["emb_test"]]).astype(np.float32)
    Xt = np.vstack([np.stack([t_emb[t] for t in lab_tr[q_pos]]), np.stack([t_emb[t] for t in pred_te])])
    n_fit, n_val, n_te = len(fit), len(val), len(te)
    nq = n_fit + n_val + n_te
    S = np.nan_to_num(np.asarray(ctx["scores_train"], dtype=np.float64), nan=0.0)   # adaptor: missing -> 0.0
    effect = np.zeros((nq, M)); cost = np.zeros((nq, M))
    effect[:n_fit + n_val] = S[q_pos]
    usd = np.array([[float((rows[tr[j]]["usages"].get(m) or {}).get("cost", 0.0) or 0.0) for m in models] for j in q_pos])
    lab_q = lab_tr[q_pos]
    for t in tasks:  # per-task min-max over TRAINING rows (graphrouter_adaptor._normalize_costs_by_task)
        mk = lab_q == t
        lo, hi = usd[mk].min(), usd[mk].max()
        cost[:n_fit + n_val][mk] = (usd[mk] - lo) / (hi - lo) if hi > lo else 0.0
    # split_data(): utility per scenario ("Performance First"), multi-hot tie labels
    util = 1.0 * effect - 0.0 * cost
    row_max = util.max(1, keepdims=True)
    label = np.isclose(util, row_max, atol=GR_HP["tie_atol"]).astype(np.float32)
    label[n_fit + n_val:] = 0.0  # test edges: no labels
    effect_l, cost_l, util_l = effect.reshape(-1), cost.reshape(-1), util.reshape(-1)
    combined = np.concatenate([cost_l.reshape(-1, 1), effect_l.reshape(-1, 1)], 1)
    edge_org = [q for q in range(nq) for _ in range(M)]
    edge_des = list(range(edge_org[0], edge_org[0] + M)) * nq
    E = nq * M
    m_fit = torch.zeros(E); m_fit[:n_fit * M] = 1
    m_val = torch.zeros(E); m_val[n_fit * M:(n_fit + n_val) * M] = 1
    m_te = torch.zeros(E); m_te[(n_fit + n_val) * M:] = 1

    cfg = dict(GR_HP); cfg["llm_num"] = M; cfg["model_path"] = str(ctx["workdir"] / "graphrouter_best.pth")
    epoch_mult = _gr_epoch_mult(); cfg["train_epoch"] = GR_HP["train_epoch"] * epoch_mult
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    fd = form_data("cpu")
    kw = dict(task_id=Xt, query_feature=Xq, llm_feature=llm_emb, org_node=edge_org, des_node=edge_des,
              edge_feature=util_l, label=label.reshape(-1, 1), combined_edge=combined, cost_usd=None)
    # their multi_task_graph_router.train_GNN, with the val carve-out in the role of their test set
    d_train = fd.formulation(edge_mask=m_fit, train_mask=m_fit, valide_mask=torch.zeros(E), test_mask=m_val, **kw)
    d_val = fd.formulation(edge_mask=m_val, train_mask=m_fit, valide_mask=torch.zeros(E), test_mask=m_val, **kw)
    rec = _RecordingWandb()
    gnn = GNN_prediction(query_feature_dim=Xq.shape[1], llm_feature_dim=llm_emb.shape[1],
                         hidden_features_size=cfg["embedding_dim"], in_edges_size=cfg["edge_dim"], wandb=rec,
                         config=cfg, device="cpu")
    # query_task_ids=None: their per-task accuracy/cost loggers (O(E) Python loops per epoch) only feed wandb and
    # the printed summary; the checkpoint rule (best mean utility of the argmax model) does not use them.
    import contextlib, io, time
    _t0, _n = time.time(), [0]

    def _progress(*_a, **_k):  # one optimizer step per epoch in train_validate; progress only
        _n[0] += 1
        if _n[0] % 200 == 0:
            print(f"[graphrouter] epoch {_n[0]}/{cfg['train_epoch']} {time.time() - _t0:.0f}s", file=sys.stderr, flush=True)
    gnn.optimizer.register_step_post_hook(_progress)
    # checkpoint recorder: wrap torch.save as seen by graph_nn (their save call); _n[0] = current 1-based epoch,
    # since the optimizer step precedes the per-epoch eval/save in train_validate
    import graph_nn as _GNNMOD
    save_epochs = []
    _orig_save = _GNNMOD.torch.save

    def _rec_save(obj, path, *a, **k):
        if str(path) == cfg["model_path"]:
            save_epochs.append(_n[0])
        return _orig_save(obj, path, *a, **k)
    _GNNMOD.torch.save = _rec_save
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            gnn.train_validate(data=d_train, data_validate=d_val, data_for_test=d_val, query_task_ids=None)
    finally:
        _GNNMOD.torch.save = _orig_save
    vu = np.asarray(rec.val_utility)
    if len(vu) != cfg["train_epoch"] or not save_epochs or save_epochs[-1] != int(np.argmax(vu)) + 1:
        raise RuntimeError(f"checkpoint recorder inconsistent: {len(vu)} epochs, last save {save_epochs[-1:]}, "
                           f"argmax val utility epoch {int(np.argmax(vu)) + 1 if len(vu) else None}")
    best = gnn.best_test_metrics
    # test: val-selected checkpoint, test edges see all training-row edges (fit + val)
    gnn.model.load_state_dict(torch.load(cfg["model_path"], map_location="cpu"))
    gnn.model.eval()
    d_te = fd.formulation(edge_mask=m_te, train_mask=m_fit, valide_mask=m_val, test_mask=m_te, **kw)
    with torch.no_grad():
        pe = gnn.model(task_id=d_te.task_id, query_features=d_te.query_features, llm_features=d_te.llm_features,
                       edge_index=d_te.edge_index, edge_mask=m_te.bool(), edge_can_see=(m_fit + m_val).bool(),
                       edge_weight=d_te.combined_edge)
    P = pe.reshape(-1, M).double().numpy()
    log["graphrouter"] = {"val_sample_avg_acc_at_ckpt": best.get("sample_avg_acc"),
                          "train_epoch": cfg["train_epoch"], "epoch_mult": epoch_mult,
                          "selected_epoch": save_epochs[-1], "n_checkpoint_saves": len(save_epochs),
                          "selected_epoch_frac_of_schedule": save_epochs[-1] / cfg["train_epoch"],
                          "save_epochs": save_epochs, "val_utility_at_ckpt": float(vu.max()),
                          "val_utility_per_epoch": rec.val_utility, "val_accuracy_per_epoch": rec.val_accuracy,
                          "train_loss_per_epoch": rec.train_loss,
                          "n_fit": int(n_fit), "n_val": int(n_val), "n_test": int(n_te),
                          "llm_descriptions": dict(zip(models, llm_txt)), "task_descriptions": task_txt,
                          "stdout_tail": buf.getvalue()[-3000:]}
    return P


def fit_predict(ctx, variants=None):
    import time
    variants = variants or VARIANTS
    rows, tr, te = _split_indices(ctx)
    fit, val = _carve(np.asarray(ctx["labels_train"]), ctx["split_seed"])
    log = {"lrb_commit": LRB_COMMIT, "split_seed": ctx["split_seed"], "val_fraction": VAL_FRACTION}
    out = {}
    for v in variants:
        t0 = time.time()
        out[v] = {"embedllm": _embedllm, "graphrouter": _graphrouter}[v](ctx, rows, tr, te, fit, val, log)
        log[v]["seconds"] = time.time() - t0
        print(f"[lrb_adaptors] {ctx['pool']} split {ctx['split_seed']} {v}: {log[v]['seconds']:.0f}s "
              f"{ {k: x for k, x in log[v].items() if k in ('best_epoch', 'val_macro_int_labels', 'val_sample_avg_acc_at_ckpt', 'selected_epoch', 'train_epoch')} }",
              flush=True)
    (ctx["workdir"] / f"lrb_adaptors_{'_'.join(variants)}.json").write_text(json.dumps(log, indent=1, default=str) + "\n")
    return out
