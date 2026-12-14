#!/usr/bin/env python3
"""GraphRouter (ICLR 2025, Feng et al., github.com/ulab-uiuc/GraphRouter)
trained under the paper's matched protocol: LRB pool, seed-42 70/30 split,
macro AvgAcc ruler.

FAITHFUL parts (verbatim from their model/graph_nn.py — the EncoderDecoderNet
class below is copied unchanged):
  - heterogeneous graph: query nodes + LLM nodes; edge (query, llm) with
    3-dim edge feature [scenario-effect, raw cost, raw effect]
  - 2-layer GeneralConv encoder (hidden 8 = their embedding_dim), BatchNorm,
    edge-feature MLP; decoder = sigmoid(mean(x_ini[q] * x[llm]))
  - random edge masking during training (train_mask_rate 0.5, 32 maskings
    per epoch), BCE on one-hot best-LLM labels
  - AdamW lr 3e-4, weight decay 1e-4, 1000 epochs
  - query/task/LLM-description embeddings: sentence-transformers
    all-MiniLM-L6-v2 (their exact encoder; our cached ec2_minilm_384d.npy is
    the same model, verified in reproduce/DATA.md)
  - checkpoint selection: macro-F1 on validation (their rule)

ADAPTATIONS (documented in heavy_router.md):
  1. splits: theirs is per-task contiguous 70/10/20; ours is the paper's
     fixed seed-42 70/30 split, with a stratified 10% of TRAIN carved out as
     validation (no test peeking). Transductive masking otherwise identical:
     val edges see train edges; test edges see train+val edges.
  2. task-description and LLM-description texts written for the LRB pool
     (theirs cover their own 10-LLM pool); embedded with the same MiniLM.
  3. scenario = "Performance First" (effect weight 1.0, cost 0.0) so the
     router score is a pure quality estimate; the paper's cost sweep
     (score - lambda * model-mean-cost) is then applied downstream, exactly
     as for every other router in Table 4. Their native Balance / Cost First
     scenarios can be run via --scenario for reference points.
  4. per-(query,llm) cost feature: observed per-query cost from usages,
     min-max normalized per task (their construct_router_data.py rule).
  5. --tie-break: their label is one-hot(argmax(effect)). On their data
     (continuous bert-score effects) ties are rare; on our 0/0.5/1 score
     matrix MANY queries have several tied-best models and np.argmax breaks
     ties by model ORDER (models[0]=claude-sonnet-4), which teaches the GNN
     "always pick the first model" — a pure adaptation artifact ('first'
     collapsed to always-claude, macro 47.0). 'random' breaks ties uniformly
     at random among the tied-best (seeded); 'multihot' labels every
     tied-best model 1 (BCE unchanged). Variant chosen on val only.

Output: p_te npz (test-query x 13 sigmoid edge scores) for eval_protocol.py.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch_geometric.data import Data
from torch_geometric.nn import GeneralConv

TASK_DESCRIPTIONS = {
    "aime": "Competition mathematics problems from the American Invitational Mathematics Examination requiring multi-step reasoning and an exact integer answer.",
    "arenahard": "Challenging open-ended user queries from Chatbot Arena covering writing, coding, and reasoning, judged for response quality.",
    "gpqa": "Graduate-level multiple-choice science questions in biology, physics, and chemistry that are google-proof and require expert reasoning.",
    "hle": "Humanity's Last Exam: extremely difficult closed-ended academic questions across many disciplines at the frontier of human knowledge.",
    "livecodebench": "Recent competitive programming problems requiring the generation of correct, efficient code solutions.",
    "livemathbench": "Recent competition-style mathematics problems requiring rigorous step-by-step derivation and an exact final answer.",
    "mmlupro": "Multiple-choice questions across professional and academic subjects with ten answer options requiring broad knowledge and reasoning.",
    "simpleqa": "Short fact-seeking questions with a single verifiable answer testing precise factual knowledge.",
    "swe-bench": "Real GitHub software engineering issues requiring a code patch that resolves the issue in a large repository.",
    "tau2": "Agentic tool-use dialogues where the model must operate as a customer-service agent following domain policy over multiple turns.",
}

LLM_DESCRIPTIONS = {
    "claude-sonnet-4": "Anthropic's Claude Sonnet 4, a frontier general-purpose model strong at coding, agentic tasks and long-context reasoning, at a premium price per million tokens.",
    "deepseek-r1-0528": "DeepSeek R1, a large open reasoning model that produces long chains of thought, strong at mathematics and code, at a low price per million tokens.",
    "deepseek-v3-0324": "DeepSeek V3, a large open mixture-of-experts chat model with strong general capabilities and a very low price per million tokens.",
    "deepseek-v3.1-terminus": "DeepSeek V3.1 Terminus, a hybrid reasoning-and-chat mixture-of-experts model with strong agentic and coding ability at a very low price.",
    "gemini-2.5-flash": "Google's Gemini 2.5 Flash, a fast cost-efficient model with solid reasoning and multimodal ability at a low price per million tokens.",
    "gemini-2.5-pro": "Google's Gemini 2.5 Pro, a frontier reasoning model excelling at mathematics, science and code, at a high price per million tokens.",
    "glm-4.6": "Zhipu's GLM-4.6, a large open bilingual model with strong coding and agentic performance at a moderate price.",
    "gpt-5": "OpenAI's GPT-5, a frontier reasoning model with state-of-the-art performance across mathematics, code and knowledge, at a premium price.",
    "gpt-5-chat": "OpenAI's GPT-5 Chat, the non-reasoning conversational variant of GPT-5, fast and cheap but weaker on hard reasoning.",
    "intern-s1": "InternLM's Intern-S1, an open multimodal reasoning model specialized in scientific domains at a very low price.",
    "kimi-k2-0905": "Moonshot's Kimi K2, a trillion-parameter open mixture-of-experts model strong at coding and agentic tool use at a low price.",
    "qwen3-235b-a22b-2507": "Alibaba's Qwen3 235B A22B Instruct, a large open mixture-of-experts non-reasoning model with broad capabilities at a low price.",
    "qwen3-235b-a22b-thinking-2507": "Alibaba's Qwen3 235B A22B Thinking, the long-chain-of-thought reasoning variant, strong at mathematics and code at a low price.",
}


LLM_DESCRIPTIONS_RB = {
    "WizardLM/WizardLM-13B-V1.2": "WizardLM 13B v1.2, an open instruction-tuned Llama-2-based model with decent general chat ability at a very low price per million tokens.",
    "claude-instant-v1": "Anthropic's Claude Instant v1, a fast lightweight assistant model with solid general capabilities at a low price.",
    "claude-v1": "Anthropic's Claude v1, a strong general-purpose assistant model with good reasoning at a high price per million tokens.",
    "claude-v2": "Anthropic's Claude v2, a frontier-generation assistant model with strong reasoning and long-context ability at a high price.",
    "gpt-3.5-turbo-1106": "OpenAI's GPT-3.5 Turbo, a fast inexpensive chat model with good general performance across tasks.",
    "gpt-4-1106-preview": "OpenAI's GPT-4 Turbo preview, the strongest model in the pool with state-of-the-art reasoning, knowledge and code, at the highest price.",
    "meta/code-llama-instruct-34b-chat": "Meta's Code Llama 34B Instruct, a code-specialized Llama-2 model strong at programming tasks but weaker at general knowledge, at a low price.",
    "meta/llama-2-70b-chat": "Meta's Llama 2 70B Chat, a large open chat model with solid general ability at a low price.",
    "mistralai/mistral-7b-chat": "Mistral 7B Instruct, a small efficient open model with basic capabilities at the lowest price in the pool.",
    "mistralai/mixtral-8x7b-chat": "Mistral's Mixtral 8x7B Instruct, an open mixture-of-experts model with strong quality for its cost.",
    "zero-one-ai/Yi-34B-Chat": "01.AI's Yi 34B Chat, an open bilingual model with competitive general performance at a low price.",
}
LLM_DESCRIPTIONS.update(LLM_DESCRIPTIONS_RB)


def task_desc(d):
    """LRB descriptions are hand-written; other pools (e.g. RouterBench's 67
    datasets) fall back to a name-derived template — documented adaptation."""
    if d in TASK_DESCRIPTIONS:
        return TASK_DESCRIPTIONS[d]
    name = d.replace("-", " ").replace("_", " ")
    return f"Questions and problems from the {name} benchmark dataset."


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_jsonl(p):
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ---------------- their EncoderDecoderNet (verbatim from graph_nn.py) ----------------
class FeatureAlign(nn.Module):
    def __init__(self, query_feature_dim, llm_feature_dim, common_dim):
        super().__init__()
        self.query_transform = nn.Linear(query_feature_dim, common_dim)
        self.llm_transform = nn.Linear(llm_feature_dim, common_dim * 2)
        self.task_transform = nn.Linear(llm_feature_dim, common_dim)

    def forward(self, task_id, query_features, llm_features):
        aligned_task_features = self.task_transform(task_id)
        aligned_query_features = self.query_transform(query_features)
        aligned_two_features = torch.cat([aligned_task_features, aligned_query_features], 1)
        aligned_llm_features = self.llm_transform(llm_features)
        return torch.cat([aligned_two_features, aligned_llm_features], 0)


class EncoderDecoderNet(nn.Module):
    def __init__(self, query_feature_dim, llm_feature_dim, hidden_features, in_edges):
        super().__init__()
        self.in_edges = in_edges
        self.model_align = FeatureAlign(query_feature_dim, llm_feature_dim, hidden_features)
        self.encoder_conv_1 = GeneralConv(in_channels=hidden_features * 2, out_channels=hidden_features * 2, in_edge_channels=in_edges)
        self.encoder_conv_2 = GeneralConv(in_channels=hidden_features * 2, out_channels=hidden_features * 2, in_edge_channels=in_edges)
        self.edge_mlp = nn.Linear(in_edges, in_edges)
        self.bn1 = nn.BatchNorm1d(hidden_features * 2)
        self.bn2 = nn.BatchNorm1d(hidden_features * 2)

    def forward(self, task_id, query_features, llm_features, edge_index, edge_mask=None,
                edge_can_see=None, edge_weight=None):
        if edge_mask is not None:
            edge_index_mask = edge_index[:, edge_can_see]
            edge_index_predict = edge_index[:, edge_mask]
            if edge_weight is not None:
                edge_weight_mask = edge_weight[edge_can_see]
        edge_weight_mask = F.relu(self.edge_mlp(edge_weight_mask.reshape(-1, self.in_edges)))
        edge_weight_mask = edge_weight_mask.reshape(-1, self.in_edges)
        x_ini = self.model_align(task_id, query_features, llm_features)
        x = F.relu(self.bn1(self.encoder_conv_1(x_ini, edge_index_mask, edge_attr=edge_weight_mask)))
        x = self.bn2(self.encoder_conv_2(x, edge_index_mask, edge_attr=edge_weight_mask))
        edge_predict = torch.sigmoid((x_ini[edge_index_predict[0]] * x[edge_index_predict[1]]).mean(dim=-1))
        return edge_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--test-jsonl", required=True)
    ap.add_argument("--ref-npz", required=True)
    ap.add_argument("--query-emb", required=True, help="ec2_minilm_384d.npy (train||test order)")
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--scenario", choices=["performance", "balance", "cost"], default="performance")
    ap.add_argument("--tie-break", choices=["first", "random", "multihot"], default="random")
    ap.add_argument("--select-metric", choices=["f1", "macro"], default="f1",
                    help="checkpoint selection on val: 'f1' = their macro-F1 rule; "
                         "'macro' = val macro AvgAcc (aligned with the paper ruler; still no test peeking)")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--train-mask-rate", type=float, default=0.5)
    ap.add_argument("--maskings-per-epoch", type=int, default=32)  # their batch_size
    ap.add_argument("--hidden", type=int, default=8)               # their embedding_dim
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.1)
    args = ap.parse_args()
    setup_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    zr = np.load(args.ref_npz, allow_pickle=True)
    models = [str(m) for m in zr["models"]]
    M = len(models)

    tr = load_jsonl(args.train_jsonl)
    te = load_jsonl(args.test_jsonl)
    recs = tr + te
    N = len(recs)
    Ntr, Nte = len(tr), len(te)

    eff = np.zeros((N, M), dtype=np.float32)
    cst = np.full((N, M), np.nan, dtype=np.float32)
    ds = []
    for i, r in enumerate(recs):
        ds.append(r["dataset"])
        for j, m in enumerate(models):
            eff[i, j] = r["records"].get(m, 0.0)
            cst[i, j] = r["usages"].get(m, {}).get("cost", np.nan)
    ds = np.array(ds)
    cst = np.nan_to_num(cst, nan=np.nanmean(cst))

    # per-task min-max cost normalization (their construct_router_data.py)
    cost_n = np.zeros_like(cst)
    for d in set(ds.tolist()):
        m = ds == d
        lo, hi = cst[m].min(), cst[m].max()
        cost_n[m] = (cst[m] - lo) / (hi - lo + 1e-9)

    # scenario-weighted effect + one-hot labels (their split_data)
    if args.scenario == "performance":
        seff = 1.0 * eff - 0.0 * cost_n
    elif args.scenario == "balance":
        seff = 0.5 * eff - 0.5 * cost_n
    else:
        seff = 0.2 * eff - 0.8 * cost_n
    is_best = (seff >= seff.max(1, keepdims=True) - 1e-9)
    if args.tie_break == "first":
        label = np.eye(M)[seff.argmax(1)].reshape(-1)      # their literal rule
    elif args.tie_break == "random":
        rng_l = np.random.RandomState(args.seed)
        pick_lab = np.array([rng_l.choice(np.where(r)[0]) for r in is_best])
        label = np.eye(M)[pick_lab].reshape(-1)
    else:  # multihot
        label = is_best.astype(np.float64).reshape(-1)

    # embeddings
    Q = np.load(args.query_emb).astype(np.float32)
    assert Q.shape[0] == N, f"emb rows {Q.shape[0]} != {N}"
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("all-MiniLM-L6-v2")
    T_by_ds = {d: st.encode([task_desc(d)])[0] for d in set(ds.tolist())}
    T = np.stack([T_by_ds[d] for d in ds]).astype(np.float32)   # (N,384) task-desc emb per query
    L = st.encode([LLM_DESCRIPTIONS[m] for m in models]).astype(np.float32)  # (M,384)

    # edges query-major: edge k = (query i, llm j), k = i*M+j
    org = np.repeat(np.arange(N), M)
    des = np.tile(np.arange(M), N) + N
    edge_index = torch.tensor(np.stack([org, des]), dtype=torch.long, device=device)
    edge_feat = np.stack([seff.reshape(-1), cost_n.reshape(-1), eff.reshape(-1)], axis=1)  # their cat(edge_weight, cost, effect)
    edge_feat = torch.tensor(edge_feat, dtype=torch.float, device=device)
    labels_t = torch.tensor(label, dtype=torch.float, device=device)

    # splits: stratified 10% val out of train; test = fixed 30%
    rng = np.random.RandomState(args.seed)
    va_q = []
    for d in set(ds[:Ntr].tolist()):
        idxs = np.where(ds[:Ntr] == d)[0]
        rng.shuffle(idxs)
        va_q += idxs[:max(1, int(len(idxs) * args.val_frac))].tolist()
    va_q = np.array(sorted(va_q))
    tr_q = np.setdiff1d(np.arange(Ntr), va_q)
    te_q = np.arange(Ntr, N)
    print(f"[+] queries: train {len(tr_q)} val {len(va_q)} test {len(te_q)}; edges {N*M}", flush=True)

    def qmask(qs):
        m = torch.zeros(N * M, dtype=torch.bool, device=device)
        for q in qs:
            m[q * M:(q + 1) * M] = True
        return m

    mask_tr, mask_va, mask_te = qmask(tr_q), qmask(va_q), qmask(te_q)

    Xq = torch.tensor(Q, dtype=torch.float, device=device)
    Xt = torch.tensor(T, dtype=torch.float, device=device)
    Xl = torch.tensor(L, dtype=torch.float, device=device)

    net = EncoderDecoderNet(query_feature_dim=Q.shape[1], llm_feature_dim=L.shape[1],
                            hidden_features=args.hidden, in_edges=3).to(device)
    opt = AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    crit = nn.BCELoss()

    uds = sorted(set(ds.tolist()))

    def macro_of(P, qs):
        pick = P.argmax(1)
        got = eff[qs, :][np.arange(len(qs)), pick]
        dd = ds[qs]
        return float(np.mean([got[dd == d].mean() for d in uds if (dd == d).any()]) * 100)

    best_f1, best_state = -1.0, None
    log = []
    for epoch in range(args.epochs):
        net.train()
        loss_mean = 0.0
        for _ in range(args.maskings_per_epoch):
            rm = (torch.rand(N * M, device=device) < args.train_mask_rate)
            mask = mask_tr & ~rm                      # predicted edges
            can_see = mask_tr & rm                    # observed edges
            opt.zero_grad()
            pred = net(task_id=Xt, query_features=Xq, llm_features=Xl,
                       edge_index=edge_index, edge_mask=mask, edge_can_see=can_see,
                       edge_weight=edge_feat)
            loss = crit(pred.reshape(-1), labels_t[mask].reshape(-1))
            loss_mean += loss
        loss_mean = loss_mean / args.maskings_per_epoch
        loss_mean.backward()
        opt.step()

        net.eval()
        with torch.no_grad():
            pv = net(task_id=Xt, query_features=Xq, llm_features=Xl, edge_index=edge_index,
                     edge_mask=mask_va, edge_can_see=mask_tr, edge_weight=edge_feat)
            Pva = pv.reshape(-1, M)
            pred_idx = Pva.argmax(1).cpu().numpy()
            lab_idx = torch.tensor(seff[va_q].argmax(1))
            f1 = f1_score(lab_idx.numpy(), pred_idx, average="macro")
            vm = macro_of(Pva.cpu().numpy(), va_q)
            crit_val = f1 if args.select_metric == "f1" else vm
            if crit_val > best_f1:
                best_f1 = crit_val
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if (epoch + 1) % 25 == 0:
                log.append({"epoch": epoch + 1, "loss": float(loss_mean.item()), "val_f1": float(f1), "val_macro": vm})
                print(f"epoch {epoch+1:4d}  loss {loss_mean.item():.4f}  val f1 {f1:.4f}  val macro {vm:.2f}", flush=True)

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pt = net(task_id=Xt, query_features=Xq, llm_features=Xl, edge_index=edge_index,
                 edge_mask=mask_te, edge_can_see=(mask_tr | mask_va), edge_weight=edge_feat)
    Pte = pt.reshape(-1, M).cpu().numpy()
    mte = macro_of(Pte, te_q)
    print(f"[+] best val f1 {best_f1:.4f}   TEST macro (lambda=0, {args.scenario}) {mte:.2f}", flush=True)

    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, p_te=Pte, models=np.array(models), test_macro_l0=mte, best_val_f1=best_f1)
    with open(str(args.out_npz) + ".trainlog.json", "w") as f:
        json.dump({"args": vars(args), "log": log, "best_val_f1": best_f1, "test_macro_l0": mte}, f, indent=2)
    print(f"[+] wrote {args.out_npz}", flush=True)


if __name__ == "__main__":
    main()
