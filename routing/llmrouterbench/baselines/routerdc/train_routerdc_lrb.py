#!/usr/bin/env python3
"""RouterDC (NeurIPS 2024, Chen et al., github.com/shuhao02/RouterDC) trained
under the paper's matched protocol: LRB pool, seed-42 70/30 split, macro
AvgAcc ruler.

FAITHFUL parts (verbatim from their train_router_mdeberta.py):
  - backbone microsoft/mdeberta-v3-base, CLS token, cos-similarity to
    trainable per-model embeddings (std 0.78 init), temperature 1
  - sample-LLM dual contrastive loss (top_k=3 positives, last_k=3 negatives,
    positives masked when score<=0, negatives masked when score>0.5)
  - cluster contrastive loss weight 1.0, sample-sample loss weight 0
    (their published main config, train_scripts/router_train.sh)
  - AdamW lr 5e-5, batch 64, 1000 training steps, seed 42, max_len 512
    (truncation_side left), per-dataset upsampling to
    training_samples_per_dataset=1000

HONEST DEVIATIONS (documented in heavy_router.md):
  1. cluster ids: their pipeline runs MulticoreTSNE(5d)+KMeans(8) on
     mdeberta CLS states; MulticoreTSNE officially supports only 2 comps and
     is unmaintained — we run KMeans(8) directly on the (L2-normed) CLS
     states. Variant with their k=8 kept.
  2. checkpoint selection: their code selects best checkpoint on the TRAIN
     files' eval ("best_training_model") or TEST (peeking). We select on a
     held-out 10% validation split carved from OUR train split (no test
     peeking).
  3. config B (--balance natural) additionally runs without the 1000/dataset
     upsampling since our task sizes are far more skewed (42..3028) than
     their 5-task setup; A-vs-B chosen on val only.

Output: p_te npz (test-query x 13 model cos-similarity scores) for
eval_protocol.py.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

EPS = 1e-9


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def load_jsonl(p):
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


# ------------------------- their RouterModule (verbatim) -------------------------
class RouterModule(nn.Module):
    def __init__(self, backbone, hidden_state_dim=768, node_size=3, similarity_function="cos"):
        super().__init__()
        self.backbone = backbone
        self.hidden_state_dim = hidden_state_dim
        self.node_size = node_size
        self.embeddings = nn.Embedding(node_size, hidden_state_dim)
        std_dev = 0.78
        with torch.no_grad():
            nn.init.normal_(self.embeddings.weight, mean=0, std=std_dev)
        self.similarity_function = similarity_function

    def compute_similarity(self, input1, input2):
        if self.similarity_function == "cos":
            return (input1 @ input2.T) / (torch.norm(input1, dim=1).unsqueeze(1) * torch.norm(input2, dim=1).unsqueeze(0))
        return input1 @ input2.T

    def forward(self, t=1, **input_kwargs):
        x = self.backbone(**input_kwargs)
        hidden_state = x["last_hidden_state"][:, 0, :]
        x = self.compute_similarity(hidden_state, self.embeddings.weight)
        x = x / t
        return x, hidden_state

    def compute_sample_llm_loss(self, x, index_true, top_k, last_k):
        loss = 0
        top_index_true, top_index = index_true.sort(dim=-1, descending=True)
        last_index_true, negtive_index = index_true.topk(k=last_k, largest=False, dim=-1)
        for i in range(top_k):
            positive_index = top_index[:, i].view(-1, 1)
            mask = torch.where(top_index_true[:, i].view(-1, 1) > 0, 1, 0)
            top_x = torch.gather(x, 1, positive_index)
            last_x = torch.gather(x, 1, negtive_index)
            last_x = torch.where(last_index_true > 0.5, float("-inf"), last_x)
            temp_x = torch.concat([top_x, last_x], dim=-1)
            softmax_x = nn.Softmax(dim=-1)(temp_x)
            log_x = torch.log(softmax_x[:, 0])
            log_x = log_x * mask
            loss += torch.mean(-log_x)
        return loss

    def compute_cluster_loss(self, hidden_state, cluster_ids, t, H=3):
        similar_score = self.compute_similarity(hidden_state, hidden_state)
        last_k2 = H
        all_index = []
        for cluster_id in cluster_ids:
            positive_indexs = torch.nonzero(cluster_ids == cluster_id)
            select_positive_index = random.choice(positive_indexs)
            negtive_indexs = torch.nonzero(cluster_ids != cluster_id)
            if len(negtive_indexs) < last_k2:
                continue
            index_of_negtive_indexs = random.sample(range(0, len(negtive_indexs)), last_k2)
            select_negtive_index = negtive_indexs[index_of_negtive_indexs].view(-1)
            select_index = torch.concat([select_positive_index, select_negtive_index])
            all_index.append(select_index)
        if not all_index:
            return torch.tensor(0.0, device=hidden_state.device)
        all_index = torch.stack(all_index)
        rearrange_similar_score = torch.gather(similar_score, 1, all_index)
        softmax_sample_x = torch.softmax(rearrange_similar_score, dim=-1)
        log_sample_x = torch.log(softmax_sample_x)
        return torch.mean(-log_sample_x[:, 0])


# ------------------------- data -------------------------
class QDataset(Dataset):
    def __init__(self, questions, scores, cluster_ids, tokenizer, max_len=512):
        self.q = questions
        self.s = scores
        self.c = cluster_ids
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.q)

    def __getitem__(self, i):
        enc = self.tok(self.q[i], max_length=self.max_len, padding="max_length",
                       truncation=True, return_attention_mask=True,
                       add_special_tokens=True, return_tensors="pt")
        return ({"input_ids": enc.input_ids.flatten(),
                 "attention_mask": enc.attention_mask.flatten()},
                torch.tensor(self.s[i], dtype=torch.float32),
                int(self.c[i]))


@torch.no_grad()
def embed_cls(model, tokenizer, questions, device, bs=64, max_len=512):
    model.eval()
    outs = []
    for i in range(0, len(questions), bs):
        enc = tokenizer(questions[i:i + bs], max_length=max_len, padding=True,
                        truncation=True, return_tensors="pt").to(device)
        h = model(**enc)["last_hidden_state"][:, 0, :]
        outs.append(h.cpu())
    return torch.cat(outs).numpy()


@torch.no_grad()
def score_split(router, tokenizer, questions, device, bs=64, max_len=512):
    router.eval()
    outs = []
    for i in range(0, len(questions), bs):
        enc = tokenizer(questions[i:i + bs], max_length=max_len, padding="max_length",
                        truncation=True, return_tensors="pt").to(device)
        x, _ = router.forward(t=1, **enc)
        outs.append(x.cpu())
    return torch.cat(outs).numpy()


def macro_avgacc(P, S, ds):
    """lambda=0 macro AvgAcc given router scores P, gt scores S, dataset labels."""
    pick = P.argmax(1)
    got = S[np.arange(len(S)), pick]
    uds = sorted(set(ds))
    return float(np.mean([got[np.array(ds) == d].mean() for d in uds]) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--test-jsonl", required=True)
    ap.add_argument("--ref-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--balance", choices=["published", "natural"], default="published")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--last-k", type=int, default=3)
    ap.add_argument("--cluster-loss-weight", type=float, default=1.0)
    ap.add_argument("--sample-loss-weight", type=float, default=0.0)
    ap.add_argument("--n-clusters", type=int, default=8)
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--samples-per-dataset", type=int, default=1000)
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

    def table(recs):
        S = np.zeros((len(recs), M), dtype=np.float32)
        Q, D = [], []
        for i, r in enumerate(recs):
            Q.append(r["query"])
            D.append(r["dataset"])
            for j, m in enumerate(models):
                S[i, j] = r["records"].get(m, 0.0)
        return Q, S, D

    Qtr, Str, Dtr = table(tr)
    Qte, Ste, Dte = table(te)

    # --- stratified 90/10 train/val split (no test peeking) ---
    rng = np.random.RandomState(args.seed)
    idx_by_ds = {}
    for i, d in enumerate(Dtr):
        idx_by_ds.setdefault(d, []).append(i)
    tr_idx, va_idx = [], []
    for d, idxs in idx_by_ds.items():
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        nv = max(1, int(len(idxs) * args.val_frac))
        va_idx += idxs[:nv].tolist()
        tr_idx += idxs[nv:].tolist()
    tr_idx, va_idx = np.array(sorted(tr_idx)), np.array(sorted(va_idx))
    print(f"[+] train {len(tr_idx)}  val {len(va_idx)}  test {len(Qte)}  models {M}", flush=True)

    from transformers import AutoTokenizer, DebertaV2Model
    tokenizer = AutoTokenizer.from_pretrained("microsoft/mdeberta-v3-base", truncation_side="left", padding=True)
    encoder = DebertaV2Model.from_pretrained("microsoft/mdeberta-v3-base", dtype=torch.float32).to(device)
    # A10G 24GB cannot hold bs64 x len512 mdeberta fp32 activations; gradient
    # checkpointing is numerically identical (same loss/gradients), just slower.
    encoder.gradient_checkpointing_enable()

    # --- cluster ids on training questions (deviation: KMeans on CLS, no 5d t-SNE) ---
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import Normalizer
    H0 = embed_cls(encoder, tokenizer, [Qtr[i] for i in tr_idx], device)
    H0 = Normalizer("l2").fit_transform(H0)
    km = KMeans(n_clusters=args.n_clusters, n_init=10, random_state=args.seed).fit(H0)
    clus = km.labels_
    print(f"[+] cluster ids: {Counter(clus.tolist())}", flush=True)

    # --- build training index list (their per-dataset upsampling or natural) ---
    q_tr = [Qtr[i] for i in tr_idx]
    s_tr = Str[tr_idx]
    d_tr = [Dtr[i] for i in tr_idx]
    if args.balance == "published":
        sel = []
        for d in sorted(set(d_tr)):
            pos = [k for k, dd in enumerate(d_tr) if dd == d]
            reps = pos.copy()
            while len(reps) < args.samples_per_dataset:
                reps.extend(pos)
            sel += reps[:args.samples_per_dataset]
    else:
        sel = list(range(len(q_tr)))
    ds_train = QDataset([q_tr[k] for k in sel], s_tr[sel], clus[sel], tokenizer)
    print(f"[+] training pool {len(ds_train)} ({args.balance})", flush=True)

    router = RouterModule(encoder, hidden_state_dim=768, node_size=M, similarity_function="cos").to(device)
    opt = torch.optim.AdamW(router.parameters(), lr=args.lr)

    q_va = [Qtr[i] for i in va_idx]
    s_va = Str[va_idx]
    d_va = [Dtr[i] for i in va_idx]

    best_val, best_state, log = -1.0, None, []
    step = 0
    done = False
    while not done:
        loader = DataLoader(ds_train, batch_size=args.bs, shuffle=True)
        for enc, scores, cids in loader:
            router.train()
            opt.zero_grad()
            enc = {k: v.to(device) for k, v in enc.items()}
            scores = scores.to(device)
            cids = cids.to(device)
            x, hidden = router.forward(t=1, **enc)
            loss = router.compute_sample_llm_loss(x=x, index_true=scores, top_k=args.top_k, last_k=args.last_k)
            if args.cluster_loss_weight:
                loss = loss + args.cluster_loss_weight * router.compute_cluster_loss(hidden, cids, t=1, H=3)
            loss.backward()
            opt.step()
            step += 1
            if step % args.eval_steps == 0:
                Pva = score_split(router, tokenizer, q_va, device)
                mv = macro_avgacc(Pva, s_va, d_va)
                log.append({"step": step, "loss": float(loss.item()), "val_macro": mv})
                print(f"step {step:5d}  loss {loss.item():.4f}  val macro {mv:.2f}", flush=True)
                if mv > best_val:
                    best_val = mv
                    best_state = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
            if step >= args.steps:
                done = True
                break

    print(f"[+] best val macro {best_val:.2f}", flush=True)
    router.load_state_dict(best_state)
    Pte = score_split(router, tokenizer, Qte, device)
    mte = macro_avgacc(Pte, Ste, Dte)
    print(f"[+] TEST macro (lambda=0) {mte:.2f}", flush=True)

    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, p_te=Pte, models=np.array(models),
             val_macro=best_val, test_macro_l0=mte)
    with open(str(args.out_npz) + ".trainlog.json", "w") as f:
        json.dump({"args": vars(args), "log": log, "best_val": best_val, "test_macro_l0": mte}, f, indent=2)
    print(f"[+] wrote {args.out_npz}", flush=True)


if __name__ == "__main__":
    main()
