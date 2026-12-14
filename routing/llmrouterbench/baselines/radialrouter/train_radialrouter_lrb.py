#!/usr/bin/env python3
"""RadialRouter (arXiv:2506.03880) under the paper's matched protocol: LRB pool,
seed-42 70/30 split, macro AvgAcc ruler.

Three independent reviewer reports listed RadialRouter as a missing baseline. It
is a structured query-model interaction router -- exactly the architecture
family the plateau claim is about -- so "we expect it behaves like RouterDC"
would not settle it. This runs it.

FAITHFUL parts (their Sec. 4.4 Implementation Details and Algorithm 1):
  - mDeBERTaV3-base as the language encoder E(x); CLS state as query embedding
  - RadialFormer: T=6 layers, 768-dim hidden, 4 heads x 32 dim. Per layer,
    verbatim from their Algorithm 1:
      satellite i: C_i^t = [s_i^{t-1}; m_i; r^{t-1}]
                   s_i^t = LayerNorm(ReLU(MHAttn(s_i^{t-1}, C_i^t)))
      relay:       r^t   = LayerNorm(ReLU(MHAttn(r^{t-1}, [r^{t-1}; S^t])))
    Satellites initialise from trainable per-model embeddings m_i, relay from q.
  - scoring MLP with hidden dim 128 on the final satellite states s_i^T
  - loss = KL(p || q), q from the exponent of the true scores (their Eq. 4),
    plus a query-query contrastive loss over query clusters, weight lambda=0.5
  - AdamW, lr 5e-5, batch 64, seed 42

HONEST DEVIATIONS (recorded in the appendix, never silent):
  1. Their "maximum training epoch is 1000" is over RouterBench's smaller
     per-scenario training sets; on LRB's 8710 train rows that is ~136k steps.
     We cap at --steps (default 3000, the upper end of the RouterDC grid this
     paper already runs) and select the checkpoint on a 10% validation carve-out
     of OUR train half. Test is never used to select.
  2. Query clusters for the contrastive term: their text does not fix the
     clustering, so we use KMeans(8) on L2-normed encoder CLS states -- the same
     choice already documented for RouterDC's cluster term.
  3. Their scenarios set alpha in {0, 0.02, 0.1} to trade cost against accuracy.
     We do not use alpha: this paper's ruler sweeps its own lambda grid over
     model-level costs, so cost enters through the shared hull accounting.
     Supervision targets correctness, i.e. their alpha=0 "Performance First".

Output: p_te npz (test-query x M scores) for eval_protocol.py.
"""
import argparse
import json
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

EPS = 1e-9


def setup_seed(s):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    np.random.seed(s)
    random.seed(s)
    torch.backends.cudnn.deterministic = True


def load_jsonl(p):
    out = []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


class QDS(Dataset):
    def __init__(self, rows, models):
        self.rows, self.models = rows, models

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        y = np.array([float(r["records"][m]) for m in self.models], dtype=np.float32)
        return r["query"], y, i


def collate(batch, tok, max_len):
    enc = tok([b[0] for b in batch], padding=True, truncation=True,
              max_length=max_len, return_tensors="pt")
    y = torch.tensor(np.stack([b[1] for b in batch]))
    idx = torch.tensor([b[2] for b in batch])
    return enc, y, idx


class RadialFormer(nn.Module):
    """Their Algorithm 1, T layers deep."""

    def __init__(self, d=768, T=6, heads=4, head_dim=32):
        super().__init__()
        self.T, self.h, self.hd = T, heads, head_dim
        inner = heads * head_dim
        mk = lambda f: nn.ModuleList(f() for _ in range(T))
        self.sat_q = mk(lambda: nn.Linear(d, inner))
        self.sat_kv = mk(lambda: nn.Linear(d, 2 * inner))
        self.sat_o = mk(lambda: nn.Linear(inner, d))
        self.rel_q = mk(lambda: nn.Linear(d, inner))
        self.rel_kv = mk(lambda: nn.Linear(d, 2 * inner))
        self.rel_o = mk(lambda: nn.Linear(inner, d))
        self.sat_ln = mk(lambda: nn.LayerNorm(d))
        self.rel_ln = mk(lambda: nn.LayerNorm(d))

    def _attn(self, q, kv, ql, kvl, ol):
        Q = ql(q)
        K, V = kvl(kv).chunk(2, dim=-1)
        sp = lambda t: t.view(*t.shape[:-1], self.h, self.hd)
        Q, K, V = sp(Q), sp(K), sp(V)
        att = torch.einsum('...hd,...lhd->...hl', Q, K) / (self.hd ** 0.5)
        out = torch.einsum('...hl,...lhd->...hd', att.softmax(-1), V)
        return ol(out.reshape(*out.shape[:-2], self.h * self.hd))

    def forward(self, q, m):
        B, n = q.shape[0], m.shape[0]
        M = m.unsqueeze(0).expand(B, n, -1)
        s, r = M, q                                   # s^0 <- m_i, r^0 <- q
        for t in range(self.T):
            C = torch.stack([s, M, r.unsqueeze(1).expand(B, n, -1)], dim=2)
            s = self.sat_ln[t](F.relu(
                self._attn(s, C, self.sat_q[t], self.sat_kv[t], self.sat_o[t])))
            # The relay attends as a single query vector: pass r with batch dims
            # (B,) only, so _attn's ellipsis binds (B,) on both sides and the
            # context axis l = 1 + n. Giving it a length-1 sequence axis instead
            # makes the ellipses (B,1) vs (B,) and einsum broadcasts batch
            # against context.
            Cr = torch.cat([r.unsqueeze(1), s], dim=1)
            r = self.rel_ln[t](F.relu(self._attn(
                r, Cr, self.rel_q[t], self.rel_kv[t], self.rel_o[t])))
        return s


class RadialRouter(nn.Module):
    def __init__(self, encoder, n_models, d=768, T=6, heads=4, head_dim=32,
                 mlp_hidden=128):
        super().__init__()
        self.enc = encoder
        self.m = nn.Parameter(torch.randn(n_models, d) * 0.02)
        self.rf = RadialFormer(d, T, heads, head_dim)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_hidden), nn.ReLU(),
                                 nn.Linear(mlp_hidden, 1))

    def forward(self, enc_in):
        h = self.enc(**enc_in).last_hidden_state[:, 0]
        return self.mlp(self.rf(h, self.m)).squeeze(-1), h


def qq_contrastive(h, cl, tau=0.1):
    """Same-cluster queries pull together (their query-query contrastive term)."""
    h = F.normalize(h, dim=-1)
    sim = h @ h.t() / tau
    eye = torch.eye(len(cl), device=h.device)
    same = (cl.unsqueeze(0) == cl.unsqueeze(1)).float() * (1 - eye)
    if same.sum() == 0:
        return h.new_zeros(())
    sim = sim - sim.max(dim=-1, keepdim=True).values.detach()
    logp = sim - torch.log((sim.exp() * (1 - eye)).sum(-1, keepdim=True) + EPS)
    return -(same * logp).sum() / (same.sum() + EPS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--test-jsonl", required=True)
    ap.add_argument("--ref-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--encoder", default="microsoft/mdeberta-v3-base")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=32)
    ap.add_argument("--mlp-hidden", type=int, default=128)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--clusters", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    setup_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    models = [str(x) for x in np.load(a.ref_npz, allow_pickle=True)["models"]]
    tr_rows, te_rows = load_jsonl(a.train_jsonl), load_jsonl(a.test_jsonl)
    print(f"[i] {len(tr_rows)} train / {len(te_rows)} test / {len(models)} models",
          flush=True)

    tok = AutoTokenizer.from_pretrained(a.encoder)
    # dtype pinned: transformers>=5 loads at the checkpoint's dtype, and
    # mdeberta-v3-base ships fp16 weights, which then mismatch the fp32
    # RadialFormer. Their setup trains full precision on one A100, so fp32 is
    # the faithful choice, not a convenience cast.
    enc = AutoModel.from_pretrained(a.encoder, dtype=torch.float32)
    # Their batch 64 x max_len 512 through DeBERTa's disentangled attention needs
    # more than an L40S's 45GB (they train on an 80GB A100). Trade compute for
    # memory rather than shrinking the batch or the context: activation
    # checkpointing is exactly what the RouterDC run under this same protocol
    # does, so the two heavy baselines stay comparable and no input is truncated
    # beyond their own 512 limit.
    enc.gradient_checkpointing_enable()
    net = RadialRouter(enc, len(models), enc.config.hidden_size, a.layers,
                       a.heads, a.head_dim, a.mlp_hidden).to(dev)

    rng = np.random.RandomState(a.seed)
    perm = rng.permutation(len(tr_rows))
    nval = int(len(tr_rows) * a.val_frac)
    val_rows = [tr_rows[i] for i in perm[:nval]]
    fit_rows = [tr_rows[i] for i in perm[nval:]]

    print("[i] clustering train queries for the contrastive term", flush=True)
    net.eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(fit_rows), 128):
            b = tok([r["query"] for r in fit_rows[i:i + 128]], padding=True,
                    truncation=True, max_length=a.max_len,
                    return_tensors="pt").to(dev)
            embs.append(net.enc(**b).last_hidden_state[:, 0].float().cpu().numpy())
    E = np.concatenate(embs)
    E /= (np.linalg.norm(E, axis=1, keepdims=True) + EPS)
    cl_t = torch.tensor(KMeans(a.clusters, n_init=10,
                               random_state=a.seed).fit_predict(E), device=dev)

    def mk(rows, shuffle):
        return DataLoader(QDS(rows, models), batch_size=a.batch, shuffle=shuffle,
                          collate_fn=lambda b: collate(b, tok, a.max_len),
                          drop_last=shuffle)

    fit_dl, val_dl, te_dl = mk(fit_rows, True), mk(val_rows, False), mk(te_rows, False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)

    def predict(dl):
        net.eval()
        out = []
        with torch.no_grad():
            for b, y, idx in dl:
                sc, _ = net({k: v.to(dev) for k, v in b.items()})
                out.append(sc.float().cpu().numpy())
        return np.concatenate(out)

    Yval = np.stack([[float(r["records"][m]) for m in models] for r in val_rows])
    dsval = np.array([r["dataset"] for r in val_rows])

    def val_macro():
        P = predict(val_dl)
        got = Yval[np.arange(len(Yval)), P.argmax(1)]
        return float(np.mean([got[dsval == d].mean()
                              for d in np.unique(dsval)]) * 100)

    best, best_state, step = -1e9, None, 0
    print(f"[i] training up to {a.steps} steps", flush=True)
    while step < a.steps:
        net.train()
        for b, y, idx in fit_dl:
            if step >= a.steps:
                break
            sc, h = net({k: v.to(dev) for k, v in b.items()})
            l_kl = F.kl_div(F.log_softmax(sc, -1), F.softmax(y.to(dev), -1),
                            reduction="batchmean")
            l_qq = qq_contrastive(h, cl_t[idx.to(dev)])
            loss = l_kl + a.lam * l_qq
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % a.eval_every == 0:
                v = val_macro()
                print(f"  step {step:>5} kl {l_kl.item():.4f} "
                      f"qq {l_qq.item():.4f} val_macro {v:.2f}", flush=True)
                if v > best:
                    best = v
                    best_state = {k: t.detach().cpu().clone()
                                  for k, t in net.state_dict().items()}
                    # Score the test half and write the npz on every validation
                    # improvement, not only at the end. The step cap is a
                    # deviation from their 1000-epoch schedule, so the cap has to
                    # be a reported number rather than a silent one: writing as
                    # we go means the shipped npz always states the step it was
                    # selected at, and a run stopped early yields the
                    # best-on-val checkpoint reached rather than nothing.
                    np.savez(a.out_npz, p_te=predict(te_dl),
                             models=np.array(models), val_macro=np.array(best),
                             steps=np.array(step), step_cap=np.array(a.steps))
                    print(f"    -> wrote {a.out_npz} @ step {step}", flush=True)
                net.train()
    if best_state is not None:
        net.load_state_dict(best_state)
    print(f"[=] best val_macro {best:.2f}", flush=True)

    P_te = predict(te_dl)
    np.savez(a.out_npz, p_te=P_te, models=np.array(models),
             val_macro=np.array(best), steps=np.array(step))
    print(f"[+] wrote {a.out_npz}  p_te {P_te.shape}", flush=True)


if __name__ == "__main__":
    main()
