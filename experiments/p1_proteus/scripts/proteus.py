#!/usr/bin/env python3
"""Unofficial reimplementation of PROTEUS (Bhatti et al., arXiv 2601.19402v3), scored under the
paper's matched-budget decomposition (a reviewer). No official code exists.

From the paper (Sec. 2.2-3.1), implemented as written:
  * DeBERTa-v3-small encoder -> 2-layer MLP -> 256-d z.
  * Performance head: shared linear layer z -> K sigmoid correctness probabilities p_i(x).
  * Policy: 2-layer MLP (256 hidden) on [z, tau, lambda] with a lambda gate -> Beta(alpha, beta)
    over the quality preference mu in [0,1] (softplus).
  * Routing score (eq. 2): s_i = p_i(x) + mu*b_i - (1-mu)^gamma * c_i, m* = argmax s_i, with
    learned per-model b_i and learned gamma in [2, 8].
  * Dual variable (eq. 3): lambda <- [lambda + 0.4 (tau - batch accuracy)]_+, updated every 5 batches.
  * Reward (eq. 4): w_q(tau) y - w_c(tau) c_hat + lambda (y - tau), with w_q = e^{2 tau_n},
    w_c = e^{2(1 - tau_n)}, costs normalized to [0, 1].
  * PPO, batch 32, 10K steps, AdamW lr 3e-4, grad clip 1.0, sessions with a fixed tau.
  * Inference: lambda fixed at 1.0, the policy responds to tau.

Choices the paper leaves open (disclosed in the README):
  * Training is two-stage. The encoder, MLP and performance head are trained by masked BCE on train
    correctness, then frozen, and PPO trains the policy on the frozen z and p(x).
  * b_i is fixed to model i's train accuracy ("systematic model strengths independent of query").
    Learning it by a relaxation of the reward made it a second cost term (v1, discarded). gamma is learned
    by a softmax relaxation (T = 0.05) of eq. 2 against the same reward, because it enters only through
    an argmax.
  * c_i in eq. 2 is the min-max normalized model-level train-mean cost (the paper gives no scale).
  * tau range. The paper's [0.85, 0.91] / [0.85, 0.95] lie on its own accuracy scale (RB oracle 91.4).
    Here tau spans the band this router can attain, i.e. validation accuracy at mu = 0 and at mu = 1, as the
    paper's own targets do (RB [0.85, 0.91] against its 90.1). v1 used [cheapest model, oracle], which is
    unattainable at the top. v2 used [cheapest, best single], where cheap routing already met most
    targets, so lambda stayed at 0 and mu collapsed to ~0.05.
  * mu at inference is the Beta mean.
  * No truncation: queries longer than 512 DeBERTa tokens are chunked and mean-pooled over all
    tokens (no cross-chunk attention), and chunked queries are counted.

Scoring: for a grid of tau, the test routing decisions give router operating points (model-level
cost, macro accuracy). The residual vs the train-selected per-task policy (TPOL) is read on the exact
mixing hull at each point's cost, exactly as in decomp/exact_hull_decomp.py, both at the raw points
and with the router's own points hulled (symmetric).

Run on EC2 (GPU).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
ROUTING = REPO / "routing" / "llmrouterbench"
sys.path.insert(0, str(ROUTING / "decomp"))
sys.path.insert(0, str(ROUTING))
from pareto_macro import _load_jsonl  # noqa: E402
from exact_hull_decomp import sweep_exact, upper_hull, hull_at, macro  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "seed_split_hull", REPO / "experiments/p1_seed_split_hull/scripts/seed_split_hull.py")
SSH = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SSH)

ENC = "microsoft/deberta-v3-small"
MAX_CHUNK = 512


# ---------------------------------------------------------------- data
def load_texts(pool, sprout_prompts):
    if pool == "SPROUT":
        return [json.loads(l)["prompt"] for l in open(sprout_prompts)]
    d = ROUTING / SSH.POOLS[pool]["split_dir"]
    return [r["query"] for r in _load_jsonl(d / "train.jsonl") + _load_jsonl(d / "test.jsonl")]


def tokenize(texts, tok):
    chunks, n_tok = [], []
    for t in texts:
        ids = tok(t, add_special_tokens=True)["input_ids"]
        n_tok.append(len(ids))
        chunks.append([ids[i:i + MAX_CHUNK] for i in range(0, len(ids), MAX_CHUNK)])
    n_tok = np.asarray(n_tok)
    nc = np.array([len(c) for c in chunks])
    info = dict(truncation="none", max_chunk=MAX_CHUNK, n_queries=int(len(n_tok)),
                n_chunked_queries=int((nc > 1).sum()), max_chunks=int(nc.max()),
                tok_p50=float(np.median(n_tok)), tok_max=int(n_tok.max()))
    return chunks, n_tok, info


class Encoder(nn.Module):
    def __init__(self, K):
        super().__init__()
        from transformers import AutoModel
        self.bb = AutoModel.from_pretrained(ENC)
        h = self.bb.config.hidden_size
        self.proj = nn.Sequential(nn.Linear(h, 256), nn.GELU(), nn.Linear(256, 256))
        self.perf = nn.Linear(256, K)

    def pooled(self, chunks_of, n_tok_of, pad_id, device):
        """Exact token-mean over all chunks of each query in the batch."""
        flat, owner = [], []
        for q, cs in enumerate(chunks_of):
            for c in cs:
                flat.append(c)
                owner.append(q)
        L = max(len(c) for c in flat)
        ids = torch.full((len(flat), L), pad_id, dtype=torch.long)
        msk = torch.zeros((len(flat), L), dtype=torch.long)
        for i, c in enumerate(flat):
            ids[i, :len(c)] = torch.tensor(c)
            msk[i, :len(c)] = 1
        ids, msk = ids.to(device), msk.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = self.bb(input_ids=ids, attention_mask=msk).last_hidden_state
        s = (hs.float() * msk.unsqueeze(-1).float()).sum(1)
        out = torch.zeros((len(chunks_of), s.shape[1]), device=device)
        out.index_add_(0, torch.tensor(owner, device=device), s)
        return out / torch.tensor(n_tok_of, device=device, dtype=torch.float32).unsqueeze(1)

    def forward(self, chunks_of, n_tok_of, pad_id, device):
        z = self.proj(self.pooled(chunks_of, n_tok_of, pad_id, device))
        return z, self.perf(z)


def masked_bce(logit, y, m):
    return (nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none") * m).sum() / (m.sum() + 1e-8)


MAX_CHUNKS_MB = 24   # sequences of <= 512 tokens per forward (DeBERTa uses eager attention)


def chunk_microbatches(idx, chunks, cap=MAX_CHUNKS_MB):
    """Split idx into groups whose total chunk count is <= cap (a single long query may exceed it
    and then forms its own group, processed chunk-batched in one forward)."""
    out, cur, n = [], [], 0
    for i in idx:
        c = len(chunks[i])
        if cur and n + c > cap:
            out.append(cur)
            cur, n = [], 0
        cur.append(i)
        n += c
    if cur:
        out.append(cur)
    return out


def batches_by_tokens(idx, n_tok, chunks=None, cap=48):
    """Inference batches: sorted by length, <= cap chunks per forward."""
    order = sorted(idx, key=lambda i: n_tok[i])
    return chunk_microbatches(order, chunks, cap)


def stage1(enc, chunks, n_tok, Y, V, ti, vi, args, device, pad_id):
    opt = torch.optim.AdamW([{"params": enc.bb.parameters(), "lr": args.enc_lr},
                             {"params": list(enc.proj.parameters()) + list(enc.perf.parameters()),
                              "lr": args.lr}], weight_decay=0.01)
    hist, best, best_state, bad = [], float("inf"), None, 0
    for ep in range(args.stage1_epochs):
        enc.train()
        order = np.random.permutation(len(ti))
        for k in range(0, len(ti), 32):
            sl = ti[order[k:k + 32]]
            denom = float(V[sl].sum()) + 1e-8
            opt.zero_grad()
            # micro-batches of <= MAX_CHUNKS_MB chunks; summed loss / step denominator = exact batch gradient
            for mb in chunk_microbatches(sl, chunks):
                _, logit = enc([chunks[i] for i in mb], [n_tok[i] for i in mb], pad_id, device)
                loss = (nn.functional.binary_cross_entropy_with_logits(
                    logit, Y[mb].to(device), reduction="none") * V[mb].to(device)).sum() / denom
                loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            if args.smoke and k > 32 * 20:
                break
        lv = float(masked_bce(infer(enc, chunks, n_tok, vi, device, pad_id)[1], Y[vi], V[vi]))
        hist.append({"epoch": ep, "val_bce": lv})
        print(f"  stage1 ep{ep} val_bce={lv:.4f}", flush=True)
        no_es = getattr(args, "stage1_no_early_stop", False)   # diagnostic: train all epochs, keep the LAST state
        if no_es or lv < best - 1e-5:
            best, bad = min(best, lv), 0
            best_state = {k: v.detach().clone().cpu() for k, v in enc.state_dict().items()}
        else:
            bad += 1
            if bad >= 1:
                break
        if args.smoke:
            break
    enc.load_state_dict(best_state)
    return hist


@torch.no_grad()
def infer(enc, chunks, n_tok, idx, device, pad_id):
    enc.eval()
    Z = torch.zeros((len(idx), 256))
    Lg = None
    pos = {int(i): k for k, i in enumerate(idx)}
    for mb in batches_by_tokens(list(idx), n_tok, chunks):
        z, lg = enc([chunks[i] for i in mb], [n_tok[i] for i in mb], pad_id, device)
        if Lg is None:
            Lg = torch.zeros((len(idx), lg.shape[1]))
        rows = [pos[int(i)] for i in mb]
        Z[rows] = z.float().cpu()
        Lg[rows] = lg.float().cpu()
    return Z, Lg


# ---------------------------------------------------------------- policy
class Policy(nn.Module):
    def __init__(self, K):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(256 + 2, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.gate = nn.Linear(1, 256)                      # lambda gate on the trunk
        self.ab = nn.Linear(256, 2)
        self.v = nn.Linear(256, 1)
        self.register_buffer("b", torch.zeros(K))          # per-model quality boost (set from train accuracy)
        self.g_raw = nn.Parameter(torch.tensor(-0.4055))   # gamma = 2 + 6 sigmoid(g_raw) -> 3.0

    def gamma(self):
        return 2.0 + 6.0 * torch.sigmoid(self.g_raw)

    tau_lo, tau_hi, tau_norm, lam_log = 0.0, 1.0, False, False

    def _inputs(self, tau, lam):
        t = (tau - self.tau_lo) / max(1e-8, self.tau_hi - self.tau_lo) if self.tau_norm else tau
        l = torch.log1p(lam) if self.lam_log else lam
        return t, l

    def forward(self, z, tau, lam):
        t, l = self._inputs(tau, lam)
        x = torch.cat([z, t.unsqueeze(1), l.unsqueeze(1)], 1)
        h = self.trunk(x) * torch.sigmoid(self.gate(l.unsqueeze(1)))
        ab = nn.functional.softplus(self.ab(h)) + 1.0
        return ab[:, 0], ab[:, 1], self.v(h).squeeze(1)

    def scores(self, p, mu, c):
        return p + mu.unsqueeze(1) * self.b - (1 - mu).unsqueeze(1).clamp(min=1e-6) ** self.gamma() * c


def stage2(pol, Z, P, Ytr, c_hat, tau_lo, tau_hi, args, device):
    opt = torch.optim.AdamW(pol.parameters(), lr=args.lr)
    N = len(Z)
    lam, tau, hist = 0.0, None, []
    acc_buf = []
    steps = 300 if args.smoke else args.steps
    for step in range(steps):
        if step % args.session == 0:
            tau = float(np.random.uniform(tau_lo, tau_hi))
        tn = (tau - tau_lo) / max(1e-8, tau_hi - tau_lo)
        wq, wc = float(np.exp(2 * tn)), float(np.exp(2 * (1 - tn)))
        sl = np.random.randint(0, N, size=32)
        z, p, y = Z[sl].to(device), P[sl].to(device), Ytr[sl].to(device)
        T = torch.full((32,), tau, device=device)
        Lm = torch.full((32,), lam, device=device)
        with torch.no_grad():
            a, b, v = pol(z, T, Lm)
            dist = torch.distributions.Beta(a, b)
            mu = dist.sample().clamp(1e-4, 1 - 1e-4)
            logp_old = dist.log_prob(mu)
            pick = pol.scores(p, mu, c_hat).argmax(1)
            yc = y[torch.arange(32), pick]
            r = wq * yc - wc * c_hat[pick] + lam * (yc - tau)
            adv = r - v
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        for _ in range(args.ppo_epochs):
            a, b, v = pol(z, T, Lm)
            dist = torch.distributions.Beta(a, b)
            ratio = torch.exp(dist.log_prob(mu) - logp_old)
            l_pi = -torch.min(ratio * adv, ratio.clamp(1 - 0.2, 1 + 0.2) * adv).mean()
            l_v = ((v - r) ** 2).mean()
            # gamma: softmax relaxation of eq. 2 against the per-model reward (b is a fixed prior)
            R = wq * y - wc * c_hat.unsqueeze(0) + lam * (y - tau)
            w = torch.softmax(pol.scores(p, mu, c_hat) / 0.05, 1)
            l_bg = -(w * R).sum(1).mean()
            loss = l_pi + 0.5 * l_v - 0.01 * dist.entropy().mean() + l_bg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
        acc_buf.append(float(yc.mean()))
        if (step + 1) % 5 == 0:
            lam = max(0.0, lam + 0.4 * (tau - float(np.mean(acc_buf))))
            if args.lam_clip > 0:
                lam = min(lam, args.lam_clip)
            acc_buf = []
        if step % 1000 == 0:
            hist.append(dict(step=step, tau=tau, lam=lam, batch_acc=float(yc.mean()),
                             mu_mean=float(mu.mean()), gamma=float(pol.gamma())))
            print(f"  ppo step {step} tau={tau:.3f} lam={lam:.3f} acc={float(yc.mean()):.3f} "
                  f"mu={float(mu.mean()):.3f} gamma={float(pol.gamma()):.2f}", flush=True)
    return hist


# ---------------------------------------------------------------- scoring
def hulls(C, Ctr, ds, dtr, cost):
    """BS, TPOL, TASKORC, ORC hulls on the exact breakpoint enumeration (exact_hull_decomp)."""
    N, M = C.shape
    uds = sorted(set(ds))
    n_d = {d: int((ds == d).sum()) for d in uds}
    D = len(uds)
    tp, tk = [], []
    for d in uds:
        mtr, mte = dtr == d, ds == d
        w = D * n_d[d] / N
        ev = C[mte].mean(0)
        tp.append(dict(ds=d, k=n_d[d], w=w, ev=ev, sel=Ctr[mtr].mean(0) if mtr.sum() else ev))
        tk.append(dict(ds=d, k=n_d[d], w=w, ev=ev, sel=ev))
    keys = {}
    for i in range(N):
        keys.setdefault((ds[i], C[i].tobytes()), []).append(i)
    orc = [dict(ds=d, k=len(ix), w=D * n_d[d] / N, ev=C[ix[0]], sel=C[ix[0]])
           for (d, _), ix in keys.items()]
    bs = [(float(cost[j]), macro(C[:, j], ds, uds)) for j in range(M)]
    return dict(
        BS=upper_hull(bs + [(0.0, 0.0)]),
        TPOL=upper_hull(sweep_exact(tp, cost, n_d, uds, N)[0] + bs),
        TASK=upper_hull(sweep_exact(tk, cost, n_d, uds, N)[0] + bs),
        ORC=upper_hull(sweep_exact(orc, cost, n_d, uds, N)[0] + bs)), uds


def decompose_points(points, H):
    """points: [(cost, macro)]. Returns rows at points with gain >= 1pp over the BS hull."""
    Hr = upper_hull(points)
    rows, seen = [], set()
    for c, a in points:
        bs = hull_at(H["BS"], c)
        if a - bs < 1.0:
            continue
        key = (round(c, 6), round(a, 3))
        if key in seen:
            continue
        seen.add(key)
        tp = hull_at(H["TPOL"], c)
        rows.append(dict(cost=c, acc=a, gain=a - bs, resid=a - tp,
                         resid_rhull=max(hull_at(Hr, c), a) - tp,
                         room=hull_at(H["ORC"], c) - hull_at(H["TASK"], c)))
    return rows


def summarize(rows):
    if not rows:
        return None
    R = lambda k: float(np.median([r[k] for r in rows]))
    return dict(n_points=len(rows), resid=R("resid"), resid_rhull=R("resid_rhull"),
                gain=R("gain"), room=R("room"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["RB", "SPROUT"], required=True)
    ap.add_argument("--split-seed", type=int, required=True, help="1001..1008 as seed_split_hull; 42 = committed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sprout-prompts", default=str(REPO / "experiments/p1_proteus/data/sprout_prompts.jsonl"))
    ap.add_argument("--stage1-epochs", type=int, default=3)
    ap.add_argument("--enc-lr", type=float, default=2e-5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--session", type=int, default=50)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--n-tau", type=int, default=60)
    ap.add_argument("--tau-input", choices=["raw", "norm"], default="raw",
                    help="policy sees tau raw or min-max normalized to the training range (unstated in the paper)")
    ap.add_argument("--lam-input", choices=["raw", "log1p"], default="raw")
    ap.add_argument("--lam-clip", type=float, default=0.0, help="upper bound on lambda (0 = none)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"
    t0 = time.time()

    from transformers import AutoTokenizer
    pool = SSH.load_pool(args.pool)
    texts = load_texts(args.pool, args.sprout_prompts)
    n = len(texts)
    assert n == len(pool["labels"]), (n, len(pool["labels"]))
    tok = AutoTokenizer.from_pretrained(ENC)
    chunks, n_tok, tokinfo = tokenize(texts, tok)
    print(json.dumps(tokinfo), flush=True)

    tf = pool["n_train"] / n
    if args.split_seed == 42:
        tr, te = np.arange(pool["n_train"]), np.arange(pool["n_train"], n)
    else:
        tr, te = SSH.stratified_split(pool["labels"], tf, args.split_seed)
    labels = pool["labels"]
    a_tr, a_va = SSH.stratified_split(labels[tr], 0.85, args.seed)
    ti, vi = tr[a_tr], tr[a_va]

    C = np.nan_to_num(pool["scores"], nan=0.0).astype(np.float32)
    Y, V = torch.tensor(C), torch.tensor(pool["valid"].astype(np.float32))
    cost = np.asarray(pool["costs"], float)
    K = C.shape[1]

    enc = Encoder(K).to(device)
    pad_id = tok.pad_token_id
    h1 = stage1(enc, chunks, n_tok, Y, V, ti, vi, args, device, pad_id)
    t1 = time.time()
    Z_all, L_all = infer(enc, chunks, n_tok, np.arange(n), device, pad_id)
    P_all = torch.sigmoid(L_all)
    del enc
    torch.cuda.empty_cache()

    c_hat = torch.tensor((cost - cost.min()) / (cost.max() - cost.min()), dtype=torch.float32, device=device)
    Ytr = Y[ti]
    acc_m = Ytr.mean(0).numpy()
    pol = Policy(K).to(device)
    pol.b.copy_(torch.tensor(acc_m, dtype=torch.float32))
    # tau range = what this router can attain: validation accuracy at mu = 0 and at mu = 1
    # (the paper's targets lie inside its router's attainable band, e.g. RB [0.85, 0.91] vs 90.1)
    with torch.no_grad():
        Pv, Yv = P_all[vi].to(device), Y[vi].to(device)
        def acc_at(m):
            mu = torch.full((len(vi),), m, device=device)
            pick = pol.scores(Pv, mu, c_hat).argmax(1)
            return float(Yv[torch.arange(len(vi)), pick].mean())
        tau_lo, tau_hi = acc_at(1e-4), acc_at(1 - 1e-4)
    if tau_hi - tau_lo < 0.01:
        tau_hi = tau_lo + 0.01
    print(f"  tau range (attainable on val) [{tau_lo:.3f}, {tau_hi:.3f}]", flush=True)
    pol.tau_lo, pol.tau_hi = tau_lo, tau_hi
    pol.tau_norm, pol.lam_log = args.tau_input == "norm", args.lam_input == "log1p"
    h2 = stage2(pol, Z_all[ti], P_all[ti], Ytr, c_hat, tau_lo, tau_hi, args, device)
    t2 = time.time()

    # inference over a tau grid, lambda = 1
    pol.eval()
    Zte, Pte = Z_all[te].to(device), P_all[te].to(device)
    ds_te, ds_tr = labels[te], labels[tr]
    Cte, Ctr = C[te], C[tr]
    uds = sorted(set(ds_te))
    points, per_tau = [], []
    with torch.no_grad():
        for tau in np.linspace(tau_lo, tau_hi, args.n_tau):
            T = torch.full((len(te),), float(tau), device=device)
            Lm = torch.ones(len(te), device=device)
            a, b, _ = pol(Zte, T, Lm)
            mu = a / (a + b)
            pick = pol.scores(Pte, mu, c_hat).argmax(1).cpu().numpy()
            c_star = float(cost[pick].mean())
            acc = macro(Cte[np.arange(len(te)), pick], ds_te, uds)
            micro = float(Cte[np.arange(len(te)), pick].mean() * 100)
            points.append((c_star, acc))
            per_tau.append(dict(tau=float(tau), cost=c_star, macro=acc, micro=micro,
                                mu_mean=float(mu.mean())))
    taus = np.array([r["tau"] for r in per_tau])
    mus = np.array([r["mu_mean"] for r in per_tau])
    tau_mu_corr = float(np.corrcoef(taus, mus)[0, 1]) if mus.std() > 1e-9 else 0.0
    n_distinct = len({(round(c, 6), round(a, 3)) for c, a in points})
    H, _ = hulls(Cte, Ctr, ds_te, ds_tr, cost)
    rows = decompose_points(points, H)
    summary = summarize(rows)
    best_single = max(macro(Cte[:, j], ds_te, uds) for j in range(K))
    oracle = macro(Cte.max(1), ds_te, uds)

    out = dict(
        method="PROTEUS (unofficial reimplementation)", pool=args.pool, split_seed=args.split_seed,
        seed=args.seed, config=vars(args), tokenization=tokinfo, train_fraction=tf,
        n_train=int(len(tr)), n_test=int(len(te)), tau_range=[tau_lo, tau_hi],
        stage1=h1, ppo=h2, learned=dict(b_fixed_train_acc=pol.b.detach().cpu().tolist(), gamma=float(pol.gamma())),
        per_tau=per_tau, rows=rows, summary=summary,
        diagnostics=dict(tau_mu_corr=tau_mu_corr, mu_range=[float(mus.min()), float(mus.max())],
                         n_distinct_points=n_distinct, policy_collapsed=bool(mus.max() - mus.min() < 0.05)),
        reference=dict(best_single_macro=best_single, oracle_macro=oracle,
                       max_macro=max(p[1] for p in points)),
        timings=dict(stage1_s=t1 - t0, ppo_s=t2 - t1, total_s=time.time() - t0),
        environment=dict(python=sys.version.split()[0], platform=platform.platform(),
                         torch=torch.__version__, gpu=torch.cuda.get_device_name(0)))
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    tag = f"proteus{args.tag}_{args.pool}_split_{args.split_seed}_seed_{args.seed}"
    (od / f"{tag}.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(od / f"{tag}.npz", test_indices=te, P_test=P_all[te].numpy(),
                        Z_test=Z_all[te].numpy())
    s = summary
    print(f"[{tag}] " + (f"resid {s['resid']:+.3f} rhull {s['resid_rhull']:+.3f} gain {s['gain']:+.2f} "
                         f"room {s['room']:.2f} n={s['n_points']}" if s else "no retained point")
          + f" | mu {mus.min():.2f}-{mus.max():.2f} corr {tau_mu_corr:+.2f} pts {n_distinct}"
          + f" | max macro {out['reference']['max_macro']:.2f} best-single {best_single:.2f} "
            f"oracle {oracle:.2f} | {(time.time()-t0)/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
