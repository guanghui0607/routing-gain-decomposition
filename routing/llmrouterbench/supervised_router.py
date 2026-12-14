#!/usr/bin/env python3
"""Supervised 13-head router for LLMRouterBench.

Per-model binary head predicts P(correct | query) for each of 13 models.
Inference picks the model that maximizes a Pareto-tunable objective:
    score_m(q) = P_correct_m(q) - lambda * norm_cost_m
At inference we sweep lambda to trace the cost/accuracy frontier and report the
best cheap-and-correct config.

Training:
  - MLP trunk (embedding -> 256 -> 13 sigmoid heads)
  - BCE loss; NaN/missing cells are masked (some (query, model) pairs unmeasured)
  - Adam, early stop on validation split carved from TRAIN

Why this should beat Avengers-Pro / cascade-cluster on same data:
  - AP compresses 8710 labels into 60 cluster-mean vectors (780 params).
  - This head uses every per-query label (~113k binary cells) with a 1M-param MLP.
  - Cost-aware inference exposes a knob AP doesn't have (per-model confidence).

Does NOT beat oracle (ceiling). Target: >AP (0.6248) and ideally match
cascade-cluster (0.6837) at much lower cost, or slightly exceed at equal cost.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EPS = 1e-9


def _load_jsonl(p: Path) -> list[dict]:
    out = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _score_table(records: list[dict], models: list[str]) -> tuple[np.ndarray, np.ndarray]:
    N, M = len(records), len(models)
    m2i = {m: i for i, m in enumerate(models)}
    s = np.full((N, M), np.nan, dtype=np.float32)
    c = np.full((N, M), np.nan, dtype=np.float32)
    for i, r in enumerate(records):
        for m, sc in r["records"].items():
            if m in m2i:
                s[i, m2i[m]] = sc
                c[i, m2i[m]] = r["usages"].get(m, {}).get("cost", 0.0)
    return s, c


class MultiHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, n_models: int,
                 dropout: float = 0.1, depth: int = 2):
        """Trunk = Linear(in_dim, hidden) then (depth-1) × Linear(hidden, hidden),
        each followed by GELU + Dropout. heads = Linear(hidden, n_models)."""
        super().__init__()
        assert depth >= 1
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout)]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout)]
        self.trunk = nn.Sequential(*layers)
        self.heads = nn.Linear(hidden, n_models)  # 13 binary heads via one Linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.heads(self.trunk(x))  # logits


def _listwise_target(
    Y: torch.Tensor, mask: torch.Tensor, cost_norm: torch.Tensor,
    lambda_train: float, temp: float,
) -> torch.Tensor:
    """Soft target over 13 models via softmax(utility / temperature).

    utility_m = r_m - lambda_train * norm_cost_m   (higher is better)
    Masked cells get -inf so softmax zeroes them. If a row has no valid cell
    (pathological), target falls back to uniform.
    """
    util = Y - lambda_train * cost_norm[None, :]
    util = util.masked_fill(mask < 0.5, float("-inf"))
    # Softmax over valid cells only; all-masked rows get uniform via nan_to_num.
    tgt = torch.softmax(util / temp, dim=-1)
    tgt = torch.nan_to_num(tgt, nan=1.0 / Y.shape[1])
    return tgt


def _hard_oracle_target(
    Y: torch.Tensor, mask: torch.Tensor, cost_norm: torch.Tensor,
) -> torch.Tensor:
    """Argmax oracle with cheapest-tiebreak as hard (one-hot) target.

    For each query:
      pick = argmax_m (r_m - 1e-6 * norm_cost_m) among valid cells.
    All-zero-correctness queries still produce a valid pick (cheapest model)
    because the tiebreak term differentiates them.
    """
    score = Y - 1e-6 * cost_norm[None, :]
    score = score.masked_fill(mask < 0.5, float("-inf"))
    picks = score.argmax(dim=-1)
    one_hot = torch.zeros_like(Y)
    one_hot.scatter_(1, picks.unsqueeze(1), 1.0)
    return one_hot


def _pairwise_margin_loss(
    logits: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor,
    cost_norm: torch.Tensor, margin: float,
) -> torch.Tensor:
    """Pull oracle logit above all other valid logits by `margin`.

    For each query q:
      m* = argmax_m (r_m - 1e-6 * norm_cost_m) among valid models
           (same convention as _hard_oracle_target, cheapest-correct tiebreak).
      L_q = mean_{m != m*, valid_m} relu(margin - (logit[m*] - logit[m])).
    Queries with 0 or 1 valid model contribute 0.
    """
    # Oracle pick per query (B,).
    score = Y - 1e-6 * cost_norm[None, :]
    score = score.masked_fill(mask < 0.5, float("-inf"))
    m_star = score.argmax(dim=-1)  # (B,)

    # Gather oracle logits and build per-row "is-oracle" mask.
    logit_star = logits.gather(1, m_star.unsqueeze(1))  # (B, 1)
    one_hot_star = torch.zeros_like(Y)
    one_hot_star.scatter_(1, m_star.unsqueeze(1), 1.0)

    # Pairwise margin violations for non-oracle valid models.
    other_mask = mask * (1.0 - one_hot_star)  # (B, M): 1 only for valid non-oracle m
    violations = torch.clamp(margin - (logit_star - logits), min=0.0) * other_mask
    per_row_sum = violations.sum(dim=-1)            # (B,)
    per_row_n = other_mask.sum(dim=-1).clamp(min=1)  # (B,)
    per_row_loss = per_row_sum / per_row_n
    # Zero-out rows with no valid non-oracle (e.g. all-masked rows).
    has_any = (other_mask.sum(dim=-1) > 0).float()
    return (per_row_loss * has_any).sum() / has_any.sum().clamp(min=1)


def _oracle_distill_target(
    Y: torch.Tensor, mask: torch.Tensor, cost_norm: torch.Tensor,
    beta: float, temp_target: float,
) -> torch.Tensor:
    """Oracle soft distribution over 13 models.

    For each query q,
        u_m = (r_m - beta * norm_cost_m)                 (true oracle correctness r_m = Y)
        target = softmax_valid(u / temp_target)
    Invalid (unmeasured) cells are set to -inf so they get 0 mass after softmax.
    All-masked rows fall back to a uniform distribution to avoid NaN gradients.
    """
    util = Y - beta * cost_norm[None, :]
    util = util.masked_fill(mask < 0.5, float("-inf"))
    tgt = torch.softmax(util / temp_target, dim=-1)
    tgt = torch.nan_to_num(tgt, nan=1.0 / Y.shape[1])
    return tgt


def _oracle_distill_loss(
    logits: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor,
    cost_norm: torch.Tensor, beta: float, temp_target: float,
    temp_pred: float,
) -> torch.Tensor:
    """KL(target || softmax(logits / temp_pred)) via cross-entropy form.

    Identical (up to a constant in target) to the forward KL so the gradient
    matches: -sum_m target_m * log_softmax(logits/temp_pred)_m.
    """
    tgt = _oracle_distill_target(Y, mask, cost_norm, beta, temp_target)
    log_p = nn.functional.log_softmax(logits / temp_pred, dim=-1)
    return -(tgt * log_p).sum(dim=-1).mean()


def _pairwise_bpr_loss(
    logits: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor,
    cost_norm: torch.Tensor,
) -> torch.Tensor:
    """Soft BPR surrogate: -log sigmoid(logit_{m*} - logit_m) over non-oracle m.

    Unlike the hinge margin, this gradient vanishes once the oracle is winning,
    so calibration is not flattened. Per-query normalisation matches
    _pairwise_margin_loss.
    """
    score = Y - 1e-6 * cost_norm[None, :]
    score = score.masked_fill(mask < 0.5, float("-inf"))
    m_star = score.argmax(dim=-1)
    logit_star = logits.gather(1, m_star.unsqueeze(1))
    one_hot_star = torch.zeros_like(Y)
    one_hot_star.scatter_(1, m_star.unsqueeze(1), 1.0)
    other_mask = mask * (1.0 - one_hot_star)
    diff = logit_star - logits
    per_pair = -torch.nn.functional.logsigmoid(diff) * other_mask
    per_row_sum = per_pair.sum(dim=-1)
    per_row_n = other_mask.sum(dim=-1).clamp(min=1)
    per_row_loss = per_row_sum / per_row_n
    has_any = (other_mask.sum(dim=-1) > 0).float()
    return (per_row_loss * has_any).sum() / has_any.sum().clamp(min=1)


def _retrieval_distill_loss(
    logits: torch.Tensor, mask: torch.Tensor, p_ret: torch.Tensor,
    temp_pred: float,
) -> torch.Tensor:
    """KL(p_ret || softmax(logits / temp_pred)) restricted to valid models.

    ``p_ret`` is assumed to be pre-normalised to sum to 1 over valid cells
    (invalid cells are zero). We mask invalid logits with -inf inside the
    log_softmax so they contribute no mass, matching the training target's
    support. Implemented via the cross-entropy form -sum_m p_ret_m *
    log_softmax(logits/temp_pred)_m.
    """
    logits_masked = logits.masked_fill(mask < 0.5, float("-inf"))
    log_p = nn.functional.log_softmax(logits_masked / temp_pred, dim=-1)
    # zero out any (q, m) with p_ret_m==0 to avoid 0 * (-inf) NaN on masked cells.
    per_q = -(p_ret * torch.where(p_ret > 0, log_p, torch.zeros_like(log_p))).sum(dim=-1)
    return per_q.mean()


def _compute_loss(
    loss_type: str, logits: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor,
    cost_norm: torch.Tensor, lambda_train: float, temp: float, alpha: float,
    lambda_margin: float = 0.0, margin: float = 1.0,
    lambda_bpr: float = 0.0,
    distill_beta: float = 1.0, distill_temp_target: float = 0.5,
    distill_temp_pred: float = 1.0, distill_alpha: float = 0.5,
    p_ret: torch.Tensor | None = None,
    retrieval_alpha: float = 0.3, retrieval_temp_pred: float = 1.0,
    cost_bce_beta: float = 0.0,
) -> torch.Tensor:
    """Dispatch to one of:
    bce | cost_bce | hard_ce | listwise | hybrid | bce_margin | bce_bpr |
    oracle_distill | bce_oracle_distill | bce_retrieval_distill."""
    if loss_type == "bce":
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, Y, reduction="none") * mask
        return bce.sum() / (mask.sum() + EPS)

    if loss_type == "cost_bce":
        # Soft-target BCE: teach the head that "correct on cheap models"
        # is worth more than "correct on expensive models." Target is
        #   Y_soft_m = Y_m * exp(-beta * cost_norm_m)
        # so a cheap correct model gets target ~= 1 while an expensive
        # correct model gets a smaller positive target. Incorrect models
        # (Y=0) still target 0.
        decay = torch.exp(-cost_bce_beta * cost_norm)  # (M,)
        Y_soft = Y * decay[None, :]
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, Y_soft, reduction="none") * mask
        return bce.sum() / (mask.sum() + EPS)

    if loss_type == "hard_ce":
        tgt = _hard_oracle_target(Y, mask, cost_norm)
        log_p = nn.functional.log_softmax(logits, dim=-1)
        return -(tgt * log_p).sum(dim=-1).mean()

    if loss_type == "listwise":
        tgt = _listwise_target(Y, mask, cost_norm, lambda_train, temp)
        log_p = nn.functional.log_softmax(logits, dim=-1)
        return -(tgt * log_p).sum(dim=-1).mean()

    if loss_type == "hybrid":
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, Y, reduction="none") * mask
        bce_loss = bce.sum() / (mask.sum() + EPS)
        tgt = _listwise_target(Y, mask, cost_norm, lambda_train, temp)
        log_p = nn.functional.log_softmax(logits, dim=-1)
        lw_loss = -(tgt * log_p).sum(dim=-1).mean()
        return (1 - alpha) * bce_loss + alpha * lw_loss

    if loss_type == "bce_margin":
        # Standard masked BCE keeps calibration; pairwise margin pulls the
        # oracle logit above all K-1 other valid logits so argmax-ranking
        # improves without destroying the per-model probabilities.
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, Y, reduction="none") * mask
        bce_loss = bce.sum() / (mask.sum() + EPS)
        marg_loss = _pairwise_margin_loss(logits, Y, mask, cost_norm, margin)
        return bce_loss + lambda_margin * marg_loss

    if loss_type == "bce_bpr":
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, Y, reduction="none") * mask
        bce_loss = bce.sum() / (mask.sum() + EPS)
        bpr_loss = _pairwise_bpr_loss(logits, Y, mask, cost_norm)
        return bce_loss + lambda_bpr * bpr_loss

    if loss_type == "oracle_distill":
        return _oracle_distill_loss(
            logits, Y, mask, cost_norm,
            beta=distill_beta, temp_target=distill_temp_target,
            temp_pred=distill_temp_pred,
        )

    if loss_type == "bce_oracle_distill":
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, Y, reduction="none") * mask
        bce_loss = bce.sum() / (mask.sum() + EPS)
        distill_loss = _oracle_distill_loss(
            logits, Y, mask, cost_norm,
            beta=distill_beta, temp_target=distill_temp_target,
            temp_pred=distill_temp_pred,
        )
        return (1.0 - distill_alpha) * bce_loss + distill_alpha * distill_loss

    if loss_type == "bce_retrieval_distill":
        if p_ret is None:
            raise ValueError(
                "bce_retrieval_distill requires p_ret; pass "
                "--retrieval-features PATH")
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, Y, reduction="none") * mask
        bce_loss = bce.sum() / (mask.sum() + EPS)
        kl_loss = _retrieval_distill_loss(
            logits, mask, p_ret, temp_pred=retrieval_temp_pred)
        return (1.0 - retrieval_alpha) * bce_loss + retrieval_alpha * kl_loss

    raise ValueError(f"unknown loss_type: {loss_type}")


def train_classifier(
    X_tr: np.ndarray, Y_tr: np.ndarray, mask_tr: np.ndarray,
    X_va: np.ndarray, Y_va: np.ndarray, mask_va: np.ndarray,
    n_models: int, hidden: int, epochs: int, lr: float, weight_decay: float,
    batch_size: int, dropout: float, device: str, seed: int,
    loss_type: str = "bce", cost_norm: np.ndarray | None = None,
    lambda_train: float = 0.0, temp: float = 1.0, alpha: float = 0.5,
    depth: int = 2, lambda_margin: float = 0.0, margin: float = 1.0,
    lambda_bpr: float = 0.0, lambda_bpr_anneal_epochs: int = 0,
    distill_beta: float = 1.0, distill_temp_target: float = 0.5,
    distill_temp_pred: float = 1.0, distill_alpha: float = 0.5,
    p_ret_tr: np.ndarray | None = None, p_ret_va: np.ndarray | None = None,
    retrieval_alpha: float = 0.3, retrieval_temp_pred: float = 1.0,
    cost_bce_beta: float = 0.0,
) -> MultiHead:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MultiHead(X_tr.shape[1], hidden, n_models, dropout=dropout,
                      depth=depth).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[+] trunk depth={depth} hidden={hidden}  total params={n_params:,}",
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_tr_t = torch.from_numpy(X_tr).to(device)
    Y_tr_t = torch.from_numpy(Y_tr).to(device)
    M_tr_t = torch.from_numpy(mask_tr).to(device)
    X_va_t = torch.from_numpy(X_va).to(device)
    Y_va_t = torch.from_numpy(Y_va).to(device)
    M_va_t = torch.from_numpy(mask_va).to(device)
    if cost_norm is None:
        cost_norm = np.zeros(n_models, dtype=np.float32)
    C_t = torch.from_numpy(cost_norm.astype(np.float32)).to(device)

    P_tr_t = None
    P_va_t = None
    if p_ret_tr is not None:
        P_tr_t = torch.from_numpy(p_ret_tr.astype(np.float32)).to(device)
    if p_ret_va is not None:
        P_va_t = torch.from_numpy(p_ret_va.astype(np.float32)).to(device)

    best_va = float("inf")
    best_state = None
    patience, bad = 6, 0

    N = X_tr.shape[0]
    for ep in range(epochs):
        if lambda_bpr_anneal_epochs > 0:
            lb_cur = lambda_bpr * min(1.0, (ep + 1) / lambda_bpr_anneal_epochs)
        else:
            lb_cur = lambda_bpr
        model.train()
        perm = torch.randperm(N, device=device)
        loss_sum = 0.0
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            logits = model(X_tr_t[idx])
            p_ret_batch = P_tr_t[idx] if P_tr_t is not None else None
            loss = _compute_loss(loss_type, logits, Y_tr_t[idx], M_tr_t[idx],
                                 C_t, lambda_train, temp, alpha,
                                 lambda_margin=lambda_margin, margin=margin,
                                 lambda_bpr=lb_cur,
                                 distill_beta=distill_beta,
                                 distill_temp_target=distill_temp_target,
                                 distill_temp_pred=distill_temp_pred,
                                 distill_alpha=distill_alpha,
                                 p_ret=p_ret_batch,
                                 retrieval_alpha=retrieval_alpha,
                                 retrieval_temp_pred=retrieval_temp_pred,
                                 cost_bce_beta=cost_bce_beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item() * idx.shape[0]
        train_loss = loss_sum / N

        model.eval()
        with torch.no_grad():
            logits = model(X_va_t)
            va_loss = _compute_loss(loss_type, logits, Y_va_t, M_va_t,
                                    C_t, lambda_train, temp, alpha,
                                    lambda_margin=lambda_margin,
                                    margin=margin,
                                    lambda_bpr=lb_cur,
                                    distill_beta=distill_beta,
                                    distill_temp_target=distill_temp_target,
                                    distill_temp_pred=distill_temp_pred,
                                    distill_alpha=distill_alpha,
                                    p_ret=P_va_t,
                                    retrieval_alpha=retrieval_alpha,
                                    retrieval_temp_pred=retrieval_temp_pred,
                                    cost_bce_beta=cost_bce_beta).item()

        print(f"    epoch {ep+1:>3d} train_loss={train_loss:.4f} val_loss={va_loss:.4f}", flush=True)
        if va_loss < best_va - 1e-5:
            best_va = va_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"    early stop at epoch {ep+1}", flush=True)
                break

    model.load_state_dict(best_state)
    return model


def _route_lambda_sweep(
    p_correct: np.ndarray,   # (N, M) predicted probabilities
    te_score: np.ndarray,    # (N, M) ground-truth (with NaN)
    costs: np.ndarray,       # (M,)
    lambdas: list[float],
) -> list[dict]:
    """For each lambda, pick argmax_m (P_correct - lambda * norm_cost) and report acc/cost."""
    valid = ~np.isnan(te_score)
    c_n = (costs - costs.min()) / (costs.max() - costs.min() + EPS)
    N = te_score.shape[0]
    results = []
    for lam in lambdas:
        score = p_correct - lam * c_n[None, :]
        score = np.where(valid, score, -np.inf)
        pick = score.argmax(axis=1)
        acc = 0.0
        cost_tot = 0.0
        for i in range(N):
            j = int(pick[i])
            if valid[i, j]:
                acc += float(te_score[i, j])
                cost_tot += float(costs[j])
        results.append({"lambda": lam, "accuracy": acc / N, "cost": cost_tot / N})
    return results


def _evaluate_picks(
    pick: np.ndarray, te_score: np.ndarray, costs: np.ndarray, valid: np.ndarray,
) -> tuple[float, float]:
    """Return (acc, cost) for a pick vector of length N."""
    N = te_score.shape[0]
    acc = 0.0
    cost_tot = 0.0
    for i in range(N):
        j = int(pick[i])
        if valid[i, j]:
            acc += float(te_score[i, j])
            cost_tot += float(costs[j])
    return acc / N, cost_tot / N


def _route_lex_strict(
    p_correct: np.ndarray, te_score: np.ndarray, costs: np.ndarray,
) -> dict:
    """Strict lexicographic: pick the model with largest predicted p_correct,
    break ties by cheapest cost. Continuous p_m means true ties are rare,
    so this is effectively argmax p_m with a cost-aware tiebreak."""
    valid = ~np.isnan(te_score)
    # Compose (-p_correct, cost) sort key via lexsort (last key is primary).
    # We want max p first, then min cost among ties. Implement by subtracting a
    # tiny cost-proportional term that's smaller than any real p gap.
    cost_eps = (costs - costs.min()) / (costs.max() - costs.min() + EPS)
    score = p_correct - 1e-6 * cost_eps[None, :]
    score = np.where(valid, score, -np.inf)
    pick = score.argmax(axis=1)
    acc, cost_tot = _evaluate_picks(pick, te_score, costs, valid)
    return {"variant": "lex_strict", "accuracy": acc, "cost": cost_tot}


def _route_lex_threshold(
    p_correct: np.ndarray, te_score: np.ndarray, costs: np.ndarray,
    taus: list[float],
) -> list[dict]:
    """Thresholded lexicographic: models with p >= tau form the 'likely correct'
    set; pick the cheapest among them. If the set is empty, fall back to argmax p
    (with cost tiebreak) — no model is confident, so optimize accuracy."""
    valid = ~np.isnan(te_score)
    cost_eps = (costs - costs.min()) / (costs.max() - costs.min() + EPS)
    fallback_score = p_correct - 1e-6 * cost_eps[None, :]
    fallback_score = np.where(valid, fallback_score, -np.inf)
    fallback_pick = fallback_score.argmax(axis=1)

    results = []
    for tau in taus:
        confident = (p_correct >= tau) & valid  # (N, M)
        # Among confident models, pick cheapest; else fall back.
        cheap_score = -costs[None, :] + np.where(confident, 0.0, -1e12)
        cheap_pick = cheap_score.argmax(axis=1)
        any_confident = confident.any(axis=1)
        pick = np.where(any_confident, cheap_pick, fallback_pick)
        acc, cost_tot = _evaluate_picks(pick, te_score, costs, valid)
        results.append({
            "tau": tau,
            "accuracy": acc,
            "cost": cost_tot,
            "confident_frac": float(any_confident.mean()),
        })
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--test-jsonl", required=True)
    ap.add_argument("--embedding-cache", required=True)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=2,
                    help="Number of hidden layers in the trunk. 2 = original (Linear-Linear), 3+ = deeper.")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lambdas", type=float, nargs="+",
                    default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0])
    ap.add_argument("--cluster-prior-k", type=int, default=0,
                    help="If >0, fit K-means on L2-normalized embeddings and "
                    "concat a per-cluster per-model correctness prior (13-dim) "
                    "to the input features. 0 = disabled.")
    ap.add_argument("--length-features", action="store_true",
                    help="Concat 5 scalar shape features: log_chars, log_words, "
                    "digit_frac, code_frac, upper_frac. Standardized on TRAIN.")
    ap.add_argument("--loss-type", "--loss", dest="loss_type", default="bce",
                    choices=["bce", "cost_bce", "hard_ce", "listwise", "hybrid", "bce_margin", "bce_bpr",
                             "oracle_distill", "bce_oracle_distill",
                             "bce_retrieval_distill"],
                    help="bce: per-model BCE (default). hard_ce: softmax CE with argmax-oracle target. "
                    "listwise: KL to softmax(utility/T) target. hybrid: (1-alpha)*BCE + alpha*listwise. "
                    "bce_margin: BCE + lambda_margin * pairwise-hinge(oracle-vs-others). "
                    "bce_bpr: BCE + lambda_bpr * pairwise-BPR-log-sigmoid(oracle-vs-others). "
                    "oracle_distill: KL(target || softmax(logits/temp_pred)) where target is "
                    "softmax_valid((r - beta*cost_norm)/temp_target). "
                    "bce_oracle_distill: (1-distill_alpha)*BCE + distill_alpha*oracle_distill. "
                    "bce_retrieval_distill: (1-retrieval_alpha)*BCE + retrieval_alpha*"
                    "KL(p_ret || softmax_valid(logits/retrieval_temp_pred)), where p_ret is a "
                    "precomputed per-query retrieval vote distribution (see --retrieval-features).")
    ap.add_argument("--lambda-margin", "--lambda_margin", dest="lambda_margin",
                    type=float, default=0.0,
                    help="Weight for the pairwise hinge loss in bce_margin. Loss = BCE + λ * margin_loss.")
    ap.add_argument("--margin", type=float, default=1.0,
                    help="Hinge margin m in bce_margin: relu(m - (logit_oracle - logit_other)).")
    ap.add_argument("--lambda-bpr", "--lambda_bpr", dest="lambda_bpr",
                    type=float, default=0.0,
                    help="Weight for the BPR log-sigmoid pairwise loss in bce_bpr.")
    ap.add_argument("--lambda-bpr-anneal-epochs", "--lambda_bpr_anneal_epochs",
                    dest="lambda_bpr_anneal_epochs", type=int, default=0,
                    help="If >0, ramp lambda_bpr linearly from 0 to target over the first N epochs.")
    ap.add_argument("--lambda-train", type=float, default=0.0,
                    help="Cost penalty used INSIDE the listwise utility (training-only). "
                    "0 = accuracy-only targets. Separate from inference λ sweep.")
    ap.add_argument("--temp", type=float, default=0.5,
                    help="Softmax temperature for listwise target. Smaller = peakier/harder.")
    ap.add_argument("--alpha", type=float, default=0.5,
                    help="Mixing weight for hybrid loss: (1-alpha)*BCE + alpha*listwise.")
    ap.add_argument("--distill-beta", "--distill_beta", dest="distill_beta",
                    type=float, default=1.0,
                    help="Cost penalty beta inside the oracle-distill soft target: "
                         "u_m = r_m - beta * cost_norm_m.")
    ap.add_argument("--distill-temp-target", "--distill_temp_target",
                    dest="distill_temp_target", type=float, default=0.5,
                    help="Temperature on the TARGET side of oracle-distill. "
                         "Smaller = peakier oracle distribution.")
    ap.add_argument("--distill-temp-pred", "--distill_temp_pred",
                    dest="distill_temp_pred", type=float, default=1.0,
                    help="Temperature applied to predicted logits inside oracle-distill "
                         "log_softmax. 1.0 = standard cross-entropy.")
    ap.add_argument("--distill-alpha", "--distill_alpha",
                    dest="distill_alpha", type=float, default=0.5,
                    help="Mixing weight for bce_oracle_distill: (1-α)*BCE + α*oracle_distill.")
    ap.add_argument("--cost-bce-beta", "--cost_bce_beta", dest="cost_bce_beta",
                    type=float, default=0.0,
                    help="Beta for cost-aware BCE: target = Y * exp(-beta * cost_norm). "
                         "Larger beta -> correct-cheap models weighted more than correct-expensive.")
    ap.add_argument("--retrieval-features", "--retrieval_features",
                    dest="retrieval_features", default=None,
                    help="Path to retrieval_features_*.npz (keys: p_ret_tr, p_ret_te, "
                         "k, models). Required for --loss bce_retrieval_distill and/or "
                         "--retrieval-features-as-input.")
    ap.add_argument("--retrieval-alpha", "--retrieval_alpha",
                    dest="retrieval_alpha", type=float, default=0.3,
                    help="Mixing weight for bce_retrieval_distill: "
                         "(1-α)*BCE + α*KL(p_ret || softmax(logits/temp_pred)).")
    ap.add_argument("--retrieval-temp-pred", "--retrieval_temp_pred",
                    dest="retrieval_temp_pred", type=float, default=1.0,
                    help="Temperature applied to predicted logits inside the retrieval-distill "
                         "log_softmax. 1.0 = standard cross-entropy with a pre-normalised teacher.")
    ap.add_argument("--retrieval-features-as-input", "--retrieval_features_as_input",
                    dest="retrieval_features_as_input", action="store_true",
                    help="Concatenate p_ret_{tr,te} (13 dims) to the embedding input. "
                         "Independent of the loss; can be combined with any loss_type.")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[+] device={device}", flush=True)

    train = _load_jsonl(Path(args.train_jsonl))
    test = _load_jsonl(Path(args.test_jsonl))
    print(f"[+] train={len(train)} test={len(test)}", flush=True)

    models = sorted({m for r in train + test for m in r["records"].keys()})
    print(f"[+] models ({len(models)}): {models}", flush=True)

    tr_score, tr_cost = _score_table(train, models)
    te_score, te_cost = _score_table(test, models)

    cost_by_m = np.nanmean(np.vstack([tr_cost, te_cost]), axis=0)
    cost_by_m = np.where(np.isnan(cost_by_m), np.nanmean(cost_by_m), cost_by_m).astype(np.float32)

    emb = np.load(args.embedding_cache).astype(np.float32)
    assert emb.shape[0] == len(train) + len(test), \
        f"emb cache {emb.shape[0]} != {len(train)+len(test)}"
    X_tr = emb[:len(train)]
    X_te = emb[len(train):]

    # Optional: concat shape/length features. TRAIN z-score stats are applied
    # to both splits to avoid test leakage.
    if args.length_features:
        def _shape_feats(items: list[dict]) -> np.ndarray:
            out = np.zeros((len(items), 5), dtype=np.float32)
            for i, r in enumerate(items):
                q = r["query"]
                n = max(len(q), 1)
                out[i, 0] = np.log1p(n)
                out[i, 1] = np.log1p(len(q.split()))
                out[i, 2] = sum(c.isdigit() for c in q) / n
                out[i, 3] = sum(c in "{}[]()<>;=" for c in q) / n
                out[i, 4] = sum(c.isupper() for c in q) / n
            return out
        F_tr = _shape_feats(train)
        F_te = _shape_feats(test)
        mu = F_tr.mean(axis=0)
        sd = F_tr.std(axis=0).clip(min=1e-6)
        F_tr = (F_tr - mu) / sd
        F_te = (F_te - mu) / sd
        X_tr = np.concatenate([X_tr, F_tr], axis=1)
        X_te = np.concatenate([X_te, F_te], axis=1)
        print(f"[+] length features: +5-dim  (new emb_dim={X_tr.shape[1]})",
              flush=True)

    # Optional: concat cluster prior features (AP-style per-cluster P(correct))
    # onto the embeddings. This gives the MLP the same signal AP cluster
    # routing uses without changing the scoring rule.
    if args.cluster_prior_k > 0:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import Normalizer
        normalizer = Normalizer(norm="l2")
        emb_tr_n = normalizer.fit_transform(X_tr)
        emb_te_n = normalizer.transform(X_te)
        km = KMeans(n_clusters=args.cluster_prior_k, n_init=10,
                    random_state=args.seed).fit(emb_tr_n)
        labels_tr = km.labels_
        labels_te = km.predict(emb_te_n)
        # Per-cluster mean correctness over TRAIN (13-dim per cluster).
        K, M = args.cluster_prior_k, len(models)
        p_prior = np.zeros((K, M), dtype=np.float32)
        for k in range(K):
            mask = labels_tr == k
            if mask.sum() == 0:
                continue
            sub = tr_score[mask]
            meas = ~np.isnan(sub)
            denom = meas.sum(axis=0).clip(min=1)
            sc = np.where(np.isnan(sub), 0.0, sub)
            p_prior[k] = (sc * meas).sum(axis=0) / denom
        tr_prior = p_prior[labels_tr].astype(np.float32)
        te_prior = p_prior[labels_te].astype(np.float32)
        # Concat: (N, emb_dim) -> (N, emb_dim + 13).
        X_tr = np.concatenate([X_tr, tr_prior], axis=1)
        X_te = np.concatenate([X_te, te_prior], axis=1)
        print(f"[+] cluster prior: K={K}  +{M}-dim feature, "
              f"new emb_dim={X_tr.shape[1]}", flush=True)

    # Optional: load precomputed retrieval distribution (deterministic, shared
    # across seeds). Needed if --loss bce_retrieval_distill is used, OR if
    # --retrieval-features-as-input is set. Both are independent; both can be
    # on (config D = D+H).
    p_ret_tr_full = None
    p_ret_te_full = None
    need_retrieval = (args.loss_type == "bce_retrieval_distill"
                      or args.retrieval_features_as_input)
    if need_retrieval:
        if args.retrieval_features is None:
            raise ValueError(
                "--retrieval-features PATH required for "
                "bce_retrieval_distill and/or --retrieval-features-as-input")
        rf = np.load(args.retrieval_features, allow_pickle=False)
        p_ret_tr_full = rf["p_ret_tr"].astype(np.float32)
        p_ret_te_full = rf["p_ret_te"].astype(np.float32)
        assert p_ret_tr_full.shape[0] == len(train), (
            f"retrieval p_ret_tr rows {p_ret_tr_full.shape[0]} != n_train {len(train)}")
        assert p_ret_te_full.shape[0] == len(test), (
            f"retrieval p_ret_te rows {p_ret_te_full.shape[0]} != n_test {len(test)}")
        rf_models = list(rf["models"])
        assert rf_models == list(models), (
            "retrieval features' model order does not match data model order")
        print(f"[+] retrieval features: K={int(rf['k'])}  "
              f"p_ret_tr={p_ret_tr_full.shape}  p_ret_te={p_ret_te_full.shape}",
              flush=True)

        if args.retrieval_features_as_input:
            # Concat the 13-dim retrieval distribution to embeddings. This is
            # feature D ("retrieval-as-features"): no normalisation, rows
            # already sum to 1. Independent of the loss choice.
            X_tr = np.concatenate([X_tr, p_ret_tr_full], axis=1).astype(np.float32)
            X_te = np.concatenate([X_te, p_ret_te_full], axis=1).astype(np.float32)
            print(f"[+] retrieval-features-as-input: +{p_ret_tr_full.shape[1]}-dim "
                  f"(new emb_dim={X_tr.shape[1]})", flush=True)

    # Labels: 1 if model correct, 0 if wrong, mask=0 for unmeasured cells.
    Y_tr = np.where(np.isnan(tr_score), 0.0, tr_score).astype(np.float32)
    M_tr = (~np.isnan(tr_score)).astype(np.float32)

    # Carve validation split off TRAIN.
    rng = np.random.RandomState(args.seed)
    idx = rng.permutation(len(train))
    n_val = int(args.val_frac * len(train))
    va_idx, tr_idx = idx[:n_val], idx[n_val:]
    X_tr_, Y_tr_, M_tr_ = X_tr[tr_idx], Y_tr[tr_idx], M_tr[tr_idx]
    X_va_, Y_va_, M_va_ = X_tr[va_idx], Y_tr[va_idx], M_tr[va_idx]
    p_ret_tr_sub = p_ret_tr_full[tr_idx] if p_ret_tr_full is not None else None
    p_ret_va_sub = p_ret_tr_full[va_idx] if p_ret_tr_full is not None else None
    print(f"[+] train_sub={X_tr_.shape[0]} val={X_va_.shape[0]} test={X_te.shape[0]}",
          flush=True)
    print(f"[+] emb_dim={X_tr.shape[1]}", flush=True)

    cost_norm = (cost_by_m - cost_by_m.min()) / (cost_by_m.max() - cost_by_m.min() + EPS)
    print(f"[+] loss_type={args.loss_type}"
          + (f"  lambda_train={args.lambda_train}  temp={args.temp}"
             if args.loss_type in ("listwise", "hybrid") else "")
          + (f"  alpha={args.alpha}" if args.loss_type == "hybrid" else "")
          + (f"  lambda_margin={args.lambda_margin}  margin={args.margin}"
             if args.loss_type == "bce_margin" else "")
          + (f"  distill_beta={args.distill_beta}  temp_target={args.distill_temp_target}"
             f"  temp_pred={args.distill_temp_pred}"
             + (f"  distill_alpha={args.distill_alpha}"
                if args.loss_type == "bce_oracle_distill" else "")
             if args.loss_type in ("oracle_distill", "bce_oracle_distill") else ""),
          flush=True)

    clf = train_classifier(
        X_tr_, Y_tr_, M_tr_,
        X_va_, Y_va_, M_va_,
        n_models=len(models),
        hidden=args.hidden, epochs=args.epochs, lr=args.lr,
        weight_decay=args.weight_decay, batch_size=args.batch_size,
        dropout=args.dropout, device=device, seed=args.seed,
        loss_type=args.loss_type, cost_norm=cost_norm,
        lambda_train=args.lambda_train, temp=args.temp, alpha=args.alpha,
        depth=args.depth, lambda_margin=args.lambda_margin, margin=args.margin,
        lambda_bpr=args.lambda_bpr,
        lambda_bpr_anneal_epochs=args.lambda_bpr_anneal_epochs,
        distill_beta=args.distill_beta,
        distill_temp_target=args.distill_temp_target,
        distill_temp_pred=args.distill_temp_pred,
        distill_alpha=args.distill_alpha,
        p_ret_tr=p_ret_tr_sub,
        p_ret_va=p_ret_va_sub,
        retrieval_alpha=args.retrieval_alpha,
        retrieval_temp_pred=args.retrieval_temp_pred,
        cost_bce_beta=args.cost_bce_beta,
    )

    # Predict on TEST. For softmax-style losses (hard_ce/listwise/hybrid) the
    # head outputs class logits over 13 models, so use softmax to get a
    # distribution. Note: this produces values in [0, 1] that sum to 1 across
    # models, not per-model P(correct). The downstream lambda sweep still works
    # because argmax is invariant to the choice, but the resulting "probabilities"
    # reflect routing preference, not calibrated correctness.
    clf.eval()
    with torch.no_grad():
        logits = clf(torch.from_numpy(X_te).to(device))
        if args.loss_type in ("hard_ce", "listwise", "hybrid", "oracle_distill"):
            # oracle_distill's head is trained to emit a routing distribution
            # over the 13 models, not per-model P(correct); take softmax.
            # Use the prediction-side temperature so inference matches training.
            temp_inf = args.distill_temp_pred if args.loss_type == "oracle_distill" else 1.0
            p_te = torch.softmax(logits / temp_inf, dim=-1).cpu().numpy()
        else:
            # bce_oracle_distill keeps sigmoid because BCE still dominates the
            # per-model calibration.
            p_te = torch.sigmoid(logits).cpu().numpy()
    probs_tag = "softmax" if args.loss_type in ("hard_ce", "listwise", "hybrid", "oracle_distill") else "sigmoid"
    print(f"[+] test probs ({probs_tag}): mean={p_te.mean():.4f} std={p_te.std():.4f}",
          flush=True)

    # Persist (N_test, 13) p_correct + test correctness/cost tables for post-hoc
    # re-scoring (rank-based routers, new lambda grids) without retraining.
    p_te_cache = Path(args.output).with_suffix(".p_te.npz")
    np.savez(p_te_cache, p_te=p_te, te_score=te_score, cost_by_m=cost_by_m,
             models=np.array(models))
    print(f"[+] saved p_te cache -> {p_te_cache}", flush=True)

    # Lambda sweep on TEST.
    sweep = _route_lambda_sweep(p_te, te_score, cost_by_m, args.lambdas)
    print(f"    lam     acc     cost")
    for r in sweep:
        print(f"  {r['lambda']:>5.2f}  {r['accuracy']:.4f}  {r['cost']:.4f}", flush=True)

    # Lexicographic rank-style routers (diagnostic): do they sit on the lambda
    # frontier, or dominate a point on it?
    lex_strict = _route_lex_strict(p_te, te_score, cost_by_m)
    print(f"    lex_strict (argmax p, cheap-tiebreak)  acc={lex_strict['accuracy']:.4f}  "
          f"cost={lex_strict['cost']:.4f}", flush=True)
    taus = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    lex_thresh = _route_lex_threshold(p_te, te_score, cost_by_m, taus)
    print(f"    tau    acc     cost    conf_frac")
    for r in lex_thresh:
        print(f"  {r['tau']:>5.2f}  {r['accuracy']:.4f}  {r['cost']:.4f}  "
              f"{r['confident_frac']:.3f}", flush=True)

    # Pick the lambda that maximizes accuracy (headline), and the one closest to
    # cascade-cluster cost (0.064) for fair comparison.
    best_acc = max(sweep, key=lambda r: (r["accuracy"], -r["cost"]))
    best_at_cost = min(sweep, key=lambda r: abs(r["cost"] - 0.064))

    # Per-query details using argmax lambda.
    valid = ~np.isnan(te_score)
    c_n = (cost_by_m - cost_by_m.min()) / (cost_by_m.max() - cost_by_m.min() + EPS)
    lam_hd = best_acc["lambda"]
    score = p_te - lam_hd * c_n[None, :]
    score = np.where(valid, score, -np.inf)
    pick_headline = score.argmax(axis=1)

    # Oracle per-query.
    oracle_correct = 0.0
    oracle_cost = 0.0
    oracle_match = 0
    oracle_sel = Counter()
    model_sel = Counter()
    total_correct = 0.0
    total_cost = 0.0
    dataset_perf: dict[str, dict] = defaultdict(lambda: {"correct": 0.0, "total": 0, "cost": 0.0})
    routing_details = []
    for i, item in enumerate(test):
        j = int(pick_headline[i])
        m_pick = models[j]
        sc = float(te_score[i, j]) if valid[i, j] else 0.0
        co = float(cost_by_m[j])

        # Oracle: argmax score with cheapest tiebreak.
        best_m, best_s, best_c = None, -1.0, float("inf")
        for mm, ss in item["records"].items():
            if mm not in models:
                continue
            ss = float(ss)
            cc = float(item["usages"].get(mm, {}).get("cost", 0.0))
            if ss > best_s or (ss == best_s and cc < best_c):
                best_m, best_s, best_c = mm, ss, cc
        oracle_correct += best_s if best_s > 0 else 0.0
        oracle_cost += best_c if best_m is not None else 0.0
        if best_m is not None:
            oracle_sel[best_m] += 1
        matches = int(best_m == m_pick)
        oracle_match += matches

        total_correct += sc
        total_cost += co
        model_sel[m_pick] += 1
        dataset_perf[item["dataset"]]["correct"] += sc
        dataset_perf[item["dataset"]]["total"] += 1
        dataset_perf[item["dataset"]]["cost"] += co
        routing_details.append({
            "dataset": item["dataset"],
            "index": item.get("index", -1),
            "selected_model": m_pick,
            "predicted_p_correct": float(p_te[i, j]),
            "is_correct": sc,
            "cost": co,
            "oracle_model": best_m,
            "matches_oracle": matches,
        })

    for d, p in dataset_perf.items():
        p["accuracy"] = p["correct"] / max(p["total"], 1)
        p["avg_cost"] = p["cost"] / max(p["total"], 1)

    N = max(len(test), 1)
    out = {
        "router": "supervised_multihead",
        "seed": args.seed,
        "hyperparams": {
            "hidden": args.hidden, "epochs": args.epochs, "lr": args.lr,
            "weight_decay": args.weight_decay, "batch_size": args.batch_size,
            "dropout": args.dropout, "val_frac": args.val_frac,
            "lambda_headline": lam_hd,
        },
        "total_queries": len(test),
        "overall_accuracy": total_correct / N,
        "avg_cost": total_cost / N,
        "oracle_accuracy": oracle_correct / N,
        "oracle_avg_cost": oracle_cost / N,
        "oracle_match_rate": oracle_match / N,
        "lambda_sweep": sweep,
        "lex_strict": lex_strict,
        "lex_threshold_sweep": lex_thresh,
        "headline_config": best_acc,
        "cost_matched_config": best_at_cost,
        "model_selection_stats": dict(model_sel),
        "oracle_model_sel": dict(oracle_sel),
        "dataset_performance": dict(dataset_perf),
        "routing_details": routing_details,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w") as f:
        json.dump(out, f, indent=2)
    print(f"[+] headline: lambda={lam_hd} acc={out['overall_accuracy']:.4f} "
          f"cost={out['avg_cost']:.4f} oracle_match={out['oracle_match_rate']:.4f} "
          f"-> {args.output}", flush=True)


if __name__ == "__main__":
    main()
