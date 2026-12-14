"""Source-aligned PROTEUS components; NOT an official implementation.

Documented equations/defaults: arXiv:2601.19402v3, sections 2--3.1.
The paper does not specify how gradients update b/gamma through argmax.
The reward-relaxation update below is therefore an explicit implementation
choice, not something claimed to be reproduced from the source.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os

import numpy as np
import torch
from torch import nn


@dataclass
class Config:
    steps: int = 10000
    batch_size: int = 32
    lr: float = 3e-4
    dual_lr: float = 0.4
    dual_every: int = 5
    inference_lambda: float = 1.0
    grad_clip: float = 1.0
    # All entries below are unreported implementation choices.
    session_batches: int = 50
    ppo_epochs: int = 4
    ppo_clip: float = 0.2
    entropy_weight: float = 0.01
    critic_weight: float = 0.5
    cost_ema_decay: float = 0.95
    cost_percentile_low: float = 5.0
    cost_percentile_high: float = 95.0
    score_temperature: float = 0.05
    score_loss_weight: float = 1.0
    initial_gamma: float = 3.0
    validation_every: int = 250
    # 0 = unbounded dual (paper default). A cap keeps lambda inside the range the
    # policy sees at inference when targets are hard to meet on this substrate.
    dual_max: float = 0.0
    # Eq. 3/4 write p_{m*}(x), the head's correctness probability; "outcome" uses labels.
    reward_signal: str = "outcome"
    # "full": b and gamma both follow the full-reward surrogate (earlier runs). "quality": b follows
    # the quality term only (the paper calls b a per-model quality boost), gamma the full reward.
    boost_objective: str = "full"
    # Eq. 4 EMA percentile bounds over "selected" action costs (earlier runs; collapses once the
    # policy concentrates on one model) or over all "candidates" in the batch.
    cost_ema_source: str = "selected"

    def __post_init__(self):
        if self.steps < 1 or self.batch_size < 2 or self.dual_every < 1:
            raise ValueError("Invalid training dimensions")
        if self.session_batches < 1 or self.ppo_epochs < 1 or self.validation_every < 1:
            raise ValueError("Invalid update schedule")
        if self.session_batches % self.dual_every:
            raise ValueError("Sessions must end on a dual-update boundary")
        if self.lr <= 0 or self.dual_lr <= 0 or self.score_temperature <= 0:
            raise ValueError("Learning rates and temperature must be positive")
        if not 0 <= self.cost_ema_decay < 1:
            raise ValueError("EMA decay must lie in [0,1)")
        if not 0 <= self.cost_percentile_low < self.cost_percentile_high <= 100:
            raise ValueError("Invalid percentile bounds")
        if not 2 < self.initial_gamma < 8:
            raise ValueError("Initial gamma must lie strictly inside (2,8)")
        if self.cost_ema_source not in ("selected", "candidates"):
            raise ValueError("cost_ema_source must be selected or candidates")
        if self.boost_objective not in ("full", "quality"):
            raise ValueError("boost_objective must be full or quality")
        if self.reward_signal not in ("outcome", "predicted"):
            raise ValueError("reward_signal must be outcome or predicted")

    def to_dict(self):
        return asdict(self)


class PercentileEMA:
    """Online, percentile-bound cost normalization for Eq. 4 only.

    Initialization uses training costs. Subsequent updates use selected training
    action costs. Decay, percentiles, and this sampling choice are unreported by
    PROTEUS and must accompany results. Evaluation never updates these bounds.
    """
    def __init__(self, decay=0.95, low=5.0, high=95.0):
        if not 0 <= decay < 1 or not 0 <= low < high <= 100:
            raise ValueError("Invalid EMA settings")
        self.decay, self.low, self.high = decay, low, high
        self.lower = self.upper = None
        self.updates = 0

    def update(self, costs):
        x = np.asarray(costs, dtype=float)
        if x.size == 0 or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("Training costs must be finite and nonnegative")
        lo, hi = np.percentile(x, [self.low, self.high])
        if self.lower is None:
            self.lower, self.upper = float(lo), float(hi)
        else:
            self.lower = self.decay*self.lower + (1-self.decay)*float(lo)
            self.upper = self.decay*self.upper + (1-self.decay)*float(hi)
        self.updates += 1

    def normalize(self, costs):
        if self.lower is None:
            raise RuntimeError("Initialize EMA on training costs before use")
        span = max(self.upper-self.lower, 1e-12)
        if torch.is_tensor(costs):
            return ((costs-self.lower)/span).clamp(0, 1)
        return np.clip((np.asarray(costs)-self.lower)/span, 0, 1)

    def state_dict(self):
        return {k: getattr(self, k) for k in
                ("decay", "low", "high", "lower", "upper", "updates")}

    def load_state_dict(self, state):
        for k in ("decay", "low", "high", "lower", "upper", "updates"):
            setattr(self, k, state[k])


class Policy(nn.Module):
    def __init__(self, n_models, input_dim=256, initial_gamma=3.0):
        super().__init__()
        if not 2 < initial_gamma < 8:
            raise ValueError("gamma must initialize in (2,8)")
        self.trunk = nn.Sequential(
            nn.Linear(input_dim+2, 256), nn.GELU(),
            nn.Linear(256, 256), nn.GELU(),
        )
        # Gate form is not specified in the paper.
        self.gate = nn.Linear(1, 256)
        self.ab = nn.Linear(256, 2)
        self.critic = nn.Linear(256, 1)
        self.b = nn.Parameter(torch.zeros(n_models))
        # Input conditioning (unreported in the paper): raw by default.
        self.tau_bounds = None
        self.dual_log = False
        # (mean, std) from training embeddings; z is standardized and scaled by 1/sqrt(d) so that
        # the scalar tau/lambda inputs are not swamped (input scaling is unreported in the paper).
        self.z_stats = None
        u = (initial_gamma-2)/6
        self.gamma_raw = nn.Parameter(torch.tensor(math.log(u/(1-u))))

    def gamma(self):
        return 2+6*torch.sigmoid(self.gamma_raw)

    def forward(self, z, tau, dual):
        if self.z_stats is not None:
            mean, std = self.z_stats
            z = (z-mean)/std/math.sqrt(z.shape[1])
        if self.tau_bounds is not None:
            lo, hi = self.tau_bounds
            tau = (tau-lo)/(hi-lo)
        if self.dual_log:
            dual = torch.log1p(dual)
        h = self.trunk(torch.cat((z, tau[:, None], dual[:, None]), dim=1))
        h = h*torch.sigmoid(self.gate(dual[:, None]))
        # Unlike the previous +1, epsilon does not forbid concentrations <1.
        ab = nn.functional.softplus(self.ab(h)) + 1e-4
        return ab[:, 0], ab[:, 1], self.critic(h).squeeze(1)

    def scores(self, predictions, mu, scoring_costs, b=None, gamma=None):
        b = self.b if b is None else b
        gamma = self.gamma() if gamma is None else gamma
        return (predictions + mu[:, None]*b
                - (1-mu[:, None]).clamp_min(1e-7)**gamma*scoring_costs)


def reward(outcomes, normalized_costs, tau, dual, tau_range):
    """Equation 4; fractional outcomes are allowed."""
    lo, hi = tau_range
    if not 0 <= lo < hi <= 1:
        raise ValueError("Invalid accuracy-target range")
    tn = (tau-lo)/(hi-lo)
    return (math.exp(2*tn)*outcomes
            - math.exp(2*(1-tn))*normalized_costs + dual*(outcomes-tau))


def update_dual(dual, tau, batch_accuracy, lr=0.4):
    return max(0.0, float(dual)+lr*(tau-float(batch_accuracy)))


def dropout_free_training(module):
    """Keep backbone training/checkpointing active, but deterministic PPO inputs.

    Includes HuggingFace StableDropout, which is not necessarily nn.Dropout.
    This is a disclosed optimizer choice, not a paper-specified setting.
    """
    module.train()
    for child in module.modules():
        if "dropout" in child.__class__.__name__.lower():
            child.eval()


def make_scoring_costs(raw, mode, normalizer):
    """Keep Eq. 2 costs distinct from Eq. 4 reward normalization."""
    if mode == "raw":
        return raw
    if mode == "train_minmax":
        return (raw-raw.min())/(raw.max()-raw.min()).clamp_min(1e-12)
    if mode == "reward_bounds":
        return normalizer.normalize(raw)
    raise ValueError(f"Unknown routing-cost scale {mode}")


def target_response(rows):
    tau = np.array([r["tau"] for r in rows], dtype=float)
    mu = np.array([r["mu_mean"] for r in rows], dtype=float)
    if len(rows) < 2 or not np.isfinite(mu).all():
        raise ValueError("Need at least two finite target evaluations")
    return {
        "tau_mu_mean_correlation": (
            float(np.corrcoef(tau, mu)[0, 1])
            if tau.std() > 1e-9 and mu.std() > 1e-9 else None),
        "mu_target_range": float(np.ptp(mu)),
        "floor_compliance_micro": float(np.mean([r["floor_met_micro"] for r in rows])),
        "n_distinct_model_count_vectors": len({tuple(r["model_counts"]) for r in rows}),
    }


@torch.no_grad()
def evaluate(policy, z, predictions, outcomes, raw_costs, labels,
             taus, normalizer, scoring_cost_mode, dual=1.0):
    """Both SLA (query-average) and paper-12917 macro metrics; frozen bounds."""
    before = normalizer.state_dict().copy()
    policy.eval()
    cost = make_scoring_costs(raw_costs, scoring_cost_mode, normalizer)
    rows = []
    for tau in taus:
        T = torch.full((len(z),), float(tau), device=z.device)
        L = torch.full_like(T, float(dual))
        a, b, _ = policy(z, T, L)
        mu = a/(a+b)
        pick = policy.scores(predictions, mu, cost).argmax(1)
        y = outcomes.gather(1, pick[:, None]).squeeze(1)
        task_means = [y[torch.as_tensor(np.asarray(labels) == task,
                                       device=y.device)].mean().item()
                      for task in sorted(set(labels))]
        rows.append({
            "tau": float(tau), "dual": float(dual),
            "micro": float(y.mean().item()*100),
            "macro": float(np.mean(task_means)*100),
            "cost": float(raw_costs[pick].mean().item()),
            "mu_mean": float(mu.mean().item()),
            "mu_std_queries": float(mu.std(unbiased=False).item()),
            "floor_met_micro": bool(y.mean().item()+1e-7 >= tau),
            "model_counts": torch.bincount(
                pick, minlength=predictions.shape[1]).cpu().tolist(),
        })
    assert before == normalizer.state_dict()
    return rows


def train_policy(policy, z, predictions, outcomes, raw_costs, tau_range,
                 config, seed=0, validation=None, joint_features=None,
                 extra_parameter_groups=(), bce_weight=1.0):
    """PPO over mu plus EXPLICIT reward-relaxation updates for b/gamma.

    joint_features(indices) optionally returns (z, p, masked_bce) with gradients.
    Frozen and joint encoder modes are both assumptions, not paper-confirmed.
    Validation callback returns (selection_key, metrics) using validation only.
    """
    if not 0 <= tau_range[0] < tau_range[1] <= 1:
        raise ValueError("Invalid target range")
    if len(z) < 2 or not torch.isfinite(outcomes).all():
        raise ValueError("Need finite training outcomes")
    if predictions.shape != outcomes.shape or len(z) != len(outcomes):
        raise ValueError("Mismatched training shapes")
    if outcomes.shape[1] != len(raw_costs) or len(raw_costs) != len(policy.b):
        raise ValueError("Mismatched model columns")
    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(
        [{"params": policy.parameters(), "lr": config.lr}]
        + list(extra_parameter_groups), weight_decay=0.01)
    normalizer = PercentileEMA(config.cost_ema_decay,
                               config.cost_percentile_low,
                               config.cost_percentile_high)
    normalizer.update(raw_costs.detach().cpu().numpy())
    history, validation_history = [], []
    dual, accuracy_buffer, best_key, best_state = 0.0, [], None, None
    initial_boost = policy.b.detach().clone()
    initial_gamma = float(policy.gamma().detach())
    # mode assigned by runner; literal dollars is the documented Eq. 2 default.
    score_mode = getattr(policy, "scoring_cost_mode", "raw")
    for step in range(config.steps):
        if step % config.session_batches == 0:
            tau = float(rng.uniform(*tau_range))
        ids = rng.randint(0, len(z), size=config.batch_size)
        y = outcomes[ids]
        T = torch.full((len(ids),), tau, device=z.device)
        L = torch.full_like(T, dual)
        policy.train()
        with torch.no_grad():
            if joint_features:
                zb, pb, _ = joint_features(ids)
            else:
                zb, pb = z[ids], predictions[ids]
            if config.reward_signal == "predicted":
                y = pb.detach().float()
            a, b, v = policy(zb, T, L)
            dist = torch.distributions.Beta(a, b)
            # Numerical boundary handling is an explicit implementation choice.
            mu = dist.sample().clamp(torch.finfo(z.dtype).eps,
                                     1-torch.finfo(z.dtype).eps)
            old_logp = dist.log_prob(mu)
            score_cost = make_scoring_costs(raw_costs, score_mode, normalizer)
            pick = policy.scores(pb, mu, score_cost).argmax(1)
            yc = y.gather(1, pick[:, None]).squeeze(1)
            if config.cost_ema_source == "candidates":
                normalizer.update(raw_costs.expand(len(ids), -1).cpu().numpy().ravel())
            else:
                normalizer.update(raw_costs[pick].cpu().numpy())
            reward_cost = normalizer.normalize(raw_costs)
            r = reward(yc, reward_cost[pick], tau, dual, tau_range)
            adv = r-v
            adv = (adv-adv.mean())/adv.std().clamp_min(1e-8)
        # Keep score costs/bounds fixed across updates for this rollout.
        for _ in range(config.ppo_epochs):
            aux = torch.zeros((), device=z.device)
            if joint_features:
                zb, pb, aux = joint_features(ids)
            a, b, v = policy(zb, T, L)
            dist = torch.distributions.Beta(a, b)
            ratio = torch.exp(dist.log_prob(mu)-old_logp)
            policy_loss = -torch.minimum(
                ratio*adv, ratio.clamp(1-config.ppo_clip,
                                      1+config.ppo_clip)*adv).mean()
            critic_loss = ((v-r)**2).mean()
            R = reward(y, reward_cost[None, :], tau, dual, tau_range)
            # This surrogate is NOT stated by the paper; record it with results.
            if config.boost_objective == "quality":
                wb = torch.softmax(policy.scores(pb, mu, score_cost, gamma=policy.gamma().detach())
                                   / config.score_temperature, dim=1)
                wg = torch.softmax(policy.scores(pb, mu, score_cost, b=policy.b.detach())
                                   / config.score_temperature, dim=1)
                score_loss = -(wb*y).sum(1).mean() - (wg*R).sum(1).mean()
            else:
                weights = torch.softmax(
                    policy.scores(pb, mu, score_cost)/config.score_temperature, dim=1)
                score_loss = -(weights*R).sum(1).mean()
            loss = (policy_loss + config.critic_weight*critic_loss
                    - config.entropy_weight*dist.entropy().mean()
                    + config.score_loss_weight*score_loss + bce_weight*aux)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PPO loss")
            opt.zero_grad()
            loss.backward()
            params = [p for group in opt.param_groups for p in group["params"]]
            torch.nn.utils.clip_grad_norm_(params, config.grad_clip,
                                          error_if_nonfinite=True)
            opt.step()
        accuracy_buffer.append(float(yc.mean()))
        if (step+1) % config.dual_every == 0:
            dual = update_dual(dual, tau, np.mean(accuracy_buffer), config.dual_lr)
            if config.dual_max > 0:
                dual = min(dual, config.dual_max)
            accuracy_buffer = []
        if step == 0 or (step+1) % config.validation_every == 0:
            record = {
                "step": step+1, "tau": tau, "dual": dual,
                "batch_micro_accuracy": float(yc.mean()),
                "mu_mean": float(mu.mean()), "gamma": float(policy.gamma().detach()),
                "boost_min": float(policy.b.detach().min()),
                "boost_max": float(policy.b.detach().max()),
                "cost_normalizer": normalizer.state_dict(),
            }
            history.append(record)
            print("ppo", record["step"], "lambda", round(dual, 4),
                  "mu", round(record["mu_mean"], 4), flush=True)
        if validation and ((step+1) % config.validation_every == 0
                           or step+1 == config.steps):
            key, metrics = validation(policy, normalizer, dual)
            validation_history.append({"step": step+1, **metrics})
            # PROTEUS_SELECT_LAST=1 (post-hoc diagnostic, ALIGNMENT.md 2026-10-31): keep the LAST checkpoint
            if best_key is None or tuple(key) < tuple(best_key) or os.environ.get("PROTEUS_SELECT_LAST") == "1":
                best_key = tuple(key)
                best_state = {
                    "policy": {k: v.detach().cpu().clone()
                               for k, v in policy.state_dict().items()},
                    "normalizer": normalizer.state_dict().copy(),
                    "step": step+1, "dual": dual,
                }
                # Runner captures any joint encoder state at the same checkpoint.
                if hasattr(validation, "capture_encoder"):
                    best_state["encoder"] = validation.capture_encoder()
    return {
        "history": history, "validation_history": validation_history,
        "normalizer": normalizer, "best_state": best_state, "final_dual": dual,
        "boost_max_change": float((policy.b.detach()-initial_boost).abs().max()),
        "gamma_change": float(policy.gamma().detach())-initial_gamma,
    }
