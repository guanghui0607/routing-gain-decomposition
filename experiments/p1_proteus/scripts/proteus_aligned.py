#!/usr/bin/env python3
"""PROTEUS source-alignment attempt, separate from all historical runs.

--preflight is read-only and loads no encoder. Actual LLM training requires CUDA.
See ../ALIGNMENT.md for confirmed corrections and unresolved implementation choices.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
from pathlib import Path

import numpy as np
import torch

from proteus_aligned_core import (
    Config, Policy, dropout_free_training, evaluate, target_response, train_policy,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TAU = {"RB": (0.85, 0.91), "SPROUT": (0.85, 0.95), "RB_PAPER": (0.85, 0.91)}


def legacy_module():
    spec = importlib.util.spec_from_file_location("proteus_legacy", HERE/"proteus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def query_split(n, seed):
    """70/15/15 query-level split; exact original split IDs are unavailable."""
    p = np.random.RandomState(seed).permutation(n)
    a, b = int(round(0.7*n)), int(round(0.85*n))
    return tuple(np.sort(x) for x in (p[:a], p[a:b], p[b:]))


def keyed_prompts(keys, jsonl, parquet_dir=None):
    lookup = {}
    def add(key, text):
        key = str(key)
        if key in lookup and lookup[key] != text:
            raise ValueError(f"Conflicting prompt texts for key {key}")
        lookup[key] = text
    if jsonl.exists():
        with jsonl.open() as f:
            for line in f:
                row = json.loads(line)
                add(row["key"], row["prompt"])
    missing = set(map(str, keys))-lookup.keys()
    if missing and parquet_dir is not None:
        import pyarrow.parquet as pq
        for path in sorted(parquet_dir.glob("*.parquet")):
            # Never load model outputs when recovering input text.
            for row in pq.read_table(path, columns=["key", "prompt"]).to_pylist():
                add(row["key"], row["prompt"])
    missing = set(map(str, keys))-lookup.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} prompt keys; cannot align outcomes")
    return [lookup[str(key)] for key in keys]


def load_data(args, old):
    if args.pool == "RB_PAPER":
        # Original RouterBench 0-shot release with fractional scores, the substrate whose
        # statistics match PROTEUS Table 2 (GPT-4 78.1 vs 77.9, cheapest 30.6 vs 30.4, oracle 91.2 vs 91.4).
        import pandas as pd
        from huggingface_hub import hf_hub_download
        df = pd.read_pickle(hf_hub_download("withmartian/routerbench", "routerbench_0shot.pkl",
                                            repo_type="dataset"))
        models = [c for c in df.columns if c+"|total_cost" in df.columns]
        raw = df[models].astype(float).values
        valid = np.isfinite(raw).astype(np.float32)
        labels = df["eval_name"].astype(str).values
        keys = df["sample_id"].astype(str).values
        texts = df["prompt"].astype(str).tolist()
        ti, vi, te = query_split(len(raw), args.split_seed)
        outer = ti
        costs = np.nanmean(df[[m+"|total_cost" for m in models]].astype(float).values[ti], axis=0)
        split = "70/15/15 query-level random split of routerbench_0shot.pkl; not original split IDs"
        provenance = {"input_ids": "RouterBench sample_id", "scores": "fractional, as released",
                      "costs": "per-model mean total_cost over training rows"}
    elif args.pool == "SPROUT":
        base = ROOT/"routing/llmrouterbench/baselines/sprout"
        with np.load(base/"sprout_matrix.npz", allow_pickle=True) as m:
            tags = ("tr", "va", "te") if args.protocol == "paper" else ("tr", "te")
            sizes = [len(m[f"{tag}_score"]) for tag in tags]
            raw = np.concatenate([m[f"{tag}_score"] for tag in tags])
            valid = np.isfinite(raw).astype(np.float32)
            labels = np.concatenate([m[f"{tag}_ds"] for tag in tags]).astype(str)
            keys = np.concatenate([m[f"{tag}_key"] for tag in tags]).astype(str)
            models = list(map(str, m["models"]))
            costs = np.nanmean(m["tr_cost"], axis=0).astype(float)
        texts = keyed_prompts(keys, args.sprout_prompts, base)
        if args.protocol == "paper":
            a, b = sizes[0], sizes[0]+sizes[1]
            ti, vi, te = np.arange(a), np.arange(a, b), np.arange(b, sum(sizes))
            outer = ti
            split = "official SPROUT train/validation/test; key-aligned inputs"
        else:
            outer, te = old.SSH.stratified_split(
                labels, sizes[0]/sum(sizes), args.split_seed)
            a, b = old.SSH.stratified_split(labels[outer], 0.85, args.seed)
            ti, vi = outer[a], outer[b]
            split = "historical matched redraw on train+test; official validation excluded"
        provenance = {
            "input_ids": "SPROUT matrix keys",
            "costs": "official training-set model-mean costs",
            "pool_difference": "13 released models; paper describes 14 including o3-mini",
        }
    else:
        p = old.SSH.load_pool("RB")
        texts = old.load_texts("RB", str(args.sprout_prompts))
        raw, labels, costs, models = p["scores"], p["labels"], p["costs"], p["models"]
        valid = p["valid"]
        keys = np.array([f"RB-union-row-{i}" for i in range(len(raw))])
        if args.protocol == "paper":
            ti, vi, te = query_split(len(raw), args.split_seed)
            outer = ti
            split = "70/15/15 query-level random split; not original paper split IDs"
        else:
            outer, te = old.SSH.stratified_split(
                labels, p["n_train"]/len(labels), args.split_seed)
            a, b = old.SSH.stratified_split(labels[outer], 0.85, args.seed)
            ti, vi = outer[a], outer[b]
            split = "historical stratified matched redraw with validation carve-out"
        provenance = {
            "input_ids": "row IDs in committed train+test union",
            "costs": "committed model-level cost constants; not query-cost foresight",
        }
    if not np.isfinite(costs).all() or (np.asarray(costs) < 0).any():
        raise ValueError("Invalid model costs")
    assert len(texts) == len(raw) == len(labels) == len(keys)
    assert not set(ti) & set(vi) and not set(ti) & set(te) and not set(vi) & set(te)
    assert len(ti)+len(vi)+len(te) == len(raw)
    # Missing outcomes retain historical zero-scoring convention, disclosed below.
    return dict(scores=np.nan_to_num(raw, nan=0.0).astype(np.float32), valid=valid,
                labels=np.asarray(labels), costs=np.asarray(costs, dtype=np.float32),
                models=models, keys=keys, texts=texts, train=ti, val=vi, test=te,
                comparator_train=outer, split=split, provenance=provenance)


def preflight(data, args):
    train = data["scores"][data["train"]]
    labels = data["labels"][data["train"]]
    macro = lambda a: float(np.mean([a[labels == k].mean()
                                    for k in sorted(set(labels))]))
    return {
        "method": "PROTEUS source-alignment attempt; unofficial",
        "source": "https://arxiv.org/html/2601.19402v3",
        "protocol": args.protocol, "split": data["split"],
        "split_seed_effect": (
            "none for official SPROUT splits; repeat with different training seeds"
            if args.pool == "SPROUT" and args.protocol == "paper"
            else "controls query-level split"),
        "n_train": len(data["train"]), "n_validation": len(data["val"]),
        "n_test": len(data["test"]), "n_models": len(data["models"]),
        "tau_range": list(TAU[args.pool]), "sla_objective": "query-average outcomes",
        "train_best_single_micro": float(train.mean(0).max()),
        "train_oracle_micro": float(train.max(1).mean()),
        "train_best_single_macro": max(macro(train[:, j]) for j in range(train.shape[1])),
        "train_oracle_macro": macro(train.max(1)),
        "missing_outcomes_by_split": {
            s: int((1-data["valid"][data[s]]).sum()) for s in ("train", "val", "test")},
        "missing_policy": "masked BCE; missing outcomes scored as zero in RL/evaluation",
        "provenance": data["provenance"],
        "unresolved": {
            "boost_gamma_update": "explicit reward-softmax surrogate; not specified in paper",
            "encoder_mode": args.encoder_mode,
            "gate": "multiplicative sigmoid lambda gate; unreported form",
            "cost_ema": {
                "decay": args.cost_ema_decay, "percentiles": args.cost_percentiles,
                "updates": "selected training costs",
                "source_status": "unreported choices",
            },
            "score_surrogate": {
                "temperature": args.score_temperature,
                "weight": args.score_loss_weight,
                "source_status": "unreported choice",
            },
            "routing_cost_scale": args.routing_cost_scale,
            "inference_mu": "Beta mean; not specified by paper",
            "session_batches": args.session,
            "initial_boost": "training per-model mean outcome; learnable thereafter",
            "checkpoint": "validation mean floor shortfall, then model cost, lambda=1",
            "encoder_pooling": "all-token chunk-mean pooling; original pooling unspecified",
            "not_guaranteed": "published accuracy, original split IDs, full optimizer fidelity",
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", choices=TAU, required=True)
    ap.add_argument("--protocol", choices=("paper", "matched"), default="paper")
    ap.add_argument("--split-seed", type=int, default=1001)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--sprout-prompts", type=Path, default=HERE.parent/"data/sprout_prompts.jsonl")
    ap.add_argument("--encoder-mode", choices=("frozen", "joint"), default="frozen")
    ap.add_argument("--score-with", choices=("predicted", "outcomes"), default="predicted",
                    help="LEAKAGE DIAGNOSTIC: 'outcomes' scores Eq. 2 with the true per-query outcomes in "
                         "training, validation AND test (tests whether the paper's numbers arise from that "
                         "reading of p_i); never a valid router")
    ap.add_argument("--routing-cost-scale", choices=("raw", "train_minmax", "reward_bounds"),
                    default="raw")
    ap.add_argument("--stage1-epochs", type=int, default=3)
    ap.add_argument("--stage1-no-early-stop", action="store_true",
                    help="DIAGNOSTIC: train stage 1 for all epochs and keep the last state (overfit-head hypothesis)")
    ap.add_argument("--enc-lr", type=float, default=2e-5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--session", type=int, default=50)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--validation-every", type=int, default=250)
    ap.add_argument("--joint-bce-weight", type=float, default=1.0)
    ap.add_argument("--cost-ema-decay", type=float, default=.95)
    ap.add_argument("--cost-percentiles", type=float, nargs=2, default=[5., 95.])
    ap.add_argument("--score-temperature", type=float, default=.05)
    ap.add_argument("--score-loss-weight", type=float, default=1.0)
    ap.add_argument("--n-tau", type=int, default=13)
    # Conditioning choices the paper leaves unspecified; defaults keep the earlier behaviour.
    ap.add_argument("--tau-range", choices=("paper", "auto"), default="paper",
                    help="auto: [cheapest-model train accuracy, head-argmax validation accuracy]")
    ap.add_argument("--tau-input", choices=("raw", "norm"), default="raw")
    ap.add_argument("--dual-input", choices=("raw", "log1p"), default="raw")
    ap.add_argument("--dual-max", type=float, default=0.0)
    ap.add_argument("--reward-signal", choices=("outcome", "predicted"), default="outcome",
                    help="predicted: Eq. 3/4 literal p_{m*}(x); evaluation always uses outcomes")
    ap.add_argument("--boost-objective", choices=("full", "quality"), default="full")
    ap.add_argument("--boost-mode", choices=("learned", "fixed_train_acc"), default="learned",
                    help="fixed_train_acc: b = per-model training accuracy, not updated")
    ap.add_argument("--cost-ema-source", choices=("selected", "candidates"), default="selected")
    ap.add_argument("--z-input", choices=("raw", "standardized"), default="raw")
    ap.add_argument("--eval-train-rows", action="store_true",
                    help="diagnostic: also evaluate the final policy on its TRAINING rows (train_per_tau)")
    ap.add_argument("--stage1-cache", type=Path,
                    help="frozen mode: reuse/save stage-1 embeddings and logits for this split")
    args = ap.parse_args()
    if args.n_tau < 2 or args.stage1_epochs < 1 or args.joint_bce_weight < 0:
        ap.error("Need n-tau>=2, positive epochs, and nonnegative BCE weight")
    if args.score_loss_weight <= 0:
        ap.error("Positive score surrogate weight required to update b/gamma")
    config = Config(
        steps=args.steps, lr=args.lr, session_batches=args.session,
        ppo_epochs=args.ppo_epochs, validation_every=args.validation_every,
        cost_ema_decay=args.cost_ema_decay,
        cost_percentile_low=args.cost_percentiles[0],
        cost_percentile_high=args.cost_percentiles[1],
        score_temperature=args.score_temperature,
        score_loss_weight=args.score_loss_weight,
        dual_max=args.dual_max,
        reward_signal=args.reward_signal,
        boost_objective=args.boost_objective,
        cost_ema_source=args.cost_ema_source,
    )
    old = legacy_module()
    data = load_data(args, old)
    info = preflight(data, args)
    print(json.dumps(info, indent=2), flush=True)
    if args.preflight:
        return
    if not torch.cuda.is_available():
        ap.error("Actual encoder training must run on a CUDA worker; preflight is CPU-safe")
    if args.out_dir is None:
        ap.error("--out-dir is required for training")
    tag = f"aligned_{args.protocol}_{args.pool}_split_{args.split_seed}_seed_{args.seed}" + (
        "_scoreY_LEAK" if args.score_with == "outcomes" else "")
    od = args.out_dir/tag
    if od.exists():
        ap.error(f"Refusing to overwrite existing run: {od}")
    # Reserve a new directory before training; incomplete runs are left recoverable.
    od.mkdir(parents=True)
    (od/"preflight.json").write_text(json.dumps(info, indent=2)+"\n")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    from transformers import AutoTokenizer
    # transformers 5 loads checkpoint dtype by default; fp16 master weights make AdamW's
    # eps underflow and NaN every untouched embedding row after the first step.
    enc = old.Encoder(len(data["models"])).float().cuda()
    assert all(p.dtype == torch.float32 for p in enc.parameters())
    enc.bb.gradient_checkpointing_enable()
    tok = AutoTokenizer.from_pretrained(old.ENC)
    chunks, n_tok, tokinfo = old.tokenize(data["texts"], tok)
    Y, V = torch.tensor(data["scores"]), torch.tensor(data["valid"])
    ti, vi, te = data["train"], data["val"], data["test"]
    args.smoke = False
    cache = None
    if args.stage1_cache is not None:
        if args.encoder_mode != "frozen":
            ap.error("--stage1-cache only applies to the frozen encoder mode")
        cache = args.stage1_cache/f"stage1_{args.protocol}_{args.pool}_split_{args.split_seed}_seed_{args.seed}.pt"
    if cache is not None and cache.exists():
        saved = torch.load(cache, weights_only=False)  # our own cache file
        assert saved["n"] == len(Y) and np.array_equal(saved["train"], ti), "stale stage-1 cache"
        h1, Z, logits = saved["stage1"], saved["Z"], saved["logits"]
        print("loaded stage-1 cache", cache, flush=True)
    else:
        h1 = old.stage1(enc, chunks, n_tok, Y, V, ti, vi, args, "cuda", tok.pad_token_id)
        Z, logits = old.infer(enc, chunks, n_tok, np.arange(len(Y)), "cuda", tok.pad_token_id)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"n": len(Y), "train": ti, "stage1": h1, "Z": Z, "logits": logits}, cache)
    P = logits.sigmoid()
    if args.score_with == "outcomes":
        if args.encoder_mode != "frozen":
            ap.error("--score-with outcomes is only defined for the frozen encoder mode")
        P = torch.nan_to_num(Y.clone().float(), nan=0.0)     # leakage diagnostic: Eq. 2 sees true outcomes
        print("LEAKAGE DIAGNOSTIC: Eq. 2 scored with true outcomes", flush=True)
    policy = Policy(len(data["models"]), initial_gamma=3.0).cuda()
    policy.scoring_cost_mode = args.routing_cost_scale
    if args.tau_range == "auto":
        # Train/validation only: never derived from test outcomes.
        lo = float(Y[ti][:, int(np.argmin(data["costs"]))].mean())
        hi = float(Y[vi].gather(1, P[vi].argmax(1, keepdim=True)).mean())
        tau_range = (lo, max(hi, lo+0.02))
    else:
        tau_range = TAU[args.pool]
    if args.tau_input == "norm":
        policy.tau_bounds = tau_range
    policy.dual_log = args.dual_input == "log1p"
    if args.z_input == "standardized":
        zt = Z[ti].float()
        policy.z_stats = (zt.mean(0).cuda(), zt.std(0).clamp_min(1e-6).cuda())
    with torch.no_grad():
        policy.b.copy_(Y[ti].mean(0).cuda())
    if args.boost_mode == "fixed_train_acc":
        policy.b.requires_grad_(False)
    costs = torch.tensor(data["costs"], device="cuda")
    taus = np.linspace(*tau_range, args.n_tau)
    def features(indices):
        # Evaluate dropout-free features for coherent PPO ratios, while keeping gradients.
        dropout_free_training(enc)
        idx = ti[np.asarray(indices)]
        z, lg = enc([chunks[i] for i in idx], n_tok[idx], tok.pad_token_id, "cuda")
        return z, lg.sigmoid(), old.masked_bce(lg, Y[idx].cuda(), V[idx].cuda())

    def validation(pol, norm, dual):
        if args.encoder_mode == "joint":
            zv, lv = old.infer(enc, chunks, n_tok, vi, "cuda", tok.pad_token_id)
            pv = lv.sigmoid()
        else:
            zv, pv = Z[vi], P[vi]
        eval_args = (pol, zv.cuda(), pv.cuda(), Y[vi].cuda(), costs,
                     data["labels"][vi], taus, norm, args.routing_cost_scale)
        rows = evaluate(*eval_args, dual=config.inference_lambda)
        # Diagnose lambda shortcut without selecting on any test outcomes.
        pressure_rows = evaluate(*eval_args, dual=dual)
        key = (np.mean([max(r["tau"]-r["micro"]/100, 0) for r in rows]),
               np.mean([r["cost"] for r in rows]))
        return key, {
            "lambda_1": rows, "training_lambda": pressure_rows,
            "lambda_1_diagnostics": target_response(rows),
            "training_lambda_diagnostics": target_response(pressure_rows),
        }

    if args.encoder_mode == "joint":
        validation.capture_encoder = lambda: {
            k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}
        groups = [{"params": enc.parameters(), "lr": args.enc_lr}]
    else:
        enc.cpu()
        groups = []
    trained = train_policy(
        policy, Z[ti].cuda(), P[ti].cuda(), Y[ti].cuda(), costs, tau_range,
        config, seed=args.seed, validation=validation,
        joint_features=features if args.encoder_mode == "joint" else None,
        extra_parameter_groups=groups, bce_weight=args.joint_bce_weight,
    )
    best = trained["best_state"]
    policy.load_state_dict(best["policy"])
    trained["normalizer"].load_state_dict(best["normalizer"])
    if args.encoder_mode == "joint":
        enc.load_state_dict(best["encoder"])
        Z, logits = old.infer(enc, chunks, n_tok, np.arange(len(Y)),
                             "cuda", tok.pad_token_id)
        P = logits.sigmoid()
    rows = evaluate(policy, Z[te].cuda(), P[te].cuda(), Y[te].cuda(), costs,
                    data["labels"][te], taus, trained["normalizer"],
                    args.routing_cost_scale, dual=config.inference_lambda)
    train_rows = evaluate(policy, Z[ti].cuda(), P[ti].cuda(), Y[ti].cuda(), costs, data["labels"][ti], taus,
                          trained["normalizer"], args.routing_cost_scale,
                          dual=config.inference_lambda) if args.eval_train_rows else None
    H, _ = old.hulls(data["scores"][te], data["scores"][data["comparator_train"]],
                     data["labels"][te], data["labels"][data["comparator_train"]],
                     data["costs"])
    decomp = old.decompose_points([(r["cost"], r["macro"]) for r in rows], H)
    Cte, dte = data["scores"][te], data["labels"][te]
    task_macro = lambda a: float(np.mean([
        a[dte == k].mean() for k in sorted(set(dte))])*100)
    output = {
        **info, "config": config.to_dict(), "arguments": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "tau_range_used": list(tau_range),
        "tokenization": tokinfo, "stage1": h1, "history": trained["history"],
        "validation_history": trained["validation_history"],
        "selected_step": best["step"], "selected_training_dual": best["dual"],
        "learned": {"b": policy.b.detach().cpu().tolist(),
                    "gamma": float(policy.gamma().detach()),
                    "normalizer": trained["normalizer"].state_dict()},
        "test_per_tau": rows, "train_per_tau": train_rows, "matched_budget_rows": decomp,
        "matched_budget_summary": old.summarize(decomp),
        "target_response": target_response(rows),
        "floor_compliance_micro": float(np.mean([r["floor_met_micro"] for r in rows])),
        "reference": {
            "best_single_micro": float(Cte.mean(0).max()*100),
            "best_single_macro": max(task_macro(Cte[:, j]) for j in range(Cte.shape[1])),
            "oracle_micro": float(Cte.max(1).mean()*100),
            "oracle_macro": task_macro(Cte.max(1)),
        },
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), HERE/"proteus_aligned_core.py", HERE/"proteus.py")},
        "environment": {"torch": torch.__version__, "platform": platform.platform(),
                        "gpu": torch.cuda.get_device_name(0)},
    }
    (od/"result.json").write_text(json.dumps(output, indent=2)+"\n")
    np.savez_compressed(od/"predictions.npz", test_indices=te,
                        train_indices=ti, validation_indices=vi, keys=data["keys"][te],
                        model_names=data["models"], model_costs=data["costs"],
                        P_test=P[te].numpy(), Z_test=Z[te].numpy())
    torch.save({"policy": best["policy"], "normalizer": best["normalizer"],
                "encoder": enc.cpu().state_dict()}, od/"checkpoint.pt")
    print("Saved", od, flush=True)


if __name__ == "__main__":
    main()
