#!/usr/bin/env python3
"""RouterDC (fine-tuned mDeBERTa) under the paper's 8x3 primary protocol, LRB.

For each of the eight stratified 70/30 redraws (split seeds 1001..1008, the same
`stratified_split` as seed_split_hull.py, on the committed train+test row order)
this driver writes the split's train/test JSONL, fine-tunes RouterDC with the
published-default configuration (lr 5e-5, 1000 steps, cluster-loss weight 1.0,
validation-selected checkpoint on a 10% carve-out of the TRAINING rows; seed =
split seed) via routing/llmrouterbench/baselines/routerdc/train_routerdc_lrb.py,
and converts the resulting per-model cosine scores into the canonical
`split_<s>_head_0.npz` prediction layout so predicted_task_hull.py can read the
router against the out-of-split predicted-task lookup unchanged.

Scores: RouterDC emits cosine similarities in [-1, 1]; they are mapped linearly
to [0, 1] ((x+1)/2) so that the shared lambda grid prices them on the same scale
as the head's probabilities. A linear rescaling changes only which budgets the
sweep visits, not the argmax at any budget relative to a rescaled lambda.

Runs on the GPU box in the flattened /home/ubuntu/p1 layout (baselines/, router_data/)
or in the repository (routing/llmrouterbench/...). One fit per GPU at a time.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def find_root() -> Path:
    for cand in (Path(os.environ.get("P1_ROOT", "")), Path.home() / "p1", HERE.parents[2] / "routing" / "llmrouterbench"):
        if cand and (cand / "baselines" / "AvengersPro" / "data" / "seed42_split0.7" / "train.jsonl").exists():
            return cand
    raise SystemExit("cannot find the LRB data root; set P1_ROOT")


def stratified_split(labels: np.ndarray, train_fraction: float, seed: int):
    rng = np.random.RandomState(seed)
    train, test = [], []
    for label in sorted(set(labels)):
        idx = np.where(labels == label)[0]
        idx = idx[rng.permutation(len(idx))]
        n_train = int(round(train_fraction * len(idx)))
        train.append(idx[:n_train])
        test.append(idx[n_train:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(test))


def load_jsonl(p: Path):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, nargs="+", default=list(range(1001, 1009)))
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES value for the trainer")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--cluster-loss-weight", type=float, default=1.0)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--trainer", default=None, help="path to train_routerdc_lrb.py")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    root = find_root()
    split_dir = root / "baselines/AvengersPro/data/seed42_split0.7"
    ref_npz = None
    for cand in (root / "router_data/supervised_pca96_seed42.p_te.npz", root / "baselines/routerdc/supervised_pca96_seed42.p_te.npz"):
        if cand.exists():
            ref_npz = cand
            break
    assert ref_npz is not None, "ref npz missing"
    trainer = Path(a.trainer) if a.trainer else (root / "baselines/routerdc/train_routerdc_lrb.py")
    assert trainer.exists(), trainer
    out_dir = Path(a.out_dir) if a.out_dir else root / "out/routerdc_8x3"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(split_dir / "train.jsonl") + load_jsonl(split_dir / "test.jsonl")
    n_train = len(load_jsonl(split_dir / "train.jsonl"))
    labels = np.array([r["dataset"] for r in records])
    train_fraction = n_train / len(records)
    zr = np.load(ref_npz, allow_pickle=True)
    models = [str(m) for m in zr["models"]]
    costs = np.nan_to_num(np.asarray(zr["cost_by_m"], dtype=float), nan=0.0)
    print(f"[+] {len(records)} rows, {len(models)} models, train_fraction {train_fraction:.4f}", flush=True)

    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"splits": {}}
    for s in a.splits:
        tr_idx, te_idx = stratified_split(labels, train_fraction, s)
        sdir = out_dir / f"split_{s}"
        sdir.mkdir(exist_ok=True)
        with open(sdir / "train.jsonl", "w") as f:
            for i in tr_idx:
                f.write(json.dumps(records[i]) + "\n")
        with open(sdir / "test.jsonl", "w") as f:
            for i in te_idx:
                f.write(json.dumps(records[i]) + "\n")
        raw_npz = sdir / "routerdc_p_te.npz"
        if not raw_npz.exists():
            env = dict(os.environ)
            if a.gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
            cmd = [a.python, "-u", str(trainer), "--train-jsonl", str(sdir / "train.jsonl"), "--test-jsonl", str(sdir / "test.jsonl"),
                   "--ref-npz", str(ref_npz), "--out-npz", str(raw_npz), "--steps", str(a.steps), "--lr", str(a.lr),
                   "--cluster-loss-weight", str(a.cluster_loss_weight), "--seed", str(s)]
            print("[+] " + " ".join(cmd), flush=True)
            with open(sdir / "train.log", "w") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
        z = np.load(raw_npz, allow_pickle=True)
        P = np.asarray(z["p_te"], dtype=np.float32)
        assert [str(m) for m in z["models"]] == models
        assert P.shape == (len(te_idx), len(models)), P.shape
        P01 = np.clip((P + 1.0) / 2.0, 0.0, 1.0)
        pred_dir = out_dir / "predictions"
        pred_dir.mkdir(exist_ok=True)
        np.savez_compressed(pred_dir / f"split_{s}_head_0.npz", test_indices=te_idx, predictions=P01,
                            model_names=np.asarray(models), model_costs=costs)
        manifest["splits"][str(s)] = {"val_macro": float(z["val_macro"]), "test_macro_lambda0": float(z["test_macro_l0"]),
                                      "n_train": int(len(tr_idx)), "n_test": int(len(te_idx))}
        manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"[+] split {s}: val macro {float(z['val_macro']):.2f}, test lambda=0 macro {float(z['test_macro_l0']):.2f}", flush=True)
    print("[+] done", flush=True)


if __name__ == "__main__":
    main()
