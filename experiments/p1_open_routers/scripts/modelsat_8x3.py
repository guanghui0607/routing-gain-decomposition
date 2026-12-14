#!/usr/bin/env python3
"""MODEL-SAT (Capability Instruction Tuning, arXiv 2502.17282) under the 8x3 primary protocol, LRB (DESIGN_20261031.md E1
+ "Review 1 -> E1" amendments, which supersede E1 where they differ).

GPU-side driver, the routerdc_8x3.py precedent: per split it writes the method's data files, runs the benchmark
authors' MODEL-SAT training code UNCHANGED (LLMRouterBench baselines/MODEL-SAT/model_sat_train.py, pinned commit
0b81ba3053fbb74828382690a883849e2443e2d8, train.sh hyper-parameters) through the DeepSpeed launcher, scores the test
rows with OUR loader + inference, and writes predictions/split_<s>_head_0.npz in the canonical layout
(test_indices, predictions (n_test, 13) float32, model_names, model_costs) for predicted_task_hull.py --prediction-root
on the CPU worker.

Protocol (fixed before any number):
  * rows      = committed train.jsonl + test.jsonl order of baselines/AvengersPro/data/seed42_split0.7; models and
                costs from router_data/supervised_pca96_seed42.p_te.npz (as routerdc_8x3.py).
  * split     = seed_split_hull.stratified_split(labels, n_train/N, s), s in 1001..1008 (verbatim copy below;
                predicted_task_hull.py re-checks test_indices).
  * carve-out = stratified 10% of the TRAINING rows, seed = split seed (lrb_adaptors._carve, verbatim). The method
                trains on FIT = train minus carve-out; their periodic evaluation (every 3000 steps and at the final
                step, as the code does) runs on the carve-out; the checkpoint with the best carve-out macro over tasks
                of the argmax model's is_correct_sc (their `overall_sc`, recomputed exactly from the printed per-task
                values and the per-task carve-out counts) is selected; ties -> earliest. Non-best checkpoints are
                deleted after each evaluation (eval log kept).
  * labels    = their thresholds: is_correct_sc = score > 0 (construct_dataset.py); missing model outcomes filled
                with 0.0 (modelsat_adaptor.py).
  * descriptions = OUR re-implementation of generate_model_descriptions.py's sentence template ("The model achieves
                accuracy x% on the task of c, ..."; categories sorted, models sorted, accuracy counts score == 1.0)
                with category = LRB dataset (their regex is MMLU-Pro-only), computed on FIT rows only.
  * truncation (OUR deviation, pre-registered): a query longer than 2,048 Qwen2.5 tokens is cut to its first 1,536 +
                last 512 tokens (decoded separately and concatenated), identically for fit, carve-out and test. The
                method code itself has no such limit (truncation=False). Shares per task are recorded.
  * index     = row position in the committed order (unique; LRB's (dataset, index) is not).
  * inference = OUR loader: CompositeModel rebuilt from the saved llm / embed / projector, cast with .bfloat16() as
                DeepSpeed's bf16 engine does (this also casts the rotary inv_freq buffers), cached_embed recomputed; their process_batched / custom_collate_fn, DistributedSampler(shuffle=False), batch 4.
                Gate: the reloaded model must reproduce the selected checkpoint's carve-out macro (|diff| <= 0.5pp;
                exactness reported). Test rows get a dummy is_correct_sc (False); "Yes"/"No" asserted single tokens.
  * output    = identity on the full-vocabulary P("Yes") at the answer position; the softmax is taken in float32 on
                the model's logits (their evaluation takes it in the logits' dtype; float32 only breaks bf16 ties,
                it is monotone in the same quantity). No cost folding: the hull's lambda grid prices cost.

Usage (on the GPU box, all paths explicit):
  modelsat_8x3.py lengths  --base B
  modelsat_8x3.py run      --base B --split 1001 [--smoke longest|random]
  (internal roles are selected by env MSAT_ROLE=train_entry|infer_entry)
Layout under --base B: msat_src/MODEL-SAT (pinned method code), msat_src/lrb_data/{train,test}.jsonl + ref npz,
models/{Qwen2.5-7B-Instruct,gte_Qwen2-7B-instruct}, venv/, runs/<tag>/.
"""
from __future__ import annotations

import argparse
import builtins
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

LRB_COMMIT = "0b81ba3053fbb74828382690a883849e2443e2d8"
TRUNC_LIMIT, TRUNC_HEAD, TRUNC_TAIL = (int(os.environ.get(k, d)) for k, d in
                                      (("MSAT_TRUNC_LIMIT", 2048), ("MSAT_TRUNC_HEAD", 1536), ("MSAT_TRUNC_TAIL", 512)))
# defaults are the pre-registered 2,048 cut; env overrides only for the T10 sensitivity run (DESIGN_20261031.md)
VAL_FRACTION = 0.10
GATE_TOL = 0.005  # 0.5pp on the macro, pre-registered
# scripts/train.sh values (BATCH_SIZE, MAX_LENGTH, PROJ_LR, LLM_UNFREEZE_STEP, LLM_LR, EMBED_LR, NUM_EPOCHS, PROJECTOR_TYPE)
TRAIN_SH = dict(batch_size=4, max_length=1024, proj_lr=1e-5, llm_unfreeze_step=1000, llm_lr=1e-6, embed_lr=1e-6,
                num_train_epochs=5, projector_type="nonlinear")
NUM_GPUS = 8


def log(*a):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]", *a, flush=True)


# ------------------------------------------------------------------ protocol pieces (verbatim copies)
def stratified_split(labels: np.ndarray, train_fraction: float, seed: int):
    """seed_split_hull.stratified_split, verbatim."""
    rng = np.random.RandomState(seed)
    train, test = [], []
    for label in sorted(set(labels)):
        idx = np.where(labels == label)[0]
        idx = idx[rng.permutation(len(idx))]
        n_train = int(round(train_fraction * len(idx)))
        train.append(idx[:n_train])
        test.append(idx[n_train:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(test))


def carve(labels_train: np.ndarray, seed: int):
    """lrb_adaptors._carve, verbatim: stratified 10% carve-out of TRAINING positions."""
    rng = np.random.RandomState(seed)
    fit, val = [], []
    for t in sorted(set(labels_train.tolist())):
        idx = np.where(labels_train == t)[0]
        idx = idx[rng.permutation(len(idx))]
        n_val = int(round(VAL_FRACTION * len(idx))) if len(idx) >= 10 else 0
        val.append(idx[:n_val]); fit.append(idx[n_val:])
    return np.sort(np.concatenate(fit)), np.sort(np.concatenate(val))


def paths(base: Path):
    return dict(src=base / "msat_src" / "MODEL-SAT", data=base / "msat_src" / "lrb_data",
                llm=base / "models" / "Qwen2.5-7B-Instruct", emb=base / "models" / "gte_Qwen2-7B-instruct",
                venv=base / "venv", runs=base / "runs")


def load_pool(base: Path):
    P = paths(base)
    rows = []
    for part in ("train", "test"):
        with open(P["data"] / f"{part}.jsonl") as f:
            rows += [json.loads(l) for l in f if l.strip()]
    with open(P["data"] / "train.jsonl") as f:
        n_train = sum(1 for l in f if l.strip())
    z = np.load(P["data"] / "supervised_pca96_seed42.p_te.npz", allow_pickle=True)
    models = [str(m) for m in z["models"]]
    costs = np.nan_to_num(np.asarray(z["cost_by_m"], dtype=float), nan=0.0)
    m2i = {m: i for i, m in enumerate(models)}
    S = np.full((len(rows), len(models)), np.nan)
    for i, r in enumerate(rows):  # pareto_macro._score_tables semantics
        for m, sc in r["records"].items():
            if m in m2i:
                S[i, m2i[m]] = sc
    labels = np.asarray([str(r["dataset"]) for r in rows])
    return dict(rows=rows, n_train=n_train, models=models, costs=costs, scores_nan=S, labels=labels)


# ------------------------------------------------------------------ truncation (pre-registered, OUR deviation)
def truncated_queries(base: Path, pool):
    """Returns (texts, info) with the 1536+512 cut applied to queries longer than 2048 tokens; cached per box."""
    cache = paths(base)["runs"] / "truncated_queries.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        assert len(d["texts"]) == len(pool["rows"])
        return d["texts"], d["info"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(paths(base)["llm"]), trust_remote_code=True)
    texts, n_tok, n_tok_after = [], [], []
    for r in pool["rows"]:
        q = str(r["query"])
        ids = tok.encode(q, add_special_tokens=False)
        n_tok.append(len(ids))
        if len(ids) > TRUNC_LIMIT:
            q = tok.decode(ids[:TRUNC_HEAD]) + tok.decode(ids[-TRUNC_TAIL:])
            n_tok_after.append(len(tok.encode(q, add_special_tokens=False)))
        else:
            n_tok_after.append(len(ids))
        texts.append(q)
    n_tok = np.asarray(n_tok); n_after = np.asarray(n_tok_after)
    per_task = {}
    for t in sorted(set(pool["labels"].tolist())):
        m = pool["labels"] == t; v = n_tok[m]
        per_task[t] = {"n_rows": int(m.sum()), "median_tokens": float(np.median(v)), "p90_tokens": float(np.percentile(v, 90)),
                       "max_tokens": int(v.max()), "share_gt_1024": float((v > 1024).mean()),
                       "n_truncated": int((v > TRUNC_LIMIT).sum()), "share_truncated": float((v > TRUNC_LIMIT).mean()),
                       "max_tokens_after_cut_reencoded": int(n_after[m].max())}
    info = {"rule": f"if > {TRUNC_LIMIT} Qwen2.5 tokens (add_special_tokens=False): first {TRUNC_HEAD} + last {TRUNC_TAIL} tokens, "
                    "decoded separately and concatenated", "tokenizer": "Qwen/Qwen2.5-7B-Instruct",
            "n_rows": int(len(n_tok)), "n_truncated": int((n_tok > TRUNC_LIMIT).sum()),
            "share_truncated": float((n_tok > TRUNC_LIMIT).mean()), "per_task": per_task,
            "tokens": n_tok.tolist(), "tokens_after_cut": n_after.tolist()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"texts": texts, "info": info}))
    return texts, info


def descriptions(scores_fit: np.ndarray, labels_fit: np.ndarray, models):
    """generate_model_descriptions.py template, re-implemented with category = LRB dataset (FIT rows only)."""
    cats = sorted(set(labels_fit.tolist()))
    S = np.nan_to_num(scores_fit, nan=0.0)  # adaptor fill
    out = {}
    for m in sorted(models):
        j = models.index(m)
        acc = {c: float((S[labels_fit == c, j] == 1.0).sum()) / float((labels_fit == c).sum()) for c in cats}
        out[m] = "The model achieves " + ", ".join(f"accuracy {acc[c] * 100:.1f}% on the task of {c}" for c in cats) + "."
    return out


def write_items(path: Path, row_pos, texts, scores_nan, labels, models, dummy=False):
    items = []
    for i in row_pos:
        for j, m in enumerate(models):
            sc = 0.0 if np.isnan(scores_nan[i, j]) else float(scores_nan[i, j])
            items.append({"query": texts[i], "model": m, "is_correct_sc": False if dummy else bool(sc > 0.0),
                          "task": str(labels[i]), "index": int(i)})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)
    return len(items)


# ------------------------------------------------------------------ prep
def prep(base: Path, split: int, smoke: str | None, wdir: Path):
    pool = load_pool(base)
    texts, tinfo = truncated_queries(base, pool)
    labels, models, S = pool["labels"], pool["models"], pool["scores_nan"]
    N = len(pool["rows"])
    tr, te = stratified_split(labels, pool["n_train"] / N, split)
    fitp, valp = carve(labels[tr], split)
    fit, val = tr[fitp], tr[valp]
    assert len(set(tr.tolist()) | set(te.tolist())) == N and not (set(tr.tolist()) & set(te.tolist()))
    assert len(np.unique(np.concatenate([fit, val, te]))) == N  # index = row position, unique
    meta = {"split_seed": split, "smoke": smoke, "n_rows": N, "n_train": int(len(tr)), "n_test": int(len(te)),
            "n_fit": int(len(fit)), "n_val": int(len(val)), "models": models,
            "n_missing_cells_filled_0": {"fit": int(np.isnan(S[fit]).sum()), "val": int(np.isnan(S[val]).sum()),
                                          "test": int(np.isnan(S[te]).sum())},
            "n_fractional_cells_fit": int(((S[fit] > 0) & (S[fit] < 1)).sum())}
    if smoke:
        # smoke (amendment B2): fit set = the longest (truncated) fit queries ("longest") or a random sample ("random"),
        # 1280 items = 40 optimiser steps at 8 GPUs x 4; tiny carve-out = 3 carve-out queries per task.
        tok_after = np.asarray(tinfo["tokens_after_cut"])
        n_q = 1280 // len(models) + 1
        if smoke == "longest":
            fit = np.sort(fit[np.argsort(-tok_after[fit], kind="stable")[:n_q]])
        else:
            fit = np.sort(np.random.RandomState(split).choice(fit, n_q, replace=False))
        rs = np.random.RandomState(split)
        val = np.sort(np.concatenate([rs.choice(val[labels[val] == t], min(3, int((labels[val] == t).sum())), replace=False)
                                      for t in sorted(set(labels[val].tolist()))]))
        meta.update(n_fit=int(len(fit)), n_val=int(len(val)), smoke_fit_max_tokens=int(tok_after[fit].max()),
                    smoke_fit_median_tokens=float(np.median(tok_after[fit])))
    full_fit = tr[fitp]  # descriptions always from the split's full FIT rows (also in smoke runs)
    desc = descriptions(S[full_fit], labels[full_fit], models)
    (wdir / "model_description.json").write_text(json.dumps(desc, indent=4))
    meta["n_items"] = {"fit": write_items(wdir / "fit.json", fit, texts, S, labels, models),
                       "val": write_items(wdir / "val.json", val, texts, S, labels, models),
                       "test": write_items(wdir / "test.json", te, texts, S, labels, models, dummy=True)}
    vt = {t: int((labels[val] == t).sum()) for t in sorted(set(labels[val].tolist()))}
    (wdir / "val_task_counts.json").write_text(json.dumps(vt))
    np.savez(wdir / "rows.npz", train=tr, test=te, fit=fit, val=val)
    trunc_split = {part: {t: int(((np.asarray(tinfo["tokens"])[idx] > TRUNC_LIMIT) & (labels[idx] == t)).sum())
                          for t in sorted(set(labels.tolist()))} for part, idx in (("fit", fit), ("val", val), ("test", te))}
    meta["n_truncated_queries"] = trunc_split
    meta["truncation_rule"] = tinfo["rule"]
    per_rank = -(-meta["n_items"]["fit"] // NUM_GPUS)
    meta["steps_per_epoch"] = per_rank // TRAIN_SH["batch_size"]
    (wdir / "prep.json").write_text(json.dumps(meta, indent=1))
    log(f"prep split {split} smoke={smoke}: fit {meta['n_fit']} val {meta['n_val']} test {len(te)} queries; items {meta['n_items']}; "
        f"steps/epoch {meta['steps_per_epoch']}")
    return meta


# ------------------------------------------------------------------ GPU memory poller
class MemPoll(threading.Thread):
    def __init__(self, out: Path, every=5.0):
        super().__init__(daemon=True); self.out, self.every, self.stop_ = out, every, threading.Event(); self.peak = {}

    def run(self):
        while not self.stop_.is_set():
            try:
                o = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
                for line in o.strip().splitlines():
                    i, m = [x.strip() for x in line.split(",")]
                    self.peak[i] = max(self.peak.get(i, 0), int(m))
                self.out.write_text(json.dumps({"peak_memory_used_mib_nvidia_smi": self.peak}))
            except Exception:
                pass
            self.stop_.wait(self.every)


# ------------------------------------------------------------------ train (their code, unchanged, via DeepSpeed)
def train(base: Path, wdir: Path, smoke: str | None, port: int):
    P = paths(base)
    hp = dict(TRAIN_SH)
    if smoke:
        hp.update(llm_unfreeze_step=20, num_train_epochs=1)  # amendment B2: unfreeze at 20; final step (=40) forces eval+save
    ckpt = wdir / "checkpoints"; ckpt.mkdir(exist_ok=True)
    ds_name = json.dumps({"train": str(wdir / "fit.json"), "validation": str(wdir / "val.json")})
    cmd = [str(P["venv"] / "bin" / "deepspeed"), "--num_gpus", str(NUM_GPUS), "--master_port", str(port), str(Path(__file__).resolve()),
           "--base_model_name_or_path", str(P["llm"]), "--embed_model_name_or_path", str(P["emb"]),
           "--experts_information_file", str(wdir / "model_description.json"), "--dataset_name", ds_name,
           "--output_dir", str(ckpt), "--batch_size", str(hp["batch_size"]), "--max_length", str(hp["max_length"]),
           "--proj_lr", str(hp["proj_lr"]), "--llm_unfreeze_step", str(hp["llm_unfreeze_step"]), "--llm_lr", str(hp["llm_lr"]),
           "--embed_lr", str(hp["embed_lr"]), "--num_train_epochs", str(hp["num_train_epochs"]), "--projector_type", hp["projector_type"]]
    env = dict(os.environ, PATH=f"{P['venv'] / 'bin'}:{os.environ.get('PATH', '')}", MSAT_ROLE="train_entry", MSAT_SRC=str(P["src"]), MSAT_WDIR=str(wdir),
               HF_DATASETS_CACHE=str(wdir / "hf_datasets_cache"), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               WANDB_MODE="disabled", DS_SKIP_CUDA_CHECK="1", TORCH_CUDA_ARCH_LIST="9.0", CUDA_HOME="/usr/local/cuda",
               TORCH_EXTENSIONS_DIR=str(base / "torch_extensions"))
    (wdir / "train_cmd.json").write_text(json.dumps({"cmd": cmd, "hp": hp}, indent=1))
    poll = MemPoll(wdir / "train_mem.json"); poll.start()
    t0 = time.time()
    log("train: " + " ".join(cmd))
    with open(wdir / "train.log", "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
    poll.stop_.set(); poll.join(10)
    dt = time.time() - t0
    log(f"train rc={rc} {dt / 3600:.2f} h")
    if rc != 0:
        raise SystemExit(f"training failed rc={rc}; see {wdir / 'train.log'}")
    (wdir / "train_done.json").write_text(json.dumps({"seconds": dt}))
    return dt


def fingerprint(model):
    """Per-tensor float64 sum and sum of squares of every parameter, plus the cached description embeddings."""
    import torch
    with torch.no_grad():
        fp = {n: [float(p.detach().double().sum()), float(p.detach().double().pow(2).sum()), str(p.dtype)] for n, p in model.named_parameters()}
        cb = model.cached_embed_buf
        fp["__cached_embed__"] = [float(cb.double().sum()), float(cb.double().pow(2).sum()), str(cb.dtype)]
    return fp


def _train_entry():
    """DeepSpeed child process: their model_sat_train.main() unchanged, with three OBSERVERS patched in:
    module-level print (records the eval blocks they print, deletes non-best checkpoints after each eval, counts their
    skipped non-finite batches), save_model_and_configs (records the checkpoint path, then calls the original), and
    tqdm.write (adds a timestamp to their every-20-steps loss line). No numerical behaviour is changed."""
    import random
    import torch
    src, wdir = os.environ["MSAT_SRC"], Path(os.environ["MSAT_WDIR"])
    sys.path.insert(0, src)
    import model_sat_train as MST
    rank = int(os.environ.get("RANK", "0"))
    vt = json.loads((wdir / "val_task_counts.json").read_text())
    st = {"evals": [], "saves": {}, "deleted": [], "skipped_batches": [], "best": None, "cur": None}
    real_print = builtins.print

    def dump():
        if rank == 0:
            tmp = wdir / "eval_log.json.tmp"; tmp.write_text(json.dumps({k: v for k, v in st.items() if k not in ("cur", "_model")}, indent=1))
            tmp.replace(wdir / "eval_log.json")

    def hook(*a, **k):
        real_print(*a, **k)
        if rank != 0:
            return
        line = " ".join(str(x) for x in a)
        m = re.match(r"^★ Global step (\d+)", line)
        if m:
            st["cur"] = {"step": int(m.group(1)), "time": time.time(), "per_task_printed": {}}; return
        m = re.match(r"^\s*Validation loss: ([-\d.naif]+) \| SC acc: ([\d.]+)", line)
        if m and st["cur"] is not None:
            st["cur"]["val_loss"] = float(m.group(1)); st["cur"]["overall_sc_printed"] = float(m.group(2)); return
        m = re.match(r"^\s{2}(\S+): SC ([\d.]+)$", line)
        if m and st["cur"] is not None and "overall_sc_printed" in st["cur"]:
            st["cur"]["per_task_printed"][m.group(1)] = float(m.group(2)); return
        if "OOD evaluation skipped" in line and st["cur"] is not None:
            c = st["cur"]; st["cur"] = None
            assert set(c["per_task_printed"]) == set(vt), (sorted(c["per_task_printed"]), sorted(vt))
            k_ = {t: c["per_task_printed"][t] * vt[t] for t in vt}
            assert all(abs(x - round(x)) < 0.02 for x in k_.values()), k_
            c["per_task_correct"] = {t: int(round(x)) for t, x in k_.items()}
            c["macro_exact"] = float(np.mean([c["per_task_correct"][t] / vt[t] for t in sorted(vt)]))
            c["ckpt"] = st["saves"].get(f"step_{c['step']}")
            st["evals"].append(c)
            if st["best"] is None or c["macro_exact"] > st["best"]["macro_exact"] + 1e-12:
                st["best"] = {"step": c["step"], "macro_exact": c["macro_exact"], "ckpt": c["ckpt"]}
            for s_, pth in list(st["saves"].items()):  # delete every non-best checkpoint
                if pth != st["best"]["ckpt"] and pth not in st["deleted"] and os.path.isdir(pth):
                    shutil.rmtree(pth); st["deleted"].append(pth)
            real_print(f"[msat] eval step {c['step']}: carve-out macro (exact) {c['macro_exact']:.6f}; best step {st['best']['step']} "
                       f"{st['best']['macro_exact']:.6f}", flush=True)
            dump(); return
        if "跳过该 batch" in line:
            m = re.match(r"^\[step (\d+)\]", line)
            st["skipped_batches"].append(int(m.group(1)) if m else line); dump()

    MST.print = hook
    orig_save = MST.save_model_and_configs

    def save_hook(args, model_engine, model_saving_key, state):
        orig_save(args, model_engine, model_saving_key, state)
        if rank == 0:
            st["saves"][state] = os.path.join(args.output_dir, model_saving_key, state); dump()

    MST.save_model_and_configs = save_hook

    class _DistObserver:  # delegates to torch.distributed; all_gather_object (used only by their evaluate_metrics) is recorded
        def __getattr__(self, name):
            return getattr(torch.distributed, name)

        def all_gather_object(self, object_list, obj, *a, **k):
            r = torch.distributed.all_gather_object(object_list, obj, *a, **k)
            if rank == 0:
                last = sorted(st["saves"], key=lambda x: int(x.split("_")[-1]))[-1] if st["saves"] else "none"
                dumpd = [{f"{t}|{i}": [[float(p_), bool(b_)] for p_, b_ in v] for (t, i), v in d.items()} for d in object_list]
                (wdir / f"their_eval_gathered_{last}.json").write_text(json.dumps(dumpd))
                if st.get("_model") is not None:
                    (wdir / f"their_eval_fingerprint_{last}.json").write_text(json.dumps(fingerprint(st["_model"])))
            return r

    MST.dist = _DistObserver()
    orig_init = MST.CompositeModel.__init__

    def init_hook(self, *a, **k):  # remembers the instance (for the weight fingerprint at evaluation time)
        orig_init(self, *a, **k)
        st["_model"] = self

    MST.CompositeModel.__init__ = init_hook
    orig_write = MST.tqdm.tqdm.write

    def write_hook(s, *a, **k):
        return orig_write(f"[{time.strftime('%H:%M:%S')}] {s}", *a, **k)

    MST.tqdm.tqdm.write = write_hook
    # their __main__ block
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    t0 = time.time()
    MST.main()
    mem = {"rank": rank, "max_memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
           "max_memory_reserved_gib": torch.cuda.max_memory_reserved() / 2**30, "seconds": time.time() - t0}
    (wdir / f"torch_mem_rank{rank}.json").write_text(json.dumps(mem))
    dump()


# ------------------------------------------------------------------ inference (OUR loader)
def infer(base: Path, wdir: Path, ckpt: str, port: int):
    P = paths(base)
    cmd = [str(P["venv"] / "bin" / "torchrun"), "--nproc_per_node", str(NUM_GPUS), "--master_port", str(port), str(Path(__file__).resolve())]
    env = dict(os.environ, PATH=f"{P['venv'] / 'bin'}:{os.environ.get('PATH', '')}", MSAT_ROLE="infer_entry", MSAT_SRC=str(P["src"]), MSAT_WDIR=str(wdir), MSAT_CKPT=ckpt,
               MSAT_LLM=str(P["llm"]), MSAT_EMB=str(P["emb"]), HF_DATASETS_CACHE=str(wdir / "hf_datasets_cache"),
               HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    t0 = time.time()
    log("infer: " + " ".join(cmd) + f"  ckpt={ckpt}")
    with open(wdir / "infer.log", "w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
    dt = time.time() - t0
    log(f"infer rc={rc} {dt / 60:.1f} min")
    if rc != 0:
        raise SystemExit(f"inference failed rc={rc}; see {wdir / 'infer.log'}")
    return dt


def _infer_entry():
    import datasets
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    import transformers
    from functools import partial
    from safetensors.torch import load_file
    from sentence_transformers import SentenceTransformer
    src, wdir, ckpt = os.environ["MSAT_SRC"], Path(os.environ["MSAT_WDIR"]), Path(os.environ["MSAT_CKPT"])
    sys.path.insert(0, src)
    import model_sat_train as MST
    from modeling_projector import ProjectorConfig, MLPProjector
    dist.init_process_group(backend="nccl")
    rank, world, lrank = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(lrank); device = torch.device("cuda", lrank)
    base_llm, base_emb = os.environ["MSAT_LLM"], os.environ["MSAT_EMB"]

    tokenizer = transformers.AutoTokenizer.from_pretrained(base_llm, trust_remote_code=True)  # as their main()
    yes_ids, no_ids = tokenizer.encode("Yes", add_special_tokens=False), tokenizer.encode("No", add_special_tokens=False)
    assert len(yes_ids) == 1 and len(no_ids) == 1, (yes_ids, no_ids)
    yes_token_id = yes_ids[0]
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def saved_dtype(sd):
        ds = {v.dtype for v in sd.values()}
        assert len(ds) == 1, ds
        return ds.pop()

    big = transformers.AutoModelForCausalLM.from_pretrained(str(ckpt / "llm"), torch_dtype=torch.bfloat16, trust_remote_code=True)
    big.config.use_cache = False
    big = big.to(device)
    emb = SentenceTransformer(base_emb, trust_remote_code=True)
    emb.max_seq_length = 1024  # args.max_length
    sd_e = load_file(str(ckpt / "embed" / "model.safetensors"))
    emb.load_state_dict(sd_e, strict=True)
    emb = emb.to(saved_dtype(sd_e)).to(device)
    sd_p = load_file(str(ckpt / "projector" / "model.safetensors"))
    out_features = big.get_input_embeddings().weight.shape[1]
    proj = MLPProjector(config=ProjectorConfig(in_features=3584, out_features=out_features, expansion_ratio=1), dtype=torch.float32)
    proj.load_state_dict(sd_p, strict=True)
    proj = proj.to(saved_dtype(sd_p)).to(device)
    experts = json.loads((wdir / "model_description.json").read_text())
    name2idx, desc = {}, []
    for mname, d in experts.items():  # their order
        if mname not in name2idx:
            name2idx[mname] = len(name2idx); desc.append(d)
    model = MST.CompositeModel(emb, proj, big, desc, True, 1024)
    # DeepSpeed's bf16 engine casts the whole module with .bfloat16(), which also casts float32 BUFFERS (the rotary
    # inv_freq of both Qwen2 models); their evaluation therefore ran with bf16 rotary frequencies. Without this cast the
    # reloaded model differs by ~0.01 in P(Yes) (smoke, 2026-10-31); with it, it reproduces their per-item values exactly.
    model.bfloat16()
    model.refresh_cached_embed()  # as their evaluation does, after the cast (cached_embed is a CPU bf16 buffer)
    model.eval()
    if rank == 0:
        (wdir / "our_fingerprint.json").write_text(json.dumps(fingerprint(model)))
    info = {"dtypes": {"llm": str(next(big.parameters()).dtype), "embed": str(saved_dtype(sd_e)), "projector": str(saved_dtype(sd_p))}}

    raw = datasets.load_dataset("json", data_files={"validation": str(wdir / "val.json"), "test": str(wdir / "test.json")})
    collate = partial(MST.custom_collate_fn, tokenizer=tokenizer)
    out = {}
    for part in ("validation", "test"):
        dsx = raw[part].map(MST.process_batched, fn_kwargs={"tokenizer": tokenizer, "template_type": "qwen", "expert_name_to_idx": name2idx},
                            batched=True, batch_size=4, num_proc=32, input_columns=["query", "model", "is_correct_sc", "task", "index"],
                            remove_columns=raw[part].column_names)
        sampler = torch.utils.data.distributed.DistributedSampler(dsx, shuffle=False)
        dl = torch.utils.data.DataLoader(dsx, batch_size=4, shuffle=False, sampler=sampler, collate_fn=collate)
        score_dict, recs = {}, []
        t0 = time.time()
        with torch.no_grad():
            for batch in dl:
                indices = torch.stack(batch["text_indices"]).to(device)
                input_ids = batch["input_ids"].to(device); attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                logits = model(indices, input_ids, attention_mask)
                info["logits_dtype"] = str(logits.dtype)
                for i in range(logits.size(0)):
                    tgt = (labels[i] != -100).nonzero(as_tuple=False).item()
                    p_their = F.softmax(logits[i, tgt], dim=-1)[yes_token_id].cpu()   # their evaluate_metrics
                    p32 = float(F.softmax(logits[i, tgt].float(), dim=-1)[yes_token_id].item())
                    key = (batch["task"][i], batch["index"][i])
                    score_dict.setdefault(key, []).append((p_their, bool(batch["is_correct_sc"][i])))
                    recs.append((int(batch["index"][i]), batch["model"][i], float(p_their), p32, bool(batch["is_correct_sc"][i])))
                del logits
        gathered_s, gathered_r = [None] * world, [None] * world
        dist.all_gather_object(gathered_s, score_dict); dist.all_gather_object(gathered_r, recs)
        if rank == 0:
            dumpd = [{f"{t}|{i}": [[float(p_), bool(b_)] for p_, b_ in v] for (t, i), v in d.items()} for d in gathered_s]
            (wdir / f"our_eval_gathered_{part}.json").write_text(json.dumps(dumpd))
            merged = {}
            for d in gathered_s:  # their merge order (rank order)
                for k, v in d.items():
                    merged.setdefault(k, []).extend(v)
            per_task = {}
            for (task, _), lst in merged.items():
                best = max(lst, key=lambda x: x[0])
                per_task.setdefault(task, []).append(int(best[1]))
            task_acc = {t: sum(v) / len(v) for t, v in per_task.items()}
            allr = [r for g in gathered_r for r in g]
            out[part] = {"macro_their_rule": float(sum(task_acc.values()) / len(task_acc)) if task_acc else None,
                         "per_task": task_acc, "n_records_incl_sampler_padding": len(allr), "seconds": time.time() - t0,
                         "logits_dtype": info.get("logits_dtype")}
            np.savez(wdir / f"infer_{part}.npz", index=np.asarray([r[0] for r in allr]), model=np.asarray([r[1] for r in allr]),
                     p_their=np.asarray([r[2] for r in allr]), p32=np.asarray([r[3] for r in allr]),
                     is_sc=np.asarray([r[4] for r in allr]))
            log(f"infer {part}: {len(allr)} records, macro(their rule) {out[part]['macro_their_rule']}, {time.time() - t0:.0f}s")
    if rank == 0:
        info["parts"] = out
        info["max_memory_allocated_gib_rank0"] = torch.cuda.max_memory_allocated() / 2**30
        (wdir / "infer.json").write_text(json.dumps(info, indent=1))
    dist.barrier(); dist.destroy_process_group()


# ------------------------------------------------------------------ finalize
def hardware():
    h = {"python": platform.python_version()}
    try:
        h["gpus"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip().splitlines()
    except Exception as e:
        h["gpus"] = str(e)
    try:
        import torch, transformers, deepspeed, sentence_transformers, datasets  # noqa: E401
        h.update(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__, deepspeed=deepspeed.__version__,
                 sentence_transformers=sentence_transformers.__version__, datasets=datasets.__version__)
    except Exception as e:
        h["versions_error"] = str(e)
    return h


def finalize(base: Path, wdir: Path, split: int, smoke: str | None, times: dict):
    pool = load_pool(base)
    models, labels = pool["models"], pool["labels"]
    rows = np.load(wdir / "rows.npz"); te = rows["test"]
    ev = json.loads((wdir / "eval_log.json").read_text())
    inf = json.loads((wdir / "infer.json").read_text())
    theirs, ours = ev["best"]["macro_exact"], inf["parts"]["validation"]["macro_their_rule"]
    gate = {"selected_step": ev["best"]["step"], "carve_out_macro_training_eval": theirs, "carve_out_macro_our_loader": ours,
            "abs_diff": abs(ours - theirs), "exact": abs(ours - theirs) < 1e-12, "tol": GATE_TOL, "pass": abs(ours - theirs) <= GATE_TOL}
    # per-item diagnostic: their evaluation's recorded P(Yes) list per carve-out query vs our loader's, same order
    step_key = f"step_{ev['best']['step']}"
    tf = wdir / f"their_eval_gathered_{step_key}.json"
    if tf.exists():
        th = json.loads(tf.read_text()); ou = json.loads((wdir / "our_eval_gathered_validation.json").read_text())
        def merge(lst):
            m = {}
            for d in lst:
                for k, v in d.items():
                    m.setdefault(k, []).extend(v)
            return m
        th, ou = merge(th), merge(ou)
        assert set(th) == set(ou)
        diffs = [abs(a[0] - b[0]) for k in th for a, b in zip(th[k], ou[k])]
        same_lab = all(a[1] == b[1] for k in th for a, b in zip(th[k], ou[k]))
        argmax_flip = sum(int(np.argmax([x[0] for x in th[k]]) != np.argmax([x[0] for x in ou[k]])) for k in th)
        ties_th = sum(int(sum(x[0] == max(y[0] for y in th[k]) for x in th[k]) > 1) for k in th)
        gate["per_item"] = {"n_items": len(diffs), "max_abs_diff_p": float(max(diffs)), "mean_abs_diff_p": float(np.mean(diffs)),
                            "n_exact_equal": int(sum(d_ == 0 for d_ in diffs)), "labels_aligned": bool(same_lab),
                            "n_queries": len(th), "n_queries_argmax_differs": int(argmax_flip), "n_queries_tied_max_theirs": int(ties_th)}
    ff = wdir / f"their_eval_fingerprint_{step_key}.json"
    if ff.exists() and (wdir / "our_fingerprint.json").exists():
        A, Bf = json.loads(ff.read_text()), json.loads((wdir / "our_fingerprint.json").read_text())
        bad = [k for k in A if k not in Bf or any(abs(x - y) > 1e-9 * max(1.0, abs(x)) for x, y in zip(A[k][:2], Bf[k][:2])) or A[k][2] != Bf[k][2]]
        gate["fingerprint"] = {"n_tensors": len(A), "n_mismatch": len(bad), "mismatch_examples": bad[:10], "missing_in_ours": [k for k in A if k not in Bf][:10]}
    z = np.load(wdir / "infer_test.npz", allow_pickle=True)
    pos = {int(r): k for k, r in enumerate(te)}; col = {m: j for j, m in enumerate(models)}
    Pm = np.full((len(te), len(models)), np.nan)
    n_dup, max_dup_diff = 0, 0.0
    for idx, m, p in zip(z["index"], z["model"], z["p32"]):
        a, b = pos[int(idx)], col[str(m)]
        if not np.isnan(Pm[a, b]):
            n_dup += 1; max_dup_diff = max(max_dup_diff, abs(Pm[a, b] - p)); continue
        Pm[a, b] = p
    assert np.isfinite(Pm).all(), "missing (test row, model) predictions"
    S01 = np.nan_to_num(pool["scores_nan"], nan=0.0)
    lt = labels[te]; pick = Pm.argmax(1)
    lam0 = float(np.mean([S01[te][lt == t][np.arange((lt == t).sum()), pick[lt == t]].mean() for t in sorted(set(lt.tolist()))])) * 100
    pred_dir = wdir.parent / ("predictions_smoke" if smoke else "predictions"); pred_dir.mkdir(exist_ok=True)
    npz = pred_dir / f"split_{split}_head_0.npz"
    if gate["pass"]:
        np.savez_compressed(npz, test_indices=te, predictions=Pm.astype(np.float32), model_names=np.asarray(models), model_costs=pool["costs"])
    prep_m = json.loads((wdir / "prep.json").read_text())
    tm = {}
    for f in sorted(wdir.glob("torch_mem_rank*.json")):
        d = json.loads(f.read_text()); tm[d["rank"]] = d
    log_txt = (wdir / "train.log").read_text(errors="replace")
    secs = [float(x) for x in re.findall(r"(\d+\.\d+)s/it", log_txt)]
    ts = [(int(st_), h * 3600 + mi * 60 + se) for h, mi, se, st_ in
          ((int(a), int(b), int(c), d) for a, b, c, d in re.findall(r"\[(\d\d):(\d\d):(\d\d)\] Epoch \d+ Step (\d+) \|", log_txt))]
    step_rates = [((t2 - t1) % 86400) / (s2 - s1) for (s1, t1), (s2, t2) in zip(ts, ts[1:]) if s2 > s1]
    man = {"split_seed": split, "smoke": smoke, "lrb_commit": LRB_COMMIT, "gate": gate, "prediction_file": str(npz) if gate["pass"] else None,
           "test_macro_lambda0": lam0, "eval_curve": [{k: e[k] for k in ("step", "macro_exact", "val_loss", "overall_sc_printed")} for e in ev["evals"]],
           "skipped_nonfinite_batches": ev["skipped_batches"], "deleted_checkpoints": ev["deleted"], "selected_checkpoint": ev["best"]["ckpt"],
           "test_dup_records_from_sampler_padding": n_dup, "test_dup_max_abs_diff": max_dup_diff, "prep": prep_m,
           "train_cmd": json.loads((wdir / "train_cmd.json").read_text()), "torch_memory": tm,
           "nvidia_smi_peak": json.loads((wdir / "train_mem.json").read_text()) if (wdir / "train_mem.json").exists() else None,
           "tqdm_s_per_it_last": secs[-1] if secs else None,
           "s_per_step_from_loss_lines": {"median": float(np.median(step_rates)) if step_rates else None,
                                          "mean": float(np.mean(step_rates)) if step_rates else None, "n_windows": len(step_rates)}, "infer": inf, "times_s": times, "hardware": hardware(),
           "output_map": "identity on P('Yes') (float32 softmax over the full vocabulary at the answer position)"}
    (wdir.parent / f"modelsat_split_{split}{'_smoke_' + smoke if smoke else ''}.json").write_text(json.dumps(man, indent=1))
    log(f"finalize split {split}: gate {gate}; test lambda=0 macro {lam0:.2f}; npz {npz if gate['pass'] else 'NOT WRITTEN (gate failed)'}")
    if not gate["pass"]:
        raise SystemExit("reproduction gate FAILED")


# ------------------------------------------------------------------ main
def main():
    role = os.environ.get("MSAT_ROLE")
    if role == "train_entry":
        return _train_entry()
    if role == "infer_entry":
        return _infer_entry()
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lengths", "run", "prep"])
    ap.add_argument("--base", required=True)
    ap.add_argument("--split", type=int)
    ap.add_argument("--smoke", choices=["longest", "random"], default=None)
    ap.add_argument("--port", type=int, default=29511)
    a = ap.parse_args()
    base = Path(a.base)
    if a.cmd == "lengths":
        pool = load_pool(base)
        _, info = truncated_queries(base, pool)
        out = {k: v for k, v in info.items() if k not in ("tokens", "tokens_after_cut")}
        (paths(base)["runs"] / "lengths.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1)); return
    tag = f"split_{a.split}" + (f"_smoke_{a.smoke}" if a.smoke else "")
    wdir = paths(base)["runs"] / tag
    wdir.mkdir(parents=True, exist_ok=True)
    times = {}
    t = time.time(); prep(base, a.split, a.smoke, wdir); times["prep"] = time.time() - t
    if a.cmd == "prep":
        return
    log(f"START {tag}")
    if not (wdir / "train_done.json").exists():
        times["train"] = train(base, wdir, a.smoke, a.port)
    ev = json.loads((wdir / "eval_log.json").read_text())
    assert ev["best"] is not None and ev["best"]["ckpt"] and os.path.isdir(ev["best"]["ckpt"]), ev.get("best")
    times["infer"] = infer(base, wdir, ev["best"]["ckpt"], a.port + 1)
    finalize(base, wdir, a.split, a.smoke, times)
    log(f"END {tag}")


if __name__ == "__main__":
    main()
