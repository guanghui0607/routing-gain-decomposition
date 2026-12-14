#!/usr/bin/env python3
"""Pre-registered lr selection for the full-FT experiments J, L, M, N (ANALYSIS_PLAN_20261027.md) and their
split-stage job files. For each experiment, waits until its three split-42 grid cells exist on S3, picks the
lr with the lowest best-epoch validation masked BCE (test numbers are not read), writes
pool_E2/selection_<exp>.json and pool_E2/<exp>2/jobs.txt (splits 0-4, seed 0). Polls every 5 min.
Run on an always-on box: python select_ft.py
"""
import json
import subprocess
import time

B = "s3://YOUR_BUCKET/p1_ft_scale"
C = "--backbone Qwen/Qwen2.5-7B --token-budget 32768 --max-chunk 32768 --val-seed 0 --max-epochs 3"
EXPS = {
    # name: [(lr value, cell tag on split 42)], job template for split sp at the selected lr
    "ftj": ([(5e-6, "q7b_ft_split_42_seed_0_lr5e-6"), (2e-6, "q7b_ft_split_42_seed_0_lr2e-6"),
             (1e-5, "q7b_ft_split_42_seed_0_lr1e-5")],
            lambda sp, lr, lab: f"J_ft_7b_s{sp}|ft_scale.py {C} --arm ft --bb-lr {lab} --split-seed {sp} --tag-suffix _lr{lab}"),
    "ftl": ([(1e-4, "q7b_lora_split_42_seed_0_lr0.0001_r64"), (5e-5, "q7b_lora_split_42_seed_0_lr5e-05_r64"),
             (2e-4, "q7b_lora_split_42_seed_0_lr0.0002_r64")],
            lambda sp, lr, lab: f"L_lora64_7b_s{sp}|ft_scale.py {C} --arm lora --lora-r 64 --bb-lr {lr:g} --split-seed {sp}"),
    "ftm": ([(2e-6, "q14b_ftfsdp_split_42_seed_0_lr2e-06"), (1e-6, "q14b_ftfsdp_split_42_seed_0_lr1e-06"),
             (5e-6, "q14b_ftfsdp_split_42_seed_0_lr5e-06")],
            lambda sp, lr, lab: f"M_ft14b_s{sp}|ft_fsdp.py --backbone Qwen/Qwen2.5-14B --split-seed {sp} --bb-lr {lr:g}"),
    "ftn": ([(5e-6, "q7b_xencpack_capability_split_42_seed_0_lr5e-06_fullft"),
             (2e-6, "q7b_xencpack_capability_split_42_seed_0_lr2e-06_fullft"),
             (1e-5, "q7b_xencpack_capability_split_42_seed_0_lr1e-05_fullft")],
            lambda sp, lr, lab: f"N_xencft_7b_s{sp}|--backbone Qwen/Qwen2.5-7B --descriptor capability --arm ft --split-seed {sp} --bb-lr {lr:g}"),
}
LAB = {"ftj": {5e-6: "5e-6", 2e-6: "2e-6", 1e-5: "1e-5"}}


def s3_json(key):
    r = subprocess.run(["aws", "s3", "cp", f"{B}/{key}", "-"], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 and r.stdout else None


def s3_put(key, text):
    subprocess.run(["aws", "s3", "cp", "-", f"{B}/{key}"], input=text, text=True, check=True)


def main():
    done = set()
    while len(done) < len(EXPS):
        for name, (grid, tmpl) in EXPS.items():
            if name in done:
                continue
            cells = {lr: s3_json(f"out/{tag}.json") for lr, tag in grid}
            if any(c is None for c in cells.values()):
                continue
            val = {lr: min(h["val_masked_bce"] for h in c["fit"]["history"]) for lr, c in cells.items()}
            lr = min(val, key=val.get)
            lab = LAB.get(name, {}).get(lr, f"{lr:g}")
            sel = {"experiment": name, "rule": "min best-epoch val masked BCE, split 42",
                   "val_bce": {f"{k:g}": v for k, v in val.items()}, "selected_lr": lr,
                   "selected_epoch": {f"{k:g}": c["fit"]["selected_epoch"] for k, c in cells.items()},
                   "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            s3_put(f"pool_E2/selection_{name}.json", json.dumps(sel, indent=1))
            s3_put(f"pool_E2/{name}2/jobs.txt", "\n".join(tmpl(sp, lr, lab) for sp in (0, 1, 2, 3, 4)) + "\n")
            print(json.dumps(sel), flush=True)
            done.add(name)
        if len(done) < len(EXPS):
            time.sleep(300)


if __name__ == "__main__":
    main()
