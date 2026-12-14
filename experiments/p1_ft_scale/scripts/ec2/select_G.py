#!/usr/bin/env python3
"""Pre-registered lr selection for G (14B cross-encoder) and its split job file; same rule as select_E.py.

Adapted from select_E.py: lr selection for E and phase-2 job files (ANALYSIS_PLAN_20261027.md, amendment to E).

For each scale, waits until the three split-42 capability cells (lr 5e-5, 1e-4, 2e-4) exist on S3, picks
the lr with the lowest best-epoch validation masked BCE (test numbers are not read), writes the selection
to s3://.../p1_ft_scale/pool_E2/selection_<scale>.json and the phase-2 job file of that scale's pool:
  7B  -> pool big  : the name-only ablation on 6 splits (the 6-epoch trend runs were started at all three
                     lrs before selection, pool "trend"; only the selected lr's trend run is used)
  1.5B-> pool small: capability cells on splits 0-4
Run on an always-on box: python select_E.py   (polls every 5 min, exits when both pools are written)
"""
import json
import subprocess
import time

B = "s3://YOUR_BUCKET/p1_ft_scale"
LRS = [(5e-5, "5e-05"), (1e-4, "0.0001"), (2e-4, "0.0002")]
SCALES = {"14b": ("q14b", "Qwen/Qwen2.5-14B", "g14b")}


def s3_json(key):
    r = subprocess.run(["aws", "s3", "cp", f"{B}/{key}", "-"], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 and r.stdout else None


def s3_put(key, text):
    subprocess.run(["aws", "s3", "cp", "-", f"{B}/{key}"], input=text, text=True, check=True)


def jobs(scale, backbone, lr):
    if scale == "14b":
        return "\n".join(f"G_cap_14b_s{sp}|--backbone {backbone} --bb-lr {lr:g} --descriptor capability --split-seed {sp}"
                         for sp in (0, 1, 2, 3, 4)) + "\n"
    if scale == "7b":
        base = f"--backbone {backbone} --bb-lr {lr:g}"
        out = [f"E2_name_7b_s{sp}|{base} --descriptor name --split-seed {sp}" for sp in (42, 0, 1, 2, 3, 4)]
    else:
        out = [f"E2_cap_15b_s{sp}|--backbone {backbone} --bb-lr {lr:g} --descriptor capability --split-seed {sp}"
               for sp in (0, 1, 2, 3, 4)]
    return "\n".join(out) + "\n"


def main():
    done = set()
    while len(done) < len(SCALES):
        for scale, (short, backbone, pool) in SCALES.items():
            if scale in done:
                continue
            cells = {lab: s3_json(f"out/{short}_xencpack_capability_split_42_seed_0_lr{lab}_r8.json") for _, lab in LRS}
            if any(c is None for c in cells.values()):
                continue
            val = {lab: min(h["val_masked_bce"] for h in c["fit"]["history"]) for lab, c in cells.items()}
            lab = min(val, key=val.get)
            lr = dict((b, a) for a, b in LRS)[lab]
            sel = {"scale": scale, "rule": "min best-epoch val masked BCE, split 42", "val_bce": val,
                   "selected_lr": lr, "selected_epoch": {k: c["fit"]["selected_epoch"] for k, c in cells.items()},
                   "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            s3_put(f"pool_E2/selection_{scale}.json", json.dumps(sel, indent=1))
            s3_put(f"pool_E2/{pool}/jobs.txt", jobs(scale, backbone, lr))
            print(json.dumps(sel), flush=True)
            done.add(scale)
        if len(done) < len(SCALES):
            time.sleep(300)


if __name__ == "__main__":
    main()
