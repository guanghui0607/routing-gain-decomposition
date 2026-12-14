#!/usr/bin/env python3
"""Data-parallel equivalence for xenc_pack.py (tiny random Qwen2 + LoRA, dropout 0).

Run: python -m torch.distributed.run --nproc_per_node 2 test_xenc_ddp.py
1 sharded step gradient (global denominator + all-reduce) == single-process gradient of the whole step
2 the summed step loss == single-process step loss
3 predict_sharded == predict_logits on the full index list (order kept)
4 shard_step is a partition of the step and identical on every rank
"""
import importlib.util
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("test_xenc_pack", HERE / "test_xenc_pack.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
XP = T.XP


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = f"cuda:{torch.cuda.current_device()}"
    T.DEV = dev
    XP.AMP = False
    bb, head = T.tiny()                     # same seed on every rank -> identical parameters
    bb.train(); head.train()
    g = torch.Generator().manual_seed(1)
    rnd = lambda n: torch.randint(5, 200, (n,), generator=g).tolist()
    suf = [rnd(int(k)) for k in (3, 7, 5, 9)]
    long_q = rnd(23)
    chunks = [[long_q[0:10], long_q[10:20], long_q[20:23]]] + [[rnd(int(n))] for n in (11, 4, 17, 8, 30, 6)]
    lengths = [sum(len(c) for c in ch) for ch in chunks]
    N = len(chunks)
    Y = torch.rand(N, len(suf), generator=g).round()
    V = torch.ones(N, len(suf)); V[2, 1] = 0.0; V[5, 3] = 0.0
    sl = list(range(N))
    params = list(head.parameters()) + [p for p in bb.parameters() if p.requires_grad]
    fails = []

    T.zero(bb, head)
    loss_full = XP.step_backward(bb, head, sl, chunks, lengths, Y, V, suf, 60, dev)
    g_full = torch.cat([p.grad.flatten() for p in params])
    T.zero(bb, head)
    parts = XP.shard_step(sl, chunks, suf, world)
    mine = parts[rank]
    loss = XP.step_backward(bb, head, mine, chunks, lengths, Y, V, suf, 60, dev,
                            denom=float(V[sl].sum()) + 1e-8) if mine else 0.0
    XP.allreduce_grads(params)
    t = torch.tensor([loss], device=dev); dist.all_reduce(t)
    g_dist = torch.cat([p.grad.flatten() for p in params])
    e1 = float((g_dist - g_full).abs().max() / (g_full.abs().max() + 1e-12))
    e2 = abs(float(t) - loss_full)

    # 5 bucketed all-reduce == one flat all-reduce (tiny buckets force many flushes)
    T.zero(bb, head)
    loss = XP.step_backward(bb, head, mine, chunks, lengths, Y, V, suf, 60, dev,
                            denom=float(V[sl].sum()) + 1e-8) if mine else 0.0
    XP.allreduce_grads(params, bucket=257)
    g_bucket = torch.cat([p.grad.flatten() for p in params])
    e5 = float((g_bucket - g_dist).abs().max() / (g_dist.abs().max() + 1e-12))
    allp = [None] * world
    dist.all_gather_object(allp, parts)
    part_ok = all(p == parts for p in allp) and sorted(i for p in parts for i in p) == sl

    ix = [5, 0, 3, 6, 1]
    p_full = XP.predict_logits(bb, head, ix, chunks, lengths, suf, 60, dev)
    p_sh = XP.predict_sharded(bb, head, ix, chunks, lengths, suf, 60, dev, rank, world)
    e3 = float((p_full - p_sh).abs().max())

    if rank == 0:
        for name, err, tol in (("1 sharded step gradient == single", e1, 1e-5), ("2 step loss", e2, 1e-5),
                               ("3 predict_sharded == predict_logits", e3, 1e-5),
                               ("5 bucketed all-reduce == flat", e5, 1e-6)):
            ok = err <= tol
            print(f"{'PASS' if ok else 'FAIL'} {name}: max err {err:.2e} (tol {tol:.0e})", flush=True)
            fails += [] if ok else [name]
        print(f"{'PASS' if part_ok else 'FAIL'} 4 shard_step partition identical on all ranks: {parts}", flush=True)
        fails += [] if part_ok else ["4"]
        print("ALL PASS" if not fails else f"FAILED: {fails}", flush=True)
    dist.destroy_process_group()
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
