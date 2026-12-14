#!/usr/bin/env python3
"""Equivalence tests for ft_fsdp.py (tiny random Qwen2, fp32, no autocast, dropout-free).
Run: python -m torch.distributed.run --nproc_per_node 2 test_ft_fsdp.py
1 FSDP step gradient (uneven rank loads padded with dummy units, chunked queries, global denominator,
  loss x world) == plain single-process autograd gradient of the whole step, for backbone and head
2 summed step loss == single-process loss
3 clip_joint scales exactly like torch clip_grad_norm_ over all parameters
4 embed_sharded == single-process mean-pooled embeddings (order kept)
"""
import copy
import importlib.util
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ft_fsdp", HERE / "ft_fsdp.py")
FF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FF)
FS = FF.FS
from transformers import Qwen2Config, Qwen2Model  # noqa: E402


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dev = f"cuda:{torch.cuda.current_device()}"
    FF.AMP = False
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    cfg._attn_implementation = "sdpa"
    base = Qwen2Model(cfg).float()
    head0 = FS.Head(64, 4)
    for m in head0.modules():                  # Head has Dropout(0.1): off, so both sides are deterministic
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    ref_bb, ref_head = copy.deepcopy(base).to(dev), copy.deepcopy(head0).to(dev)
    fs_base = copy.deepcopy(base)
    fs_base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})   # as in main()
    fs_base.train()
    bb = FF.wrap(fs_base, dev)
    head = copy.deepcopy(head0).to(dev)
    g = torch.Generator().manual_seed(1)
    rnd = lambda n: torch.randint(5, 200, (n,), generator=g).tolist()
    long_q = rnd(23)
    # query 0 chunked into 3, query 5 chunked into 2, others single; lengths uneven so ranks differ in work
    chunks = [[long_q[0:10], long_q[10:20], long_q[20:23]]] + [[rnd(n)] for n in (11, 4, 17, 8)] + \
             [[rnd(9), rnd(5)]] + [[rnd(n)] for n in (30, 6, 3)]
    lengths = [sum(len(c) for c in ch) for ch in chunks]
    N = len(chunks)
    Y = torch.rand(N, 4, generator=g).round()
    V = torch.ones(N, 4); V[2, 1] = 0.0; V[6, 3] = 0.0
    sl = list(range(N))
    denom = float(V[sl].sum()) + 1e-8
    fails = []

    # reference: plain autograd over the whole step on the unsharded model
    loss_ref = 0.0
    for i in sl:
        tot = sum(FF.forward_sum(ref_bb, *FS.pad([c], 0, dev))[0] for c in chunks[i])
        l = FS.objective_sum(ref_head((tot / lengths[i]).unsqueeze(0)), Y[[i]].to(dev), V[[i]].to(dev)) / denom
        l.backward(); loss_ref += float(l)
    gb_ref = {n: p.grad.detach().clone() for n, p in ref_bb.named_parameters()}
    gh_ref = torch.cat([p.grad.flatten() for p in ref_head.parameters()])

    mine = FF.shard(sl, chunks, world)[rank]
    loss = FF.step_grads(bb, head, mine, chunks, lengths, Y, V, denom, 20, 0, dev, world)
    FF.allreduce_head(head, world)
    t = torch.tensor([loss], device=dev); dist.all_reduce(t)
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    with FSDP.summon_full_params(bb, with_grads=True):
        gb = {n.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", ""): p.grad.detach().clone()
              for n, p in bb.named_parameters()}
    gh = torch.cat([p.grad.flatten() for p in head.parameters()])
    eb = max(float((gb[n] - gb_ref[n]).abs().max()) for n in gb_ref)
    sb = max(float(gb_ref[n].abs().max()) for n in gb_ref)
    e1 = eb / (sb + 1e-12)
    e1h = float((gh - gh_ref).abs().max() / (gh_ref.abs().max() + 1e-12))
    e2 = abs(float(t) - loss_ref)
    missing = set(gb_ref) - set(gb)
    ratios = sorted(float(gb[n].norm() / (gb_ref[n].norm() + 1e-20)) for n in gb_ref if gb_ref[n].norm() > 0)
    cosines = sorted(float(torch.nn.functional.cosine_similarity(gb[n].flatten(), gb_ref[n].flatten(), dim=0))
                     for n in gb_ref if gb_ref[n].norm() > 0)
    if rank == 0:
        print(f"diag: grad-norm ratio FSDP/ref min {ratios[0]:.4f} median {ratios[len(ratios)//2]:.4f} max {ratios[-1]:.4f}; "
              f"cosine min {cosines[0]:.4f} median {cosines[len(cosines)//2]:.4f}", flush=True)

    # 3 clip_joint vs torch clip over all reference params (max_norm small so clipping is active)
    tot_n = FF.clip_joint(bb, head, 1e-3)
    torch.nn.utils.clip_grad_norm_(list(ref_bb.parameters()) + list(ref_head.parameters()), 1e-3)
    with FSDP.summon_full_params(bb, with_grads=True):
        gb2 = {n.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", ""): p.grad.detach().clone()
               for n, p in bb.named_parameters()}
    e3 = max(float((gb2[n] - ref_bb.get_parameter(n).grad).abs().max()) for n in gb_ref) / \
        (max(float(ref_bb.get_parameter(n).grad.abs().max()) for n in gb_ref) + 1e-12)
    e3h = float((torch.cat([p.grad.flatten() for p in head.parameters()]) -
                 torch.cat([p.grad.flatten() for p in ref_head.parameters()])).abs().max())

    # 4 embed_sharded vs plain embeddings
    ix = [6, 0, 3, 5, 1, 8]
    E = FF.embed_sharded(bb, chunks, lengths, ix, 20, 0, dev, rank, world)
    with torch.no_grad():
        Er = torch.stack([sum(FF.forward_sum(ref_bb, *FS.pad([c], 0, dev))[0] for c in chunks[i]) / lengths[i]
                          for i in ix]).cpu()
    e4 = float((E - Er).abs().max())

    if rank == 0:
        print(f"shards: {FF.shard(sl, chunks, world)}  (ranks do different numbers of forwards -> dummy padding)")
        print(f"backbone params compared: {len(gb_ref)}, missing {sorted(missing)[:3]}")
        for name, err, tol in (("1 backbone step gradient FSDP == single", e1, 1e-5), ("1 head gradient", e1h, 1e-5),
                               ("2 step loss", e2, 1e-5), ("3 clip_joint backbone", e3, 1e-5), ("3 clip_joint head", e3h, 1e-7),
                               ("4 embed_sharded", e4, 1e-5)):
            ok = err <= tol and not missing
            print(f"{'PASS' if ok else 'FAIL'} {name}: max err {err:.2e} (tol {tol:.0e})", flush=True)
            fails += [] if ok else [name]
        print("ALL PASS" if not fails else f"FAILED: {fails}", flush=True)
    dist.destroy_process_group()
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
