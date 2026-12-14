#!/usr/bin/env python3
"""Unit tests for xenc_pack.py on a tiny random Qwen2 with LoRA (dropout 0 so passes are deterministic).

1 packed == separate full forwards of [query + descriptor_k] (embeddings)
2 packed == separate full forwards (LoRA gradients of the same loss), so the query side receives the
  gradient of every suffix exactly as in 13 separate passes
3 packing isolation: an item's embeddings do not change when other queries share its sequence
4 two-pass chunk gradient in step_backward == direct autograd through pooled_embedding
5 step_backward on a mixed step (packed singles + a chunked query) == direct autograd of the step loss
6 predict_logits: eval-mode values, restores train mode
7 pack_groups: respects the token budget, covers every query once
8 (GPU only) bf16 autocast vs fp32 packed embeddings within tolerance
9 tests 1-2 again with gradient checkpointing on (as in real runs)
10 predict_logits runs in eval mode (non-zero dropout: eval output deterministic and != train output)
11 descriptor_texts uses only the rows passed in, masks invalid rows, includes price
12 per-query suffixes: packed == separate forwards of [query + its own suffix_k] (embeddings, LoRA grads)
13 Suffixes assembly: S[i] = base + mid[key] + tail, total() == actual length; pack_groups budget with
   heterogeneous suffix lengths
14 knn_accuracy leakage: never uses rows outside inner-train, never a query's own row, only same dataset;
   validation/test rows use all inner-train rows of their dataset; 5-fold out-of-fold for inner-train
15 build_suffixes owntask/knn: each query gets its own dataset's accuracy / its own kNN value
Run on EC2: python test_xenc_pack.py
"""
import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("xenc_pack", HERE / "xenc_pack.py")
XP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(XP)

from transformers import Qwen2Config, Qwen2Model  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FAIL = []


def check(name, err, tol):
    ok = err <= tol
    print(f"{'PASS' if ok else 'FAIL'} {name}: max err {err:.2e} (tol {tol:.0e})", flush=True)
    if not ok:
        FAIL.append(name)


def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    cfg._attn_implementation = "sdpa"
    bb = Qwen2Model(cfg).to(DEV).float()
    bb = get_peft_model(bb, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
                                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                       "gate_proj", "up_proj", "down_proj"]))
    for n, p in bb.named_parameters():      # non-zero B so LoRA actually changes the forward
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.05)
    head = XP.PairHead(64).to(DEV)
    head.net[2].p = 0.0
    return bb, head


def separate(bb, prefix, suf):
    out = []
    for s in suf:
        ids = torch.tensor([prefix + s], device=DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=XP.AMP):
            hs = bb(input_ids=ids, use_cache=False).last_hidden_state[0].float()
        out.append(hs[len(prefix):].mean(0))
    return torch.stack(out)


def lora_grads(bb):
    return torch.cat([p.grad.flatten() for n, p in bb.named_parameters() if p.requires_grad and p.grad is not None])


def zero(bb, head):
    for p in list(bb.parameters()) + list(head.parameters()):
        p.grad = None


def main():
    XP.AMP = False
    bb, head = tiny()
    bb.train(); head.train()
    g = torch.Generator().manual_seed(1)
    rnd = lambda n: torch.randint(5, 200, (n,), generator=g).tolist()
    suf = [rnd(int(k)) for k in (3, 7, 5, 9)]
    items = [rnd(11), rnd(4), rnd(17)]

    # 1
    packed = XP.pack_embeddings(bb, items, suf, DEV, shared=True)
    ref = torch.stack([separate(bb, p, suf) for p in items])
    check("1 packed == separate embeddings", float((packed - ref).abs().max()), 1e-5)

    # 2
    y = torch.rand(len(items), len(suf), generator=g).round().to(DEV)
    zero(bb, head)
    sum(XP.bce_sum(head, packed[n], y[n], torch.ones_like(y[n])) for n in range(len(items))).backward()
    gp = lora_grads(bb)
    zero(bb, head)
    sum(XP.bce_sum(head, separate(bb, p, suf), y[n], torch.ones_like(y[n])) for n, p in enumerate(items)).backward()
    gs = lora_grads(bb)
    check("2 packed == separate LoRA gradients", float((gp - gs).abs().max() / (gs.abs().max() + 1e-12)), 1e-4)
    zero(bb, head)

    # 3
    with torch.no_grad():
        alone = XP.pack_embeddings(bb, [items[1]], suf, DEV, shared=True)[0]
        shared = XP.pack_embeddings(bb, items, suf, DEV, shared=True)[1]
    check("3 packing isolation", float((alone - shared).abs().max()), 1e-5)

    # 4 and 5: query 0 chunked into 3 chunks, queries 1-2 single chunk
    long_q = rnd(23)
    chunks = [[long_q[0:10], long_q[10:20], long_q[20:23]], [items[0]], [items[2]]]
    lengths = [23, len(items[0]), len(items[2])]
    Y = torch.rand(3, len(suf), generator=g).round()
    V = torch.ones(3, len(suf)); V[1, 2] = 0.0
    zero(bb, head)
    pooled = XP.pooled_embedding(bb, chunks[0], lengths[0], suf, DEV)
    (XP.bce_sum(head, pooled, Y[0].to(DEV), V[0].to(DEV)) / float(V[[0]].sum())).backward()
    g_direct = lora_grads(bb)
    zero(bb, head)
    XP.step_backward(bb, head, [0], chunks, lengths, Y, V, suf, 10_000, DEV)
    g_two = lora_grads(bb)
    check("4 two-pass chunk gradient", float((g_two - g_direct).abs().max() / (g_direct.abs().max() + 1e-12)), 1e-4)

    zero(bb, head)
    sl = [0, 1, 2]
    denom = float(V[sl].sum())
    emb = [XP.pooled_embedding(bb, chunks[i], lengths[i], suf, DEV) for i in sl]
    loss_ref = sum(XP.bce_sum(head, emb[i], Y[i].to(DEV), V[i].to(DEV)) for i in sl) / denom
    loss_ref.backward()
    g_ref = lora_grads(bb)
    gh_ref = torch.cat([p.grad.flatten() for p in head.parameters()])
    zero(bb, head)
    loss_val = XP.step_backward(bb, head, sl, chunks, lengths, Y, V, suf, 10_000, DEV)
    g_step = lora_grads(bb)
    gh_step = torch.cat([p.grad.flatten() for p in head.parameters()])
    check("5 mixed step loss", abs(loss_val - float(loss_ref)), 1e-5)
    check("5 mixed step LoRA gradients", float((g_step - g_ref).abs().max() / (g_ref.abs().max() + 1e-12)), 1e-4)
    check("5 mixed step head gradients", float((gh_step - gh_ref).abs().max() / (gh_ref.abs().max() + 1e-12)), 1e-4)
    zero(bb, head)

    # 6
    bb.train(); head.train()
    pl = XP.predict_logits(bb, head, [2, 0], chunks, lengths, suf, 10_000, DEV)
    restored = bb.training and head.training
    bb.eval(); head.eval()
    with torch.no_grad():
        ref6 = torch.stack([head(XP.pooled_embedding(bb, chunks[i], lengths[i], suf, DEV)).cpu() for i in (2, 0)])
    bb.train(); head.train()
    check("6 predict_logits values (order kept)", float((pl - ref6).abs().max()), 1e-5)
    check("6 predict_logits restores train mode", 0.0 if restored else 1.0, 0.0)

    # 7
    lens = torch.randint(1, 300, (200,), generator=g).tolist()
    ch = [[[0] * L] for L in lens]
    suf_len, budget = 40, 1000
    packs = XP.pack_groups(list(range(200)), ch, [[0] * 15, [0] * 25], budget)
    over = max(sum(lens[i] + suf_len for i in p) for p in packs) - budget
    covered = sorted(i for p in packs for i in p) == list(range(200))
    check("7 pack_groups within budget", max(0, over), 0)
    check("7 pack_groups covers each query once", 0.0 if covered else 1.0, 0.0)

    # 8
    if DEV == "cuda":
        with torch.no_grad():
            XP.AMP = False
            f32 = XP.pack_embeddings(bb, items, suf, DEV, shared=True)
            XP.AMP = True
            b16 = XP.pack_embeddings(bb, items, suf, DEV, shared=True)
            XP.AMP = False
        check("8 bf16 vs fp32 packed (relative)", float((b16 - f32).abs().max() / f32.abs().max()), 5e-2)
    else:
        print("SKIP 8 bf16 (no GPU)")

    # 9
    bb.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bb.base_model.model.enable_input_require_grads()
    bb.train()
    packed = XP.pack_embeddings(bb, items, suf, DEV, shared=True)
    check("9 packed == separate embeddings (grad ckpt)", float((packed - ref).abs().max()), 1e-5)
    zero(bb, head)
    sum(XP.bce_sum(head, packed[n], y[n], torch.ones_like(y[n])) for n in range(len(items))).backward()
    check("9 packed == separate LoRA gradients (grad ckpt)",
          float((lora_grads(bb) - gs).abs().max() / (gs.abs().max() + 1e-12)), 1e-4)
    zero(bb, head)

    # 10
    head.net[2].p = 0.5
    bb.train(); head.train()
    with torch.no_grad():
        tr_out = head(XP.pack_embeddings(bb, [items[0]], suf, DEV, shared=True)[0]).cpu()
    p1 = XP.predict_logits(bb, head, [1], chunks, lengths, suf, 10_000, DEV)
    p2 = XP.predict_logits(bb, head, [1], chunks, lengths, suf, 10_000, DEV)
    check("10 predict deterministic under dropout (eval mode)", float((p1 - p2).abs().max()), 0.0)
    check("10 train-mode output differs (dropout active)", 0.0 if float((tr_out - p1[0]).abs().max()) > 1e-4 else 1.0, 0.0)
    head.net[2].p = 0.0

    # 11
    import numpy as np
    sc = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]], np.float32)
    va = np.array([[1, 1], [1, 1], [1, 0], [1, 1]], np.float32)
    lb = np.array(["a", "a", "b", "b"])
    d = XP.descriptor_texts(["m0", "m1"], np.array([0.002, 0.001]), sc, va, lb, "capability")
    ok = ("a 0.50, b 0.50" in d[0] and "a 0.50, b 0.00" in d[1] and "price rank 2/2 | $2.000 per 1K" in d[0]
          and "price rank 1/2" in d[1])
    dn = XP.descriptor_texts(["m0", "m1"], np.array([0.002, 0.001]), sc, va, lb, "name")
    check("11 descriptor masking, price, name-only", 0.0 if ok and "accuracy" not in dn[0] else 1.0, 0.0)
    print(d, dn)

    # 12
    XP.AMP = False
    bb.base_model.model.gradient_checkpointing_disable()
    bb.train(); head.train(); head.net[2].p = 0.0
    per = [[rnd(int(k)) for k in (2, 6, 4, 8)], [rnd(int(k)) for k in (5, 3, 7, 1)], [rnd(int(k)) for k in (9, 2, 2, 3)]]
    packed = XP.pack_embeddings(bb, items, per, DEV)
    ref12 = torch.stack([separate(bb, p, per[n]) for n, p in enumerate(items)])
    check("12 per-query packed == separate embeddings", float((packed - ref12).abs().max()), 1e-5)
    zero(bb, head)
    sum(XP.bce_sum(head, packed[n], y[n], torch.ones_like(y[n])) for n in range(len(items))).backward()
    gp12 = lora_grads(bb); zero(bb, head)
    sum(XP.bce_sum(head, separate(bb, p, per[n]), y[n], torch.ones_like(y[n])) for n, p in enumerate(items)).backward()
    gs12 = lora_grads(bb); zero(bb, head)
    check("12 per-query packed == separate LoRA gradients", float((gp12 - gs12).abs().max() / (gs12.abs().max() + 1e-12)), 1e-4)

    # 13
    base = [[1, 2], [3], [4, 5, 6], [7]]
    mid = {"a": [10], "bb": [11, 12], "n/a": [13, 14, 15]}
    keys = [["a", "bb", "a", "n/a"], ["bb", "bb", "n/a", "a"], ["a", "a", "a", "a"]]
    S = XP.Suffixes(base=base, mid=mid, keys=keys, tail=[99])
    ok = (S[1][2] == [4, 5, 6, 13, 14, 15, 99] and S[0][1] == [3, 11, 12, 99]
          and all(S.total(i) == sum(len(x) for x in S[i]) for i in range(3)) and S.M == 4 and S.max_total(3) == max(S.total(i) for i in range(3)))
    check("13 Suffixes assembly and totals", 0.0 if ok else 1.0, 0.0)
    keys200 = [[["a", "bb", "n/a"][(i + j) % 3] for j in range(4)] for i in range(200)]
    S200 = XP.Suffixes(base=base, mid=mid, keys=keys200, tail=[99])
    packs = XP.pack_groups(list(range(200)), ch, S200, budget)
    over = max(sum(lens[i] + S200.total(i) for i in p) for p in packs) - budget
    check("13 pack_groups budget with per-query suffixes", max(0, over), 0)
    sh = XP.shard_step(list(range(40)), ch, S200, 3)
    check("13 shard_step partition (per-query)", 0.0 if sorted(i for p in sh for i in p) == list(range(40)) else 1.0, 0.0)

    # 14
    rs = np.random.RandomState(0)
    n14, M14 = 600, 3
    lab = np.array(["x"] * 300 + ["y"] * 300)
    emb = rs.randn(n14, 8).astype(np.float32)
    ti = np.concatenate([np.arange(0, 200), np.arange(300, 500)])
    qi = np.concatenate([np.arange(200, 300), np.arange(500, 600)])
    # (a) rows outside inner-train carry score 1, inner-train rows 0 -> every kNN value must be 0
    sc = np.zeros((n14, M14), np.float32); sc[qi] = 1.0
    va = np.ones((n14, M14), np.float32)
    acc = XP.knn_accuracy(emb, lab, sc, va, ti, qi, k=16)
    a_ok = np.nanmax(acc[np.concatenate([ti, qi])]) == 0.0 and not np.isnan(acc[np.concatenate([ti, qi])]).any()
    # (b) own row never used: each inner-train row is its own nearest point (duplicated far-apart embeddings)
    emb2 = np.zeros((n14, 400), np.float32); emb2[ti] = np.eye(400, dtype=np.float32); emb2[qi] = rs.randn(len(qi), 400)
    sc3 = np.zeros((n14, M14), np.float32); sc3[ti[0]] = 1.0           # only row ti[0] scores 1
    acc3 = XP.knn_accuracy(emb2, lab, sc3, va, ti, qi, k=400)
    b_ok = acc3[ti[0], 0] == 0.0                                     # its own 1 is never counted
    # (c) same dataset only: dataset y rows score 1, dataset x rows score 0 -> x queries get 0, y queries 1
    sc4 = np.zeros((n14, M14), np.float32); sc4[lab == "y"] = 1.0
    acc4 = XP.knn_accuracy(emb, lab, sc4, va, ti, qi, k=50)
    c_ok = np.nanmax(acc4[lab == "x"]) == 0.0 and np.nanmin(acc4[np.concatenate([ti, qi])][lab[np.concatenate([ti, qi])] == "y"]) == 1.0
    # (d) val/test with k >= |inner-train of dataset| equals the dataset's inner-train mean; inner-train rows
    #     with k large equal the mean over the OTHER folds (never all rows)
    sc5 = rs.rand(n14, M14).astype(np.float32)
    acc5 = XP.knn_accuracy(emb, lab, sc5, va, ti, qi, k=1000)
    # rebuild the folds exactly as knn_accuracy does (RandomState(0), per dataset in sorted order)
    rr = np.random.RandomState(0); fold = {}
    for t in ("x", "y"):
        w = ti[lab[ti] == t]
        for i, f in zip(w, rr.permutation(len(w)) % 5):
            fold[int(i)] = int(f)
    tx = ti[lab[ti] == "x"]; fx = np.array([fold[int(i)] for i in tx])
    exp_train = sc5[tx[fx != fold[int(ti[0])]]].mean(0)                       # ti[0]'s other four folds
    exp_test = np.mean([sc5[tx[fx != f]].mean(0) for f in range(5)], axis=0)  # mean over the five 4/5 pools
    d_ok = np.allclose(acc5[ti[0]], exp_train, atol=1e-6) and np.allclose(acc5[200], exp_test, atol=1e-6)
    # (e) invalid neighbours are masked
    va6 = np.ones((n14, M14), np.float32); va6[:, 1] = 0.0
    acc6 = XP.knn_accuracy(emb, lab, sc5, va6, ti, qi, k=16)
    e_ok = np.isnan(acc6[np.concatenate([ti, qi]), 1]).all() and not np.isnan(acc6[np.concatenate([ti, qi]), 0]).any()
    for nm, ok in (("a never uses val/test rows", a_ok), ("b own row never counted", b_ok), ("c same dataset only", c_ok),
                   ("d val/test use all inner-train; inner-train out-of-fold", d_ok), ("e invalid masked", e_ok)):
        check(f"14 knn_accuracy {nm}", 0.0 if ok else 1.0, 0.0)

    # 15
    class Tok:
        def __call__(self, x, add_special_tokens=False):
            return {"input_ids": [ord(c) % 200 for c in x]}
    dec = lambda ids: "".join(chr(i) for i in ids)
    lab15 = np.array(["x", "x", "y", "y", "x", "y"])
    sc15 = np.array([[1, 0], [1, 1], [0, 0], [0, 1], [0, 0], [1, 1]], np.float32)
    va15 = np.ones_like(sc15)
    ti15, qi15 = np.array([0, 1, 2, 3]), np.array([4, 5])
    S15, info15 = XP.build_suffixes("owntask", Tok(), ["m0", "m1"], np.array([0.001, 0.002]), sc15, va15, lab15,
                                    ti15, qi15, 2, None)
    t4 = dec(S15[4][1]); t5 = dec(S15[5][0])
    own_ok = "(x) 0.50" in t4 and "(y) 0.00" in t5 and t4.endswith(" | correct?")
    check("15 owntask: query's own dataset accuracy", 0.0 if own_ok else 1.0, 0.0)
    import tempfile, os
    embf = os.path.join(tempfile.mkdtemp(), "e.npy")
    np.save(embf, np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9], [1, 0.05], [0.05, 1]], np.float32))
    S16, info16 = XP.build_suffixes("knn", Tok(), ["m0", "m1"], np.array([0.001, 0.002]), sc15, va15, lab15,
                                    ti15, qi15, 1, embf)
    t = dec(S16[4][0])    # query 4 (dataset x), nearest inner-train x row is 0 (m0 score 1)
    knn_ok = "most similar training questions 1.00 | correct?" in t and "train accuracy" in t
    check("15 knn: query's own nearest-neighbour value in its text", 0.0 if knn_ok else 1.0, 0.0)
    print(t4, "||", t)

    print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
