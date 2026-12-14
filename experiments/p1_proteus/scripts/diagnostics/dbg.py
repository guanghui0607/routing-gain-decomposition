import sys, argparse, numpy as np, torch, torch.nn as nn
from pathlib import Path
sys.path.insert(0, 'experiments/p1_proteus/scripts')
import proteus_aligned as pa
old = pa.legacy_module()
a = argparse.Namespace(pool='RB', protocol='paper', split_seed=1001, seed=0,
                       sprout_prompts=Path('experiments/p1_proteus/data/sprout_prompts.jsonl'))
d = pa.load_data(a, old)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(old.ENC)
chunks, n_tok, info = old.tokenize(d['texts'], tok)
n_tok = np.asarray(n_tok)
print('n_tok min', n_tok.min(), 'n zero', int((n_tok == 0).sum()), 'empty chunks', sum(1 for cs in chunks if len(cs) == 0), flush=True)
Y = torch.tensor(d['scores']); V = torch.tensor(d['valid'])
ti = d['train']
for gc in (True, False):
    torch.manual_seed(0); np.random.seed(0)
    enc = old.Encoder(len(d['models'])).cuda()
    if gc: enc.bb.gradient_checkpointing_enable()
    opt = torch.optim.AdamW([{"params": enc.bb.parameters(), "lr": 2e-5},
                             {"params": list(enc.proj.parameters()) + list(enc.perf.parameters()), "lr": 3e-4}], weight_decay=0.01)
    enc.train(); order = np.random.permutation(len(ti)); first = None
    for step, k in enumerate(range(0, 32 * 300, 32)):
        sl = ti[order[k:k + 32]]; denom = float(V[sl].sum()) + 1e-8
        opt.zero_grad()
        for mb in old.chunk_microbatches(sl, chunks):
            _, logit = enc([chunks[i] for i in mb], [n_tok[i] for i in mb], tok.pad_token_id, 'cuda')
            if not torch.isfinite(logit).all() and first is None:
                first = (step, [int(i) for i in mb][:5], [int(n_tok[i]) for i in mb][:5])
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, Y[mb].cuda(), reduction='none') * V[mb].cuda()).sum() / denom
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()
        if step % 50 == 0 or not torch.isfinite(gn):
            print(f'gc={gc} step {step} loss {loss.item():.4f} gradnorm {gn.item():.3f}', flush=True)
        if first is not None:
            print('FIRST NONFINITE logit', first, flush=True); break
    del enc, opt; torch.cuda.empty_cache()
print('DBGDONE', flush=True)
