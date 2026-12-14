import sys, argparse, numpy as np, torch, torch.nn as nn
from pathlib import Path
sys.path.insert(0, 'experiments/p1_proteus/scripts')
import proteus_aligned as pa
old = pa.legacy_module()
a = argparse.Namespace(pool='RB', protocol='paper', split_seed=1001, seed=0,
                       sprout_prompts=Path('experiments/p1_proteus/data/sprout_prompts.jsonl'))
d = pa.load_data(a, old)
from transformers import AutoTokenizer
import transformers; print('transformers', transformers.__version__, flush=True)
tok = AutoTokenizer.from_pretrained(old.ENC)
chunks, n_tok, info = old.tokenize(d['texts'], tok)
n_tok = np.asarray(n_tok)
Y = torch.tensor(d['scores']); V = torch.tensor(d['valid']); ti = d['train']
torch.manual_seed(0); np.random.seed(0)
enc = old.Encoder(len(d['models'])).cuda()
bad = [n for n, p in enc.named_parameters() if not torch.isfinite(p).all()]
print('nonfinite params at init', bad[:5], flush=True)
bufs = [n for n, b in enc.named_buffers() if b.is_floating_point() and not torch.isfinite(b).all()]
print('nonfinite buffers at init', bufs[:5], flush=True)
order = np.random.permutation(len(ti))
b1 = ti[order[32:64]]
enc.eval()
with torch.no_grad():
    for mb in old.chunk_microbatches(b1, chunks):
        _, lg = enc([chunks[i] for i in mb], [n_tok[i] for i in mb], tok.pad_token_id, 'cuda')
        print('fresh fwd bf16 batch1 finite', bool(torch.isfinite(lg).all()), flush=True)
opt = torch.optim.AdamW([{"params": enc.bb.parameters(), "lr": 2e-5},
                         {"params": list(enc.proj.parameters()) + list(enc.perf.parameters()), "lr": 3e-4}], weight_decay=0.01)
enc.train(); sl = ti[order[:32]]; denom = float(V[sl].sum()) + 1e-8
opt.zero_grad()
for mb in old.chunk_microbatches(sl, chunks):
    _, logit = enc([chunks[i] for i in mb], [n_tok[i] for i in mb], tok.pad_token_id, 'cuda')
    loss = (nn.functional.binary_cross_entropy_with_logits(logit, Y[mb].cuda(), reduction='none') * V[mb].cuda()).sum() / denom
    loss.backward()
nog = [n for n, p in enc.named_parameters() if p.requires_grad and p.grad is None]
badg = [n for n, p in enc.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
print('params with no grad', len(nog), nog[:5], flush=True)
print('nonfinite grads', badg[:5], flush=True)
torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0); opt.step()
bad = [n for n, p in enc.named_parameters() if not torch.isfinite(p).all()]
print('nonfinite params after step', len(bad), bad[:8], flush=True)
print('DBGDONE', flush=True)
