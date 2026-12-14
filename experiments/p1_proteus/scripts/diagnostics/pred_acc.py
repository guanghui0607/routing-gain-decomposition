import sys, numpy as np, torch, argparse
from pathlib import Path
sys.path.insert(0, 'experiments/p1_proteus/scripts')
import proteus_aligned as pa
old = pa.legacy_module()
d = pa.load_data(argparse.Namespace(pool='RB_PAPER', protocol='paper', split_seed=1001, seed=0, sprout_prompts=Path('x')), old)
cache = torch.load('/root/cache/stage1_paper_RB_PAPER_split_1001_seed_0.pt', weights_only=False)
P = cache['logits'].sigmoid().float()[d['test']].numpy(); Y = d['scores'][d['test']]; c = np.asarray(d['costs'])
for lam in [0, 30, 100, 300, 1000]:
    pk = (P - lam*c).argmax(1); r = np.arange(len(pk))
    print(f'lam={lam:5d} cost ${c[pk].mean()*1000:.2f}/1K | TRUE accuracy {Y[r,pk].mean()*100:.1f}% | PREDICTED p of chosen model {P[r,pk].mean()*100:.1f}%')
print('calibration: mean predicted p over all (query, model) %.1f%% vs mean outcome %.1f%%' % (P.mean()*100, Y.mean()*100))
