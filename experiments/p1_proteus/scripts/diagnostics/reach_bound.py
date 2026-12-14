import sys, glob, json, numpy as np, torch
sys.path.insert(0, 'experiments/p1_proteus/scripts')
import argparse
from pathlib import Path
import proteus_aligned as pa
from proteus_aligned_core import Policy, make_scoring_costs, PercentileEMA
old = pa.legacy_module()
a = argparse.Namespace(pool='RB_PAPER', protocol='paper', split_seed=1001, seed=0, sprout_prompts=Path('x'))
d = pa.load_data(a, old)
cache = torch.load('/root/cache/stage1_paper_RB_PAPER_split_1001_seed_0.pt', weights_only=False)
P = cache['logits'].sigmoid().float(); te, vi = d['test'], d['val']
Y = torch.tensor(d['scores']).float(); raw = torch.tensor(d['costs']).float()
def rep(name, idx):
    Pt, Yt = P[idx], Y[idx]
    pick = Pt.argmax(1); acc = Yt.gather(1, pick[:, None]).mean()*100
    print(f'[{name}] head argmax-p routing: micro {acc:.1f}% at ${raw[pick].mean()*1000:.2f}/1K | query oracle {Yt.max(1).values.mean()*100:.1f}% | best single {Yt.mean(0).max()*100:.1f}%')
    # head-only Pareto: argmax p - lam*c over lam
    best = []
    for lam in np.concatenate([[0], np.geomspace(1, 3000, 40)]):
        pk = (Pt - lam*raw).argmax(1); best.append((float(raw[pk].mean()*1000), float(Yt.gather(1, pk[:, None]).mean()*100)))
    at = [b for b in best if b[0] <= 0.40]
    print(f'   head + cost sweep: best micro at <= $0.40/1K: {max(at, key=lambda x: x[1]) if at else None}; overall max {max(best, key=lambda x: x[1])}')
    for f in sorted(glob.glob('/root/out/v7_*/aligned_paper_RB_PAPER_split_1001_seed_0/checkpoint.pt')):
        ck = torch.load(f, weights_only=False); pol = Policy(raw.numel()); pol.load_state_dict(ck['policy'])
        res = json.load(open(f.replace('checkpoint.pt', 'result.json'))); mode = res['arguments']['routing_cost_scale']
        norm = PercentileEMA(); norm.load_state_dict(ck['normalizer']); c = make_scoring_costs(raw, mode, norm)
        reach = torch.zeros_like(Pt, dtype=torch.bool)
        with torch.no_grad():
            for mu in np.linspace(0, 1, 401):
                M = torch.full((len(Pt),), float(mu)); reach[torch.arange(len(Pt)), pol.scores(Pt, M, c).argmax(1)] = True
        ub = (Yt.masked_fill(~reach, -1).max(1).values).mean()*100
        print(f'   {f.split("/")[3]:28s} reachable models/query {reach.float().sum(1).mean():.2f} | UPPER BOUND any PROTEUS policy: {ub:.1f}%')
rep('validation', vi); rep('test', te)
print('PROTEUS paper Table 2 (RB): 90.1% at $0.33/1K; oracle 91.4%')
