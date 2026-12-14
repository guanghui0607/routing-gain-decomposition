import sys, glob, json, math, torch, numpy as np
sys.path.insert(0, 'experiments/p1_proteus/scripts')
from proteus_aligned_core import Policy, reward, PercentileEMA
cache = torch.load('/root/cache/stage1_matched_RB_split_1001_seed_0.pt', weights_only=False)
ti = cache['train']; P = cache['logits'].sigmoid()[ti].cuda()
import importlib.util
spec = importlib.util.spec_from_file_location('L', 'experiments/p1_proteus/scripts/proteus.py'); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
pool = L.SSH.load_pool('RB'); Y = torch.tensor(np.nan_to_num(pool['scores'])[ti]).float().cuda()
raw = torch.tensor(pool['costs']).float().cuda()
for run in ['v6_paper_minmax', 'v6_auto_minmax']:
    ck = torch.load(f'/root/out/{run}/aligned_matched_RB_split_1001_seed_0/checkpoint.pt', weights_only=False)
    res = json.load(open(f'/root/out/{run}/aligned_matched_RB_split_1001_seed_0/result.json'))
    pol = Policy(raw.numel()).cuda(); pol.load_state_dict(ck['policy'])
    norm = PercentileEMA(); norm.load_state_dict(ck['normalizer']); rc = norm.normalize(raw)
    c = (raw-raw.min())/(raw.max()-raw.min())
    lo, hi = res['tau_range_used']; mus = np.linspace(0, 1, 21)
    print('==', run, 'gamma %.2f' % float(pol.gamma()), 'b', [round(float(x), 2) for x in pol.b])
    for tau in np.linspace(lo, hi, 5):
        Rp, Ry, acc, cost = [], [], [], []
        for mu in mus:
            M = torch.full((len(P),), float(mu), device='cuda')
            with torch.no_grad(): pick = pol.scores(P, M, c).argmax(1)
            pp = P.gather(1, pick[:, None]).squeeze(1); yy = Y.gather(1, pick[:, None]).squeeze(1)
            Rp.append(float(reward(pp, rc[pick], tau, 1.0, (lo, hi)).mean())); Ry.append(float(reward(yy, rc[pick], tau, 1.0, (lo, hi)).mean()))
            acc.append(float(yy.mean())); cost.append(float(raw[pick].mean())*1000)
        print(f'  tau {tau:.3f}: argmax mu (pred reward) {mus[int(np.argmax(Rp))]:.2f}  (true reward) {mus[int(np.argmax(Ry))]:.2f}')
    print('  mu ->  acc / cost($/1K):', ' '.join(f'{m:.1f}:{a:.3f}/{cc:.2f}' for m, a, cc in list(zip(mus, acc, cost))[::4]))
