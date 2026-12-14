import sys, glob, torch, numpy as np
sys.path.insert(0, 'experiments/p1_proteus/scripts')
from proteus_aligned_core import Policy
cache = torch.load(glob.glob('/root/cache/stage1_matched_RB_split_1001_seed_0.pt')[0], weights_only=False)
Z = cache['Z'][cache['train'][:4000]].cuda()
for run in sorted(glob.glob('/root/out/v6_*/aligned_matched_RB_split_1001_seed_0/checkpoint.pt')):
    ck = torch.load(run, weights_only=False)
    pol = Policy(ck['policy']['b'].numel()).cuda(); pol.load_state_dict(ck['policy']); pol.eval()
    import json; res = json.load(open(run.replace('checkpoint.pt', 'result.json')))
    lo, hi = res['tau_range_used']; pol.tau_bounds = (lo, hi)
    print('==', run.split('/')[3], 'tau range', round(lo, 3), round(hi, 3), 'selected step', res['selected_step'])
    with torch.no_grad():
        for lam in (0.0, 1.0, 5.0, 20.0, 60.0):
            row = []
            for tau in np.linspace(lo, hi, 5):
                T = torch.full((len(Z),), float(tau), device='cuda'); L = torch.full_like(T, lam)
                a, b, _ = pol(Z, T, L); row.append(float((a/(a+b)).mean()))
            print(f'   lam={lam:5.1f} mu over tau:', [round(x, 3) for x in row])
    hist = res['history']; print('   training lambda range', round(min(h['dual'] for h in hist), 2), round(max(h['dual'] for h in hist), 2))
