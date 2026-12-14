import sys, numpy as np, torch
sys.path.insert(0, 'experiments/p1_proteus/scripts')
from proteus_aligned_core import Config, Policy, train_policy
torch.manual_seed(0); N = 4000
z = torch.randn(N, 256).cuda()
P = torch.tensor([[0.5, 1.0]]).repeat(N, 1).cuda(); Y = P.clone()
cost = torch.tensor([0.0, 1.0]).cuda()
def run(name, boost, freeze_b, steps=5000, src='candidates'):
    pol = Policy(2, initial_gamma=3.0).cuda(); pol.scoring_cost_mode = 'train_minmax'; pol.tau_bounds = (0.0, 1.0)
    with torch.no_grad(): pol.b.copy_(P.mean(0))
    if freeze_b: pol.b.requires_grad_(False)
    pol.z_stats = (z.mean(0), z.std(0))
    cfg = Config(steps=steps, reward_signal='predicted', boost_objective=boost, cost_ema_source=src, validation_every=10**9)
    out = train_policy(pol, z, P, Y, cost, (0.0, 1.0), cfg, seed=0)
    pol.eval(); rows = []
    with torch.no_grad():
        for t in np.linspace(0, 1, 6):
            T = torch.full((N,), float(t), device='cuda'); L = torch.full_like(T, 1.0)
            a, b, _ = pol(z, T, L); mu = a/(a+b)
            pick = pol.scores(P, mu, cost).argmax(1)
            rows.append(f'{t:.1f}:mu={float(mu.mean()):.2f},exp={float(pick.float().mean()):.2f}')
    print(f'{name:16s} gamma={float(pol.gamma()):.2f} b={[round(float(x),2) for x in pol.b]} | ' + ' '.join(rows), flush=True)
run('full + zstd', 'full', False)
run('full + zstd 10k', 'full', False, steps=10000)
run('quality + zstd', 'quality', False)
run('quality + zstd 10k', 'quality', False, steps=10000)
run('fixed b + zstd', 'full', True)
print('expected: exp=0 below tau~0.67, exp=1 above')
