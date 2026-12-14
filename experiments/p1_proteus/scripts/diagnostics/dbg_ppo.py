import sys, numpy as np, torch
sys.path.insert(0, 'experiments/p1_proteus/scripts')
from proteus_aligned_core import Policy
torch.manual_seed(0); N = 4000; z = torch.randn(N, 256).cuda()
def ppo(name, steps=5000, lr=3e-4, ent=0.01, epochs=4, batch=32, session=50, norm_adv=True, zscale=1.0):
    pol = Policy(2).cuda(); pol.tau_bounds = (0.0, 1.0)
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=0.01); rng = np.random.RandomState(0)
    for step in range(steps):
        if step % session == 0: tau = float(rng.uniform(0, 1))
        ids = rng.randint(0, N, size=batch); zb = z[ids]*zscale
        T = torch.full((batch,), tau, device='cuda'); L = torch.zeros_like(T)
        with torch.no_grad():
            a, b, v = pol(zb, T, L); d = torch.distributions.Beta(a, b); mu = d.sample().clamp(1e-6, 1-1e-6); old = d.log_prob(mu)
            r = -(mu - tau)**2; adv = r - v
            if norm_adv: adv = (adv - adv.mean())/adv.std().clamp_min(1e-8)
        for _ in range(epochs):
            a, b, v = pol(zb, T, L); d = torch.distributions.Beta(a, b); ratio = torch.exp(d.log_prob(mu) - old)
            loss = -torch.minimum(ratio*adv, ratio.clamp(0.8, 1.2)*adv).mean() + 0.5*((v-r)**2).mean() - ent*d.entropy().mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
    with torch.no_grad():
        out = []
        for t in np.linspace(0, 1, 6):
            T = torch.full((N,), float(t), device='cuda'); a, b, _ = pol(z*zscale, T, torch.zeros_like(T)); out.append(round(float((a/(a+b)).mean()), 2))
    print(f'{name:34s} mu(tau=0..1) = {out}', flush=True)
ppo('paper defaults')
ppo('no adv normalization', norm_adv=False)
ppo('z scaled 0.1', zscale=0.1)
ppo('lr 1e-3', lr=1e-3)
ppo('20k steps', steps=20000)
print('target: [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]')
