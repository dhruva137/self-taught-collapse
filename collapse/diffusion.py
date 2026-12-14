"""The same chain, but the model is a small diffusion model.

Every generation trains a NEW diffusion model from scratch on N points, then
draws the next generation from it. Many independent chains run at once as one
batched network, which is only a speed trick: chains never share data or weights.

usage: python -m collapse.diffusion [generations] [chains per a] [steps] [out.json] [seed]
"""
import json
import math
import sys
import time

import torch

G, C, STEPS = (int(x) for x in (sys.argv[1:4] + ['100', '16', '1500'][len(sys.argv) - 1:]))
OUT = sys.argv[4] if len(sys.argv) > 4 else 'diffusion.json'
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 0
K, N, WIDTH, T = 8, 100, 96, 60
AS = [0.0, 0.005, 0.05]
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
gen = torch.Generator(dev).manual_seed(SEED)
M = C * len(AS)
a_of = torch.tensor(AS, device=dev).repeat_interleave(C)

ang = torch.arange(K, device=dev) * 2 * math.pi / K
centres = 1.3 * torch.stack([ang.cos(), ang.sin()], -1)


def real(m, n):
    k = torch.randint(K, (m, n), generator=gen, device=dev)
    return centres[k] + 0.05 * torch.randn(m, n, 2, generator=gen, device=dev)


def alpha_bar(t):  # cosine schedule, t in [0, 1]
    return torch.cos((t * 0.98 + 0.01) * math.pi / 2) ** 2


def feats(x, t):
    f = torch.pi * 2 ** torch.arange(4, device=dev)
    return torch.cat([x, t, torch.sin(f * x[..., :1]), torch.sin(f * x[..., 1:]), torch.cos(f * x[..., :1]),
                      torch.cos(f * x[..., 1:]), torch.sin(f * t), torch.cos(f * t)], -1)


SIZES = [3 + 24, WIDTH, WIDTH, WIDTH, 2]


def new_nets():
    ps = []
    for i, o in zip(SIZES[:-1], SIZES[1:]):
        w = torch.randn(M, i, o, generator=gen, device=dev) * math.sqrt((2 if o != 2 else 0.01) / i)
        ps += [w.requires_grad_(), torch.zeros(M, 1, o, device=dev, requires_grad=True)]
    return ps


def net(ps, x, t):
    h = feats(x, t)
    for j in range(0, len(ps), 2):
        h = torch.baddbmm(ps[j + 1], h, ps[j])
        if j < len(ps) - 2:
            h = torch.nn.functional.silu(h)
    return h


def fit(data):
    ps = new_nets()
    opt = torch.optim.Adam(ps, lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, 1e-5)
    for _ in range(STEPS):
        idx = torch.randint(N, (M, 128), generator=gen, device=dev)
        x0 = torch.gather(data, 1, idx[..., None].expand(-1, -1, 2))
        t = torch.rand(M, 128, 1, generator=gen, device=dev)
        e = torch.randn(x0.shape, generator=gen, device=dev)
        ab = alpha_bar(t)
        loss = ((net(ps, ab.sqrt() * x0 + (1 - ab).sqrt() * e, t) - e) ** 2).mean((1, 2)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return ps


@torch.no_grad()
def sample(ps, n):
    x = torch.randn(M, n, 2, generator=gen, device=dev)
    ts = torch.linspace(1, 0, T + 1, device=dev)
    for i in range(T):
        ab, nx = alpha_bar(ts[i]), alpha_bar(ts[i + 1])
        e = net(ps, x, ts[i].expand(M, n, 1))
        x0 = ((x - (1 - ab).sqrt() * e) / ab.sqrt()).clamp(-2.5, 2.5)
        s = ((1 - nx) / (1 - ab) * (1 - ab / nx)).clamp(min=0).sqrt()
        x = nx.sqrt() * x0 + (1 - nx - s ** 2).clamp(min=0).sqrt() * e + s * torch.randn(x.shape, generator=gen, device=dev)
    return x


def shares(x):
    d = torch.cdist(x, centres.expand(x.shape[0], -1, -1))
    near = d.min(-1)
    return torch.nn.functional.one_hot(near.indices, K).float().mean(1), (near.values > 0.4).float().mean(1)


def spread(x):
    """Root mean square distance of points from the mean of their own cluster."""
    one = torch.nn.functional.one_hot(torch.cdist(x, centres.expand(x.shape[0], -1, -1)).argmin(-1), K).float()
    mean = torch.einsum('mnk,mnd->mkd', one, x) / one.sum(1).clamp(min=1)[..., None]
    return ((x - torch.einsum('mnk,mkd->mnd', one, mean)) ** 2).sum(-1).mean(1).sqrt()


data, log, t0 = real(M, N), [], time.time()
for g in range(G + 1):
    p, off = shares(data)
    H = 1 - (p ** 2).sum(-1)
    log.append(dict(g=g, H=H.tolist(), off=off.tolist(), spread=spread(data).tolist(), p=p.tolist()))
    if g % 10 == 0 or g < 3:
        print(g, f'{time.time()-t0:.0f}s', *(f'a={a}: H/H0={H[a_of == a].mean()/(1-1/K):.3f} off={off[a_of == a].mean():.3f}' for a in torch.tensor(AS, device=dev)), flush=True)
    if g == G:
        break
    made = sample(fit(data), N)
    fresh = torch.rand(M, N, 1, generator=gen, device=dev) < a_of[:, None, None]
    data = torch.where(fresh, real(M, N), made)
json.dump(dict(K=K, N=N, AS=AS, C=C, steps=STEPS, log=log), open(OUT, 'w'))
