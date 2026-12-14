"""Why does the diffusion model lose variety faster than the formula?

Written AFTER seeing that it does, so treat this as a follow-up, not a planned test.

Step 1. One round only: give the model known shares, train, and see what shares come back.
        Summarise the push by one number g: output share proportional to (given share)^g.
        g = 1 means no push. g > 1 means big clusters gain and small ones lose.
Step 2. Put that g, measured without looking at the long chains, into the exact resampling
        simulation, and compare its 100-round curve with the diffusion chains.

usage: python -m collapse.push measure STEPS OUT.json
       python -m collapse.push predict results/push.json results/run1.json results/run2.json
"""
import json
import runpy
import sys

import numpy as np

from .theory import simulate, variety

CONFIGS = [[40, 25, 15, 8, 5, 4, 2, 1], [30, 20, 15, 11, 9, 7, 5, 3], [55, 15, 10, 6, 5, 4, 3, 2], [20, 18, 15, 13, 11, 9, 8, 6]]


def measure(steps, out):
    import torch
    sys.argv = ['diffusion.py', '0', '32', str(steps), '_tmp.json']
    m = runpy.run_module('collapse.diffusion')
    dev, M, N, K, centres, gen = m['dev'], m['M'], m['N'], m['K'], m['centres'], m['gen']
    rows = []
    for c in CONFIGS:
        # every model gets its own random assignment of shares to clusters
        perm = torch.stack([torch.randperm(K, generator=gen, device=dev) for _ in range(M)])
        lab = perm[:, torch.repeat_interleave(torch.arange(K, device=dev), torch.tensor(c, device=dev))]
        data = centres[lab] + 0.05 * torch.randn(M, N, 2, generator=gen, device=dev)
        ps = m['fit'](data)
        p = sum(m['shares'](m['sample'](ps, 1000))[0] for _ in range(4)) / 4
        rows.append(torch.gather(p, 1, perm).tolist())
        print(c, [round(100 * v, 2) for v in np.mean(rows[-1], 0)], flush=True)
    json.dump(dict(steps=steps, configs=CONFIGS, out=rows), open(out, 'w'))


def g_of(d, pick=None):
    """Least squares slope through log shares, centred within each model."""
    num = den = 0.0
    for c, o in zip(d['configs'], d['out']):
        o = np.array(o)
        o = o if pick is None else o[pick]
        w = np.array(c, float)
        x = np.log(w / w.sum())
        y = np.log(np.clip(o, 2.5e-4, None))
        x = x - (w * x).sum() / w.sum()
        y = y - (w * y).sum(1, keepdims=True) / w.sum()
        num += (w * x * y).sum()
        den += (w * x * x).sum() * len(o)
    return num / den


def predicted(a, g, real):
    """Variety of the exact chain with the push switched on, aligned with the diffusion run."""
    return variety(simulate(a, 100, 101, real, push=g, seed=3))[1:].mean(1) / variety(real)


if __name__ == '__main__':
    if sys.argv[1] == 'measure':
        measure(int(sys.argv[2]), sys.argv[3])
        sys.exit()
    d = json.load(open(sys.argv[2]))
    rng, n = np.random.default_rng(0), len(d['out'][0])
    g = g_of(d)
    lo, hi = np.percentile([g_of(d, rng.integers(0, n, n)) for _ in range(2000)], [2.5, 97.5])
    print(f"steps {d['steps']}: push g = {g:.4f} [{lo:.4f}, {hi:.4f}]")
    real = np.full(8, 1 / 8)
    runs = [json.load(open(f)) for f in sys.argv[3:]]
    for i, a in enumerate(runs[0]['AS']):
        H = np.concatenate([np.array([x['H'] for x in r['log']]).reshape(len(r['log']), 3, -1)[:, i] for r in runs], 1) / variety(real)
        none, push = predicted(a, 1, real), predicted(a, g, real)
        print(f'a={a}')
        for t in (20, 50, 100):
            print(f'   gen {t:3}: diffusion {H[t].mean():.3f} | no push {none[t]:.3f} | with push {push[t]:.3f}')
