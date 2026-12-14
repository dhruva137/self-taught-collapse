"""Summary table and figure. usage: python -m collapse.report results/run1.json results/run2.json"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .push import g_of, predicted
from .theory import expected_variety, simulate, stuck

real = np.full(8, 1 / 8)
runs = [json.load(open(f)) for f in sys.argv[1:]]
AS, N, K, G = runs[0]['AS'], runs[0]['N'], runs[0]['K'], len(runs[0]['log']) - 1
rng = np.random.default_rng(0)


def arr(r, key, *tail):
    return np.array([x[key] for x in r['log']]).reshape(G + 1, len(AS), r['C'], *tail)


def ci(x):  # bootstrap over chains, the independent unit
    return np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)], [2.5, 97.5])


summary = []
for name, rs in [(f'run {i + 1}', [r]) for i, r in enumerate(runs)] + [('all', runs)]:
    for i, a in enumerate(AS):
        H = np.concatenate([arr(r, 'H')[:, i] for r in rs], 1) / (1 - 1 / K)
        p = np.concatenate([arr(r, 'p', K)[:, i] for r in rs], 1)
        off = np.concatenate([arr(r, 'off')[:, i] for r in rs], 1)
        q = a / K + (1 - a) * p[:-1]
        move, want = ((p[1:] - q) ** 2).sum((0, 2)), (q * (1 - q)).sum((0, 2))
        idx = [rng.integers(0, H.shape[1], H.shape[1]) for _ in range(4000)]
        ne = np.percentile([want[j].sum() / move[j].sum() for j in idx], [2.5, 97.5])
        # generation 0 of a run is already N real samples, so it is step 1 of the formula
        row = dict(run=name, a=a, chains=H.shape[1], kept=H[-1].mean(), ci=ci(H[-1]).tolist(), formula=expected_variety(a, N, G + 1)[-1],
                   effective_n=want.sum() / move.sum(), effective_n_ci=ne.tolist(), far_from_clusters=off.mean(), far_at_end=off[-1].mean())
        summary.append(row)
        print(f"{name}  fresh {a:<6} kept {row['kept']:.3f} [{row['ci'][0]:.3f}, {row['ci'][1]:.3f}]  formula {row['formula']:.3f}  "
              f"effective N {row['effective_n']:.0f} [{ne[0]:.0f}, {ne[1]:.0f}]  far from clusters {off.mean():.0%}, at the end {off[-1].mean():.0%}")
json.dump(summary, open('results/summary.json', 'w'), indent=1)

g = g_of(json.load(open('results/push.json')))
col = ['#b3261e', '#a86400', '#00634e']
plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white'})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
x = np.arange(G + 1)
for i, a in enumerate(AS):
    H = np.concatenate([arr(r, 'H')[:, i] for r in runs], 1) / (1 - 1 / K)
    m, se = H.mean(1), H.std(1, ddof=1) / H.shape[1] ** .5
    ax[0].fill_between(x, m - 1.96 * se, m + 1.96 * se, color=col[i], alpha=.18, lw=0)
    ax[0].plot(x, m, color=col[i], lw=2.2, label='diffusion model' if not i else None)
    ax[0].plot(x, expected_variety(a, N, G + 1)[1:], '--', color=col[i], lw=1.3, label='formula' if not i else None)
    ax[0].plot(x, predicted(a, g, real), ':', color=col[i], lw=1.6, label='formula + measured push' if not i else None)
    ax[0].text(G + 2, m[-1], 'no fresh data' if a == 0 else f'{a:.1%} fresh', color=col[i], va='center')
ax[0].set(xlabel='generation', ylabel='variety kept', ylim=(0, 1.03), xlim=(0, G * 1.27))
leg = ax[0].legend(frameon=False, loc='lower left', fontsize=9.5)
for h in leg.legend_handles:
    h.set_color('#333')
ax[0].set_title('A real diffusion model collapses faster than theory', loc='left', fontsize=11)
two = simulate(0.005, N, 1500, [.5, .5], chains=1, seed=4)[:, 0]
ax[1].plot(two[:, 0], color='#222', lw=.6)
for lo in (0, .95):
    ax[1].axhspan(lo, lo + .05, color=col[0], alpha=.2, lw=0)
ax[1].set(xlabel='generation', ylabel='share of cluster 1', ylim=(0, 1), xlim=(0, 1500))
ax[1].set_title('Exact chain, 0.5% fresh: stuck, then escapes', loc='left', fontsize=11)
fig.tight_layout()
fig.savefig('figures/collapse.png', dpi=170)
for a in (0.001, 0.005, 0.05):
    f, r = stuck(simulate(a, N, 200000, [.5, .5], chains=1, seed=1)[:, 0])
    print(f'two clusters, fresh {a}: nearly all one cluster {f:.1%} of the time, mean stretch {r:.0f} generations')
