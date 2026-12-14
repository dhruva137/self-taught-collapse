"""The exact chain, its formula, and a small planner.

One generation: draw N samples. Each is fresh real data with probability a,
otherwise it comes from the current model. The new model is the empirical
distribution of those N samples. This is the Wright-Fisher model of genetic
drift with immigration.

Variety is H = 1 - sum(p_i^2), the chance that two random samples differ.
"""
import numpy as np


def expected_variety(a, n, generations, h0=1.0):
    """Mean variety in every generation, starting from h0 (the real data)."""
    b, h, out = (1 - a) ** 2, h0, [h0]
    for _ in range(generations):
        h = (1 - 1 / n) * ((1 - b) * h0 + b * h)
        out.append(h)
    return np.array(out)


def long_run(a, n):
    """Share of the real variety that survives for ever."""
    b, c = (1 - a) ** 2, 1 - 1 / n
    return c * (1 - b) / (1 - c * b)


def fresh_needed(n, keep):
    """Smallest fresh share a that keeps a given share of the variety in the long run."""
    c = 1 - 1 / n
    if not 0 <= keep < c:
        raise ValueError(f"with N={n} you can keep at most {c:.4f} of the variety, even with all-fresh data")
    return 1 - ((c - keep) / (c * (1 - keep))) ** 0.5


def simulate(a, n, generations, real, chains=20000, push=1.0, seed=0):
    """Exact chain. push > 1 makes big clusters gain a little each round (see push.py).

    Returns the shares, with shape (generations + 1, chains, clusters).
    """
    rng = np.random.default_rng(seed)
    real = np.asarray(real, float)
    mu = np.tile(real, (chains, 1))
    out = [mu]
    for t in range(generations):
        made = mu ** push if t else mu  # the first model is the real data itself
        made = made / made.sum(1, keepdims=True)
        mu = rng.multinomial(n, a * real + (1 - a) * made) / n
        out.append(mu)
    return np.array(out)


def variety(shares):
    return 1 - (np.asarray(shares) ** 2).sum(-1)


def stuck(shares, level=0.95):
    """Share of time one cluster holds at least `level`, and the mean length of such stretches."""
    s = np.asarray(shares).max(-1) >= level
    edges = np.flatnonzero(np.diff(np.r_[0, s.astype(int), 0]))
    runs = edges[1::2] - edges[::2]
    return s.mean(), (runs.mean() if len(runs) else 0.0)
