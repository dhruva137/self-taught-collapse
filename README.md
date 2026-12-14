# self-taught-collapse

A generative model is trained on its own samples, over and over. How fast does it lose variety, and how much real data stops that?

For the simplest model there is an exact answer. I tested it on a real diffusion model, which **loses variety much faster than the exact answer says**.

![Left: variety kept over 100 generations, diffusion model against the formula. Right: the exact chain getting stuck in one cluster and escaping.](figures/collapse.png)

| Fresh real data | Variety kept by the diffusion model | Exact formula |
|---|---|---|
| none | **5.5%** (2.1 to 9.4) | 36.2% |
| 0.5% | **20.5%** (13.4 to 28.0) | 56.3% |
| 5% | **86.6%** (83.8 to 89.0) | 90.6% |

After 100 generations of 100 samples each. 48 independent chains per row, from two runs with different seeds. Brackets are 95% bootstrap intervals over chains.

## The exact answer

There are K clusters with real shares r_i. In each generation, N samples are drawn. Each one is real with probability a, otherwise it comes from the current model. The next model is the empirical distribution of those samples.

Measure variety by H = 1 − Σ pᵢ², the chance that two random samples come from different clusters. With b = (1 − a)²:

$$E[H_{n+1}] = \left(1-\tfrac1N\right)\left((1-b)H_0 + b\,E[H_n]\right)$$

<details>
<summary>Proof</summary>

Given the current shares pᵢ, a sample lands in cluster i with probability qᵢ = a rᵢ + (1 − a) pᵢ, so the new count is Binomial(N, qᵢ). Its square has mean

$$E[p_i'^2] = q_i^2 + \frac{q_i(1-q_i)}{N}$$

Summing over clusters, E[H′] = (1 − 1/N)(1 − Σ qᵢ²). By induction E[pᵢ] = rᵢ in every generation. Expanding the square and averaging gives E[Σ qᵢ²] = (1 − b) Σ rᵢ² + b E[Σ pᵢ²]. Substitute and collect terms.
</details>

Two things follow:

- **With no real data, variety always dies.** It shrinks by a factor 1 − 1/N each generation.
- **The number of real samples matters, not the percentage.** In the long run about 2aN / (1 + 2aN) of the variety survives. One real sample every two generations keeps half of it, whatever N is.

```console
$ python -m collapse plan --n 1000 --keep 0.9
4.5 fresh samples per generation (0.451% of 1000) keep 90% of the variety.
This is for exact resampling. A trained network loses more: see the README.
```

## Why does the diffusion model do worse?

Every generation trains a new diffusion model from scratch on 100 points, then samples the next 100 from it.

**It is not extra randomness.** The shares jump about from one generation to the next just as much as the theory says. The size of the jumps matches N = 91 to 95, against a true 100.

**There is also a small push.** Each round of training and sampling makes big clusters slightly bigger and small ones slightly smaller. Measured separately, on single rounds with known shares, output shares go as (input share)^1.016 (95% interval 1.013 to 1.018). That is hard to see in one round, but it compounds. My first one-round check looked fine to me, and I had to go back to it.

**The push explains part of the gap, not all of it.** Adding it to the exact chain, with nothing fitted to the long runs:

| Fresh real data | Formula | Formula + push | Diffusion model |
|---|---|---|---|
| none | 36.1% | 19.0% | 5.5% |
| 0.5% | 56.6% | 36.9% | 20.5% |
| 5% | 90.6% | 88.1% | 86.6% |

The rest is open. One candidate is that clusters blur as the model learns from its own output: their typical width doubles in the first 10 generations. With no real data the push inside the long chains also grows, from about 1.01 early on to 1.04 later. That fits, but I have not tested it directly.

## Limits

- One toy data set: eight equal clusters in two dimensions. One network size, one N, one training recipe.
- Points are assigned to the nearest original cluster. About 16% of them end up far from every cluster, so late shares are approximate.
- The push analysis came after seeing the result. [PREDICTIONS.md](PREDICTIONS.md) has what I wrote down before the first run. Its four predictions held, but I had expected the numbers to land much closer to the formula.
- The model is retrained from scratch each generation. This says nothing about what happens inside a single training run.

## Run it

```bash
pip install -r requirements.txt
python -m pytest                                               # 13 checks, about 10 seconds
python -m collapse.report results/run1.json results/run2.json  # table and figure from saved results
python -m collapse.diffusion 100 16 1500 results/run1.json 0   # rerun: 11 minutes on a laptop GPU
python -m collapse.diffusion 100 32 1500 results/run2.json 1
python -m collapse.push measure 1500 results/push.json
python -m collapse.push predict results/push.json results/run1.json results/run2.json
```

| File | What it does |
|---|---|
| `collapse/theory.py` | the exact chain, its formula and the planner |
| `collapse/diffusion.py` | 48 to 96 small diffusion models trained at once as one batched network |
| `collapse/push.py` | measures the one-round push and predicts the long runs from it |
| `collapse/report.py` | summary table and figure |

## Related work

The exact chain is the Wright-Fisher model of genetic drift with immigration, and others have already connected it to model collapse. The formula is not new. The test on a diffusion model and the push measurement are what I added.

- Riis, [Drift and selection in LLM text ecosystems](https://arxiv.org/abs/2604.08554) (2026)
- Gilestro, [The evolution of sex for artificial intelligence](https://arxiv.org/abs/2609.18560) (2026)
- Athreya, Bhattacharya and Borkar, [A dynamical systems view of training generative models and the memorization phenomenon](https://arxiv.org/abs/2605.19483) (2026), which uses the same kind of chain as a model of collapse
- [Recursively Trained Diffusion Models](https://arxiv.org/abs/2606.13796) (2026), a theory of the limiting distribution

## Licence

MIT
