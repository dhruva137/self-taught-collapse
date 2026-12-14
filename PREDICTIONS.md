# Predictions, written before the first diffusion run (14 December 2026)

**Question.** A generative model is retrained, again and again, on N samples. A fraction a of them is fresh real data and the rest comes from the previous model. How much variety survives?

**Setup.** Real data: 8 equally likely clusters on a circle. Variety H = 1 - sum(p_i^2), where p_i is the share of samples in cluster i. At the start H0 = 7/8. N = 100 samples per generation, 100 generations, a = 0, 0.005 and 0.05, 16 independent chains for each a.

**Theory** (exact for resampling, derived in README.md). With F = E[sum p_i^2], b = (1-a)^2:

    E[H_(n+1)] = (1 - 1/N) * ( (1-b) H0 + b E[H_n] )

**Predictions for the diffusion model**

1. With a = 0, variety falls generation after generation. Theory: H/H0 = 0.366 at generation 100.
2. It falls at least as fast as the theory, because training adds error on top of sampling. In other words the "effective" N is at most 100.
3. With a = 0.05 (about 5 fresh samples per generation) at least 80% of the variety survives at generation 100. Theory: about 0.91.
4. With a = 0.005 (one fresh sample every two generations) the result lies between the other two.

**What would count against the theory:** variety rising with a = 0, or the effective N being more than twice or less than half of 100.

The link between model collapse and the Wright-Fisher model of genetic drift is already published (arXiv 2604.08554, 2609.18560). This is a check, not a discovery.
