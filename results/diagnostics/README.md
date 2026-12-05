# Diagnostics of the saved retrains

Three analyses of the 120 retrained ensembles in `results/hpo/` (24 studies x 5 seeds), run on 2026-12-05. None of them trains models. Each script resumes from its JSON output and checks its exact model TVDs against the stored values, which they reproduce exactly.

## FCFW quadratic program (`fcfw_conditioning.json`)

**Question.** Is the fully corrective QP well posed when its Gram matrix is estimated from sampled operators with a U-statistic-corrected diagonal (`src/core/weighting.py`)?

**Setup.** For each ensemble:
- 3 fresh operator batches from P_sigma (1024 operators per bandwidth, 400 circuit samples; JAX keys 10000 + 100 seed + batch);
- eigenvalues of the Gram matrix along the zero-sum directions of the simplex, with and without the diagonal correction;
- QP weights from the uniform start and from 20 Dirichlet(1) starts (numpy seed = retrain seed), and with the uncorrected diagonal;
- exact TVD of every weight vector.

**Outcome.**
- Fresh batches reproduce the stored FCFW TVD: mean difference 0.0001, sd 0.0024, largest spread within one seed 0.017.
- Heavy-hex and 2D grid: the corrected Gram matrix is positive definite in 239 of 240 batches (the exception has relative eigenvalue -4e-6), with smallest-to-largest eigenvalue ratio 1e-4 to 3e-3. The 20 starts agree to 1.5e-4 in TVD. The uncorrected diagonal changes TVD by at most 0.005 on average per study.
- Fully connected: indefinite in all 120 batches, because the components are nearly identical. Every start still reaches the same solution, with 8.4-9 of 10 weights at zero.

```bash
uv run python scripts/fcfw_conditioning.py
```

## Residual signal versus finite-sample noise (`noise_floor.json`)

**Question.** Is the residual after the first component distinguishable from sampling noise? The paper uses a noise floor to explain the fully connected stall.

**Setup.** Exact computation over all 2^20 states.
- MMD^2(q, p) = sum_a P_sigma(a) (q_hat(a) - p_hat(a))^2 with q_hat the Walsh-Hadamard transform, averaged over each study's bandwidths.
- Computed for the first component, the sequentially weighted ensemble and the FCFW ensemble: the squared MMD to the target, and its unbiased estimate against the training set.
- Noise is the sd of the unbiased MMD^2 between the target and 50 fresh training sets of the same size (numpy seed 1000 + retrain seed).
- SNR = signal / noise sd.

**Outcome (SNR range over 5 seeds).**
- Fully connected, Hopfield P=2: first component 0.5-2.0 (beta 1.5) and 0.9-1.5 (beta 2.0). The residual is at the noise floor.
- Fully connected, Hopfield P=1: 9-49. Fully connected, Bernoulli: 16-140. The residual is well above noise, so the noise floor does not explain the stall there.
- Heavy-hex and 2D grid: first component 57-519; FCFW ensemble 0.6-7.3 on Hopfield targets and 3-28 on the Bernoulli mixtures.

```bash
uv run python scripts/noise_floor.py
```

## Anticoncentration (`anticoncentration.json`)

**Question.** Are the trained circuits in the anticoncentrated regime that sampling-hardness arguments rely on?

**Setup.** Exact collision probability Z = 2^n sum_x p(x)^2 (1 for uniform, about 2 for Porter-Thomas) for every component, both ensembles and the target.

**Outcome.**
- Targets: 1.1e3 to 1.9e5. FCFW ensembles: 2.2e2 to 2.2e5; the sparse ones lie within about 0.7-1.5x of their target.
- Sparse components reach 1e6. Some later fully connected components stay near 2 (close to their random initialization).
- The trained models are 2-5 orders of magnitude from anticoncentration.

```bash
uv run python scripts/anticoncentration.py
```
