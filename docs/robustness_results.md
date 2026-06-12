# Noise / OOD robustness of the learned front-end vs. standard estimators

**Question.** The venue review's central objection is "a solution looking for a problem — these
observables already have closed-form estimators." The one rebuttal the review itself names is to show
the learned layer earns its keep where the standard estimator fails: *noisy or out-of-distribution data*.
This experiment tests exactly that.

**Setup.** Target = kinetic helicity $H=\langle u,\nabla\times u\rangle$. Spectral helicity is the
*exact* operator, so the only thing separating ground truth from the analytical estimator is corruption
of the input. Three methods, all calibrated/trained at one corruption level (Gaussian sensor noise
$\sigma{=}0.3$, 50% of sensors observed at random), then tested under heavier noise, sparser sensing, and
a different turbulence spectrum (OOD physics, correlation length $\ell:1.0\to1.8$):

- **Analytical estimator** — the exact spectral helicity of the corrupted field, scale-calibrated on train. No learning.
- **Cup-net (ours)** — a small learned denoiser $\phi_\theta$ (a few-channel 3D conv, *zero-initialised so it starts exactly at the analytical estimator*) feeding the **fixed** helicity readout.
- **CNN** — a generic 3D conv net mapping the corrupted field to $H$ (no fixed readout).

**Result (single seed shown; 5-seed error bars in the notebook).** Test $R^2$:

| test condition | Analytical | Cup-net (ours) | CNN |
|---|---|---|---|
| in-distribution (train cond) | 0.98 | **0.99** | 0.99 |
| noise $\sigma{=}0.8$ | 0.92 | **0.98** | 0.97 |
| **noise $\sigma{=}1.5$** | 0.58 | **0.93** | 0.77 |
| **OOD physics (50% sensors)** | 0.94 | **0.97** | 0.47 |
| OOD physics (25% sensors) | 0.41 | 0.51 | **0.65** |
| sparse 25% sensors | 0.42 | 0.46 | **0.60** |
| sparse 10% sensors | 0.08 | 0.09 | **0.13** |

**Three honest regimes:**
1. **Noise (OOD severity).** As noise grows past the trained level, the raw analytical estimator
   degrades sharply ($0.98\to0.58$ at $\sigma{=}1.5$) because the curl amplifies high-frequency noise.
   The cup-net's learned denoiser keeps it at **0.93** — *more robust than both the analytical estimator
   and the CNN* (0.77). This is the clearest win.
2. **OOD physics.** On a turbulence spectrum never seen in training, the CNN collapses ($0.47$): it
   memorised the training spectrum. The cup-net holds at **0.97**, matching the analytical estimator's
   physical generalisation while remaining trainable. The fixed cup readout is what transfers.
3. **Extreme sparsity (honest limitation).** When sensors are so sparse the operator can barely be
   evaluated, the physically-constrained cup-net and the analytical estimator degrade together, and the
   *unconstrained* CNN wins (0.60 vs 0.46 at 25%). The inductive bias is a liability here, not an asset.

**Takeaway.** The cup-net is the only method robust to **both** measurement noise (unlike the analytical
estimator) **and** distribution shift (unlike the CNN); its weakness is severe data incompleteness. This
is a concrete regime — noisy and/or out-of-distribution physical data — where hard-wiring the cup while
learning the front-end beats both standard alternatives, which is precisely the "where would I use this?"
answer the review asked for. It is reported with the boundary honestly drawn, not as a clean sweep.

*Code: `noise_ood.py` (module), `run_noise.py` (single-seed driver), `noise_ood_kaggle.ipynb`
(5-seed error bars). The spectral helicity operator is verified against an analytic Beltrami/ABC flow
(curl$(u)=u$ to $5\times10^{-7}$; helicity $=\lVert u\rVert^2$).*
