# Adjusted Cup-Product Neural Layer

A neural layer that **hard-wires the cohomological cup product** together with the *adjustment* term
from higher gauge theory, producing a gauge-invariant readout for topological observables (Chern
numbers, Chern–Simons invariants, linking numbers, helicity, topological charge).

> **Central result.** On a closed cycle the layer's output equals `κ·⟨dA ∪ A, [M]⟩`, so setting the
> adjustment coefficient `κ = 0` makes the output *identically zero* — the adjustment is the **sole**
> source of gauge-invariant signal. This is a *necessity* result, not a "removing-it-hurts" ablation.

This repository contains the code, notebooks, formal theory, and the arXiv paper source.
Paper PDF: [`paper/main.pdf`](paper/main.pdf).

---

## The idea in one paragraph

Many topological observables are **cup products** in cohomology: a bilinear, orientation-aware pairing
of a field with itself, integrated over a manifold. A stack of convolutions is *linear* in the field
and cannot represent such a *quadratic* object (Proposition 1); a naive cup of a connection with its own
curvature is not gauge-invariant on a discrete mesh; the **adjustment** is the correction that repairs
this. The layer learns only a small front-end `φ_θ` that produces a 1-cochain (a value per edge); the
cup pairing and the fundamental-cycle readout are fixed, so the output is a topological invariant by
construction.

```
Algorithm: AdjustedCupLayer(X; K, θ)
  A ← φ_θ(X)                  # learned 1-cochain on edges
  F ← d₁ A                    # curvature 2-cochain (sparse coboundary)
  C ← AW_cup(F, A)            # 3-cochain, Alexander–Whitney cup (local per top-cell)
  Φ ← κ · Σ_σ w_σ C(σ)        # pair with the fundamental cycle
  return Φ
```

---

## Headline results (honest summary)

| Experiment | Cup class | Adjusted cup | Strongest baseline (test) | κ=0 |
|---|---|---|---|---|
| **Phase A** — 3D Chern–Simons (L=8) | non-conv. | **R² 0.99**, flat from M=64 | CNN memorizes, test ≤0 (0.21 only @16384); GNN/MPSN/SNN ≤0 | ≤0 |
| **Phase B** — kinetic helicity (L=16) | conv.-expr. | R² 0.99 from M=256 | CNN **catches up** (0.92→0.99 by M=1024) | ≈0 |
| **Phase C** — 4D topological charge (L=6) | non-conv. | **R² 0.91** | CNN memorizes (1.00), test **0.00** | ≈0 |
| **Haldane** 2D Chern, natural gauge (L=128) | non-conv. | **96.2%** (rising ceiling) | fair CNN 66.2% | 16% (≈ majority) |
| **Haldane**, gauge-scrambled (L=96) | non-conv. | **94.8%** | CNN **collapses to 15.0%** | 15% |
| **D4** linking number (L=48) | non-conv. | **93.6% / R² 0.77** | CNN R² ≈ −0.02 (chance) | ≈ majority |
| **Multi-band** Chern, U(N) | non-abelian | 100% (0-param *ceiling*) | GEBLNet 97/81/40% (partial reimpl.); MLP fails N≥4 | — |

**What this establishes (and what it doesn't):**
- The **necessity-vs-efficiency boundary** is clean: for *non-convolutional* cups only the cup
  generalizes; for the one *convolution-expressible* cup (helicity) a fair CNN catches up. Reported, not hidden.
- The **κ=0 ablation** is the smoking gun across A/B/C/D4 (Theorem 1).
- The **gauge-scramble** (Haldane) is the cleanest single demonstration of gauge-invariance.
- **Not** a leaderboard claim: our own fair CNN reaches 66% on Haldane (not the literature's 31%), so we
  lead with the scramble result. Multi-band `CUP-NA` is a 0-parameter *structural ceiling* (the label
  function), not a learned competitor; GEBLNet is a **partial** reimplementation (no quantitative claim).

Full table with caveats: [`docs/cross_domain_results.md`](docs/cross_domain_results.md).
Robustness to noise / distribution shift: [`docs/robustness_results.md`](docs/robustness_results.md).
Formal theorems + proofs: [`docs/expressivity_theorem.md`](docs/expressivity_theorem.md).

---

## Repository layout

```
cup-nn/
├── experiments/         # self-contained PyTorch modules, each with a run() and a __main__
│   ├── phase_a.py       # 3D Chern–Simons; baselines: ADJUSTED/FAKE-FLAT/GNN/MPSN/SNN/CNN-3D
│   ├── phase_b.py       # kinetic helicity (the honest convolution-expressible boundary)
│   ├── phase_c.py       # 4D topological charge
│   ├── haldane.py       # 2D Chern (external Haldane-bundle benchmark) + gauge-scramble toggle
│   ├── d4_link.py       # linking number of 3D curves (closed-form-calibrated cup)
│   ├── mbchern.py       # multi-band non-abelian Chern + GEBLNet (partial) + MLP
│   ├── noise_ood.py     # noise / sparse-sensor / OOD robustness module
│   ├── run_noise.py     # robustness driver
│   └── seedstats.py     # multi-seed error-bar + paired significance harness
├── notebooks/           # one self-contained Kaggle/Colab notebook per experiment (GPU-ready)
├── paper/               # arXiv source: main.tex, figure scripts + PDFs, compiled main.pdf
└── docs/                # formal theory, full results, response to reviews, robustness writeup
```

---

## Installation

```bash
git clone https://github.com/nssprogrammer/cup-nn.git
cd cup-nn
pip install -r requirements.txt
```

Requires Python ≥3.9 and PyTorch. A GPU is recommended for the larger lattices (L≥8); the modules fall
back to CPU automatically.

## Running the experiments

Each module is self-contained and runs directly (defaults are small for a quick smoke test):

```bash
cd experiments
python phase_a.py          # 3D Chern–Simons sweep
python haldane.py          # 2D Chern (add scramble=True inside run() for the gauge test)
python d4_link.py          # linking number
python mbchern.py          # multi-band non-abelian Chern
python run_noise.py        # noise / OOD robustness table
python seedstats.py        # error bars + significance (imports mbchern)
```

Or import and call `run(...)` with your own settings:

```python
import torch, phase_a
dev = "cuda" if torch.cuda.is_available() else "cpu"
K = phase_a.build_torus_sparse(8, device=dev)
phase_a.run(K, target="cs", M_list=[64, 256, 1024], steps=3000, device=dev)
```

The **notebooks** in `notebooks/` are the easiest entry point: each embeds its module and reproduces one
experiment end-to-end on a single GPU. The `noise_ood_kaggle.ipynb` runs the 5-seed robustness sweep with
error bars.

## Building the paper

```bash
cd paper
pdflatex main.tex && pdflatex main.tex     # figures are committed as PDFs; figs.py regenerates them
```

---

## Caveats and scope

This project is deliberately self-critical. Several results are **0-parameter structural operators**
(Chern, linking, multi-band) — the genuine *learning* claims rest on the trained Chern–Simons, helicity,
and charge experiments and on the gauge-scramble. The construction is **abelian**; the non-abelian
extension appears only through the structural Wilson-loop cup. Targets are synthetic or external
benchmarks with known estimators; a setting with genuinely measured data where existing estimators fail
(noisy lattice-QCD charge, sparse-sensor turbulence helicity) remains the most valuable next step. See
the limitations section of the paper and `docs/` for the complete accounting.

## Citation

```bibtex
@misc{khilar2026adjustedcup,
  title  = {Adjusted Cup-Product Neural Layer},
  author = {Khilar, Snigdha Chandan},
  year   = {2026},
  note   = {https://github.com/nssprogrammer/cup-nn}
}
```

## License

MIT — see [LICENSE](LICENSE).
