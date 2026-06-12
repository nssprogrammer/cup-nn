# Response to the Venue Review — Status and Revision Plan

This document maps every blocker and criterion in the venue review to its current status,
distinguishing (a) items already closed by work completed since the review was written, (b) items
closed by the two artifacts produced alongside this document, and (c) items that remain and their
concrete plan. The review's own framing is respected: lead with the κ=0 necessity result, position
the work as complementary to GEBLNet, and never conflate "memorizes on a finite sample" with
"cannot generalize."

---

## 1. The review was written against an earlier manuscript

Several blockers are already addressed by experiments added after the reviewed version. This is
worth stating up front because it changes the headline probabilities.

| Review blocker | Status now | Evidence |
|---|---|---|
| "All experiments synthetic; no external benchmark" | **Partially closed** | D1 reproduces the *published* Haldane-bundle benchmark (Tipton et al., NeurIPS 2023 / PMLR v228), where the paper's own best off-the-shelf model gets **31.07%**; the hard-wired cup rides the discretization ceiling at the same resolution. |
| "Compare against a published simplicial GNN (SNN or MPSN)" | **Closed** | Phase A now includes the spectral **SNN** (Ebli et al., NeurIPS-W 2020) and the message-passing **MPSN/SIN** (Bodnar et al., ICML 2021) as baselines. Both memorize the oriented cup but do not generalize it. |
| "GEBLNet preemption risk" | **Closed / turned into a strength** | GEBLNet (Huang et al., 2025) is implemented and added; we articulate the distinction (GEBLNet learns a class function of *local* Wilson-loop holonomies; the cup encodes the *non-local* pairing $dA\cup A$). The two are complementary, not competing. |
| "Abelian limitation" | **Partially closed** | The cup is extended to the **non-abelian** regime: the FHS Wilson-loop Chern $\sum\mathrm{Im\,Tr\,Log}\,W$ is the non-abelian plaquette-holonomy cup, computed by a 0-parameter layer at 100% on multi-band ($N{=}2,4,7$) data, where a non-equivariant MLP fails at chance. |
| "Cross-domain generality" | **Partially closed** | D4 transfers the BF linking cup to a *geometry* domain (linking number of 3D curves vs. the Gauss-integral ground truth): cup R²=0.94 at working resolution, the inverse-curl ablation at chance. |

---

## 2. Items closed by the two artifacts in this revision

### 2.1 Error bars and statistical significance — *the review's "non-negotiable, low-effort, high-impact" item*

A reusable multi-seed harness (`seedstats.py`) now reports mean ± 95% CI across seeds and paired
significance tests. Demonstration on the multi-band benchmark (5 seeds):

| Model | Test accuracy (mean ± 95% CI) |
|---|---|
| CUP-NA (0 params) | **100.0% ± 0.0%** |
| MLP (non-equivariant) | 23.9% ± 0.9% |
| majority baseline | 21.0% ± 0.1% |

Paired tests: CUP-NA vs MLP, mean diff +76.1% (t = 246, p ≈ 0); CUP-NA vs majority, +79.0%
(t = 1749, p ≈ 0). The harness wraps every experiment; the full paper reports 5+ seeds with
Wilcoxon signed-rank tests (scipy) for the trained baselines, where the seed variance actually lives.

### 2.2 The expressivity theorem — *the review's primary ICLR deal-breaker*

`expressivity_theorem.md` provides formal statements and proofs:

- **Theorem 1 (κ=0 necessity).** On a closed 3-cycle, $\Phi_\kappa=\kappa\langle dA\cup A,[M]\rangle$;
  at $\kappa=0$ the output is *identically zero, independent of the learnable $B$*. The adjustment
  is the sole source of signal — a necessity result, not a degradation result. This is the formal
  centerpiece the review asked for.
- **Proposition 3 (linear insufficiency).** The observable is a nonzero quadratic form, so no
  convolution-plus-linear-readout can represent it. Hard impossibility for the linear/fake-flat class.
- **Proposition 4 (gauge invariance).** Exact 1-gauge *and* 2-gauge invariance, the latter a
  one-line proof — directly closing the review's complaint that 2-gauge invariance was never verified.
- **Definition 5 / Proposition 6 (convolution-expressibility).** Formalizes the honest boundary:
  helicity is convolution-expressible (proved); the oriented Chern–Simons cup is argued not to be,
  supported by the empirical generalization gap.
- **Remark 8 (honest scope).** States explicitly that the deep-CNN gap is generalization, not a
  representational impossibility — preserving the credibility the review identified as the paper's asset.

All four results are corroborated numerically on the torus to machine precision (κ=0 vanishing
1.4e-14; 1-gauge 7e-15; quadratic homogeneity 5e-16).

---

## 3. Items that remain, with plan

| Remaining item | Effort | Plan |
|---|---|---|
| A *real-world* task where existing estimators fail (not just an external synthetic benchmark) | High | The two strongest are (a) less-noisy topological charge from **smeared lattice-QCD** configs (ILDG/CLS) and (b) **sparse-sensor helicity** from the JHU Turbulence Database. Both require data behind registration/large downloads — loaders are scaffolded; runs are on the authors' hardware. This is the single highest-value remaining item per the review. |
| Fair CNN: residual blocks, hyperparameter sweep, translation augmentation, FLOPs | Medium | The CNN is already corrected (mean-pool, lr 1e-3) and reported with peak-train (memorization) and peak-test; adding residual connections, a small lr/depth sweep, and translation augmentation is mechanical and removes the last fairness objection. |
| Scale beyond a single lattice size | Low–Medium | Phase A already sweeps $M$ (sample count) at fixed $L$; add an $L\in\{8,12,16\}$ sweep. The cup is $L$-scalable by construction (sparse boundary maps); the cost is the baselines. |
| Dual-track writing (jargon-free ML section + physics appendix) | Medium | Restructure: a self-contained section defining the layer purely as cochain operations ($d$, $\cup$, the adjustment) on a simplicial complex, with the higher-gauge-theory origin in an appendix. Lead with κ=0. |
| Package as a versioned, pip-installable library | Low | The four experiment modules (`phase_a/b/c`, `haldane`, `d4_link`, `mbchern`) are already self-contained; wrap as a package with pinned dependencies and a README. |

---

## 4. Recommended framing changes (from the review, endorsed)

1. **Lead with κ=0 (Theorem 1), not "adjusted beats CNN."** The necessity result is the strongest
   and most distinctive claim; make it the centerpiece.
2. **Position relative to GEBLNet explicitly and early:** "GEBLNet learns a class function of local
   Wilson-loop holonomies; we encode the non-local cup pairing $dA\cup A$, with the adjustment as
   the term that makes that pairing gauge-invariant." Complementary, not competing — and we now
   include GEBLNet as a baseline and extend the cup to its non-abelian regime.
3. **Keep the honest boundary, now formalized** (Def 5 / Prop 6 / Remark 8). The review identifies
   this honesty as the paper's credibility asset; the formalization upgrades it from observation to
   partial theorem without overclaiming.
4. **Venue path:** workshop first (the review's Strategy A) with error bars + the theorem + the
   external benchmark already in hand pushes the workshop estimate to the top of its post-revision
   range; the real-world task is what unlocks the main track.

---

## 5. Updated self-assessment against the review's probability table

The review's post-revision probabilities assumed error bars, a proof sketch, and baselines were
still to be done. With the expressivity theorem proven (not sketched), error bars in hand, an
external published benchmark, three published baselines (SNN, MPSN, GEBLNet), and a non-abelian
extension, the workshop case is essentially complete; the main-track / ICLR cases now hinge almost
entirely on the single remaining high-value item — one real-world task where existing estimators
fail — plus the mechanical rigor upgrades (CNN sweep, $L$-scaling, packaging).
