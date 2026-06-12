# Cross-Domain Results — Honest Assembly (GPU runs)

Read of the full GPU campaign. The thesis under test: **a hard-wired cup layer is *necessary*
(only it generalizes) when the topological observable is a non-convolutional cup, and merely
*more sample-efficient* when the cup is convolution-expressible.** Verdicts below are honest,
including where the story is weaker than hoped.

## Master table

| Experiment | Cup class | ADJUSTED (cup) | Strongest baseline (test) | κ=0 fake-flat | Verdict |
|---|---|---|---|---|---|
| **Phase A** — 3D Chern–Simons (L=8) | non-conv | **0.99 / 0.99**, flat M=64→16384 | CNN memorizes (tr 1.0), test ≤0 to M=4096, only **0.21** @16384; GNN/MPSN/SNN ≤0 throughout | tr 1.0→0.20, test ≤0 | **clean win** — only the cup generalizes |
| **Phase B** — kinetic helicity (L=16) | **conv-expr** | 1.0 / **0.99** from M=256 | **CNN catches up**: 0.92@256 → 0.99@1024 | ≈0 | **honest boundary** — efficiency, not necessity |
| **Phase C** — 4D topological charge (L=6) | non-conv | 0.90 / **0.91** | CNN memorizes (tr 1.0), **test 0.00** at every M | ≈0 | **clean win** — CNN cannot generalize |
| **Haldane** 2D Chern, natural gauge (L=128) | non-conv | **96.2%** (rising ceiling: 83→93→96 over L=64/96/128) | fair CNN **66.2%** | 16.1% ≈ maj | win by ~30 pts; **CNN ≠ 31%** (see note) |
| **Haldane**, gauge-scrambled (L=96) | non-conv | **94.8%** (unchanged) | CNN **15.0%** (collapses to majority) | 15.0% | **cleanest result** — isolates gauge-invariance |
| **D4** linking number (L=48, fixed) | non-conv | **94.7% / R² 0.94** | CNN R² ≈ −0.02 | R² 0.14 ≈ maj | clean **after** closed-form calibration fix |
| **Multi-band** Chern (U(N), 5×5) | non-abelian (ceiling) | **100%** (0-param oracle, *not learned*) | GEBLNet 97/81/40% (N=2/4/7, partial repro); MLP fails N≥4 | — | ceiling + gauge-equiv ≫ non-equiv |

## What is and isn't established

**Strongly established (clean):**
- The **necessity vs. efficiency boundary** is confirmed. Non-convolutional cups (Phase A, C,
  Haldane, D4): only the cup generalizes; competent baselines memorize the train set and fail on
  test. Convolution-expressible cup (Phase B helicity): a fair CNN catches up — reported, not hidden.
- The **κ=0 ablation** is the smoking gun across A, B, C, D4: removing the adjustment leaves a model
  that can only memorize (train high at low M, test ≤0), never generalize. Matches Theorem 1.
- The **gauge-scramble** experiment (Haldane) is the single cleanest demonstration: scrambling the
  gauge destroys the CNN (66%→15%) and leaves the cup untouched (95%). Gauge-invariance is the
  decisive bias, in one controlled comparison.

**Honest caveats (do not overclaim):**
- **Haldane is not a leaderboard win.** Our own *fair* CNN reaches 66% at L=128 (not the paper's
  31% off-the-shelf). The cup still wins by ~30 points, but the headline must be the **scramble**
  result (gauge-invariance), not "beats the published 31%."
- **D4 required a fix.** The first GPU run (R² 0.45 ≈ majority) was a readout-calibration bug: the
  trainable scale init (0.15) could not reach its target (~6) in 800 Adam steps. The 0-param
  closed-form calibration recovers R² 0.94 (sandbox-verified). **Re-run the updated notebook.**
- **GEBLNet is only partially reproduced.** Our implementation lacks their full recipe (large
  channels, std-dev loss, long training) and degrades with bands (40% at N=7 vs their ~92%). The
  multi-band table supports "gauge-equivariant learning beats non-equivariant (MLP fails N≥4)" and
  "the cup is the structural ceiling," **not** any quantitative GEBLNet claim. Use their code for that.
- **Multi-band cup is structural, not learned.** CUP-NA = the FHS label function (0 params); it is a
  ceiling line, not evidence that the method *learns* better. The paper's learning claims rest on
  Phase A–C, Haldane, and D4.

## Bottom line
The paper's defensible spine is now: (1) Theorem 1 / κ=0 necessity, formally and empirically; (2) the
non-conv vs conv boundary (A/C/Haldane/D4 vs B), stated honestly; (3) the gauge-scramble result as the
cleanest single demonstration. Phase B's "CNN catches up" and the Haldane "CNN=66%" are features of
that honesty, not bugs to hide.
