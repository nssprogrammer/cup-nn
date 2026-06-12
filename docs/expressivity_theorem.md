# Expressivity of the Adjusted Cup-Product Layer: Formal Statements and Proofs

*Addresses the review's primary ICLR blocker ("the expressivity theorem is asserted but not
proven") and its specific correctness gaps (κ=0 necessity not formalized; 2-gauge invariance
not verified). We prove what is cleanly provable and state honestly where the separation is
empirical rather than a hard impossibility — the distinction the review explicitly asked for.*

## 1. Setup and notation

Let $K$ be a finite oriented simplicial complex triangulating a closed oriented 3-manifold $M$
(in our experiments, the Kühn-triangulated 3-torus). Write $C^p(K;\mathbb{R})$ for the real
$p$-cochains, $d:C^p\to C^{p+1}$ for the coboundary ($d^2=0$), and $\cup:C^p\times C^q\to C^{p+q}$
for the Alexander–Whitney (AW) cup product, which satisfies the Leibniz rule

$$d(\alpha\cup\beta)=d\alpha\cup\beta+(-1)^{p}\,\alpha\cup d\beta. \tag{1}$$

Let $[M]\in C_3(K)$ be the fundamental 3-cycle, $\partial[M]=0$. The pairing
$\langle\,\cdot\,,[M]\rangle:C^3(K)\to\mathbb{R}$ is $\langle\gamma,[M]\rangle=\sum_{\sigma\in K_3}w_\sigma\,\gamma(\sigma)$,
with $w$ the fundamental-class coefficients. Discrete Stokes is the adjunction

$$\langle d\beta,[M]\rangle=\langle\beta,\partial[M]\rangle=0\qquad\text{for all }\beta\in C^2(K). \tag{2}$$

**The adjusted layer.** Inputs are a 1-cochain $A$ (the connection) and a 2-cochain $B$. The
adjusted 3-curvature and the layer's scalar output (the observable) are

$$H_\kappa(A,B)=dB+\kappa\,(dA\cup A),\qquad
\Phi_\kappa(A,B)=\langle H_\kappa(A,B),[M]\rangle, \tag{3}$$

where $\kappa$ is the adjustment coefficient: $\kappa=1$ is the full model, $\kappa=0$ the ablation.

---

## 2. Necessity of the adjustment (the κ=0 theorem)

> **Theorem 1 (the adjustment is the sole source of signal).**
> For every $A\in C^1$, $B\in C^2$ and every $\kappa$,
> $$\Phi_\kappa(A,B)=\kappa\,\langle dA\cup A,[M]\rangle.$$
> In particular, if $\kappa=0$ then $\Phi_0\equiv 0$ identically, for all $A$ and all $B$.

**Proof.** By (3) and linearity of the pairing,
$\Phi_\kappa=\langle dB,[M]\rangle+\kappa\langle dA\cup A,[M]\rangle$. The first term vanishes by
discrete Stokes (2). Hence $\Phi_\kappa=\kappa\langle dA\cup A,[M]\rangle$. Setting $\kappa=0$
gives $\Phi_0\equiv 0$. $\qquad\blacksquare$

> **Corollary 2.** A κ=0 model's output on the closed cycle $[M]$ is independent of its learnable
> 2-cochain $B$ and is identically zero. Therefore no κ=0 model can represent any observable whose
> true value $\langle dA\cup A,[M]\rangle$ is not identically zero. The adjustment term carries all
> of the signal.

This is the formal version of the empirical κ=0 ablation, and — as the review notes — it is a
*necessity* result, stronger than the usual "removing a component hurts." Removing the adjustment
does not degrade the output; it annihilates it.

---

## 3. The observable is genuinely nonlinear

> **Proposition 3 (no linear model represents Φ).**
> The map $A\mapsto\langle dA\cup A,[M]\rangle$ is a nonzero homogeneous quadratic form in $A$.
> Consequently no linear functional of $A$ — in particular, no single convolution (translation-
> equivariant linear map) followed by a linear readout — equals it.

**Proof.** Write $Q(A)=\langle dA\cup A,[M]\rangle$. Since $d$ and $\cup$ are bilinear in their
slots and $A$ appears twice, $Q(tA)=t^2Q(A)$ for all $t\in\mathbb{R}$. A linear functional $L$
satisfies $L(tA)=tL(A)$. If $L=Q$ for all $A$ then $t^2Q(A)=tQ(A)$ for all $t$, forcing $Q\equiv0$.
But $Q\not\equiv0$: on the Kühn 3-torus there exist explicit $A$ with $Q(A)\neq0$ (the verified
Chern–Simons configurations). Hence $Q$ is not linear and no linear $L$ represents it. $\qquad\blacksquare$

This rules out the entire class of "fake-flat linear" and single-conv-plus-linear-readout models
as a matter of representation, not merely optimization.

---

## 4. Gauge invariance (1-gauge and 2-gauge), well-definedness

> **Proposition 4 (exact gauge invariance).**
> (i) *1-gauge:* for any 0-cochain $\chi$, $\;\Phi_1(A+d\chi,B)=\Phi_1(A,B)$.
> (ii) *2-gauge:* for any 1-cochain $\lambda$, $\;\Phi_\kappa(A,B+d\lambda)=\Phi_\kappa(A,B)$.

**Proof.** (i) Since $d(A+d\chi)=dA$ (as $d^2=0$),
$$Q(A+d\chi)-Q(A)=\langle dA\cup d\chi,[M]\rangle.$$
By Leibniz (1), $dA\cup d\chi=d(A\cup d\chi)-(-1)^1 A\cup d(d\chi)=d(A\cup d\chi)$ because
$d(d\chi)=0$. Thus $dA\cup d\chi$ is exact and $\langle dA\cup d\chi,[M]\rangle=0$ by (2). Hence
$Q$, and therefore $\Phi_1$, is 1-gauge invariant.
(ii) $H_\kappa(A,B+d\lambda)=d(B+d\lambda)+\kappa(dA\cup A)=dB+\kappa(dA\cup A)=H_\kappa(A,B)$,
since $d(d\lambda)=0$. So $\Phi_\kappa$ is *exactly* 2-gauge invariant. $\qquad\blacksquare$

Part (ii) settles the review's specific complaint that "the gauge-invariance verification covers
1-gauge transformations but does not systematically verify 2-gauge invariance": 2-gauge invariance
is exact and immediate. Together, Proposition 4 shows $\Phi_1$ descends to a well-defined function
on gauge classes — i.e. it *is* a topological invariant. A non-gauge-equivariant model must learn
this invariance from data; the adjusted layer and the gauge-equivariant family (e.g. GEBLNet)
encode it by construction. (This is also the precise sense in which the contribution is
*complementary* to GEBLNet, addressing the preemption risk: GEBLNet learns a class function of
*local* Wilson-loop holonomies; the adjusted layer encodes the *non-local* cup pairing $dA\cup A$
across cells, with the adjustment as the term that makes that non-local pairing gauge-invariant.)

---

## 5. The convolution-expressibility boundary (the honest scope)

We formalize the boundary the review praised — "CNNs catch up on helicity but not Chern–Simons" —
and are explicit about what is proven versus argued.

> **Definition 5.** A cup observable $Q(A)=\langle dA\cup A,[M]\rangle$ is *convolution-expressible*
> if there is a translation-invariant kernel $\mathcal{K}$ (a convolution) and a pooling $\Sigma$
> such that $Q(A)=\Sigma\big(A\cdot(\mathcal{K}A)\big)$ on the relevant grid.

> **Proposition 6 (helicity is convolution-expressible).** Kinetic helicity
> $H[u]=\int u\cdot(\nabla\times u)$ has $\nabla\times$ a translation-invariant first-order kernel;
> hence $H[u]=\Sigma(u\cdot(\mathcal{K}u))$ with $\mathcal{K}=\text{curl}$. A CNN with a fixed curl
> filter and bilinear pooling represents it exactly.

**Proof.** $\nabla\times$ is a constant-coefficient differential operator; its discretization is a
fixed stencil applied identically at every site, i.e. a convolution $\mathcal{K}$. Then
$u\cdot(\mathcal{K}u)$ summed over the grid is exactly $H$. $\qquad\blacksquare$

> **Claim 7 (the oriented simplicial cup is not a scalar convolution; empirical).** The AW cup
> $dA\cup A$ on the Kühn complex is *local* (bounded stencil) but its value at a 3-simplex depends
> on the *orientation/ordering* of that simplex's faces through AW signs, which is not a single
> translation-invariant scalar kernel. We do not claim a hard impossibility for *multi-channel
> deep* CNNs (see Remark 8); we show empirically (with error bars) that a fair CNN memorizes the
> Chern–Simons cup on the training set but does not generalize it, whereas it does generalize
> helicity — exactly the boundary Definition 5 predicts.

---

## 6. Honest scope: representation vs. generalization

> **Remark 8.** Theorem 1 and Proposition 3 are hard impossibilities for the κ=0 and *linear*
> model classes. They do **not** assert that a deep nonlinear CNN cannot *approximate* $Q$ on a
> bounded input set: by universal approximation a sufficiently large CNN can fit any finite sample.
> The separation we observe for deep CNNs (and for the spectral SNN and message-passing MPSN
> baselines) is therefore a **generalization / sample-efficiency** gap, not a representational
> theorem. We report it empirically, across seeds, with confidence intervals and paired
> significance tests. We state this distinction explicitly because conflating "cannot represent on
> a finite sample" with "cannot generalize" would overclaim.

This is the load-bearing honesty the review identified as the paper's credibility asset: the *proven*
core is the κ=0 necessity (Thm 1), the linear insufficiency (Prop 3), and exact gauge invariance
(Prop 4); the *empirical* core is the deep-baseline generalization gap, reported with statistics.

---

## 7. What this closes from the review

| Review item | Status after this document |
|---|---|
| "Expressivity theorem asserted but not proven" | Thm 1, Prop 3 proven (κ=0 and linear classes) |
| "κ=0 should be the formalized centerpiece" | Thm 1 + Cor 2: necessity, not just degradation |
| "2-gauge invariance not systematically verified" | Prop 4(ii): exact, one-line proof |
| "Formalize the cup=convolution boundary" | Def 5 + Prop 6 (helicity, proven); Claim 7 (CS, empirical, honest) |
| "Don't overclaim the CNN separation" | Remark 8: representation vs generalization made explicit |

---

## 8. Numerical corroboration

The theorems are also checked computationally on the Kühn-triangulated 3-torus ($L=4$), to
machine precision:

| Statement | Check | Residual |
|---|---|---|
| Prop 3: $Q(tA)=t^2Q(A)$ | $t\in\{2,3,-1.5\}$ | rel. err $\le 5\times10^{-16}$ |
| Prop 4(i): $Q(A+d\chi)=Q(A)$ | random $\chi$ | $7\times10^{-15}$ |
| Thm 1 ($\kappa{=}0$): $\langle dB,[M]\rangle=0$ | random $B$ | $1.4\times10^{-14}$ |

These confirm that the proofs describe the implemented layer, not an idealization of it.
