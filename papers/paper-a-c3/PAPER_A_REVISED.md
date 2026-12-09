# Exact Carry-Independent $C_3$ Quotient Dynamics in Involutive ARX Constructions: Linear Skeletons, Nonlinear Differential Invariants, and Marginal Energy Floors

**Status:** `TECHNICAL_TEXT_FROZEN | LITERATURE_AUDIT_COMPLETED_V1 | FULL_REPRODUCTION_NOT_COMPLETED`  
**Manuscript File:** `papers/paper-a-c3/PAPER_A_REVISED.md` (Technical Freeze Edition)  
**Evidence Artifacts:** `results/raw/paperA_validationA_log.json`, `experiments/original_extracted/val_a_c3.py`, `verification/verify_c3.py`

---

## Abstract

We analyze a generalized family of two-word $w$-bit ARX-like round functions of the form
$$x^{(r+1)} = \bigl(P(x^{(r)}) + y^{(r)} \bmod 2^w\bigr) \oplus rk^{(r)}, \qquad y^{(r+1)} = Q(y^{(r)}) \oplus x^{(r+1)},$$
where $P, Q \in \mathrm{GL}(w, \mathbb{F}_2)$ are invertible $\mathbb{F}_2$-linear operators on $w$-bit words. We prove two exact, word-length-independent algebraic results—one characterizing the global XOR-linearized skeleton and one surviving full nonlinear modular carries in a two-bit quotient under arbitrary common round-varying keys—and compare them against empirical marginal-distribution relaxation and Dynamic Mode Decomposition (DMD) diagnostics.

First (Theorem 1), we prove that the global XOR-linearized update matrix $B(P,Q) \in \mathrm{GL}(2w, \mathbb{F}_2)$ satisfies the $\mathbb{F}_4$-polynomial identity $B(P,Q)^2 + B(P,Q) + I_{2w} = 0$ over $\mathbb{F}_2$ if and only if $P = Q$ and $P^2 = I_w$. Second (Theorem 2), we prove that when $P = Q$ is a bit-permutation involution ($P^2 = I_w$) with $a = P(0)$, the two-bit differential quotient state $(u_r, v_r) = (\Delta y^{(r)}_0,\, \Delta x^{(r)}_a \oplus \Delta y^{(r)}_a)$ evolves deterministically via $(u_{r+1}, v_{r+1}) = (u_r \oplus v_r, u_r) \pmod 2$ with probability $1$ across all input pairs and any common round-varying key schedule $\{rk^{(r)}\}_{r \ge 0}$, strictly canceling every nonlinear carry entering bit $a$.

Independent randomized quotient checks ($589{,}824$ state-round transitions under independent random per-round keys in `verification/verify_c3.py`) verify exact probability-$1$ quotient transitions, and controlled Monte Carlo simulations on 8-bit nonlinear ARX variants ($w = 8$, $N = 200{,}000$, initial difference $\Delta x^{(0)} = \texttt{0x01}, \Delta y^{(0)} = \texttt{0x00}$, measuring the two-word sum of squared $L^2$ marginal deviation energies $E_{\text{total}}(R) = E_X(R) + E_Y(R)$ over $0 \le R \le 15$) demonstrate two regimes across the four tested involutive variants distinguished by $a = P(0)$:
1. **Non-fixed-LSB invariant-subspace regime (`Bit-Reverse`, `Nibble-Swap`, `Rand-Invol`, where $a \neq 0$ and $(u_0, v_0) = (0, 0)$):** All three remain locked in $(u_r, v_r) = (0, 0)$ (which analytically enforces $E_{\text{total}}(R) \ge 2^{-8}$), approach the theoretical marginal energy floor over the observed round range ($R \le 15$, reaching $E_{\text{total}}(12) \in [3.915 \times 10^{-3}, 4.072 \times 10^{-3}]$ relative to $2^{-8} = 3.90625 \times 10^{-3}$), and exhibit strong empirical lag-3 direction autocorrelation ($C_3 \in [+0.860, +0.919]$) and normalized DMD eigenvalues $|\lambda_{C_3}| \in [0.805, 0.902]$ near $\pm 120^\circ$.
2. **Fixed-LSB nonzero quotient-cycle regime (`Identity`, $P = I_8$, an instance of $a = 0$ with $(u_0, v_0) = (0, 1)$):** $(u_r, v_r)$ cycles through $(0,1) \to (1,0) \to (1,1)$ with exact period $3$ (which analytically enforces the $a = 0$ marginal lower bound $E_{\text{total}}(R) \ge 2 \cdot 2^{-8} = 7.8125 \times 10^{-3}$), while empirically exhibiting $C_3 = +0.605$, normalized DMD $|\lambda_{C_3}| = 0.733$ ($+115.61^\circ$), and a period-3 oscillation in $E_{\text{total}}(R)$ over the observed rounds between $\approx 7.87\text{–}7.89 \times 10^{-3}$ (at $R = 12, 13, 15$) and $\approx 1.56 \times 10^{-2} \approx 4 \cdot 2^{-8}$ (at $R = 11, 14$).

In the three tested control configurations breaking the symmetric involutive hypothesis (`Mixed` with $P \neq Q$, `Same rot2` with $P^2 \neq I_8$, and `Std ARX`), observed lag-3 autocorrelations remain near zero ($C_3 \in [-0.020, +0.072]$) and observed marginal energies approach the finite-sample Monte Carlo noise floor ($E_{\text{total}}(12) \in [9.56 \times 10^{-6}, 1.01 \times 10^{-5}]$).

---

## 1. Introduction

Addition–Rotation–XOR (ARX) constructions (such as SPECK [6]) achieve confusion and diffusion by interleaving modular addition modulo $2^w$ with asymmetric, non-involutive cyclic bit rotations and bitwise XOR. A natural structural question is what algebraic and statistical degeneracies arise if the linear bit-mixing operators $P, Q \in \mathrm{GL}(w, \mathbb{F}_2)$ are chosen symmetrically and involutively ($P = Q$ and $P^2 = I_w$).

To maintain strict mathematical precision, we separate our exact algebraic statements from our empirical spectral diagnostics across three levels:
1. **Global XOR-linearized skeleton (Theorem 1):** Replacing modular addition with bitwise XOR yields a linear map $B(P,Q)$ on $\mathbb{F}_2^{2w}$. Theorem 1 proves that $B(P,Q)^2 + B(P,Q) + I_{2w} = 0$ over $\mathbb{F}_2$ if and only if $P = Q$ and $P^2 = I_w$. Note that $B^3 = I_{2w}$ alone is a weaker condition (as $B^3 = I_{2w}$ permits nonzero fixed points whereas $B^2 + B + I_{2w} = 0$ makes $\mathbb{F}_2^{2w}$ a free $\mathbb{F}_4$-module with no nonzero fixed points).
2. **Exact nonlinear 2-bit quotient dynamics (Theorem 2):** Reintroducing full nonlinear modular addition modulo $2^w$ preserves the bijective invertibility of the round function itself—since $y^{(r)} = Q^{-1}(y^{(r+1)} \oplus x^{(r+1)})$ and $x^{(r)} = P^{-1}\bigl((x^{(r+1)} \oplus rk^{(r)}) - y^{(r)} \bmod 2^w\bigr)$ uniquely recover the input state—but in general no longer preserves the global three-round identity of the XOR-linearized skeleton (apart from degenerate cases such as $w = 1$, where addition modulo $2$ coincides with XOR), because carries propagate nonlinearly toward higher bit indices. Nevertheless, we prove that when $P = Q$ is a bit-permutation involution ($P^2 = I_w$) mapping bit $0$ to $a = P(0)$, a specific 2-bit quotient projection $(u_r, v_r)$ of the full two-word XOR difference $(\Delta x^{(r)}, \Delta y^{(r)})$ cancels all nonlinear carries identically and follows an exact $\mathbb{F}_4$ period-3 linear recurrence under any common round-varying key schedule.
3. **Empirical marginal relaxation and DMD diagnostics (Section 4):** Outside the explicitly constrained 2-bit quotient, the full differential distribution experiences nonlinear carry mixing across rounds. On the concatenated word-marginal histogram space $\mathbb{R}^{2 \cdot 2^w}$ ($512$ coordinates for $w = 8$), we observe the sum of squared $L^2$ marginal deviation energies $E_{\text{total}}(R) = E_X(R) + E_Y(R)$ alongside lag-$k$ direction autocorrelations $C_k$ and rank-4 Dynamic Mode Decomposition (DMD) [12] eigenvalues within the tested 15-round window.

### Table 1: Structural Comparison of Theorem 1, Theorem 2, and Empirical Diagnostics

| Aspect | Theorem 1 (Linearized Skeleton) | Theorem 2 (Nonlinear Quotient) | Empirical Validation A (`val_a_c3.py`) |
| :--- | :--- | :--- | :--- |
| **Dynamical System** | XOR-linearized update $B(P,Q)$ on $\mathbb{F}_2^{2w}$ | Full nonlinear ARX ($\bmod\, 2^w$) projected to $(u_r, v_r) \in \mathbb{F}_2^2$ | Full nonlinear 8-bit ARX marginal histograms $(p_X, p_Y) \in \mathbb{R}^{512}$ |
| **Operator Hypothesis** | $P, Q \in \mathrm{GL}(w, \mathbb{F}_2)$ (necessary & sufficient) | Bit-permutation involution $P = Q$, $P^2 = I_w$, $a = P(0)$ (sufficient) | 7 bit-permutation pairs ($w = 8$): 4 involutive, 3 controls |
| **Analytical / Observed Law** | $B(P,Q)^2 + B(P,Q) + I_{2w} = 0 \iff P = Q \land P^2 = I_w$ | $(u_{r+1}, v_{r+1}) = (u_r \oplus v_r, u_r) \bmod 2$ with probability $1$ | Exact marginal lower bounds on $E_X(r), E_Y(r)$; observed $C_3$ & DMD modes |
| **Modular Carries** | Absent (replaced by XOR) | Fully present in state; strictly canceled in $(u_r, v_r)$ | Fully present across all 8 bits |
| **Key Condition** | Constant affine key $c \in \mathbb{F}_2^{2w}$ preserves $F^3(v) = v$ | Any common round-varying key sequence $\{rk^{(r)}\}_{r \ge 0}$ | Deterministic per-sample schedule `varying`, plus `zero` and `const` controls |

---

## 2. Theorem 1: Necessary and Sufficient Classification of $\mathbb{F}_4$-Structured Linearizations

Consider the two-word XOR-linearized update on $\mathbb{F}_2^w \oplus \mathbb{F}_2^w \cong \mathbb{F}_2^{2w}$ obtained by replacing modular addition with XOR and setting round keys to zero:
$$x' = P x + y, \qquad y' = Q y + x' = P x + (Q + I_w) y \pmod 2,$$
represented in block matrix form over $\mathbb{F}_2$ by
$$B(P, Q) = \begin{pmatrix} P & I_w \\ P & Q + I_w \end{pmatrix} \in \mathrm{GL}(2w, \mathbb{F}_2).$$
(Invertibility holds for all $P, Q \in \mathrm{GL}(w, \mathbb{F}_2)$ because subtracting the first block row from the second leaves upper-left $P$ and lower-right $Q$, so $\det B(P,Q) = \det(P)\det(Q) = 1 \in \mathbb{F}_2$.)

### Theorem 1
*Let $P, Q \in \mathrm{GL}(w, \mathbb{F}_2)$. Then*
$$B(P, Q)^2 + B(P, Q) + I_{2w} = 0 \quad \text{over } \mathbb{F}_2$$
*if and only if $P = Q$ and $P^2 = I_w$.*

**Proof.** Over characteristic $2$, addition and subtraction coincide and $(Q + I_w)^2 = Q^2 + I_w$. Direct block multiplication gives
$$B(P,Q)^2 = \begin{pmatrix} P^2 + P & P + Q + I_w \\ P^2 + QP + P & P + (Q + I_w)^2 \end{pmatrix} = \begin{pmatrix} P^2 + P & P + Q + I_w \\ P^2 + QP + P & P + Q^2 + I_w \end{pmatrix}.$$
Adding $B(P,Q) + I_{2w} = \begin{pmatrix} P + I_w & I_w \\ P & Q \end{pmatrix}$ modulo $2$ yields
$$B(P,Q)^2 + B(P,Q) + I_{2w} = \begin{pmatrix} P^2 + I_w & P + Q \\ P^2 + QP & P + Q^2 + Q + I_w \end{pmatrix} \pmod 2.$$
If $B(P,Q)^2 + B(P,Q) + I_{2w} = 0$, vanishing of the upper-right block forces $P + Q = 0$, i.e., $P = Q$, and vanishing of the upper-left block forces $P^2 + I_w = 0$, i.e., $P^2 = I_w$. Conversely, substituting $Q = P$ and $P^2 = I_w$ annihilates the lower-left block ($P^2 + P^2 = 0$) and the lower-right block ($P + I_w + P + I_w = 0$) identically. $\blacksquare$

### Corollaries of Theorem 1
* **Corollary 1.1 ($\mathbb{F}_4^w$-Module Orbit Partition):** Because $t^2 + t + 1$ is irreducible over $\mathbb{F}_2$, the subalgebra $\mathbb{F}_2[B(P,P)] \subset \mathrm{End}_{\mathbb{F}_2}(\mathbb{F}_2^{2w})$ is isomorphic to $\mathbb{F}_4$ whenever $P^2 = I_w$. Consequently, $B(P,P)^3 = I_{2w}$, $B(P,P)$ has no nonzero fixed points ($\ker(B + I_{2w}) = \{0\}$ since $(B + I_{2w})^2 = B^2 + I_{2w} = B$ is invertible), and the $2^{2w} - 1$ nonzero states partition into exactly $(2^{2w} - 1)/3$ disjoint orbits of exact period $3$.
* **Corollary 1.2 (Constant-Key Affine Period-3 Invariance):** Under $P = Q$ and $P^2 = I_w$, for any round-constant affine shift $c \in \mathbb{F}_2^{2w}$, the affine map $F(v) = B(P,P)v + c$ satisfies
  $$F^3(v) = B^3 v + (B^2 + B + I_{2w})c = v \qquad \text{for all } v \in \mathbb{F}_2^{2w}.$$

---

## 3. Theorem 2: Exact Carry-Independent $C_3$ Quotient Dynamics and Marginal Energy Floors

We now restore full nonlinear modular addition modulo $2^w$. Indexing bits from $0$ (LSB) to $w - 1$ (MSB), let $\pi \colon \{0, \dots, w-1\} \to \{0, \dots, w-1\}$ be an involutive bit permutation ($\pi(\pi(b)) = b$ for all $b$), and let $P \in \mathrm{GL}(w, \mathbb{F}_2)$ be the induced word permutation $(P(z))_{\pi(b)} = z_b$, so that $(P(z))_b = z_{\pi(b)}$ and $P^2 = I_w$. Set $a = \pi(0)$ (equivalently $\pi(a) = 0$; the fixed-point case $a = 0$ is explicitly included).

Consider two executions of the nonlinear round function with $Q = P$ driven by **the same** arbitrary round-key sequence $\{rk^{(r)}\}_{r \ge 0} \subset \{0, \dots, 2^w - 1\}$:
$$x^{(r+1)} = \bigl(P(x^{(r)}) + y^{(r)} \bmod 2^w\bigr) \oplus rk^{(r)}, \qquad y^{(r+1)} = P(y^{(r)}) \oplus x^{(r+1)},$$
$$\tilde{x}^{(r+1)} = \bigl(P(\tilde{x}^{(r)}) + \tilde{y}^{(r)} \bmod 2^w\bigr) \oplus rk^{(r)}, \qquad \tilde{y}^{(r+1)} = P(\tilde{y}^{(r)}) \oplus \tilde{x}^{(r+1)},$$
and define the XOR output differences $\Delta x^{(r)} = x^{(r)} \oplus \tilde{x}^{(r)}$ and $\Delta y^{(r)} = y^{(r)} \oplus \tilde{y}^{(r)}$.

### Theorem 2 (Exact Carry-Independent $C_3$ Quotient Factor)
*Let $P$ be any bit-permutation involution ($P^2 = I_w$) on $w$-bit words with $a = \pi(0)$, and define the 2-bit quotient variables*
$$u_r = \Delta y^{(r)}_0 \in \mathbb{F}_2, \qquad v_r = \Delta x^{(r)}_a \oplus \Delta y^{(r)}_a \in \mathbb{F}_2.$$
*Then for every pair of initial states $(x^{(0)}, y^{(0)}), (\tilde{x}^{(0)}, \tilde{y}^{(0)}) \in (\mathbb{F}_2^w)^2$, every common round-key sequence $\{rk^{(r)}\}_{r \ge 0}$, and every round $r \ge 0$,*
$$\begin{pmatrix} u_{r+1} \\ v_{r+1} \end{pmatrix} = \begin{pmatrix} 1 & 1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} u_r \\ v_r \end{pmatrix} \pmod 2$$
*holds deterministically (with probability $1$). Since $A = \begin{pmatrix} 1 & 1 \\ 1 & 0 \end{pmatrix}$ satisfies $A^2 + A + I_2 = 0$ and $A^3 = I_2$ over $\mathbb{F}_2$, we have $(u_{r+3}, v_{r+3}) = (u_r, v_r)$ identically for all $r \ge 0$.*

**Proof.** First inspect bit $0$ (LSB). Modular addition modulo $2^w$ has zero incoming carry into bit $0$: $(z + y \bmod 2^w)_0 = z_0 \oplus y_0$. Moreover, the common round key bit $rk^{(r)}_0$ cancels in the XOR difference $\Delta x^{(r+1)}_0 = x^{(r+1)}_0 \oplus \tilde{x}^{(r+1)}_0$. Using $(P(z))_0 = z_{\pi(0)} = z_a$, we obtain
$$\Delta x^{(r+1)}_0 = \Delta\bigl(P(x^{(r)})\bigr)_0 \oplus \Delta y^{(r)}_0 = \Delta x^{(r)}_a \oplus \Delta y^{(r)}_0.$$
Substituting this into the bit-$0$ component of $y^{(r+1)} = P(y^{(r)}) \oplus x^{(r+1)}$ gives
$$u_{r+1} = \Delta y^{(r+1)}_0 = \Delta\bigl(P(y^{(r)})\bigr)_0 \oplus \Delta x^{(r+1)}_0 = \Delta y^{(r)}_a \oplus \bigl(\Delta x^{(r)}_a \oplus \Delta y^{(r)}_0\bigr) = u_r \oplus v_r.$$
Second, inspect bit $a = \pi(0)$. Because $\pi$ is an involution, $\pi(a) = 0$, so $(P(y^{(r)}))_a = y^{(r)}_0$. Taking XOR differences at bit $a$ in $y^{(r+1)} = P(y^{(r)}) \oplus x^{(r+1)}$ yields
$$\Delta y^{(r+1)}_a = \Delta y^{(r)}_0 \oplus \Delta x^{(r+1)}_a.$$
XORing both sides with $\Delta x^{(r+1)}_a$ cancels $\Delta x^{(r+1)}_a$—and therefore cancels $rk^{(r)}_a$ together with every nonlinear modular carry entering bit $a$ during $P(x^{(r)}) + y^{(r)} \bmod 2^w$:
$$v_{r+1} = \Delta x^{(r+1)}_a \oplus \Delta y^{(r+1)}_a = \Delta y^{(r)}_0 = u_r.$$
This holds for every $a \in \{0, \dots, w-1\}$, including $a = 0$. $\blacksquare$

### Definition of the Observed Two-Word Marginal Energy $E_{\text{total}}(r)$ and Exact Lower Bounds

To match the exact observable computed in `experiments/original_extracted/val_a_c3.py` (lines 73–77), let $p_X^{(r)}, p_Y^{(r)} \colon \mathbb{F}_2^w \to [0, 1]$ denote the **marginal** probability distributions of $\Delta x^{(r)}$ and $\Delta y^{(r)}$ at round $r$, respectively, and define the centered marginal deviation vectors $\delta p_X^{(r)}(z) = p_X^{(r)}(z) - 2^{-w}$ and $\delta p_Y^{(r)}(z) = p_Y^{(r)}(z) - 2^{-w}$. The script concatenates $v^{(r)} = (\delta p_X^{(r)}, \delta p_Y^{(r)}) \in \mathbb{R}^{2 \cdot 2^w}$ and records the squared Euclidean norm:
$$E_{\text{total}}(r) := \|v^{(r)}\|_2^2 = E_X(r) + E_Y(r),$$
where
$$E_X(r) := \sum_{x \in \mathbb{F}_2^w} \bigl(p_X^{(r)}(x) - 2^{-w}\bigr)^2 = 2^{-w} \sum_{0 \neq m \in \mathbb{F}_2^w} \bigl(c_m^X(r)\bigr)^2, \qquad c_m^X(r) = \mathbb{E}\bigl[(-1)^{\langle m, \Delta x^{(r)} \rangle}\bigr],$$
$$E_Y(r) := \sum_{y \in \mathbb{F}_2^w} \bigl(p_Y^{(r)}(y) - 2^{-w}\bigr)^2 = 2^{-w} \sum_{0 \neq m \in \mathbb{F}_2^w} \bigl(c_m^Y(r)\bigr)^2, \qquad c_m^Y(r) = \mathbb{E}\bigl[(-1)^{\langle m, \Delta y^{(r)} \rangle}\bigr].$$

* **Deterministic Initial Value ($r = 0$):** For any deterministic initial difference $(\Delta x^{(0)}, \Delta y^{(0)})$, both marginals are Dirac point masses, so $E_X(0) = E_Y(0) = (1 - 2^{-w})^2 + (2^w - 1)2^{-2w} = 1 - 2^{-w}$, and
  $$E_{\text{total}}(0) = 2\bigl(1 - 2^{-w}\bigr).$$
  For $w = 8$, $E_{\text{total}}(0) = 2(1 - 1/256) = 255/128 = 1.9921875$ (logged to 4 significant digits in `paperA_validationA_log.json` as `1.9922`).
* **Finite-Sample Expected Marginal Energy and Monte Carlo Noise Floor:** Under $N$ i.i.d. sample pairs drawn from a true distribution with word marginals $(p_X, p_Y)$ and true marginal energy $E_{\text{total,true}} = E_{X,\text{true}} + E_{Y,\text{true}}$, each empirical histogram bin satisfies $\mathbb{E}[\hat{p}(z)^2] = p(z)^2 + p(z)(1 - p(z))/N$. Summing over $z \in \mathbb{F}_2^w$ for both marginals establishes analytically by linearity of expectation the exact finite-sample expectation formula
  $$\mathbb{E}[\widehat{E}_{\text{total}}] = E_{\text{total,true}} + \frac{2 - 2 \cdot 2^{-w} - E_{\text{total,true}}}{N}.$$
  In particular, at full marginal uniformity ($E_{\text{total,true}} = 0$), the expected two-word Monte Carlo noise floor is
  $$E_{\text{noise}}(N, w) = \frac{2(1 - 2^{-w})}{N},$$
  which equals $1.9921875 / 200{,}000 \approx 9.9609 \times 10^{-6}$ for $w = 8, N = 200{,}000$, matching the observed floor ($\approx 8.90 \times 10^{-6}$ to $1.07 \times 10^{-5}$ over $R = 11\dots 15$) of the tested non-involutive controls. At the single-marginal constrained floor $E_{\text{total,true}} = 2^{-w}$, the exact finite-sample expected energy is
  $$\mathbb{E}[\widehat{E}_{\text{total}}]\big|_{E_{\text{total,true}} = 2^{-w}} = 2^{-w} + \frac{2 - 3 \cdot 2^{-w}}{N},$$
  which evaluates for $w = 8, N = 200{,}000$ to $0.00390625 + 1.98828125 / 200{,}000 \approx 0.0039161914$.

### Corollaries of Theorem 2 for Marginal Deviation Energies

* **Corollary 2.1 (Non-Fixed-LSB Invariant Subspace Regime, $a \neq 0$ and $(u_0, v_0) = (0, 0)$):** If $\Delta y^{(0)}_0 = 0$ and $\Delta x^{(0)}_a = \Delta y^{(0)}_a$, then $(u_r, v_r) = (0, 0)$ for all $r \ge 0$ with probability $1$. Because $\Delta y^{(r)}_0 = 0$ identically, the single-bit Walsh correlation at mask $e_0 = \texttt{0x01}$ satisfies $c_{e_0}^Y(r) = \mathbb{E}[(-1)^{\Delta y^{(r)}_0}] = +1$, proving
  $$E_Y(r) \ge 2^{-w}, \qquad E_{\text{total}}(r) = E_X(r) + E_Y(r) \ge 2^{-w} \qquad (\forall r \ge 0).$$
  When $a \neq 0$, the second invariant constraint $\Delta x^{(r)}_a \oplus \Delta y^{(r)}_a = 0$ is a **cross-word** parity constraint: it forces the joint correlation $\mathbb{E}[(-1)^{\Delta x^{(r)}_a \oplus \Delta y^{(r)}_a}] = +1$, which bounds the **joint** distribution away from uniformity on $\mathbb{F}_2^{2w}$ without forcing any single-word marginal bias in $\Delta x^{(r)}$ alone. Because $E_X(r) \ge 0$ and $E_Y(r) \ge 2^{-w}$ hold in every round, we have the conditional mathematical implication: *if* $E_{\text{total}}(r) \to 2^{-w}$, *then* necessarily $E_X(r) \to 0$ (marginal uniformization of $\Delta x^{(r)}$) and $E_Y(r) \to 2^{-w}$ (marginal uniformization of $\Delta y^{(r)}$ on the hyperplane $\{y_0 = 0\}$). Empirically, observing $E_{\text{total}}(R) \approx 2^{-w}$ over a finite window ($R \le 15$) demonstrates finite-round proximity to these marginal values rather than proving infinite-round asymptotic convergence, and **even exact convergence $E_{\text{total}}(r) \to 2^{-w}$ does not imply conditional uniformization of the joint distribution $(\Delta x^{(r)}, \Delta y^{(r)})$** on the $2^{2w-2}$-element coset $\{u_r = 0, v_r = 0\}$.
* **Corollary 2.2 (Nonzero Quotient Cycle Regime and General Fixed-LSB Case $a = 0$ vs. `Identity`):** For any involutive bit permutation $P$, if $(u_0, v_0) \neq (0, 0)$, then $(u_r, v_r)$ traverses the deterministic period-3 cycle $(0,1) \to (1,0) \to (1,1) \to (0,1)$. Note that $P = I_w$ (`Identity`) implies $a = \pi(0) = 0$, **but the converse does not hold** (for $w \ge 3$, any non-identity involutive bit permutation that fixes bit $0$ while swapping disjoint pairs among bits $\{1, \dots, w-1\}$ also satisfies $a = 0$). Whenever $a = 0$ (whether $P = I_w$ or $P \neq I_w$), both $u_r = \Delta y^{(r)}_0$ and $v_r = \Delta x^{(r)}_0 \oplus \Delta y^{(r)}_0$ reside on bit $0$, fixing both words' LSB differences deterministically in every round via $(\Delta x^{(r)}_0, \Delta y^{(r)}_0) = (u_r \oplus v_r, u_r)$. Consequently, for **every** involutive bit permutation with $a = 0$ and any deterministic initial quotient state $(u_0, v_0)$, both single-word LSB Walsh correlations satisfy $|c_{e_0}^X(r)| = 1$ and $|c_{e_0}^Y(r)| = 1$, proving the general $a = 0$ marginal lower bound
  $$E_X(r) \ge 2^{-w}, \qquad E_Y(r) \ge 2^{-w}, \qquad E_{\text{total}}(r) = E_X(r) + E_Y(r) \ge 2 \cdot 2^{-w} \qquad (\forall r \ge 0).$$
  For $w = 8$ and initial difference $\Delta x^{(0)} = \texttt{0x01}, \Delta y^{(0)} = \texttt{0x00}$, any $a = 0$ involution starts at $(u_0, v_0) = (0, 1)$, cycling $(\Delta x^{(r)}_0, \Delta y^{(r)}_0)$ deterministically through $(1,1)$ at $r \equiv 1 \pmod 3$, $(0,1)$ at $r \equiv 2 \pmod 3$, and $(1,0)$ at $r \equiv 0 \pmod 3$, with rigorous lower bound $2 \cdot 2^{-8} = 7.8125 \times 10^{-3}$ in all rounds. For the specific tested variant `Identity` ($P = I_8$), we observe in Validation A that $E_{\text{total}}(r)$ approaches this $2 \cdot 2^{-8}$ bound closely at $r \equiv 0, 1 \pmod 3$ ($7.8895 \times 10^{-3}$ at $r = 12$, $7.8939 \times 10^{-3}$ at $r = 13$, $7.8744 \times 10^{-3}$ at $r = 15$), while exhibiting an additional empirical doubling of marginal energy to $\approx 4 \cdot 2^{-8}$ at $r \equiv 2 \pmod 3$ ($1.5689 \times 10^{-2}$ at $r = 11$, $1.5642 \times 10^{-2}$ at $r = 14$). This additional elevation at $r \equiv 2 \pmod 3$ for `Identity` is recorded strictly as an empirical observation; its higher-bit carry mechanism is not established in this paper.

---

## 4. Empirical Verification and Distinction of Key Conditions

### 4.1 Strict Separation of Three Key Regimes Across Theory and Code

Across our theoretical proofs, independent verification script, and Monte Carlo simulation log, three distinct round-key regimes are employed:
1. **Arbitrary Common Round-Varying Keys (Theorem 2 Proof):** Theorem 2 holds deterministically for *any* sequence $\{rk^{(r)}\}_{r \ge 0}$ shared between the paired executions $(x^{(r)}, y^{(r)})$ and $(\tilde{x}^{(r)}, \tilde{y}^{(r)})$, whether deterministic, key-scheduled, or independent random per round.
2. **Independent Random Per-Round Keys (`verification/verify_c3.py`):** The standalone verification script independently recomputes all $4$ involutive permutations (`Identity` $a=0$, `Bit-Reverse` $a=7$, `Nibble-Swap` $a=4$, `Rand-Invol` $a=5$) across all $4$ initial quotient states $(u_0, v_0) \in \{(0,0), (0,1), (1,0), (1,1)\}$, drawing $N = 4{,}096$ random state pairs with unconstrained random non-quotient difference bits and fresh i.i.d. uniform round keys `rk = rng.integers(0, 256, size=N)` at every round for $9$ rounds ($4 \times 4 \times 4{,}096 \times 9 = 589{,}824$ state-round transitions; an earlier exploratory notebook run tested $N = 20{,}000$ under the same protocol). All $589{,}824$ transitions verify $(u_{r+1}, v_{r+1}) = (u_r \oplus v_r, u_r)$ with zero violations (`100.000%` exact agreement).
3. **Structured Per-Sample Key Schedules (`experiments/original_extracted/val_a_c3.py`):** In Validation A ($N = 200{,}000$, seed `2801`, $R_{\max} = 15$, fixed initial difference $\Delta x^{(0)} = \texttt{0x01}, \Delta y^{(0)} = \texttt{0x00}$), each sample pair draws $(k_0, k_1) \in \{0, \dots, 255\}^2$ uniformly once at $r = 0$ and evolves under one of three common-key modes:
   * `varying` (default in Table 2): $rk^{(r)} = k_0 \oplus \mathrm{rotl}_8(k_1, r \bmod 8) \oplus \bigl(\texttt{0x37} \cdot (r + 1) \bmod 256\bigr)$;
   * `const` (Table 3 control): $rk^{(r)} = k_0$ for all $r$;
   * `zero` (Table 3 control): $rk^{(r)} = 0$ for all $r$.

### 4.2 Validation A-1: Seven-Variant Comparison Under `varying` Keys

In `val_a_c3.py`, normalized marginal deviation vectors in $\mathbb{R}^{512}$ are defined for $r = 1, \dots, 15$ as $\hat{v}^{(r)} = v^{(r)} / (\sqrt{E_{\text{total}}(r)} + 10^{-15})$, lag-$k$ autocorrelation is $C_k = \frac{1}{15 - k}\sum_{r=1}^{15-k} \langle \hat{v}^{(r)}, \hat{v}^{(r+k)} \rangle$, and `Raw DMD` / `Norm DMD` perform rank-4 SVD-based Exact DMD on $[v^{(1)}, \dots, v^{(15)}]$ and $[\hat{v}^{(1)}, \dots, \hat{v}^{(15)}]$, respectively, reporting the largest-magnitude eigenvalue whose phase angle lies in $105^\circ \le |\arg(\lambda)| \le 135^\circ$ (`NONE` if no eigenvalue falls in that sector).

#### Table 2: Algebraic Classification, Autocorrelation, DMD Modes, and Marginal Energy ($w = 8$, $N = 200{,}000$, `varying` Key, $\Delta x^{(0)} = \texttt{0x01}, \Delta y^{(0)} = \texttt{0x00}$)

| Cipher Variant | $a = P(0)$ & $(u_0, v_0)$ | $\mathrm{ord}(B)$ | $B^2+B+I=0$ | $C_3$ | $C_6$ | Raw DMD $C_3$ Mode | Norm DMD $C_3$ Mode | $E_{\text{total}}(12)$ | $E_{\text{total}}(14)$ | $E_{\text{total}}(15)$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Identity** (`id`, `id`) | $a=0$, $(0,1)$ | 3 | True | $+0.6048$ | $+0.6888$ | $0.3084$ ($\pm 112.72^\circ$) | $0.7325$ ($\pm 115.61^\circ$) | $7.8895 \times 10^{-3}$ | $1.5642 \times 10^{-2}$ | $7.8744 \times 10^{-3}$ |
| **Bit-Reverse** (`rev`, `rev`) | $a=7$, $(0,0)$ | 3 | True | $+0.9192$ | $+0.6790$ | $0.6084$ ($\pm 118.89^\circ$) | $0.9021$ ($\pm 118.74^\circ$) | $4.0724 \times 10^{-3}$ | $3.9872 \times 10^{-3}$ | $3.9393 \times 10^{-3}$ |
| **Nibble-Swap** (`nib`, `nib`) | $a=4$, $(0,0)$ | 3 | True | $+0.8598$ | $+0.7199$ | $0.3925$ ($\pm 124.95^\circ$) | $0.8052$ ($\pm 123.13^\circ$) | $3.9166 \times 10^{-3}$ | $3.9158 \times 10^{-3}$ | $3.9166 \times 10^{-3}$ |
| **Rand-Invol** (`rinv`, `rinv`) | $a=5$, $(0,0)$ | 3 | True | $+0.8639$ | $+0.6639$ | $0.4583$ ($\pm 125.91^\circ$) | $0.8827$ ($\pm 122.43^\circ$) | $3.9151 \times 10^{-3}$ | $3.9161 \times 10^{-3}$ | $3.9167 \times 10^{-3}$ |
| **Mixed ($P \neq Q$)** (`rev`, `nib`) | $P \neq Q$ | 6 | False | $+0.0721$ | $+0.2324$ | `NONE` | $0.6085$ ($\pm 131.56^\circ$) | $1.0125 \times 10^{-5}$ | $9.0505 \times 10^{-6}$ | $9.3989 \times 10^{-6}$ |
| **Same rot2** (`rot2`, `rot2`) | $P^2 \neq I_8$ | 6 | False | $+0.0172$ | $+0.0042$ | $0.1216$ ($\pm 112.61^\circ$) | `NONE` | $9.9178 \times 10^{-6}$ | $1.0288 \times 10^{-5}$ | $1.0289 \times 10^{-5}$ |
| **Std ARX** (`rot3`, `rot2`) | $P \neq Q, P^2 \neq I_8$ | 24 | False | $-0.0199$ | $-0.0340$ | `NONE` | `NONE` | $9.5589 \times 10^{-6}$ | $9.9326 \times 10^{-6}$ | $8.9043 \times 10^{-6}$ |

*(All numerical entries in Table 2 match the saved outputs in `results/raw/paperA_validationA_log.json`.)*

Key empirical observations within the tested 15-round window in Table 2:
1. **Finite-Round Proximity to the Constrained Marginal Floor vs. Observed Period-3 Oscillation:** For `Nibble-Swap` and `Rand-Invol`, $E_{\text{total}}(12)$ through $E_{\text{total}}(15)$ approach $3.9151 \times 10^{-3}$ to $3.9167 \times 10^{-3}$, matching the exact finite-sample expectation at $E_{\text{total,true}} = 2^{-8}$, namely $2^{-8} + (2 - 3 \cdot 2^{-8}) / N \approx 0.0039161914$, to four significant digits (`Bit-Reverse` decays more slowly along unconstrained marginal components, reaching $4.0724 \times 10^{-3}$ at $R=12$ and $3.9393 \times 10^{-3}$ at $R=15$). Conversely, `Identity` ($P = I_8$, an instance of $a=0$ with $(u_0, v_0)=(0,1)$) respects the $a=0$ lower bound $2 \cdot 2^{-8} = 7.8125 \times 10^{-3}$ and empirically oscillates with period $3$ over $R = 11\dots 15$ between $\approx 7.87\text{–}7.89 \times 10^{-3}$ ($R = 12, 13, 15$) and $1.5642 \times 10^{-2}$ ($R = 14$).
2. **Behavior of the Three Tested Non-Involutive / Asymmetric Controls:** In `Mixed (P≠Q)` (two distinct involutions `rev` and `nib`, so $P^2 = Q^2 = I_8$ but $P \neq Q$, giving $\mathrm{ord}(B) = 6$), $E_{\text{total}}(12) = 1.0125 \times 10^{-5}$ approaches the Monte Carlo noise floor and $C_3$ drops to $+0.0721$ (with a weak lag-6 correlation $C_6 = +0.2324$). In `Same rot2` ($P = Q$ but $P^2 \neq I_8$, $\mathrm{ord}(B) = 6$) and `Std ARX` ($\mathrm{ord}(B) = 24$), both $C_3$ and $C_6$ remain near zero and $E_{\text{total}}(12)$ approaches $\approx 9.56\text{–}9.92 \times 10^{-6}$.

### 4.3 Validation A-2: Key-Schedule Sensitivity (`zero` vs. `const` vs. `varying`)

#### Table 3: Key-Schedule Dependence on Involutive Variants ($N = 200{,}000$, from `paperA_validationA_log.json`)

| Variant | Key Mode | $C_3$ | $C_6$ | $E_{\text{total}}(6)$ | $E_{\text{total}}(12)$ | Raw DMD $\lvert\lambda_{C_3}\rvert$ | Norm DMD $\lvert\lambda_{C_3}\rvert$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bit-Reverse** | `zero` | $+0.9654$ | $+0.9618$ | $0.15053$ | $0.13213$ | $0.7423$ | $0.9982$ |
| **Bit-Reverse** | `const` | $+0.9661$ | $+0.9609$ | $0.14276$ | $0.12953$ | $0.7338$ | $0.9974$ |
| **Bit-Reverse** | `varying` | $+0.9192$ | $+0.6790$ | $0.022081$ | $0.0040724$ | $0.6084$ | $0.9021$ |
| **Nibble-Swap** | `zero` | $+0.7654$ | $+0.6843$ | $0.0059716$ | $0.0046087$ | $0.2599$ | $0.6929$ |
| **Nibble-Swap** | `const` | $+0.8631$ | $+0.7606$ | $0.0059505$ | $0.0045018$ | $0.3815$ | $0.8155$ |
| **Nibble-Swap** | `varying` | $+0.8598$ | $+0.7199$ | $0.0039794$ | $0.0039166$ | $0.3925$ | $0.8052$ |
| **Rand-Invol** | `zero` | $+0.7177$ | $+0.6489$ | $0.012252$ | $0.0053445$ | $0.3356$ | $0.8416$ |
| **Rand-Invol** | `const` | $+0.8381$ | $+0.7339$ | $0.011673$ | $0.0048723$ | $0.4441$ | $0.9126$ |
| **Rand-Invol** | `varying` | $+0.8639$ | $+0.6639$ | $0.0052804$ | $0.0039151$ | $0.4583$ | $0.8827$ |

Table 3 demonstrates within the tested setting how round-key variation interacts with non-quotient marginal components: while the analytical lower bound $E_{\text{total}}(R) \ge 2^{-8} = 0.00390625$ holds across all three key schedules by Corollary 2.1, round-varying keys accelerate the decay of unconstrained marginal Walsh components toward zero (most notably on `Bit-Reverse`, where `zero` and `const` keys retain substantial extra marginal energy $E_{\text{total}}(12) \approx 0.130\text{–}0.132$, whereas `varying` keys reduce $E_{\text{total}}(12)$ to $0.0040724 \approx 2^{-8}$).

---

## 5. Supporting Combinatorial Note: Dyadic Hierarchy vs. Bit-Reverse Reflection

On the single-word Walsh space $\mathbb{R}^{2^w}$ ($w$ even), let $H_j$ denote the subspace spanned by Walsh characters with $\mathrm{MSB}(m) = j$ ($0 \le j \le w - 1$, $\dim H_j = 2^j$), and let $Q_+ = \frac{1}{2}(I + U_{P_{\text{rev}}})$ denote the orthogonal projector onto the symmetric subspace under bit-reversal $P_{\text{rev}}$. Because $U_{P_{\text{rev}}}$ maps each Walsh basis vector $\chi_m$ to $\chi_{P_{\text{rev}}(m)}$, for $j < w/2$ every mask $m$ with $\mathrm{MSB}(m) = j$ has bit $0$ through bit $j$ potentially active, so if $m_0 = 1$ then $\mathrm{MSB}(P_{\text{rev}}(m)) = w - 1 \neq j$, while even if $m_0 = 0$ its lowest set bit $b \le j < w/2$ maps to $w - 1 - b \ge w/2 > j$. Thus $U_{P_{\text{rev}}}(H_j) \perp H_j$ for all $j < w/2$, establishing analytically that $\dim(H_j \cap \mathrm{Im}\, Q_+) = 0$ and that all principal angles between $H_j$ and $\mathrm{Im}\, Q_+$ equal $45^\circ$. For upper dyadic levels $j \ge w/2$ with $r = j - w/2$, masks in $H_j$ whose reflected support remains within $\{0, \dots, j\}$ form pairs and palindromes yielding $\dim(H_j \cap \mathrm{Im}\, Q_+) = 2^r(2^r + 1)/2$, with principal angles quantized strictly to $\{0^\circ, 45^\circ, 90^\circ\}$.

---

## 6. Related Work and Positioning

Our results connect to classical symmetric-key cryptanalysis and data-driven spectral diagnostics along three specific axes:
1. **Differential Cryptanalysis of Modular Addition, Truncated Differentials, and Linear Structures:** In differential cryptanalysis [1], exact algorithms for the differential properties of addition modulo $2^w$ characterize how nonlinear carries propagate from LSB toward MSB while leaving bit $0$ carry-free [4]. Theorem 2 proves that coupling modular addition with a symmetric involutive bit permutation $P = Q$ ($P^2 = I_w$) pairs bit $0$ with $a = P(0)$ so that every nonlinear carry entering bit $a$ cancels identically across rounds. This yields an explicit, all-round, probability-$1$ construction of a **truncated differential** [3] and an iterative differential **linear structure** [2] in a nonlinear ARX round topology.
2. **Weak-Key Invariants vs. Key-Independent Subspace Trails:** Invariant subspace attacks [5, 7] and nonlinear or correlation-matrix eigenvector invariant attacks [8, 10] identify subspaces or Boolean functions on cipher states that survive round transformations under weak-key or structured round-constant conditions. By contrast, Theorem 2 requires **no weak-key restriction**: because it acts on two-word **XOR differences** rather than state values, arbitrary common round-varying key schedules $\{rk^{(r)}\}_{r \ge 0}$ cancel identically, providing a concrete ARX instance of a probability-$1$ **subspace trail** [9, 11] (specifically, an invariant differential subspace of codimension $2$ when $(u_0, v_0) = (0, 0)$, and a deterministic period-$3$ coset trail when $(u_0, v_0) \neq (0, 0)$), while Theorem 1 classifies the underlying $\mathbb{F}_4$-module XOR linearization.
3. **Standard Non-Involutive ARX Designs and Empirical DMD Spectral Analysis:** Production two-word ARX block ciphers such as SPECK [6] employ asymmetric, non-involutive cyclic bit rotations ($P \neq Q$ and $P^2 \neq I_w$), placing them strictly outside the algebraic locus of Theorem 1 and the symmetric involutive hypothesis of Theorem 2. To summarize empirical multi-round transient behavior on the concatenated marginal histograms outside the 2-bit quotient in Section 4, we apply Dynamic Mode Decomposition (DMD) [12] solely as a data-driven modal diagnostic rather than an exact analytical deduction from Theorem 1 or Theorem 2.

---

## 7. Limitations and Scope Boundaries

To prevent over-interpretation of our theoretical and empirical findings, we explicitly record six scope boundaries:
1. **Theorem 2 Is a Sufficient Condition Rather Than a Complete Quotient Classification:** Whereas Theorem 1 gives a necessary and sufficient characterization of $B(P,Q)^2 + B(P,Q) + I_{2w} = 0$ on the carry-free linearized skeleton, Theorem 2 establishes a **sufficient** condition ($P = Q$ a bit-permutation involution with $a = \pi(0)$) for the existence of the carry-independent 2-bit quotient $(u_r, v_r)$. It does not classify all linear operators $P, Q \in \mathrm{GL}(w, \mathbb{F}_2)$ that admit carry-independent nonlinear quotients; indeed, inspection of the proof of Theorem 2 shows that the $(u_r, v_r)$ update itself uses only the local coordinate identities $(P(x))_0 = x_a$, $(Q(y))_0 = y_a$, and $(Q(y))_a = y_0$.
2. **Marginal Energy vs. Full Joint Conditional Uniformity (and Finite-Round Window):** The experimental energy metric $E_{\text{total}}(R) = E_X(R) + E_Y(R)$ in `val_a_c3.py` sums the squared $L^2$ deviations of the two $w$-bit **marginal** histograms $\Delta x^{(R)}$ and $\Delta y^{(R)}$ (`512` bins total for $w = 8$), rather than the $2w$-bit joint histogram (`65,536` bins), and is evaluated only over $0 \le R \le 15$. Thus, approaching $E_{\text{total}}(R) \approx 2^{-w}$ under $(u_0, v_0) = (0, 0)$ demonstrates finite-round proximity to marginal uniformization ($E_X \approx 0, E_Y \approx 2^{-w}$), and even exact marginal convergence does **not** prove joint uniformization on the invariant coset $\{(\Delta x, \Delta y) : \Delta y_0 = 0,\, \Delta x_a \oplus \Delta y_a = 0\}$ (where the joint distribution retains cross-word correlation $\mathbb{E}[(-1)^{\Delta x_a \oplus \Delta y_a}] = 1$ invisible to $(p_X, p_Y)$).
3. **Distinction Between State-Space Quotient and Marginal-Observable DMD Spectrum:** Theorem 1 acts on the $2w$-bit state space $\mathbb{F}_2^{2w}$ without carries, and Theorem 2 acts on the 2-bit quotient $\mathbb{F}_2^2$ (leaving $2w - 2$ complementary binary coordinates in the state space $\mathbb{F}_2^{2w}$), whereas autocorrelation $C_3$ and Exact DMD are computed on concatenated marginal probability deviation vectors in $\mathbb{R}^{2 \cdot 2^w}$ ($\mathbb{R}^{512}$ for $w = 8$). Neither theorem analytically derives $C_3$ or the DMD eigenvalues of $v^{(r)}$ or $\hat{v}^{(r)}$. Notably, in the $(u_0, v_0) = (0, 0)$ regime (`Bit-Reverse`, `Nibble-Swap`, `Rand-Invol`), the 2-bit quotient state itself is **stationary** at $(0, 0)$ rather than oscillating with period $3$. The empirical marginal-distribution observables outside the explicitly constrained Walsh components exhibit strong lag-three correlations ($C_3 \in [+0.860, +0.919]$) and complex DMD modes near $\pm 120^\circ$ ($|\lambda_{C_3}| \in [0.805, 0.902]$); we hypothesize—but do not prove—that these reflect damped transient modes perturbed from the $B(P,P)$ linear skeleton. Furthermore, once $E_{\text{total}}(r)$ approaches a stationary floor or the Monte Carlo noise floor (as in `Mixed (P≠Q)`, where `Norm DMD` fits $|\lambda| = 0.6085$ at $131.56^\circ$ despite `Raw DMD = NONE`), normalization $\hat{v}^{(r)} = v^{(r)}/\|v^{(r)}\|_2$ amplifies near-floor fluctuations and must not be interpreted in isolation from `Raw DMD` and $E_{\text{total}}(r)$.
4. **Dependence on LSB Round-Key Agreement (Related-Key Forcing Law):** In Theorem 2, if the paired executions use distinct round keys $rk^{(r)}$ and $\widetilde{rk}^{(r)}$ with key difference $\Delta rk^{(r)} = rk^{(r)} \oplus \widetilde{rk}^{(r)}$, then at bit $0$ we obtain $\Delta x^{(r+1)}_0 = \Delta x^{(r)}_a \oplus \Delta y^{(r)}_0 \oplus \Delta rk^{(r)}_0$ and hence $u_{r+1} = u_r \oplus v_r \oplus \Delta rk^{(r)}_0$. At bit $a = \pi(0)$, however, the relation $\Delta y^{(r+1)}_a = \Delta y^{(r)}_0 \oplus \Delta x^{(r+1)}_a$ still cancels $\Delta x^{(r+1)}_a$ identically—and therefore cancels $\Delta rk^{(r)}_a$ for the exact same reason it cancels nonlinear modular carries—yielding $v_{r+1} = u_r$. Thus, under arbitrary key differences, we establish analytically the forced quotient update
   $$\begin{pmatrix} u_{r+1} \\ v_{r+1} \end{pmatrix} = \begin{pmatrix} 1 & 1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} u_r \\ v_r \end{pmatrix} + \begin{pmatrix} \Delta rk^{(r)}_0 \\ 0 \end{pmatrix} \pmod 2.$$
   Consequently, the homogeneous quotient dynamics (and invariance of $(0, 0)$) survive if and only if $\Delta rk^{(r)}_0 = 0$ for all rounds $r \ge 0$.
5. **Non-Applicability to Standard Non-Involutive ARX Ciphers:** Production ARX designs (such as SPECK [6]) employ asymmetric, non-involutive cyclic rotations ($P \neq Q$ and $P^2 \neq I_w$). Theorem 1 proves that such designs lie outside the $B^2 + B + I_{2w} = 0$ locus, and our tested controls (`Std ARX`, `Same rot2`, `Mixed`) show no persistence above the $N = 200{,}000$ marginal noise floor. Thus, our results characterize a **structural design-space pathology** to be avoided in symmetric ARX round design, not an attack on standard ciphers.
6. **Independent Verification vs. Single-Seed Monte Carlo Log:** Theorem 1 and Theorem 2 are proved algebraically for arbitrary $w$ and independently verified across $589{,}824$ randomized per-round-key transitions by `verification/verify_c3.py`. By contrast, the $N = 200{,}000$ marginal-energy and DMD tables in Section 4 summarize the saved single-seed simulation log `results/raw/paperA_validationA_log.json` (`val_a_c3.py`, generator seed `2801`); multi-seed re-execution of Validation A has not been performed in this study.

---

## 8. Conclusion

1. **Analytically Proved Results:** We proved that the XOR-linearized two-word update $B(P,Q)$ satisfies $B(P,Q)^2 + B(P,Q) + I_{2w} = 0$ over $\mathbb{F}_2$ if and only if $P = Q$ and $P^2 = I_w$ (Theorem 1), and that for any bit-permutation involution $P = Q$ ($P^2 = I_w$, $a = P(0)$) in the full nonlinear modular-addition round function, the 2-bit quotient $(u_r, v_r) = (\Delta y^{(r)}_0, \Delta x^{(r)}_a \oplus \Delta y^{(r)}_a)$ obeys the carry-independent deterministic period-3 recurrence $(u_{r+1}, v_{r+1}) = (u_r \oplus v_r, u_r) \pmod 2$ under arbitrary common round keys (Theorem 2), enforcing exact marginal energy lower bounds $E_{\text{total}}(r) \ge 2^{-w}$ for $(u_0, v_0) = (0, 0)$ ($a \neq 0$) and $E_{\text{total}}(r) \ge 2 \cdot 2^{-w}$ for $a = 0$.
2. **Independently Verified and Empirically Observed Results:** Independent randomized simulation (`verification/verify_c3.py`) verified zero violations of Theorem 2 across $589{,}824$ state-round transitions with independent per-round keys. Within the tested 8-bit, 15-round Monte Carlo setting ($N = 200{,}000$), we observed that `Bit-Reverse`, `Nibble-Swap`, and `Rand-Invol` approach the finite-sample expected floor $2^{-8} + (2 - 3 \cdot 2^{-8})/N \approx 3.9162 \times 10^{-3}$ with strong lag-3 marginal autocorrelations ($C_3 \in [+0.860, +0.919]$), `Identity` oscillates with period $3$ at or above $2 \cdot 2^{-8}$, and the three tested non-involutive/asymmetric controls decay to the Monte Carlo noise floor ($\approx 10^{-5}$).
3. **Unestablished and Open Questions:** A necessary-and-sufficient classification of all nonlinear carry-independent quotients beyond bit-permutation involutions, an analytical derivation linking the stationary $(0,0)$ quotient or carry-perturbed $B(P,P)$ dynamics to finite-round marginal DMD eigenvalues, the higher-bit mechanism behind `Identity`'s $r \equiv 2 \pmod 3$ marginal energy doubling, joint-distribution uniformization on the invariant coset, and multi-seed replication of Validation A remain open for future investigation.

---

## References

1. E. Biham and A. Shamir, "Differential Cryptanalysis of DES-like Cryptosystems," *Journal of Cryptology*, vol. 4, no. 1, pp. 3–72, 1991 (preliminary version in *CRYPTO 1990*, DOI: 10.1007/BF00630563).
2. J.-H. Evertse, "Linear Structures in Blockciphers," in *Advances in Cryptology — EUROCRYPT '87*, LNCS 304, pp. 249–266, Springer, 1988.
3. L. R. Knudsen, "Truncated and Higher Order Differentials," in *Fast Software Encryption (FSE 1994)*, LNCS 1008, pp. 196–211, Springer, 1995.
4. H. Lipmaa and S. Moriai, "Efficient Algorithms for Computing Differential Properties of Addition," in *Fast Software Encryption (FSE 2001)*, LNCS 2355, pp. 336–350, Springer, 2002 (IACR ePrint 2001/001).
5. G. Leander, M. A. Abdelraheem, H. AlKhzaimi, and E. Zenner, "A Cryptanalysis of PRINTcipher: The Invariant Subspace Attack," in *Advances in Cryptology — CRYPTO 2011*, LNCS 6841, pp. 206–221, Springer, 2011.
6. R. Beaulieu, D. Shors, J. Smith, S. Treatman-Clark, B. Weeks, and L. Wingers, "The SIMON and SPECK Families of Lightweight Block Ciphers," IACR Cryptology ePrint Archive, Paper 2013/404, 2013 (and *DAC 2015*).
7. G. Leander, B. Minaud, and S. Rønjom, "A Generic Approach to Invariant Subspace Attacks: Cryptanalysis of Robin, iSCREAM and Zorro," in *Advances in Cryptology — EUROCRYPT 2015*, LNCS 9056, pp. 254–283, Springer, 2015 (IACR ePrint 2015/068).
8. Y. Todo, G. Leander, and Y. Sasaki, "Nonlinear Invariant Attack — Practical Attack on Full SCREAM, iSCREAM, and Midori64," in *Advances in Cryptology — ASIACRYPT 2016*, LNCS 10032, pp. 3–33, Springer, 2016 (IACR ePrint 2016/732).
9. L. Grassi, C. Rechberger, and S. Rønjom, "Subspace Trail Cryptanalysis and its Applications to AES," *IACR Transactions on Symmetric Cryptology*, vol. 2016, no. 2, pp. 192–225, 2016 (DOI: 10.13154/tosc.v2016.i2.192-225, IACR ePrint 2016/592).
10. T. Beyne, "Block Cipher Invariants as Eigenvectors of Correlation Matrices," in *Advances in Cryptology — ASIACRYPT 2018*, LNCS 11272, pp. 3–31, Springer, 2018 (IACR ePrint 2018/763).
11. G. Leander, C. Tezcan, and F. Wiemer, "Searching for Subspace Trails and Truncated Differentials," *IACR Transactions on Symmetric Cryptology*, vol. 2018, no. 1, pp. 74–100, 2018.
12. P. J. Schmid, "Dynamic mode decomposition of numerical and experimental data," *Journal of Fluid Mechanics*, vol. 656, pp. 5–28, 2010 (DOI: 10.1017/S0022112010001217).
