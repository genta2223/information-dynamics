# 情報力学プロジェクト 原本アーカイブ（Paper A〜D ドラフト ＆ 理論ノート v1〜v3）

- **抽出元**：NotebookLM ノートブック「研究」
- **用途**：独立監査・原本保全用アーカイブ
- **注記**：NotebookLM の検索チャンク抽出経由で取得した原文を、編集・改変せずそのまま収録しています。抽出仕様上、Paper A の Abstract の一部および Paper C の冒頭タイトル・Abstract 前半に一部欠落があります。

---

## 目次
1. [Paper A ドラフト](#1-paper-a-ドラフト)
2. [Paper B ドラフト](#2-paper-b-ドラフト)
3. [Paper C ドラフト](#3-paper-c-ドラフト)
4. [Paper D ドラフト](#4-paper-d-ドラフト)
5. [理論ノート v1](#5-理論ノート-v1)
6. [理論ノート v2](#6-理論ノート-v2)
7. [理論ノート v3](#7-理論ノート-v3)

---

## 1. Paper A ドラフト

### Paper A (Revised Draft — Peer-Review Upgraded)
**Exact Carry-Independent $C_3$ Dynamics in Involutive ARX Constructions: Linear Skeletons and Nonlinear Differential Invariants**
* **更新日** : 2026-12-09（チャッピー査読講評反映・Theorem 2 商力学一般化版）
* **ステータス** : Theorem 1 & 2 厳密証明・全 4 商状態確率 1 検証・Validation A 完了
* **対応実験** : Exp 17B, Exp 20C, Exp 21B, Exp 24A, Validation A (paperA_validationA_log.json), Quotient Exactness Verification

---

#### Abstract
We analyze a generalized family of two-word $w$-bit ARX-like round functions of the form $$x^{(r+1)} = \big(P(x^{(r)}) + y^{(r)} \bmod 2^w\big) \oplus rk^{(r)}, \qquad y^{(r+1)} = Q(y^{(r)}) \oplus x^{(r+1)},$$ where $P, Q \in \mathrm{GL}(w, \mathbb{F}_2)$ are invertible linear operators. We establish two exact, word-length-independent theorems—one governing the global XOR-linearized skeleton and one surviving **full nonlinear modular carries** under arbitrary common round-varying keys—and validate their spectral signatures via Dynamic Mode Decomposition (DMD).

Empirical tests on 8-bit nonlinear ARX variants ($N=200{,}000$) confirm exact probability-1 quotient dynamics across all 4 initial states, 9 rounds, and random per-round keys, alongside a sharp empirical dichotomy: all four involutive variants exhibit strong $C_3$ recurrence ($C_3 \in [+0.605, +0.919]$, normalized DMD $|\lambda_{C_3}| \in [0.733, 0.902]$ near $\pm 120^\circ$) and plateau at the exact floor $E(12) \approx 3.92 \times 10^{-3} \approx 2^{-8}$, whereas breaking either $P=Q$ or $P^2=I$ collapses $C_3$ to noise ($[-0.020, +0.072]$) and $E(R)$ to the Monte Carlo floor ($\sim 10^{-5}$).

---

#### 1. Introduction & Structural Separation of Theorems 1 and 2
Standard ARX ciphers (e.g., SPECK, ChaCha) combine modular addition $\bmod\, 2^w$ with asymmetric non-involutive bit rotations. Here we characterize the exact algebraic and differential degeneracy that arises whenever the bit permutations are involutions ($P^2 = I$).
To maintain strict mathematical precision, we separate the global linearized skeleton (Theorem 1) from the exact nonlinear quotient factor (Theorem 2):

| Property | Theorem 1 (Linearized Skeleton) | Theorem 2 (Full Nonlinear ARX) |
| ------ | ------ | ------ |
| System | XOR-linearized 2-word update $B(P,Q)$ | Full nonlinear ARX with modular addition $\bmod\, 2^w$ |
| Mathematical Object | Global $\mathbb{F}_4^w$-module action on $\mathbb{F}_2^{2w}$ | Exact 2-dimensional $C_3$ quotient dynamical system $(u_r, v_r)$ |
| Periodicity | All $2^{2w}-1$ nonzero states have exact period 3 | Quotient state $(u_r, v_r)$ has exact period 3 (or fixed at $(0,0)$) |
| Modular Carries | Absent | Fully present (strictly canceled in quotient variables) |
| Round Key Schedule | Constant affine key preserves $F^3(v)=v$ | Arbitrary common round-varying key schedule $\{rk^{(r)}\}$ |

---

#### 2. Theorem 1: Necessary and Sufficient Classification of Period-3 Linearizations [T / N?]
Consider the XOR-linearized update $x' = Px + y$, $y' = Qy + x'$, represented by $B(P, Q) = \begin{pmatrix} P & I \\ P & Q + I \end{pmatrix} \in \mathrm{GL}(2w, \mathbb{F}_2)$.
##### Theorem 1
*For $P, Q \in \mathrm{GL}(w, \mathbb{F}_2)$, $B(P, Q)^2 + B(P, Q) + I_{2w} = 0$ over $\mathbb{F}_2$ if and only if $P = Q$ and $P^2 = I_w$.*
**Proof.** Over characteristic $2$, $(Q+I)^2 = Q^2 + I$, so direct block multiplication yields $$B^2 + B + I_{2w} = \begin{pmatrix} P^2 + I & P + Q \\ P^2 + QP & P + Q^2 + Q + I \end{pmatrix}.$$ Vanishing of the upper-right block forces $P = Q$, and vanishing of the upper-left block forces $P^2 = I$. Conversely, $P = Q$ and $P^2 = I$ annihilate all four blocks identically. $\blacksquare$

##### Corollaries
* **$\mathbb{F}_4^w$-Module Structure** : Since $t^2+t+1$ is irreducible over $\mathbb{F}_2$, $\mathbb{F}_2[B] \cong \mathbb{F}_4$. Nonzero states have no fixed points and partition into $(2^{2w}-1)/3$ disjoint period-3 orbits.
* **Constant-Key Affine Invariance** : For any constant $c \in \mathbb{F}_2^{2w}$, $F(v) = Bv + c$ satisfies $F^3(v) = B^3 v + (B^2+B+I)c = v$.

---

#### 3. Theorem 2: Exact Carry-Independent $C_3$ Factor of Full Nonlinear ARX [T / N?]
Consider the full nonlinear round function with a bit-permutation involution $P$ ($P^2 = I$) and arbitrary common round key $rk^{(r)}$ applied to a pair of states $(x^{(r)}, y^{(r)})$ and $(\tilde{x}^{(r)}, \tilde{y}^{(r)})$ with XOR differences $\Delta x^{(r)} = x^{(r)} \oplus \tilde{x}^{(r)}$ and $\Delta y^{(r)} = y^{(r)} \oplus \tilde{y}^{(r)}$ : $$x^{(r+1)} = \big(P(x^{(r)}) + y^{(r)} \bmod 2^w\big) \oplus rk^{(r)}, \qquad y^{(r+1)} = P(y^{(r)}) \oplus x^{(r+1)}.$$
##### Theorem 2 (Exact Carry-Independent $C_3$ Quotient Factor)
*Let $P$ be any bit-permutation involution ($P^2 = I$) on $w$-bit words, and set $a = P(0)$ (so $P(a) = 0$; $a=0$ is permitted). Define the 2-bit quotient state $$u_r = \Delta y^{(r)}_0, \qquad v_r = \Delta x^{(r)}_a \oplus \Delta y^{(r)}_a.$$ Then for any pair of input states, any common round-varying key schedule $\{rk^{(r)}\}_{r \ge 0}$, and any round $r \ge 0$, $$\begin{pmatrix} u_{r+1} \\ v_{r+1} \end{pmatrix} = \begin{pmatrix} 1 & 1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} u_r \\ v_r \end{pmatrix} \pmod 2 \qquad \text{(with probability } 1\text{)}.$$ Because $A = \begin{pmatrix} 1 & 1 \\ 1 & 0 \end{pmatrix}$ satisfies $A^2 + A + I = 0$ and $A^3 = I$ over $\mathbb{F}_2$, we have $(u_{r+3}, v_{r+3}) = (u_r, v_r)$ identically for all $r \ge 0$.*

**Proof.** At bit $0$, modular addition $\bmod\, 2^w$ has zero carry-in, and the common round key $rk^{(r)}$ cancels in the XOR difference: $$\Delta x^{(r+1)}_0 = \Delta(P(x^{(r)}))_0 \oplus \Delta y^{(r)}_0 = \Delta x^{(r)}_a \oplus \Delta y^{(r)}_0,$$ $$\Delta y^{(r+1)}_0 = \Delta(P(y^{(r)}))_0 \oplus \Delta x^{(r+1)}_0 = \Delta y^{(r)}_a \oplus \Delta x^{(r)}_a \oplus \Delta y^{(r)}_0 = u_r \oplus v_r.$$ At bit $a = P(0)$, the second round equation $y^{(r+1)} = P(y^{(r)}) \oplus x^{(r+1)}$ implies $\Delta y^{(r+1)}_a = \Delta(P(y^{(r)}))_a \oplus \Delta x^{(r+1)}_a = \Delta y^{(r)}_0 \oplus \Delta x^{(r+1)}_a$. Rearranging cancels $\Delta x^{(r+1)}_a$ (and hence **every nonlinear carry** entering bit $a$): $$v_{r+1} = \Delta x^{(r+1)}_a \oplus \Delta y^{(r+1)}_a = \Delta y^{(r)}_0 = u_r.$$ Thus $(u_{r+1}, v_{r+1}) = (u_r \oplus v_r, u_r)$ holds deterministically for all inputs and all $a \in \{0, \dots, w-1\}$. $\blacksquare$

##### Corollaries
* **Corollary 2.1 (Probability-1 Differential Invariant Subspace)** : Whenever the initial difference satisfies $(u_0, v_0) = (0, 0)$ (i.e., $\Delta y^{(0)}_0 = 0$ and $\Delta x^{(0)}_a = \Delta y^{(0)}_a$), we have $\Delta y^{(r)}_0 = 0$ and $\Delta x^{(r)}_a = \Delta y^{(r)}_a$ with probability $1$ for all $r \ge 0$.
* **Corollary 2.2 (Deterministic Period-3 Quotient Cycle)** : For any nonzero initial quotient state, $(u_r, v_r)$ cycles deterministically through $(0,1) \to (1,0) \to (1,1) \to (0,1)$ with probability $1$, immune to all nonlinear carries.
* **Corollary 2.3 (Exact Parseval Energy Floor & Conditional Thermalization)** : Let $Y = \Delta y^{(r)} \in \mathbb{F}_2^w$ and define the squared $L^2$ deviation energy $E_Y(r) = \sum_{y \in \mathbb{F}_2^w} (p(y) - 2^{-w})^2 = 2^{-w} \sum_{m \neq 0} |c_m|^2$, where $c_m = \mathbb{E}[(-1)^{\langle m, Y \rangle}]$. Under $(u_0, v_0) = (0, 0)$, $Y_0 = 0$ holds with probability $1$, forcing $|c_1| = 1$ and hence $E_Y(r) \ge 2^{-w}$ for all $r \ge 0$. Approaching $E_Y(r) \to 2^{-w}$ signifies **Conditional Thermalization** (uniformization strictly within the constrained even-difference subspace rather than global thermalization).

---

#### 4. Empirical Verification (Validation A & Exact Quotient Test)
##### 4.1 Exact Quotient Verification (All 4 States $\times$ 9 Rounds $\times$ 20k Random Per-Round Keys)
Direct simulation on 8-bit nonlinear ARX for Identity (a=0), Bit-Reverse (a=7), Nibble-Swap (a=4), and Rand-Invol (a=5) across all 4 initial quotient states $\{(0,0),(0,1),(1,0),(1,1)\}$, 9 rounds, and $20{,}000$ independent per-round random keys confirms **100.000% exact probability-1 agreement** with Theorem 2 in all cases.

##### 4.2 Necessary & Sufficient Condition Dichotomy (Validation A, $N=200\text{k}$, Varying Keys, $\Delta x = \texttt{0x01}, \Delta y = 0$)
| Cipher Variant | Alg. Order of $B$ | $P=Q \land P^2=I$ | Autocorr $C_3$ | Autocorr $C_6$ | Raw DMD $C_3$ | Norm DMD $C_3$ | $E(R=12)$ |
| ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| **Identity** ($a=0$, $(u_0,v_0)=(0,1)$) | 3 | **True** | +0.605 | +0.689 | 0.308 (+112.7°) | 0.733 (+115.6°) | 7.9e-3 (3-cycle) |
| **Bit-Reverse** ($a=7$, $(0,0)$) | 3 | **True** | **+0.919** | +0.679 | 0.608 (+118.9°) | **0.902 (+118.7°)** | **4.07e-3** ($\approx 2^{-8}$) |
| **Nibble-Swap** ($a=4$, $(0,0)$) | 3 | **True** | **+0.860** | +0.720 | 0.393 (+125.0°) | **0.805 (+123.1°)** | **3.92e-3** ($\approx 2^{-8}$) |
| **Rand-Invol** ($a=5$, $(0,0)$) | 3 | **True** | **+0.864** | +0.664 | 0.458 (+125.9°) | **0.883 (+122.4°)** | **3.92e-3** ($\approx 2^{-8}$) |
| Mixed ($P \neq Q$ : Rev/Nib) | 6 | False | +0.072 | +0.232 | NONE | 0.609 (+131.6°) | ~1.0e-5 (noise) |
| Same rot2 ($P^2 \neq I$) | 6 | False | +0.017 | +0.004 | 0.122 (+112.6°) | NONE | ~1.0e-5 (noise) |
| Standard ARX (rot3, rot2) | 24 | False | -0.020 | -0.034 | NONE | NONE | ~1.0e-5 (noise) |

* Note how Theorem 2 explains even the subtle difference between Identity and the other three involutions for $\Delta x = \texttt{0x01}, \Delta y = 0$ : for Identity ($a=0$), $(u_0, v_0) = (0, 1)$ is **nonzero**, driving a permanent 3-cycle in $E(R)$, whereas for Bit-Reverse/Nibble-Swap/Rand-Invol ($a \neq 0$), $(u_0, v_0) = (0, 0)$ locks into the permanent invariant subspace with exact Parseval floor $2^{-8} = 3.906 \times 10^{-3}$ (400× above the Monte Carlo noise floor).

---

#### 5. Supporting Combinatorial Lemma (2-adic Hierarchy $\times$ Bit-Reverse Compatibility) [T / A-N?]
On $\mathbb{F}_2^w$ ($w$ even), the Jordan principal angles between Walsh dyadic level projection $H_j$ ($\mathrm{MSB}(m)=j$) and $Q_+ = \frac{1}{2}(I + U_{P_{\text{rev}}})$ are strictly quantized to $\{0^\circ, 45^\circ, 90^\circ\}$. Lower levels ($j < w/2$) have $\dim(H_j \cap Q_+) = 0$ (exact $45^\circ$ uncertainty barrier), while upper levels ($r = j - w/2 \ge 0$) satisfy the exact triangular-number law $\dim(H_j \cap Q_+) = 2^r(2^r+1)/2$.

---

## 2. Paper B ドラフト

### Paper B Draft
**Non-Normal Dyadic Response Geometry in ARX Ciphers: Hierarchical Bias, Metric Dependence, Irreversible Circulation, and Non-Markovian Closure Limits**
* **作成日** : 2026-12-09
* **ステータス** : Validation B 完了・初稿ドラフト完成（NotebookLM 保存版）
* **対応実験** : Exp 20B, Exp 21A/D, Exp 23A–E, Validation B (paperB_validationB_log.json)

---

#### Abstract
We introduce an operator-geometric diagnostic framework for analyzing the 2-adic hierarchical response of ARX (Addition–Rotation–XOR) ciphers. By injecting single-bit differential tracers into bit level $i$ and measuring the unbiased Walsh–Hadamard energy retained in dyadic level $j$ ($\mathrm{MSB}(m) = j$) after $R$ rounds, we construct both total-energy ($K_{\text{tot}}^{(R)}$) and per-mode density ($K_{\text{dens}}^{(R)} = \mathrm{diag}(2^{-j}) K_{\text{tot}}^{(R)}$) response matrices. Benchmarking against exact analytical lattice models (Hatano–Nelson OBC, reflecting Markov OBC, periodic Markov PBC, and non-local shortcut lattices), we decompose observed response asymmetry into three independent properties: **hierarchical localization (IPR)**, **metric-dependent vs. metric-invariant non-normality** (via stationary-distribution similarity transformation $S = D^{-1/2} M D^{1/2}$), and **detailed-balance violation** (effective irreversible circulation $J = M \mathrm{diag}(\pi) - (M \mathrm{diag}(\pi))^T$). Systematic validation across Toy-ARX ($w=8$), Pure-Carry ($w=8$, no rotations), Toy-SPN ($w=8$), and SPECK32/64 ($w=16$) for $R=1\dots 4$ ($N=200{,}000$) reveals three core findings:

1. **DoF-Separated Downward Density Bias** : While total energy naturally favors higher levels due to the exponential mode count $2^j$, per-mode information density exhibits strong downward asymmetry ($j < i$) exclusively in ARX-family ciphers (Toy-ARX R=3: 77% down; SPECK32/64 R=4: 78% down, 1% up; vs. Toy-SPN R=2: 49% down, 37% up).
2. **Type I vs. Type II Hybrid Distinction (Addition vs. Rotation)** : Removing rotations (Pure-Carry) causes the detailed-balance residual DB to decay monotonically toward reversible Type I localization (0.660 → 0.460 → 0.193 → 0.057 from $R=1$ to $4$, while IPR climbs 0.183 → 0.439). In contrast, Toy-ARX with rotations sustains large metric-invariant non-normality (W-NN: 0.049 → 0.356) and persistent Type II detailed-balance violation (DB = 0.621–1.371), confirming that ARX dynamics operate as a hybrid competition between 2-adic OBC-like carry bias and PBC-like rotational circulation.
3. **Semigroup Closure Audit** : Testing Markov semigroup closure $\|M^{(R)} - (M^{(1)})^R\|_F / \|M^{(R)}\|_F$ demonstrates that while Pure-Carry retains high 1-step closure (cos_sim = 0.850 → 0.752), full ARX ciphers break exact 1-step Markov closure (Toy-ARX: 0.699 → 0.576; SPECK32/64: 0.886 → 0.386), explicitly establishing that low-dimensional dyadic response matrices must be interpreted as **coarse-grained effective response operators** subject to Mori–Zwanzig hidden-variable memory rather than exact closed Markov transition matrices.

---

#### 1. Introduction & Positioning Against Prior Work
Modular addition $\bmod\, 2^w$ is a 2-adic 1-Lipschitz T-function (Klimov & Shamir; Lipmaa & Moriai 2001): carries propagate strictly from LSB to MSB, preserving lower-bit congruence classes. Meanwhile, non-Hermitian physics (Hatano & Nelson 1996; Yao & Wang 2018) and non-equilibrium statistical mechanics (Schnakenberg 1976) provide sharp mathematical tools—non-normality, similarity-metric symmetrization, detailed-balance residuals, and steady probability currents—to separate localization from irreversibility.

Recent cryptanalytic work (e.g., Fourier analysis of SPECK32/64 neural distinguishers, 2026) links modular-addition local constraints to Fourier modes. Our contribution is orthogonal and complementary: we apply **non-Hermitian operator geometry and metric symmetrization** directly to empirical multi-round dyadic response kernels, rigorously auditing normalization conventions, round stability, and Markov semigroup closure.

---

#### 2. Analytical Lattice Benchmarks (Type I vs. Type II Taxonomy) [T / K-A]
Under the column-stochastic convention $p(t+1) = M p(t)$ with leftward rate $p=0.6$ (towards LSB $b_0$), rightward rate $q=0.2$, and stay rate $s=0.2$ across sizes $L \in \{8, 16, 32, 64\}$ (Exp 23):
| Artificial Lattice Model | Spectrum ($L=16$) | Localization (IPR, $L=8\to 64$) | Euclidean Non-Norm | $\pi$-Weighted Non-Norm | Detailed Balance DB | Steady Current \|\|J\|\| | Classification |
| ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| **Markov OBC** (Reflecting) | Real line | Size-independent plateau (0.497 → 0.459, PN ≈ 2.3) | 0.150 / 0.078 | **7.1e-14 / 6.6e-11** | **~1e-15** | 0.0000 | **Type I** (Metric-vanishing skin) |
| **Markov PBC** (Periodic) | Complex ellipse | Delocalized (1/L, PN = L) | 0.0000 | 7.4e-16 | **0.853** | 0.1414 | **Normal Irreversible Loop** |
| **NonLocal ARX Lattice** (OBC + (j-3) mod L jump) | Broken complex loop | Intermediate (0.286 → 0.035) | 0.153 / 0.080 | **0.103 / 0.050** | **0.463 / 0.593** | 0.128 / 0.107 | **Type II** (Hybrid skin + loop) |

* **Exact Stationary Projection Law** : In Markov OBC, $\|\Pi\|_2 = \sqrt{L}\|\pi\|_2 \approx \sqrt{L/2}$ matches theory (2.00, 2.83, 4.00, 5.66 for $L=8, 16, 32, 64$). Subtracting $\Pi$ reveals true relative transient amplification $\|M^t - \Pi\|_2 / \rho_c^t$ peaking at 19.91× (L=16) vs. 1.00× for Markov PBC.

---

#### 3. Empirical Audit of Real Cipher Dyadic Response Matrices (Validation B)
We evaluate four ciphers—Toy-ARX ($w=8$), Pure-Carry ($w=8$, zero rotations), Toy-SPN ($w=8$, PRESENT 4-bit S-box), and SPECK32/64 ($w=16$)—using two independent sample batches ($N=200{,}000$ each) for unbiased Walsh energy estimation across $R=1\dots 4$.

##### 3.1 Total Energy (TOT) vs. Per-Mode Density (DENS) Separation
Because dyadic level $j$ contains $2^j$ Walsh modes, $K_{\text{tot}}$ naturally weights high-$j$ levels exponentially more than low-$j$ levels (Toy-ARX R=2 TOT: dn=0.26, up=0.44). Dividing by level degrees of freedom $2^j$ isolates the per-mode information density $K_{\text{dens}}$, revealing dramatic ARX-specific downward bias:
* **Toy-ARX (DENS)** : dn = 0.58 (R=1) → 0.64 (R=2) → 0.77 (R=3) (up = 0.08 at R=2).
* **Pure-Carry (DENS)** : dn = 0.58 → 0.63 → 0.64 → 0.66, with upward density collapsing to **up = 0.01** at $R=4$.
* **SPECK32/64 (DENS)** : dn = 0.63 (R=2) → 0.77 (R=3) → 0.78 (R=4), with upward density collapsing to **up = 0.01** at $R=4$. *(At $R=1$, SPECK32/64 has zero carry in the observed rotated XOR difference, giving an exact identity sanity check: RawNN = 0.000, DB = 0.000.)*
* **Toy-SPN (DENS)** : Nearly symmetric (dn = 0.49 → 0.49 → 0.40, up = 0.43 → 0.37 → 0.29), confirming that downward density concentration is specific to 2-adic modular addition rather than generic confusion/diffusion.

##### 3.2 Normalization Invariance & Addition-vs-Rotation Dichotomy (Type I vs. Type II)
Crucially, non-normality and detailed-balance violation are **not** artifacts of column normalization or DoF scaling:
* **Raw vs. Column-Stochastic** : RawNN remains high before column normalization (Toy-ARX R=2–4 DENS: 0.957, 1.067, 1.397; SPECK32/64 R=2–4 DENS: 0.637, 0.794, 0.949).
* **Metric-Invariant Non-Normality (W-NN) & DB Evolution** :
  * In **Pure-Carry** (no rotations), as rounds advance ($R=1 \to 4$), the detailed-balance residual **collapses monotonically toward Type I** : DB = 0.660 → 0.460 → 0.193 → 0.057, while eigenmode localization IPR rises steadily (0.183 → 0.284 → 0.297 → 0.439).
  * In **Toy-ARX** (with rotations ROR 3, ROL 2), W-NN climbs strongly (0.049 → 0.198 → 0.254 → 0.356) and DB remains large (0.660, 0.313, 1.371, 0.621), proving that **bitwise rotations inject persistent Type II irreversible circulation** that prevents relaxation to a reversible Type I detailed-balance state.
  * In **SPECK32/64**, W-NN likewise grows (0.000 → 0.015 → 0.153 → 0.177) with IPR rising (0.115 → 0.212 → 0.280), though by $R=4$ the strong 16-bit downward bias (dn=0.78, up=0.01) drives DB down (0.682 → 0.324 → 0.064).

##### 3.3 Semigroup Closure Audit & Mori–Zwanzig Boundary
Testing whether multi-round response matrices satisfy exact Markov semigroup closure $M^{(R)} \approx (M^{(1)})^R$ :
| Cipher | Closure Rel. Error (R=2, 3, 4) | Cosine Sim $\langle M^{(R)}, (M^{(1)})^R \rangle$ | Structural Interpretation |
| ------ | ------ | ------ | ------ |
| **Pure-Carry** | 0.530, 0.558, 0.665 | **0.850, 0.831, 0.752** | Closest to closed 1-step 2-adic Markov cascade |
| **Toy-ARX** | 0.725, 0.825, 0.822 | 0.699, 0.571, 0.576 | Cross-word & rotational mixing breaks 1-step closure |
| **Toy-SPN** | 0.731, 0.777 (R=2,3) | 0.682, 0.632 | Non-hierarchical S-box mixing breaks 1-step closure |
| **SPECK32/64** | 0.464, 0.833, 0.922 | 0.886, 0.554, 0.386 | Strong hidden-variable memory beyond $R=2$ |

---

#### 4. Discussion & Scope Boundaries
1. **Effective Response Operator, Not Exact Markov Chain** : Validation B-3 explicitly quantifies the non-Markovian gap (cos_sim dropping to 0.39–0.58 by $R=3, 4$ in ARX/SPECK). Thus, $M^{(R)}$ must be presented as an **effective coarse-grained dyadic response operator** capturing round-$R$ input–output geometry; exact multi-round prediction requires accounting for hidden intra-level correlations via Mori–Zwanzig memory kernels.
2. **Preservation vs. Transport** : High downward density ($j < i$) reflects the combination of 2-adic lower-bit preservation (no carry-in from above) and selective attenuation of high-weight upper-bit modes. Separating TOT and DENS makes this distinction transparent.
3. **Bridge to Neural Cryptanalysis (Paper C)** : Because ARX density concentrates strongly in low-$j$ modes while rotational circulation keeps high-order modes coupled, the resulting Walsh spectrum directly governs the task–kernel alignment encountered by neural distinguishers.

---

## 3. Paper C ドラフト

*(注：冒頭タイトルおよび Abstract 前半は抽出範囲外)*

1. **Pre-Training Predictability** : Across 10 real cipher tasks, $A_{\text{NTK}}(0)$ predicts early Bayes capture efficiency $\eta@40$ with Pearson $r = +0.688$ (and effective Walsh degree with $r = -0.624$). The optimization barrier is sharpest in the low-margin, deep-round regime (Toy-ARX(01) R=4: $A_{\text{NTK}}(0) = 0.74 \implies \eta@40 = 0.04, \eta_{\text{final}} = 0.32$; Toy-ARX(80) R=4: $A_{\text{NTK}}(0) = 2.02 \implies \eta@40 = 0.42$), whereas high-margin early rounds (SPECK32 R=4, Toy-ARX R=2, Bayes $> 93\%$) overcome moderate alignment via large signal-to-noise ratio.
2. **Strict Bijective $\mathrm{GL}(8, \mathbb{F}_2)$ Recovery (Same Dimension, Same Information)** : Applying a strictly bijective linear coordinate transform $L \in \mathrm{GL}(8, \mathbb{F}_2)$—preserving both the 8-bit input dimension and exact Bayes optimal accuracy—maps dominant high-weight Walsh masks onto degree-1 coordinates. On Toy-ARX(80) R=4, this boosts $A_{\text{NTK}}(0)$ from 2.02 → 15.78 and doubles early Bayes capture $\eta@40$ from **0.42 → 0.85** (52.95% → 53.23% vs. Bayes 53.66%); on Toy-ARX(01) R=4, it lifts $A_{\text{NTK}}(0)$ from 0.74 → 10.82 and increases $\eta@40$ by **9.5× (0.04 → 0.38)**. On already degree-1-aligned SPECK32 R=5, the transform leaves $\eta@40$ essentially unchanged (0.98 → 0.99), serving as a sharp negative control.
3. **Controlled Mechanism & Dynamic Feature Adaptation** : Complementary controlled parity experiments at fixed Bayes accuracy (85.0%, Exp 22C/22E) isolate pure representation barriers (160× speedup from $d=4$ to bijectively aligned $d=1$) and reveal a 4-stage CEEC dynamic NTK cycle (Compression $\to$ Exploration $\to$ Spectral Rank Expansion $\to$ Post-Solution Consolidation).

---

#### 1. Introduction & Differentiation from Prior Work
A central open question in neural cryptanalysis (Gohr 2019; Benamira et al. 2021; 2024 Survey; 2026 SPECK32/64 Fourier analysis) is *why* neural distinguishers readily saturate Bayes optimality on some round-reduced ciphers while failing near random guessing (50%) on others that still possess statistically detectable differential bias.
While prior work decomposes *trained* neural distinguishers in the Fourier basis or studies parity hardness in synthetic ML benchmarks (Barak et al. 2022), we connect the two **before training begins** : we evaluate the exact analytical ReLU NTK spectrum on $\{-1, +1\}^w$ against empirical cipher Walsh spectra, separate signal magnitude (Bayes margin) from representation alignment ($\eta$), and verify causal recoverability using strictly bijective $\mathrm{GL}(w, \mathbb{F}_2)$ transforms rather than lossy feature selection.

---

#### 2. Theoretical Framework: Exact Hypercube NTK Alignment [T / K-A]
For bipolar inputs $z \in \{-1, +1\}^w$ and a 2-layer ReLU MLP with bias variance $\sigma_b^2 = 0.25$, the initial NTK $K_0(z, z')$ depends solely on the Hamming distance $|z \oplus z'|$. By Walsh–Hadamard harmonic analysis, the Walsh characters $\chi_m(z) = (-1)^{\langle m, z \rangle}$ are exact eigenvectors of $K_0$, with eigenvalues $\mu_{|m|}$ depending only on Hamming weight $d = |m|$ : $$\mu_1 = 1.0353, \quad \mu_2 = 0.1330, \quad \mu_3 = 0.0038, \quad \mu_4 = 0.0087, \quad \mu_5 = 0.0026, \quad \mu_6 = 0.0045, \quad \mu_7 = 0.0023, \quad \mu_8 = 0.0035.$$

Given an unbiased squared Walsh spectrum $S(m) = \widehat{p}_A(m)\widehat{p}_B(m) \ge 0$ ($m \neq 0$) of a cipher's $w$-bit differential distribution, we define the **Pre-Training NTK Alignment** : $$A_{\text{NTK}}(0) = \frac{\sum_{m \neq 0} \mu_{|m|} S(m)}{\bar{\mu} \sum_{m \neq 0} S(m)}, \qquad \bar{\mu} = \frac{1}{2^w - 1} \sum_{m \neq 0} \mu_{|m|}.$$ Under fixed-kernel gradient flow, error modes decay as $e^{-2\mu_{|m|} t}$; thus, high-degree residual Walsh signals ($d \ge 3$) face a $\sim 270\times$–$400\times$ eigenvalue suppression relative to degree-1 modes.

---

#### 3. Empirical Validation on Real Ciphers (Validation C)
We test 10 real 8-bit differential tasks (Pure-Carry, Toy-ARX with $\Delta m \in \{\texttt{0x0080}, \texttt{0x0001}\}$, and SPECK32/64 8-bit rotated XOR window) using identical 2-layer width-256 ReLU MLPs (Adam lr=3e-3, $N_{\text{tr}}=60\text{k}, N_{\text{te}}=40\text{k}$, 180 steps). Unbiased Bayes optimal accuracy is estimated via split-sample likelihood-ratio thresholding ($N_{\text{stat}}=200\text{k}$).

##### Table 1: Pre-Training NTK Alignment vs. Bayes Capture Efficiency ($\eta$) Across 10 Real Cipher Tasks
| Cipher Task | Bayes Opt. | Raw MLP (Best) | $\eta_{\text{final}}$ | $\eta@40$ | $A_{\text{NTK}}(0)$ | Eff. Deg. | Top Mask $|m|$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pure-Carry R=6 | 87.50% | 87.47% | 1.00 | **1.00** | **11.63** | 1.65 | 1 |
| Pure-Carry R=4 | 79.13% | 78.83% | 0.99 | **0.96** | **7.88** | 2.14 | 1 |
| SPECK32 R=5 | 82.83% | 82.87% | 1.00 | **0.98** | **7.44** | 2.13 | 1 |
| Toy-ARX(80) R=3 | 69.87% | 69.70% | 0.99 | **0.91** | **7.59** | 2.23 | 2 |
| Toy-ARX(01) R=2 | 78.54% | 78.55% | 1.00 | **0.96** | **7.02** | 2.37 | 1 |
| Toy-ARX(01) R=3 | 54.32% | 53.26% | 0.75 | 0.64 | 4.31 | 2.90 | 1 |
| Toy-ARX(80) R=4 | 53.66% | 52.95% | 0.81 | **0.42** | **2.02** | 2.89 | 3 |
| Toy-ARX(01) R=4 | 50.87% | 50.28% | **0.32** | **0.04** | **0.74** | **3.45** | 3 |
| Toy-ARX(80) R=2 *(High-SNR)* | 96.88% | 96.85% | 1.00 | 0.94 | 3.15 | 3.10 | 1 |
| SPECK32 R=4 *(High-SNR)* | 93.28% | 93.16% | 1.00 | 0.95 | 2.49 | 3.26 | 1 |

* **Predictive Correlation** : $r(A_{\text{NTK}}(0), \eta@40) = +0.688$, $r(A_{\text{NTK}}(0), \eta_{\text{final}}) = +0.609$, $r(\text{EffDeg}, \eta@40) = -0.624$.
* **Regime Boundary** : In high-SNR shallow rounds (Bayes $> 93\%$), strong total bias overcomes moderate $A_{\text{NTK}}(0)$. The optimization barrier dominates precisely in the cryptanalytically relevant **deep-round, low-margin regime** (Bayes $50.8\text{–}54.5\%$), where $A_{\text{NTK}}(0) < 2.5$ causes severe early stalling ($\eta@40 = 0.04\text{–}0.42$).

##### Table 2: Strict Bijective $\mathrm{GL}(8, \mathbb{F}_2)$ Coordinate Transform (Same 8-bit Dim, Exact Same Info)
| Cipher Task (Bayes Opt.) | $A_{\text{NTK}}$ (Raw $\to$ GL) | Eff. Deg. (Raw $\to$ GL) | MLP Best (Raw $\to$ GL) | Early Capture $\eta@40$ (Raw $\to$ GL) |
| ------ | ------ | ------ | ------ | ------ |
| **Toy-ARX(80) R=4** (53.66%) | 2.02 $\to$ **15.78** | 2.89 $\to$ 1.57 | 52.95% $\to$ **53.23%** | 0.42 $\to$ **0.85 (2.0×)** |
| **Toy-ARX(01) R=4** (50.87%) | 0.74 $\to$ **10.82** | 3.45 $\to$ 2.28 | 50.28% $\to$ 50.33% | 0.04 $\to$ **0.38 (9.5×)** |
| Toy-ARX(80) R=3 (69.87%) | 7.59 $\to$ 13.13 | 2.23 $\to$ 1.72 | 69.70% $\to$ 69.42% | 0.91 $\to$ 0.96 |
| SPECK32 R=5 (82.83%, Control) | 7.44 $\to$ 8.22 | 2.13 $\to$ 2.01 | 82.87% $\to$ 82.84% | 0.98 $\to$ 0.99 |

---

#### 4. Controlled Parity Benchmark & Dynamic NTK Summary (Exp 22C, 22E)
To isolate representation alignment from cipher-specific multi-mode noise, Exp 22C holds Bayes accuracy strictly fixed at 85.0% on 12-bit parities: moving from $d=1$ to $d=4$ drops initial NTK alignment by 24× (24.07 → 1.00) and slows learning 160× (1 → 160 steps), while a bijective transform restores both (23.67, 1 step). Exp 22E further demonstrates that finite-width MLPs escape the $d=4$ barrier only via dynamic feature adaptation (frozen-feature control stalls at 50.5%), undergoing a 4-stage CEEC cycle (Compression $\to$ Exploration $\to$ Rank Expansion 12.6 → 32.4 $\to$ Post-Solution Consolidation W4: 0.035 → 0.684).

---

#### 5. Discussion & Limitations
1. **Joint Dependence on SNR and Alignment** : Validation C proves that $A_{\text{NTK}}(0)$ alone does not fully determine accuracy when Bayes margin is very large (> 90%); learnability is governed jointly by **signal magnitude (Bayes margin / sample size)** and **spectral alignment $A_{\text{NTK}}(0)$**.
2. **Distinction from Lossy Feature Engineering** : Unlike Exp 18B's 256-feature Walsh selector, the $\mathrm{GL}(8, \mathbb{F}_2)$ transform in Validation C-2 is a strict bijection on $\mathbb{F}_2^8$, rigorously isolating coordinate-basis alignment from dimensionality or information changes.
3. **Link to Paper B (Flagship Synthesis)** : Paper B showed that ARX modular addition concentrates per-mode density in low-$j$ levels while rotations inject irreversible circulation; Paper C shows that whenever deeper rounds push residual Walsh weight into higher Hamming degrees ($d \ge 3$), standard raw-bit neural distinguishers encounter an exponential NTK eigenvalue cliff that bijective basis realignment directly mitigates.

---

## 4. Paper D ドラフト

### Paper D (Final Audited Draft — Validation D2 + D2-Plus Complete Edition)
**Output-Margin Rigidity after Accuracy Saturation: The Probabilistic Calibration–Adaptability Trade-Off and Feature Adaptation Double Dissociation**
* **更新日** : 2026-12-09（Validation D2-Plus 完走：$\varepsilon$ 掃引校正法則・2×2 固定 NTK 因子分解・NormMatchedRand 解明・$\Delta\mathrm{FAB}$ 検証すべて完了）
* **ステータス** : Phase 2 数学・統計監査完了（公開準備完了）
* **対応実験** : Exp 22E, Validation D (paperD_validationD_log.json), Validation D2 (paperD_validationD2_log.json), Validation D2-Plus (paperD_validationD2_plus_log.json)

---

#### Abstract
After a neural network saturates classification accuracy on an initial task, continued training drives substantial internal reorganization (**Post-Solution Consolidation**). Prior continual learning studies attribute warm-start transfer degradation to *readout degeneration* (Ren et al., 2026) or *spectral collapse* (Prakash et al., ICML 2026; Dohare et al., Nature 2024). Here we demonstrate in a controlled 12-bit parity benchmark with exact 4,096-state population cross-entropy (zero test sampling noise) that post-saturation transfer resistance is **not** readout degeneration, but the exact mathematical consequence of **Bayes-optimal probabilistic calibration**.

Across symmetric label noise rates $\varepsilon \in \{0.05, 0.15, 0.30\}$, post-saturation training (CP2 → CP4) drives population KL calibration error to near-zero (0.269 → 0.0018, 0.133 → 0.0026, 0.029 → 0.0025) while mean absolute output logits converge precisely to the analytical Bayes optimum $|z^*(\varepsilon)| = \log((1-\varepsilon)/\varepsilon)$ (2.972 vs. 2.944, 1.720 vs. 1.735, 0.844 vs. 0.847). Consequently, switching to a conflicting or strictly $L^2$-orthogonal task immediately encounters the exact analytical initial KL barrier $\Delta\mathcal{L}_0^{\text{conf}}(\varepsilon) = (1-2\varepsilon)\log\frac{1-\varepsilon}{\varepsilon}$ and $\Delta\mathcal{L}_0^{\text{orth}}(\varepsilon) = \frac{1}{2}\Delta\mathcal{L}_0^{\text{conf}}(\varepsilon)$ (matching observations within <1.5% across all $\varepsilon$). Cleaner past tasks ($\varepsilon: 0.30 \to 0.05$) amplify post-saturation negative transfer by **16.5×** on Conflicting and **13.7×** on Partial-Orth (**Calibration–Adaptability Trade-Off**).

Using six readout interventions, a **$2\times 2$ fixed-NTK ODE factorial decomposition**, and **Feature Adaptation Benefit ($\Delta\mathrm{FAB}$)**, we establish three causal separations:
1. **Pure Logit-Margin Rigidity Accounts for $>100\%$ of Linearized Shrinkage Recovery** : Direction-preserving head shrinkage (Shrink, $c=0.05$) recovers 90.2%–96.3% of the head-reset interaction across all $\varepsilon$. In the $2\times 2$ fixed-NTK factorial ODE separating initial logits ($z_0 \to cz_0$) from body-kernel scaling ($K_{\text{body}} \to c^2 K_{\text{body}}$), pure margin shrinkage (A → B) accounts for **107.7%** (Conflicting) and **121.8%** (Partial-Orth) of total shrinkage gain (A → D), whereas shrinking $K_{\text{body}}$ alone (A → C) *degrades* transfer by **-30.5%** and **-48.2%**.
2. **Resolution of the NormMatchedRand Paradox** : Randomizing head direction while preserving norm (NormMatchedRand) reduces initial logit barriers via high-dimensional orthogonality (mean |z|: 1.72 → 0.77) while preserving 111.6% of body-kernel driving power (Tr(K_body): 6244 → 6971, vs. 15.6 for Shrink), explaining why it matches or outperforms Shrink on shared-feature tasks.
3. **Double Dissociation in Feature Adaptation ($\Delta\mathrm{FAB}$)** : Controlling for readout rigidity via FrozenReset vs. FullReset proves that post-saturation consolidation simultaneously **improves genuine feature adaptation** on 3-bit shared orthogonal tasks (Partial-Orth: **ΔFAB = +0.0062 ± 0.0024**) while **impairing genuine feature plasticity** on disjoint tasks (Disjoint-Orth: **ΔFAB = -0.0103 ± 0.0075**, co-occurring with hidden-feature rank contraction $R_\Phi: 26.51 \to 21.52$).

---

#### 1. Exact Calibration–Adaptability Law (Validation D2-Plus Part 1, 5 Seeds, 4,096 States)
For symmetric label noise $\varepsilon \in (0, 1/2)$, Bayes-optimal calibration yields $|z^*(\varepsilon)| = \log\frac{1-\varepsilon}{\varepsilon}$, enforcing exact initial excess KL barriers upon task switch: $$\Delta\mathcal{L}_0^{\text{conf}}(\varepsilon) = (1 - 2\varepsilon)\log\frac{1-\varepsilon}{\varepsilon}, \qquad \Delta\mathcal{L}_0^{\text{orth}}(\varepsilon) = \frac{1}{2}(1 - 2\varepsilon)\log\frac{1-\varepsilon}{\varepsilon}.$$

| Noise $\varepsilon$ | Theory $\|z^*\|$ | Obs CP4 $\|z\|$ | Old KL (CP2 → CP4) | Init KL Conf (Obs / Th) | Init KL Orth (Obs / Th) | $-\Delta_{\text{Full}}$ (Conf / Orth) | Shrink Recovery $R_{\text{rec}}$ (Conf / Orth) |
| ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| **0.05** | 2.944 | **2.972 ± 0.023** | 0.2690 → 0.0018 | 2.676 / 2.650 | 1.343 / 1.325 | **0.4385 / 0.2196** | 96.3% ± 0.5% / 90.7% ± 3.9% |
| **0.15** | 1.735 | **1.720 ± 0.010** | 0.1334 → 0.0026 | 1.207 / 1.214 | 0.606 / 0.607 | **0.1545 / 0.0765** | 96.0% ± 0.6% / 91.9% ± 3.1% |
| **0.30** | 0.847 | **0.844 ± 0.014** | 0.0294 → 0.0025 | 0.340 / 0.339 | 0.171 / 0.169 | **0.0265 / 0.0160** | 95.4% ± 1.5% / 90.2% ± 9.8% |

* **Refuting "Readout Degeneration"** : At CP4, old-task population KL error collapses by 12×–150× to 0.0018–0.0026 across all $\varepsilon$. The readout layer has not degenerated; it has converged to the exact Bayes-optimal probabilistic predictor. Yet cleaner tasks ($\varepsilon = 0.05$) incur 16.5× (Conflicting) and 13.7× (Partial-Orth) larger transfer penalties than noisier tasks ($\varepsilon = 0.30$).

---

#### 2. 2×2 Fixed-NTK ODE Decomposition & NormMatchedRand Paradox (Part 2, $\varepsilon=0.15$)
To rigorously decouple initial logit scaling ($z_0 \to c z_0$) from body-kernel scaling ($K_{\text{body}} \to c^2 K_{\text{body}}$) induced by Shrink ($w \to cw, c=0.05$), we simulate exact fixed-NTK cross-entropy gradient flow $\dot{z} = -K(\sigma(z) - q)$ on the 256-point probe set across all four factorial combinations:
| Task ($\varepsilon=0.15$, CP4) | A: Orig $(z_0, K)$ | B: Pure Margin $(cz_0, K)$ | C: Pure Kernel $(z_0, K_c)$ | D: Both $(cz_0, K_c)$ | Pure Margin Share | Pure Kernel Share |
| ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| **Conflicting** | 0.3819 | **0.0987** | 0.4622 *(worse!)* | 0.1189 | **107.7%** | **-30.5%** |
| **Partial-Orth** | 0.3533 | **0.2267** | 0.4034 *(worse!)* | 0.2493 | **121.8%** | **-48.2%** |

* **Causal Proof of Output-Margin Rigidity** : Shrinking $K_{\text{body}}$ alone *harms* transfer speed (-30.5% / -48.2%). Thus, 100% of the positive recovery under Shrink is driven strictly by removing the initial logit barrier (A → B), validating the **Output-Margin Rigidity** mechanism.
* **NormMatchedRand Resolution** : At CP4, Original has mean |z| = 1.7205, Tr(K_body) = 6243.9; Shrink (c=0.05) has mean |z| = 0.0860, Tr(K_body) = 15.6 (0.3%); NormMatchedRand has mean |z| = 0.7652 (high-dimensional orthogonality cuts the aligned logit barrier) while preserving Tr(K_body) = 6970.7 (111.6% full body-kernel power).

---

#### 3. 10-Seed Paired Interaction & Feature Adaptation Benefit ($\Delta\mathrm{FAB}$)
Combining the 10-seed causal decomposition (Validation D2) and 5-seed FrozenReset vs. FullReset audit (Validation D2-Plus Part 3, $\varepsilon=0.15$):
| Task | $\Delta_{\text{Full}}$ (10 seeds) | $\Delta_{\text{Reset}}$ (10 seeds) | Inter(Reset-Full) | FrozenReset (CP2→CP4) | FullReset (CP2→CP4) | $\Delta\mathrm{FAB}$ (CP4-CP2, 5 seeds) |
| ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| **Partial-Orth** | -0.0801 ± 0.0060 | **+0.0079 ± 0.0048** | +0.0880 ± 0.0049 | 0.2708 → 0.2711 | 0.1528 → 0.1468 | **+0.0062 ± 0.0024** *(Improves!)* |
| **Disjoint-Orth** | -0.0768 ± 0.0047 | **-0.0093 ± 0.0036** | +0.0675 ± 0.0039 | 0.2720 → 0.2725 | 0.1858 → 0.1966 | **-0.0103 ± 0.0075** *(Degrades!)* |
| **Conflicting** | -0.1561 ± 0.0123 | **+0.0270 ± 0.0024** | +0.1831 ± 0.0138 | 85.6% (Bayes) | 0.0861 → 0.0591 | Pure reuse (SignFlip AUC = 0.0026) |

* Because FrozenReset stays completely flat (0.271 → 0.271) on both orthogonal tasks, the positive shift on Partial-Orth (ΔFAB = +0.0062 ± 0.0024) is not merely static linear reuse—it is **improved dynamic feature adaptation** from shared 3-bit representations, contrasting sharply with genuine feature plasticity loss on Disjoint-Orth (ΔFAB = -0.0103 ± 0.0075, $R_\Phi: 26.51 \to 21.52$).

---

#### 4. Positioning Against 2024–2026 Literature
* **vs. Ren et al. (arXiv:2609.33620, Sep 2026)** : Rather than pathological *readout degeneration*, we prove that exact **Bayes probabilistic calibration** (Old KL → 0.002, |z| → log((1-ε)/ε)) inherently generates warm-start transfer resistance governed by $(1-2\varepsilon)\log\frac{1-\varepsilon}{\varepsilon}$.
* **vs. Prakash et al. (ICML 2026) & Dohare et al. (Nature 2024)** : While confirming hidden-feature rank contraction ($R_\Phi: 26.51 \to 21.52$) and genuine feature plasticity loss on disjoint tasks (ΔFAB = -0.0103), we prove that the exact same consolidation simultaneously *enhances* dynamic feature adaptation on partially shared orthogonal tasks (ΔFAB = +0.0062), and that warm-start output-margin rigidity is ~8× larger than hidden-layer plasticity loss.

---

## 5. 理論ノート v1

### 理論ノート v1：暗号情報緩和の統一モデル
**Cryptographic Information Relaxation: Thermodynamics, Dyadic Transport, and Learning Frontiers**
* **作成日** : 2026-12-08
* **対象範囲** : Exp 1〜19（Toy-ARX, Toy-SPN, Toy-AES, 公式 Keccak-f[25], 本家 SPECK32/64, Reduced-round SHA-256）
* **ログ保存先** : /content/drive/MyDrive/crypto/toy_hash_20261208/

---

#### 0. 中心思想：情報緩和の「熱力学」と「輸送論」の二層モデル
従来の暗号解析の問い「何ラウンド破れるか」から視点を転換し、暗号を **有限状態非平衡力学系** として捉えることで、暗号情報緩和は次の 2 つのセクターに分離できることを実証した。
1. **普遍的セクター（情報緩和の熱力学）** ：
   * 残存エネルギー比 $\rho = E_{\text{net}} / E_{\text{noise}}$ を制御変数にとると、ブロック長や演算ファミリー（ARX / SPN / AES / Keccak / SPECK / SHA-256）を超えて、 **Fourier V 字凝縮 $F(\rho)$** 、 **Tensor Schmidt S 字熱化 $T(\rho)$** 、 **L 字情報相空間** 、 **BBP 相転移** が 1 本の普遍曲線（Data Collapse）に崩壊する。
2. **構造固有セクター（情報緩和の輸送論）** ：
   * 情報がどの 2-adic 階層に退避し、どの方向へ輸送されるか（ARX＝絶対 LSB 沈降、SPN/AES＝中位静止、Keccak＝上位上昇）、また Fisher–Rao 球面上でどれだけ直線的に緩和するか（Tortuosity、対合による周期 3 再帰トラップ）は、暗号演算の代数構造に固有の指紋となる。

---

#### Chapter 1：3 つの調和解析空間の統一（Exp 9, 15B）
* 同じ有限状態空間 $\{0, 1\}^w$ 上の **XOR 群（Walsh–Hadamard 基底）** 、 **巡回加算群 $\mathbb{Z}_{2^w}$ （複素 1D-FFT 基底）** 、 **2-adic 剰余類階層（Haar 基底）** は、入れ子部分空間 $V_0 \subset V_1 \subset \dots \subset V_w$ への射影エネルギーとして厳密一致する： $$E_{\text{Haar}}(j) = E_{\text{Walsh}}(\text{MSB}=j) = E_{\text{FFT}}(v_2(\omega)=w-1-j)$$
* 実暗号分布（Toy-ARX R=7）の全 16 階層で最大誤差 **$5.9 \times 10^{-17}$** （浮動小数点精度限界）を検証。これにより「2-adic 記憶シェルター」を基底非依存の幾何学的対象として定義した。

#### Chapter 2：V 字スペクトル凝縮と観測誘起熱化（Exp 9〜12E）
* 全暗号ファミリー（Toy-SPN 弱/強化鍵、Toy-ARX、本家 SPECK32/64、SHA-256 a/e）で、正規化有効モード数 $\widetilde{N}_{\text{eff}}$ が **初期拡散 → V 字の底（極限凝縮）→ 1〜2 ラウンド後に 1.00 へ垂直熱化** する現象を確認（SPECK32/64 は R=6 で 0.0009 の底、R=8 で熱化）。
* 標本数 $N$ スケーリング（$100\text{k}, 1\text{M}, 4\text{M}$）および暗号なしの最小散逸モデル $c_j(R)=A_j e^{-\gamma_j R}+\varepsilon_j$ により、 **左壁＝暗号固有の緩和、右壁＝有限標本ノイズ床 $1/\sqrt{N}$ との交差点（観測誘起熱化 $\tau_{\text{obs}}(N)$）** と完全分離した。
* 情報緩和の 3 つの時間スケール： **拡散時間 $\tau_{\text{diff}}$ ＜ 凝縮時間 $\tau_{\text{cond}}$ ＜ 観測熱化時間 $\tau_{\text{obs}}(N)$** 。

#### Chapter 3：テンソル S 字・L 字相空間・解析的状態方程式（Exp 12C, 13A/C/D, 15F, 17A）
* **Fourier V 字 vs Tensor S 字の双対性** ：(X = WHT Neff, Y = SVD Reff) 相空間上で、全暗号ファミリーが **「低ランク底 ($Y \approx 0.01$) を水平凝縮 → 左下コーナー（記憶シェルター）で折り返し → 対角線上に熱化固定点 (1,1) へ上昇」する L 字軌道** を描く。
* **記憶シェルターの分離構造（Exp 13C）** ：Toy-ARX R=6 の全カット Schmidt エントロピーで、Word 分割 (x|y) が単調上昇（4.586 bits）するのに対し、Low-High 分割 (hi4|lo4) は **Area-Law 的プラトー（3.468 bits, -1.12 bits 減）** を示し、$T_R(\text{low},\text{high}) \approx f_R(\text{low}) g_R(\text{high})$ の分離近似を実証。
* **ランダム行列 BBP 相転移（Exp 13D, 14B）** ：ノイズ上端からの突出特異値数が、Toy-ARX では R=7: 15個 (4.19x) → R=8: 0個 (1.01x)、SPECK32/64 では R=7: 2個 (6.23x) → R=8: 0個 (1.00x) とバルクへ吸収。
* **解析的状態方程式（Exp 17A）** ：信号対ノイズ比 $\rho = E_s / E_n$ 、信号占有率 $\theta = \rho/(1+\rho)$ による理論式 $$\frac{R_{\text{eff}}}{R_{\text{eff, noise}}} = \exp\!\left(h_{\text{binary}}(\theta) + \theta(H_{\text{signal}} - H_{\text{noise}})\right)$$ は、256×256 人工低ランク信号＋ノイズ行列の SVD と小数第 3 位まで一致（Rank-1: $\rho=1$ で 0.1574 vs 0.1609、$\rho=10$ で 0.0138 vs 0.0139）。実暗号 6 ファミリーの Data Collapse 曲線は Rank-1〜4 の理論帯域に収まる。

#### Chapter 4：2-adic 記憶シェルター・観測器バイアス・Coherent Memory Energy（Exp 12B, 13B, 14, 15A/B）
* **絶対 LSB スケール法則** ：ARX 系ではワード長を 8-bit（Toy-ARX）→ 16-bit（SPECK32/64）→ 32-bit（SHA-256）へ拡大しても、記憶シェルターは中央へ移らず **絶対 LSB 側（b0〜b3）に完全張り付き** 。
* **観測器バイアスの発見と Coherent Memory Energy** ：低階層ほど自由度正規化後の分散が大きい（$\mathrm{Var} = 2/2^j$）ため、0 クリップ付き $\mu_{\text{Haar}}$ は純粋ノイズでも平均 4.94（中央値 3.75）へ LSB 偽偏りする。独立 2 標本のスペクトル内積（Coherent Memory Energy）を導入することで、 **SPECK32/64 R=7 は b1 = +13,438σ の本物、R=8（16-bit 差分射影）は全ビット $|Z| \le 1.73\sigma$ の観測器幻影** と厳密分離した。
* **2D 2-adic 地図（Exp 15B）＆ Exact DMD（Exp 13E）** ：Toy-ARX R=7 の 2D 地図は (dx_R=b0, dy_{R-1}=b3) に鋭く局在。正規化 Exact DMD の最長寿命 Mode #1（|λ|=0.1044, -3.26 bit/R）が 0x0109、Mode #2/#3 が周期ニブル系 0x3333 を自動抽出した。

#### Chapter 5：情報輸送の機構・情報幾何・周期 3 対合トラップ（Exp 16A/B, 17B）
* **暗号ファミリー別の輸送方向（Exp 16B）** ：Coherent 2-adic 重心は **ARX＝下方沈降（→ 1.0）、SPN/AES＝中位滞留（2.2〜2.7）、Keccak-f[25]＝上方上昇（2.00 → 5.54）** と演算構造ごとに明確に分離。
* **Fisher–Rao 情報幾何と周期 3 対合トラップ（Exp 17B）** ：
  * 球面距離 $d_{\text{FR}}(P_R, U)$ の軌道の曲がりくねり度（Tortuosity）は、Pure Carry: 25.39 ＞ Bit-Reverse: 17.36 ＞ Weak Mix: 4.54 ＞ Standard ARX: 3.33。
  * 毎段ビット反転を行う Bit-Reverse は、2-adic 階層を壊すどころか減衰が極端に遅く、単位方向ベクトルの自己相関が **$C_1 \approx 0, C_2 \approx 0$ に対し $C_3 = 0.988 \sim 0.993$（完璧な周期 3 ロックイン）** を示した。ARX 2 ワード更新の線形骨格 $\begin{pmatrix}1 & 1 \\ 1 & 0\end{pmatrix} \in \mathrm{GL}_2(\mathbb{F}_2)$ の位数 3 と対合反転の結合による幾何学的トラップを実証。

#### Chapter 6：ニューラル暗号解析の「勾配着火の壁」と突破（Exp 18, 18B, 19）
* **情報理論の壁 vs 勾配着火の壁（Optimization Barrier）** ：
  * Toy-ARX R=8 は旧最強マスク 0x0109 が 50.09% (+0.18σ) に全滅し、生ビット入力の Multi-Pair DeepSets NN（Exp 18）も勾配 SNR < 1 のため 50.09% で着火不能だった。
  * しかし Coherent Memory Energy で真の残響（+2.31σ）を確認したうえで、訓練専用データから抽出した上位 256 コヒーレント WHT 座標を統合する **Spectral Multi-Pair NN（Exp 18B, $K=1024$）** を投入すると、単一最強モード 0x011B（51.33%, +2.66σ）を大きく上回る **54.32% (+8.64σ)** で 3.3 秒で着火・突破した。
* **本家 SPECK32/64 での検証（Exp 19）** ：
  * **R=7 ($K=16$)** ：2-adic 単一最強 0x0002（57.66%, +15.32σ）を Spectral Multi-Pair NN が **58.06% (+16.12σ)** で上回った。
  * **R=8** ：Exp 15A で 16-bit 差分射影 dy_{R-1} の Coherent 残響が完全にノイズ床以下（-0.68σ）と診断されていた通り、Spectral NN ($K=1024$) は 50.51% (+1.02σ)、軽量 Value-Aware NN ($K=64$) は 50.57% (+1.14σ) に留まり、 **「真のコヒーレント残響がある領域では勾配着火壁を越えられるが、情報理論的に熱化した射影では越えられない」** という理論予測をそのまま裏付けた。

---

#### Chapter 7：次フェーズ（v2）に向けた課題
1. **暗号関数内部の非線形スクランブリング（古典 OTOC / 二階離散微分）** と差分分布緩和の因果接続。
2. **多面体差分（Polytopic Differences）や高次値依存特徴** を用いた、差分スペクトル熱化後の領域（SPECK R=8 等）における情報残存の幾何学的解明。
3. **情報輸送方程式（2-adic 階層間の遷移行列・繰り込み群的粗視化）** の厳密定式化。

---

## 6. 理論ノート v2

### 理論ノート v2：情報力学の作用素幾何学
**Operator Geometry of Information Dynamics: Microscopic Scrambling, Non-Hermitian Transport, Dynamic Learnability, and Group Selection Rules**
* **作成日** : 2026-12-09
* **対象範囲** : Exp 20〜24（古典 OTOC、非局所 2-adic 遷移行列、非エルミート・スキン局在と計量変換、二重作用素理論と動的 NTK、有限群表現論と観測選択則）
* **ログ保存先** : /content/drive/MyDrive/crypto/toy_hash_20261208/

---

#### 0. v1 から v2 への転換：現象論から「作用素幾何学」へ
v1（Exp 1〜19）では、暗号情報緩和の現象論（普遍的 Data Collapse・解析的状態方程式・2-adic 記憶シェルター・3 つの壁）を確立した。v2（Exp 20〜24）では、その背後にある微視的機構を **6 つの数学的対象の関係（Operator Geometry）** として統一的に記述した：
* 情報緩和・輸送作用素 $T$
* 2-adic 階層射影 $H_j$
* 有限群の既約表現射影 $Q_\alpha$
* 観測作用素 $C$
* 内積・計量 $G$（定常分布 $\pi$ による重み付き計量）
* 時間依存の学習作用素 $K(t)$（動的 NTK）

中心命題： **「情報の存在そのものは座標変換・計量変換によって不変だが、その局在・過渡応答・観測可能な周期・学習可能性は、作用素間の非可換性と観測基底の幾何学によって決定される。」**

---

#### Pillar 1：微視的スクランブリングと 4 段階時間スケール（Exp 20A）
16-bit Toy モデル 4 種（Standard ARX / Bit-Reverse / Pure Carry / Toy-SPN）に対し、一次離散微分（雪崩効果）と全 $16 \times 16$ 二階離散微分 $D_i D_j F_R$（古典 OTOC）を計測。
* **4 段階時間スケールの完全分離（Standard ARX）** ：
  * $\tau_{\text{diff}} (R=2)$ ：一次雪崩完了（0.517）
  * $\tau_{\text{scramble}} (R=4)$ ：二次非線形スクランブリング完了（0.497）
  * $\tau_{\text{cond}} (R=6)$ ：スペクトル凝縮（V 字の底・記憶シェルター）
  * $\tau_{\text{obs}} (R=8)$ ：有限標本での観測熱化
* **非対称キャリー光円錐と対合による非線形抑制** ：
  * R=2 の $16 \times 16$ OTOC 行列 $B(i, j)$ に、ROTR 3 による加算衝突対角線 (y0,x3)..(y4,x7) の発光と x2 デッドゾーンが顕現。
  * Bit-Reverse は R=7 でも OTOC が 0.457（Pure Carry は 0.132）に抑え込まれ、対合反転が毎段キャリー方向を逆転・相殺して非線形スクランブリングを抑制していることを実証。

---

#### Pillar 2：非正規情報輸送・非エルミート・スキン局在・計量変換（Exp 20B, 21A/D, 23）
##### 2.1 非局所 2-adic 遷移行列 $K_{i \to j}$ と非正規一時的増幅（Exp 20B, 21A/D）
* 単発 1-bit トレーサー注入による 2 ラウンド後の非局所 2-adic 遷移密度 $K_{i \to j}$ ：
  * **Standard ARX** ：Down ($j<i$) = **73.7%**, Diag = 21.1%, Up ($j>i$) = **5.2%** （Toy-SPN は 48.9% / 23.3% / 27.9%）。
  * **非正規性と一時的増幅** ：Standard ARX は非正規度 **0.957** 、$s_{\max}/\rho = 2.33\times$ 、相対増幅 $\|K^t\|_2 / \rho^t$ が t=4 でピーク **2.94x** 。最大左固有ベクトルは [0.54, 0.22, 0.09, 0.04, ...] と LSB 端への指数関数的局在を示す。

##### 2.2 スキン局在のサイズスケーリング・計量変換・詳細釣り合い（Exp 23）
列ベクトル発展規約 $p(t+1) = M p(t)$（$p=0.6, q=0.2, s=0.2$）で $L = 8, 16, 32, 64$ を解析：
* **OBC vs PBC スペクトル崩壊とサイズ非依存局在** ：
  * Markov_PBC の複素楕円が HN_OBC で実軸線分へ崩壊。
  * Markov_OBC は全固有モードが b0 端へ局在し、L=8→64 で IPR: 0.497 → 0.459（PN ≈ 2.2〜2.4）、重心 μ: 0.83 → 0.98 とサイズ非依存プラトーを維持（Markov_PBC は厳密に IPR = 1/L）。
* **定常射影 $\Pi$ の $\sqrt{L}$ 則と純粋過渡応答** ：
  * $\|\Pi\|_2 \approx \sqrt{L/2}$ が L=8, 16, 32, 64 で 2.00 → 2.83 → 4.00 → 5.66 と厳密一致。
  * $\Pi$ 除去後の純粋過渡増幅 $\|M^t - \Pi\|_2 / \rho_c^t$（L=16）は Markov_OBC で **19.91x** （PBC は 1.00x）。
* **計量変換 $S = D^{-1/2} M D^{1/2}$ による Type I vs Type II 分類と実暗号 ARX の正体** ：
  * **Type I（計量依存型：Markov_OBC）** ：通常非正規度 0.150 (L=8) / 0.078 (L=16) が、$\pi$-重み付き計量変換で **7.08e-14 / 6.60e-11** へ消失（DB ~ 1e-15, 定常流 ||J|| = 0）。
  * **正規・不可逆循環（Markov_PBC）** ：非正規度 0 だが DB = 0.853, ||J|| = 0.141。
  * **Type II（不可逆循環＋局在：NonLocal_ARX ＆ 実暗号）** ：
    * Toy-ARX (L=8, R=2)：NonNorm 0.666 → W-NonNorm 0.198, DB = 0.313, ||J|| = 0.146, IPR = 0.362
    * SPECK32/64 (L=16, R=3)：NonNorm 0.618 → W-NonNorm 0.153, DB = 0.324, ||J|| = 0.107, IPR = 0.212
  * **結論** ：実暗号 ARX は **「モジュラ加算（2-adic OBC：LSB 端へのスキン効果）」と「ビット回転（PBC：MSB↔LSB を結ぶ不可逆循環ループ）」が綱引きするハイブリッド非エルミート系（Type II）** である。

---

#### Pillar 3：二重作用素理論・動的 NTK の自己整列・CEEC サイクル（Exp 22, 22E）
##### 3.1 二重作用素モデル $T \times K$ と Information–Learnability Inversion（Exp 22A/B/D）
* 非正規輸送 $T_{\text{non}}$ と学習作用素 $K$ が交換しないとき（$[T, K] \neq 0$, C_TK = 0.151）、残存情報量 $E(t)$ は 1.00 → 0.18 へ単調減衰する一方、下位への輸送で基底適合度 $L(t)$ が 0.008 → 0.54 へ急上昇し、実効学習量 $Q(t)/Q(0)$ が **t=8 で 12.1 倍 の逆転ピーク（Learnability Window）** を形成。正規散逸（$[T, K] = 0$）では逆転なし。

##### 3.2 同一情報量における学習の壁と可逆基底変換（Exp 22C）
* 12-bit 人工分類（ラベルノイズ 15%、Bayes 最適精度 **85.0% 固定**）でパリティ次数 $d=1..4$ を比較：
  * d=1：L(f, K) = 24.07 → 75% 到達 **1 step**
  * d=2：2.61 → 20 steps、d=3：1.42 → 80 steps
  * d=4：1.00 → **160 steps**（初期 NTK 24 分の 1 の断崖）
  * **d=4 ＋ 100% 可逆座標変換** ：情報量不変のまま L(f, K) = 23.67 へ完全回復 → **1 step**（160 倍速化）。「情報量の保存 $\neq$ 学習可能性の保存」を厳密実証。

##### 3.3 動的 NTK $K(t)$ の自己整列・ランク爆発・CEEC サイクル（Exp 22E）
* **因果検証** ：特徴層固定（d=4 Frozen）は 50.5% で完全停止。動的特徴学習（Adaptability）が着火の鍵。着火スロープで途中固定線形プローブが本体精度を最大 +12.8% 先行（step 150: Live 69.87% → Probe **82.64%**）。
* **d=4 Free の 4 段階 CEEC サイクル** ：
  1. **Compression（step 0→40）** ：R_NTK: 17.1 → 12.6
  2. **Exploration（step 40→100）** ：精度 50% 高原のまま時間非可換度 C_temp = ||[K(0), K(t)]|| が 0.14〜0.19 へ上昇
  3. **Expansion（step 100→160）** ：着火相転移と同時に **R_NTK: 12.6 → 32.4 へ 2.57 倍の適応的スペクトル膨張（ランク爆発）**
  4. **Consolidation（step 160→260）** ：精度が 84.4% に飽和した **あとから** 上位 4 固有空間集中率 **W4(t): 0.035 → 0.419 → 0.684** へ急伸（Post-Solution Consolidation）、R_NTK が 32.4 → 28.3 へ再凝縮。
* **Γ 字（逆 L 字）学習相空間** ：暗号の「凝縮してから忘れる L 字」に対し、NN は「解いてから表現を研ぎ澄ます Γ 字」を描く。Information / Accessibility / Adaptability の 3 層分離を確立。

---

#### Pillar 4：有限群の表現論・対合恒等式・観測選択則（Exp 20C, 21B, 24）
##### 4.1 対合から $C_3$ が生まれる厳密代数的恒等式（Exp 24A）
* 線形化 2 ワード更新 $B = \begin{pmatrix} P & I \\ P & P+I \end{pmatrix}$ において、 **任意の対合 $P^2 = I$ に対し $\mathbb{F}_2$ 上で $B^2 + B + I = 0$ および $B^3 = I$** が厳密成立（w=4, 8, 16, 32、恒等・Bit-Reverse・Half-Swap・ランダム対合すべてで ord(B)=3, fix_dim=0）。全 $2^{2w}-1$ 個の非零状態が厳密な 3 周期軌道へ完全分割される。
* 一方、対合を外すと Same rot2 で ord(B)=6、標準 ARX (rot3, rot2) で ord(B)=24 へ遷移。実暗号の複素 DMD（Bit-Reverse: |λ|=0.997, ±120.0°、Nibble-Swap: |λ|=0.943, ±120.8°）は、この厳密 $C_3$ 対称性に対する非線形キャリー摂動として統一説明された。

##### 4.2 観測選択則・二面体フィルター・対称性選択的緩和（Exp 24B/C/D/F）
* **$C_6 \to C_3$ 観測選択則（Exp 24B）** ：全空間（観測階数 6：正六角形 0°, ±60°, ±120°, 180°）に対し、対称射影 $Q_+$（階数 3）は正三角形 0°, ±120° を、反対称射影 $Q_-$（階数 3）は回転正三角形 ±60°, 180° を選択抽出。
* **二面体群 $D_3, D_4$ 反射フィルター（Exp 24C）** ：反射対称観測では時計回り・反時計回りのカイラリティ識別差が厳密ゼロ（0.0e+00）となるが、周期 3・周期 4 の方向自己相関（C_3=1.0, C_4=1.0）は完全保存。周期情報と方向情報の分離を実証。
* **対称性エントロピー $H_{\text{sym}}$ と摂動（Exp 24D/F）** ：対称性保存摂動（S_break = 1.1e-34）は $C_3$ 既約空間を 1.0000 厳密保存し、破壊摂動（S_break = 1.6e-2）は他表現への漏れと振動を引き起こす。

##### 4.3 2-adic 階層射影 $H_j$ と群表現射影 $Q_+$ の非可換性（Exp 24E）
* 256 状態空間上の正規化交換子 $\|[H_j, Q_+]\|_F / \sqrt{2^j}$ ：
  * Bit-Reverse / Nibble-Swap：全階層 b0..b7 で [0.71, 0.71, 0.71, 0.71, 0.68, 0.66, 0.61, 0.50] と **全面非可換**（階層保護と対称性保護が競合）。
  * Hi-Nibble-Rev (b4..b7)： **[0.00, 0.00, 0.00, 0.00, 0.71, 0.71, 0.61, 0.50]** 。下位 4 階層（b0..b3）で交換子が **厳密ゼロ**（Tr(H_j Q+)/2^j = 1.0）となり、階層保護と対称性保護が同時対角化（共存）できる不変部分空間が出現。

---

#### まとめ：v2 で確立した 4 大記憶保護機構と統一非可換図式
| 記憶保護機構 | 数学的構造 | 典型モデル |
| ------ | ------ | ------ |
| **階層保護型** | 2-adic 1-Lipschitz 合同関係 | Pure Carry |
| **力学的局在型（Type II スキン）** | 非正規輸送（OBC）× 回転循環（PBC） | Standard ARX / SPECK32/64 |
| **対称性保護型** | 対合恒等式 $B^2+B+I=0$ ・有限群既約表現 | Bit-Reverse / Nibble-Swap |
| **表現隠蔽型（学習の壁）** | 初期 NTK 基底不整合 $\to$ 動的 CEEC 自己整列 | 高次パリティ / Toy-ARX R=8 |

---

## 7. 理論ノート v3

### 理論ノート v3：情報観測可能性の幾何学
**Geometry of Information Observability: Principal-Angle Quantization, Observability-Lyapunov Unification, and Projection-Induced Memory**
* **作成日** : 2026-12-09
* **対象範囲** : Exp 25〜27（部分空間の主角と不確定性原理、有限群軌道による主角量子化一般定理と三角数スケーリング、非可換群の代数的主角分裂、観測可能性 Gramian と Lyapunov 計量の統一、緩和の幾何学的コストと Jordan 臨界指数、Mori–Zwanzig 射影誘起記憶・自己エネルギー共鳴・Hankel 圧縮・遅延エコー記憶）
* **ログ保存先** : /content/drive/MyDrive/crypto/toy_hash_20261208/

---

#### 0. v3 の中心命題：観測する行為そのものの幾何学
v1（熱力学：Exp 1〜19）は「情報はどのように忘れられるか」、v2（作用素幾何学：Exp 20〜24）は「情報はどのような力学で輸送・保護・学習されるか」を確立した。v3（Exp 25〜27）では、 **「観測する部分空間と計量を選ぶという行為そのものが、情報の両立可能性・見かけの緩和コスト・時間的な記憶構造をどう決定するか」** を、純粋な線形代数・有限群論・代数的数論・制御理論・非平衡統計力学の交点として定式化した。

---

#### Pillar 1：情報構造の両立可能性と主角量子化の 3 段階（Exp 25A, 26A, 27A）
直交射影 $H$（2-adic 階層や座標部分空間）と $Q$（有限群の既約表現射影）に対し、同時局在の厳密不確定性上界 $p_H + p_Q \le 1 + \|HQ\|_2 = 1 + \cos\theta_{\min}$ が成立する。Jordan の主角 $\cos^2\theta \in \mathrm{Spectrum}(HQH)$ は、以下の 3 段階の厳密な数論的階層をなす：

##### 1.1 第 1 段階：対合による 3 値量子化と三角数スケーリング（Exp 25A, 26A-3）
* 256 状態空間上の Bit-Reverse / Nibble-Swap では、全主角が $\{0^\circ, 45^\circ, 90^\circ\}$（$\cos^2\theta \in \{1, 1/2, 0\}$）に完全量子化され、下位半分に厳密 45° 不確定性壁（上限 $1 + 1/\sqrt{2} \approx 1.7071$）が生じる。
* Bit-Reverse の上位半分共存次元 $\dim(H_j \cap Q_+)$ は、SVD 不要の軌道計数によって $w = 4, 8, 12, 16$（最大 65,536 次元）まで検証され、2 のべき乗の三角数閉形式 $$a_r = 2^{2r-1} + 2^{r-1} = \frac{2^r(2^r+1)}{2} \quad (1, 3, 10, 36, 136, 528, 2080, 8256)$$ に 100% 一致。

##### 1.2 第 2 段階：一般有限群の不変空間における有理数量子化定理（Exp 26A-1/2）
* 基底を置換する任意の有限群 $G$ の不変空間 $Q_G$ に対し、主角の二乗余弦は各軌道 $O$ の階層占有率で厳密に与えられる： $$\cos^2\theta_O = \frac{|O \cap S_j|}{|O|} = \frac{m}{\ell}$$
* 巡回群 $C_2 \sim C_6$ で密行列 SVD(HQ) と軌道計数の差が $5.55 \times 10^{-17} \sim 5.55 \times 10^{-16}$ で完全一致。高次元線形代数が純粋な組合せ論へ還元されることを実証。

##### 1.3 第 3 段階：多次元既約表現による代数的主角量子化（Exp 26A-5, 27A）
* 非可換群の多次元既約表現では、軌道内の射影が Rank-2 以上となり、単なる占有率 $m/\ell$ ではなく **幾何学的配置** に依存して主角が **代数的無理数** へ分裂する。
* **$D_5$ 黄金比分裂（Exp 27A-1）** ：同一占有率 $2/5$ の 2 頂点部分空間が配置によって分裂し、解析解と誤差 $2.78 \times 10^{-17} \sim 5.55 \times 10^{-17}$ で一致：
  * 隣接 {0,1}：$\frac{3+\sqrt{5}}{10} \approx 0.523607$ ($43.65^\circ$), $\frac{5-\sqrt{5}}{10} \approx 0.276393$ ($58.28^\circ$)
  * 非隣接 {0,2}：$\frac{5+\sqrt{5}}{10} \approx 0.723607$ ($31.72^\circ$), $\frac{3-\sqrt{5}}{10} \approx 0.076393$ ($73.95^\circ$)
* **二面体群の数論的階段（Exp 27A-2/3）** ：$D_4, D_6$（有理数 $\mathbb{Q}$）$\to D_5$（$\mathbb{Q}(\sqrt{5})$）$\to D_8$（$\mathbb{Q}(\sqrt{2})$）$\to D_7$（7 次円分体の実部分体 $\mathbb{Q}(\cos(2\pi/7))$、次数 3 の代数的数）。
* **$D_7$ 3 頂点配置の 4 類分裂** ：全 35 通りの部分集合（すべて占有率 $3/7$・トレース和 $6/7$）が、巡回ギャップ [1,3,3] (7個), [1,2,4] (14個), [2,2,3] (7個), [1,1,5] (7個) の 4 つの同値類ごとに異なる 3 次代数的固有値対へ完全分裂。

---

#### Pillar 2：観測可能性 Gramian と Lyapunov 計量の統一（Exp 25C, 25E, 27B）
##### 2.1 時間開眼と「観測可能性 vs 学習可能性」トレードオフ（Exp 25C）
* 下位 2 サイト（b0, b1）のみ見る観測器 $C$ のもと、初期不可視（$Cv=0$）な b6 は対角散逸では永久不可視（0.0）だが、非正規スキン輸送（0.1734）と巡回群（0.4942）では時間窓 $n$ を広げることで可視化される。
* 一方、観測窓が広がり隠れ自由度が入るほど、固定学習作用素 $K$ との適合度 Align(W_obs(n), K) は 0.921 → 0.679 / 0.697 へ低下し、Observability と Learnability の非単調な乖離を実証。

##### 2.2 観測可能性エネルギー収支と離散 Lyapunov 方程式（Exp 25E）
* 無限時間観測 Gramian $W_{\text{obs}}(\infty) = \sum_{t=0}^{\infty} (T^*)^t C^* C T^t$ は離散 Lyapunov 方程式 $$T^* W T - W = -C^* C$$ の厳密解（残差 $1.24 \times 10^{-14}$）。
* 将来観測可能エネルギー $E_{\text{obs}}(t) = v_t^* W v_t$ は、各ステップの瞬間観測出力 $\|Cv_t\|^2$ の分だけ厳密に消費される収支則 $E_{\text{obs}}(t+1) - E_{\text{obs}}(t) = -\|C v_t\|^2$ を満たす（最大誤差 $5.77 \times 10^{-15}$）。

##### 2.3 緩和の幾何学的コストと Jordan 臨界指数 $\beta = 2(m-1)$（Exp 25E, 27B）
* 非正規過渡増幅（$G_{\max} = 4.447$）を計量変換 $T^* G T \le \alpha^2 G$ で単調収縮へ矯正する際、目標減衰率 $\alpha \to \rho(T)$ に近づけるほど幾何学的歪み $\mathrm{cond}(G)$ が臨界発散する（$\alpha = 1.00 \to 174$, $0.80 \to 1.09 \times 10^5$, $0.65 \to 1.9 \times 10^9$, $0.55 \to 1.5 \times 10^{16}$）。
* Jordan ブロック長 $m = 2, 3, 4, 6, 8$ に対する厳密べき則 $\mathrm{cond}(G) \propto (\alpha - \rho)^{-2(m-1)}$ を検証：
  * 理論指数 $\beta = 2(m-1) = [2, 4, 6, 10, 14]$ に対し、Lyapunov 計量の実測傾きは **[1.98, 4.12, 6.22, 10.35, 14.42]** と見事に一致。緩和の幾何学的コストの発散指数から背後の Jordan 鎖長を同定可能であることを証明した。

---

#### Pillar 3：Mori–Zwanzig 射影誘起記憶・自己エネルギー共鳴・記憶圧縮（Exp 25B, 26B, 27C）
高次元マルコフ系 $z_{t+1} = T z_t$ を観測空間 $x$ と隠れ空間 $y$ に射影すると、記憶核 $M_k = B D^k C$ による非マルコフ記憶（Projection-Induced Memory）が創発する。

##### 3.1 隠れ対称性の創発と自己エネルギー共鳴（Exp 25B, 26B）
* 観測ブロック $A$ が純粋実数減衰（振動ゼロ）でも、隠れ空間 $D$ の $C_3$ モードが記憶核 $\mathrm{Tr}(M_k)$ に 3 周期パルスを生み、観測時系列 $x_t$ のみの Hankel-DMD が隠れ $C_3$ 固有値（±116.1°）を自動復元。
* 記憶核の生成関数（自己エネルギー）$\Sigma(z) = B(zI-D)^{-1}C$ の周波数応答 $\|\Sigma(e^{i\omega})\|_2$ は、$\pm 120^\circ$ に鋭い 2 本の共鳴ピークを形成。

##### 3.2 臨界記憶長と Hankel 記憶圧縮（Exp 26B）
* 隠れ減衰率 $r \in [0.30, 0.99]$ に対し、99% エネルギー捕捉ラグ $L_{99} = [2, 3, 6, 10, 21, 44, 113, 228]$ が臨界則 $L_{99} \propto 1/(1-r)$ に従って発散。
* 一方 $r = 0.95$ で畳み込みラグ L_99 = 44 を要する長距離記憶も、ブロック Hankel 特異値の上位 2 本（1.000, 0.949）が突出し、 **99.9% 最小実現次元はわずか 7** へ圧縮可能。「記憶の長さ」と「記憶の有効次元」の分離を実証。

##### 3.3 非正規 Jordan 隠れ空間による「遅延エコー記憶」（Exp 27C）
* 隠れ空間 $D$ をサイズ $m = 1, 2, 3, 4$ の Jordan 鎖とすると、記憶核は厳密公式 $|M_k| = \binom{k}{m-1} a^{m-1} r^{k-(m-1)}$（誤差 $3.5 \times 10^{-18} \sim 1.8 \times 10^{-15}$）に従い、単純減衰（$m=1: k^*=0, \text{Amp}=1.00$）から、 **時間遅れを伴って増幅する遅延エコー記憶**（$m=2: k^*=3, \text{Amp}=1.32$ / $m=3: k^*=7, \text{Amp}=2.94$ / $m=4: k^*=10, \text{Amp}=7.39$）へ変貌。
* これにより、 **Jordan 鎖長 $m$ が「幾何学的緩和コストの臨界指数 $2(m-1)$」と「射影誘起記憶の遅延エコー次数 $m-1$」を同時に支配する** という統一構造が確定した。