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

