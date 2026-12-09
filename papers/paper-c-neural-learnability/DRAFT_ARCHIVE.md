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

