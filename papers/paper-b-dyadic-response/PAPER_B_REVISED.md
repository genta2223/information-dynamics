# Non-Normal Dyadic Response Geometry in ARX Ciphers: Signal Structure, Normalization Bias, and Limits of Coarse-Grained Transport Interpretation

**Status:** Audit-Revised Manuscript (`PAPER_B_REVISED.md`, Round 2 Falsification-Centered Restructuring)  
**Primary Audited Evidence:** `results/audit_revisions/paperB_audit_sensitivity_log.json`, `experiments/audit_revisions/val_b_audit_sensitivity.py`  
**Original Baseline Artifacts:** `results/raw/paperB_validationB_log.json`, `experiments/original_extracted/val_b_dyadic.py`

---

## Abstract

Coarse-grained dyadic response matrices summarize how single-bit input differences at bit position $i$ populate Walsh–Hadamard dyadic levels $j = \mathrm{MSB}(m)$ after $R$ rounds of an iterated cipher. An appealing heuristic is to convert split-sample squared-Walsh per-mode density matrices $K_{\text{dens}}^{(R)}$ into column-stochastic matrices $M^{(R)}$ via nonnegativity clipping $\max(0, \cdot)$ and column normalization, and then interpret downward weight ($j < i$), $\pi$-weighted non-normality (`W-NN`), and detailed-balance residuals (`DB`) as signatures of cipher-intrinsic 2-adic irreversible transport.

In this paper, we subject this pipeline to a direct **pure-noise falsification audit** alongside complete signal-amplitude and numerical-stability diagnostics across `Toy-ARX` ($w = 8$), `Pure-Carry` ($w = 8$, rotations removed), `Toy-SPN` ($w = 8$), and `SPECK32` ($w = 16$) for $N = 200{,}000$ sample pairs. Our central finding is a negative methodological result that overturns standalone interpretations of normalized `W-NN` and `DB`: passing **zero-signal uniform random outputs** ($5$ independent control trials at $N = 200{,}000$) through the identical split-sample Walsh product, $\max(0, \cdot)$ clipping, $2^{-j}$ degree-of-freedom scaling, and column normalization produces large spurious downward bias, non-normality, and detailed-balance violation—yielding `DENS down = 0.585 ± 0.051`, `W-NN = 0.3130 ± 0.0424`, and `DB = 0.9521 ± 0.3483` (sample mean $\pm$ SD; maximum trial `DB = 1.3888`, exceeding `Toy-ARX` $R = 3$'s `1.3711`) for $L = 8$, and `DENS down = 0.694 ± 0.031`, `W-NN = 0.2968 ± 0.0566`, and `DB = 0.8443 ± 0.4246` for $L = 16$. Analytically, per-mode noise variance scales as $2^{-j} / N^2$, so $\max(0, \cdot)$ creates a $\propto 2^{-j/2} / N$ low-$j$ positive bias whose $1/N$ amplitude is erased by column normalization.

Consequently, we **retract** our preliminary draft's claims that large `W-NN` or `DB` values suffice to diagnose cipher-intrinsic irreversible circulation or that bitwise rotations universally sustain high `DB`. Tracking unnormalized Frobenius norms $\|K_{\text{dens,raw}}^{(R)}\|_F$ and minimum column sums across all $15$ `(cipher, round)` conditions separates normalization artifacts from genuine high-signal structure:
1. **Attenuation into weak-column amplification (`Toy-ARX` $R = 1 \to 4$, `Toy-SPN` $R = 1 \to 3$):** In `Toy-ARX`, $\|K_{\text{dens,raw}}^{(R)}\|_F$ decays by $2{,}165\times$ from $6.1609$ ($R = 1$) to $2.8459 \times 10^{-3}$ ($R = 4$). Although global $\|K_{\text{dens,raw}}^{(4)}\|_F$ remains $\approx 143\times$ above the analytical $L = 8$ pure-noise RMS ($\approx 2.00 \times 10^{-5}$), its weakest column sum drops to $4.33 \times 10^{-5}$, causing column normalization to amplify near-noise columns and inflating `W-NN` ($0.0492 \to 0.3556$) into the pure-noise range.
2. **High-SNR structural signatures (`Pure-Carry` $R = 1 \to 4$, `SPECK32` $R = 2 \to 4$):** Where unnormalized signal amplitude remains orders of magnitude above noise ($\|K_{\text{dens,raw}}\|_F \in [6.00, 6.16]$ in `Pure-Carry` and $[2.53, 12.11]$ in `SPECK32`, with clipping distortion `relFro_dens` $\le 3 \times 10^{-6}$), genuine 2-adic structure is unambiguously resolved: `Pure-Carry` exhibits monotonic `DB` decay ($0.6602 \to 0.0569$, well below the $L = 8$ noise range $[0.5529, 1.3888]$), while `SPECK32` ($R = 3, 4$) exhibits strong downward density concentration (`down = 0.768, 0.779`; `up = 0.074, 0.015`) accompanied by *decreasing* `DB` ($0.6818 \to 0.3239 \to 0.0638$) despite active rotations.

Finally, numerical audits confirm exact baseline reproducibility ($0.0$ difference across all $15$ conditions), zero degenerate columns, stationary-distribution residuals $\|M\pi - \pi\|_2 \le 1.38 \times 10^{-11}$, zero sensitivity (`0.000000`) to metric floor $\varepsilon \in [10^{-15}, 10^{-6}]$, and large 1-step Markov semigroup closure errors ($0.4637\text{–}0.9224$ in `DENS`), underscoring that $M^{(R)}$ is only a round-$R$ coarse-grained summary rather than an autonomous Markov transport operator.

---

## 1. Introduction and Audit-Driven Reassessment

Modular addition modulo $2^w$ is triangular (1-Lipschitz in the 2-adic metric; `[TODO: 文献原本照合後に書誌情報を追記]`): carries propagate strictly from least significant bit (LSB, bit $0$) toward most significant bit (MSB, bit $w - 1$). In Addition–Rotation–XOR (ARX) constructions, cyclic bit rotations couple high and low bit positions across rounds. A natural exploratory idea—borrowed heuristically from non-Hermitian lattice models and non-equilibrium Markov chains `[TODO: 文献原本照合後に書誌情報を追記]`—is to probe each input bit $i \in \{0, \dots, L-1\}$ with a single-bit XOR perturbation $e_i$, aggregate the output difference's squared Walsh–Hadamard spectrum into dyadic shells $H_j = \{m \in \{1, \dots, 2^L - 1\} : \mathrm{MSB}(m) = j\}$ ($|H_j| = 2^j$), normalize each column to sum to $1$, and compute operator-geometric diagnostics on the resulting $L \times L$ column-stochastic matrix $M^{(R)}$.

In an earlier preliminary draft (`DRAFT_ARCHIVE.md`), we interpreted high per-mode downward weight (`down`), high stationary-distribution-weighted non-normality (`W-NN`), and high detailed-balance violation (`DB`) in `Toy-ARX` ($R = 1\dots 4$) as direct evidence of persistent rotation-driven irreversible circulation, and contrasted them against `Pure-Carry`. However, an independent research-integrity audit identified a critical vulnerability in that pipeline: **nonnegativity clipping followed by degree-of-freedom scaling and column normalization is a nonlinear, scale-erasing estimator whose null behavior under zero signal had not been tested.**

Running the audited sensitivity suite (`experiments/audit_revisions/val_b_audit_sensitivity.py`, logged in `results/audit_revisions/paperB_audit_sensitivity_log.json`) revealed that pure uniform random noise generates large spurious values of `down`, `W-NN`, and `DB`—in some trials exceeding the peak `DB` observed on `Toy-ARX`. Accordingly, this revised paper restructures our contribution around **methodological falsification, explicit retraction of unsupported transport claims, and amplitude-aware separation of signal from normalization bias**.

---

## 2. Response Matrix Construction and Retracted/Corrected Definitions

### 2.1 Split-Sample Clipped Response Matrices ($K_{\text{tot}}$ and $K_{\text{dens}}$)

Fix an observation width $L \in \{8, 16\}$ and sample size $N = 200{,}000$. For each cipher and round $R$, two independent batches $A$ and $B$ of $N$ state-key pairs are drawn (`seed_A = 29000 + R`, `seed_B = 39000 + R`). For each single-bit input perturbation index $i \in \{0, \dots, L-1\}$:
* In the 16-bit two-word ciphers (`Toy-ARX`, `Pure-Carry`, `Toy-SPN`, $w = 8, L = 8$), the input perturbation is $\Delta m = 1 \ll i$ (perturbing the lower 8-bit word $y$), and the observed output difference is the lower 8-bit word $\Delta y^{(R)} = (c_0 \oplus c_1) \mathbin{\&} \texttt{0xFF} \in \{0, \dots, 255\}$.
* In `SPECK32` ($w = 16, L = 16$), the input perturbation is $\Delta y^{(0)} = 1 \ll i$ ($\Delta x^{(0)} = 0$), and the observed 16-bit output quantity is $\Delta_{\text{obs}}^{(R)} = \mathrm{ror}_{16}\bigl(\Delta x^{(R)} \oplus \Delta y^{(R)}, 2\bigr) \in \{0, \dots, 65535\}$.

Let $\hat{p}_{A,i}, \hat{p}_{B,i} \in \mathbb{R}^{2^L}$ be the empirical histograms of the observed output difference on batches $A$ and $B$, and let $\widehat{w}_{A,i} = \mathrm{FWHT}(\hat{p}_{A,i})$ and $\widehat{w}_{B,i} = \mathrm{FWHT}(\hat{p}_{B,i})$ be their unnormalized Fast Walsh–Hadamard Transforms ($\widehat{w}(m) = \frac{1}{N}\sum_{n=1}^N (-1)^{\langle m, d_n \rangle}$). The **unclipped split-sample total-energy response matrix** $K_{\text{tot,raw}}^{(R)} \in \mathbb{R}^{L \times L}$ has entries
$$K_{\text{tot,raw}}^{(R)}(j, i) := \sum_{m = 2^j}^{2^{j+1}-1} \widehat{w}_{A,i}(m)\,\widehat{w}_{B,i}(m) \qquad (0 \le i, j \le L - 1).$$
Because batches $A$ and $B$ are independent, $\mathbb{E}[K_{\text{tot,raw}}^{(R)}(j, i)] = \sum_{m \in H_j} c_{m,i}^2 \ge 0$ is an **unbiased** estimator of the true dyadic-shell squared correlation energy.

However, finite-sample realizations of $K_{\text{tot,raw}}^{(R)}(j, i)$ take negative values whenever true shell energy is small relative to estimation noise. To obtain nonnegative matrices for Markov-style column normalization, the pipeline applies elementwise **nonnegativity clipping** followed by dyadic degree-of-freedom ($|H_j| = 2^j$) scaling:
$$K_{\text{tot,clip}}^{(R)}(j, i) := \max\!\bigl(0,\, K_{\text{tot,raw}}^{(R)}(j, i)\bigr), \qquad K_{\text{dens,raw}}^{(R)}(j, i) := 2^{-j} K_{\text{tot,raw}}^{(R)}(j, i), \qquad K_{\text{dens,clip}}^{(R)}(j, i) := 2^{-j} K_{\text{tot,clip}}^{(R)}(j, i).$$

> **Terminological Correction 1 (Biased Clipped Estimator):** Because $\mathbb{E}[\max(0, Z)] > \max(0, \mathbb{E}[Z]) = 0$ for any zero-mean random variable $Z$ with positive variance, $K_{\text{tot,clip}}^{(R)}$ and $K_{\text{dens,clip}}^{(R)}$ are **not** unbiased estimators; we refer to them strictly as **nonnegativity-clipped split-sample response matrices** and quantify clipping distortion via the relative Frobenius differences
> $$\mathrm{relFro}_{\text{tot}} := \frac{\|K_{\text{tot,clip}} - K_{\text{tot,raw}}\|_F}{\|K_{\text{tot,raw}}\|_F + 10^{-15}}, \qquad \mathrm{relFro}_{\text{dens}} := \frac{\|K_{\text{dens,clip}} - K_{\text{dens,raw}}\|_F}{\|K_{\text{dens,raw}}\|_F + 10^{-15}}.$$

### 2.2 Column-Normalized Matrix $M$ and $\pi$-Weighted Similarity Diagnostics

Given a nonnegative clipped matrix $K \in \{K_{\text{tot,clip}}^{(R)}, K_{\text{dens,clip}}^{(R)}\}$, column normalization defines
$$M(:, i) := \frac{K(:, i)}{\sum_{j=0}^{L-1} K(j, i) + 10^{-15}}.$$
Let $\pi \in \mathbb{R}_{\ge 0}^L$ ($\sum_j \pi_j = 1$) be the normalized modulus of the leading right eigenvector of $M$ ($\lambda_1 = 1$), and set $\pi_s = \max(\pi, \varepsilon)$ (default $\varepsilon = 10^{-12}$). Define the normalized Henrici-type departure from normality $\mathrm{NN}(A) := \|A A^\top - A^\top A\|_F / (\|A\|_F^2 + 10^{-15})$, and record:
* **Directional weights on $M$:** $\mathrm{down} = \frac{1}{\sum_{j,i} M_{j,i}} \sum_{j < i} M_{j,i}$, $\mathrm{diag} = \frac{1}{\sum_{j,i} M_{j,i}} \sum_{j = i} M_{j,i}$, $\mathrm{up} = \frac{1}{\sum_{j,i} M_{j,i}} \sum_{j > i} M_{j,i}$.
* **Raw, column, and $\pi$-weighted non-normality:** $\mathrm{raw\_NN} = \mathrm{NN}(K)$, $\mathrm{col\_NN} = \mathrm{NN}(M)$, and $\mathrm{W\text{-}NN} = \mathrm{NN}(S)$ where $S = \mathrm{diag}(\pi_s)^{-1/2} M \mathrm{diag}(\pi_s)^{1/2}$.
* **Detailed-balance residual:** $\mathrm{DB} = \|F - F^\top\|_F / (\|F\|_F + 10^{-15})$, where $F = M \mathrm{diag}(\pi)$.
* **Eigenmode localization and mean level:** $\mathrm{IPR} = \frac{1}{L}\sum_{k=1}^L \sum_{j=0}^{L-1} w_{j,k}^2$ and $\mu = \frac{1}{L}\sum_{k=1}^L \sum_{j=0}^{L-1} j\, w_{j,k}$, where $w_{j,k} = |v_{j,k}|^2 / \sum_{\ell} |v_{\ell,k}|^2$ are squared normalized eigenvector components of $M$.

> **Terminological Correction 2 ($\pi$-Weighted Rather Than "Metric-Invariant" Non-Normality):** For a reversible positive Markov matrix ($M_{ji}\pi_i = M_{ij}\pi_j$), $S = \mathrm{diag}(\pi)^{-1/2} M \mathrm{diag}(\pi)^{1/2}$ is symmetric and hence $\mathrm{W\text{-}NN} = 0$. However, $\mathrm{W\text{-}NN} > 0$ only measures non-normality remaining after **one specific diagonal similarity transformation** defined by $\pi$; it is not an infimum over all positive-definite inner products (a matrix with distinct real eigenvalues is symmetrizable in an eigenbasis metric even when $S$ is non-normal). We therefore replace the term *"metric-invariant non-normality"* with **$\pi$-weighted similarity non-normality (`W-NN`)**.

> **Terminological Correction 3 (`SPECK32` $R = 1$ Is a Deterministic-Observable Rank-1 Uniform Matrix, Not an Identity Matrix):** In `SPECK32` at $R = 1$, $y^{(1)} = \mathrm{rol}_{16}(y^{(0)}, 2) \oplus x^{(1)}$, so $\Delta x^{(1)} \oplus \Delta y^{(1)} = \mathrm{rol}_{16}(\Delta y^{(0)}, 2)$ and $\Delta_{\text{obs}}^{(1)} = \mathrm{ror}_{16}(\Delta x^{(1)} \oplus \Delta y^{(1)}, 2) = \Delta y^{(0)} = 1 \ll i$ deterministically for all plaintexts and keys. Although $\Delta_{\text{obs}}^{(1)}$ equals the input difference bit $i$ identically, **squaring** the Walsh coefficients erases the bit-position phase $(-1)^{\langle m, e_i \rangle} \in \{\pm 1\}$, giving $\widehat{w}_A(m)\widehat{w}_B(m) = (\pm 1)^2 = 1$ for *every* mask $m \neq 0$! Consequently, $K_{\text{tot}}(j, i) = 2^j$, $K_{\text{dens}}(j, i) = 1$ for all $(j, i)$, and $M_{\text{dens}}^{(1)} = \frac{1}{16} \mathbf{1}\mathbf{1}^\top$ is the **rank-1 all-equal uniform matrix** $J_{16}/16$ (with $\|K_{\text{dens,raw}}\|_F = 16$, $|\lambda_2| = 0$, $\mathrm{down} = \frac{15}{32} \approx 0.469$, $\mathrm{diag} = \frac{1}{16} \approx 0.062$, $\mathrm{up} \approx 0.469$, $\mathrm{W\text{-}NN} = 0$, $\mathrm{DB} = 0$), **not** the identity matrix $I_{16}$. We therefore call `SPECK32` $R = 1$ a **deterministic-observable sanity check**, which simultaneously illustrates that squared-Walsh dyadic kernels lose phase localization even for a deterministic identity map.

---

## 3. Central Audit Result: Pure-Noise Falsification of Standalone Normalized Metrics

### 3.1 Pure Uniform Random Noise Control Protocol and Results

To test what the `DENS` and `TOT` diagnostic pipeline outputs in the complete absence of cryptographic structure, `val_b_audit_sensitivity.py` generates independent uniform random states (`noise_8bit_2word` with $L = 8$, domain $256$, and `noise_16bit_2word` with $L = 16$, domain $65{,}536$) at the exact experimental sample size $N = 200{,}000$ across $n = 5$ independent trials (`seeds 70000..70009` and `80000..80009`) and passes them through the unmodified `val_b_dyadic.py` pipeline.

#### Table 1: Pure Uniform Random Noise Control Matrices ($N = 200{,}000$, $n = 5$ Trials; Mean $\pm$ Sample SD and `[Min, Max]`)

| Control Geometry | `DENS` `down` | `DENS` `diag` | `DENS` `up` | `DENS` `W-NN` | `DENS` `DB` | `DENS` `col_NN` / `raw_NN` | `TOT` `W-NN` / `DB` | `relFro_dens` `[Min, Max]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`noise_8bit_2word`** ($L = 8$) | **$0.585 \pm 0.051$** `[0.509, 0.651]` | $0.091 \pm 0.047$ `[0.039, 0.149]` | $0.324 \pm 0.047$ `[0.259, 0.371]` | **$0.3130 \pm 0.0424$** `[0.2741, 0.3809]` | **$0.9521 \pm 0.3483$** `[0.5529, 1.3888]` | $0.5025 \pm 0.0926$ / $0.8907 \pm 0.1520$ | $0.2884 \pm 0.0663$ / $0.7767 \pm 0.2813$ | `[0.5547, 0.8756]` (neg $23\text{–}37 / 64$) |
| **`noise_16bit_2word`** ($L = 16$) | **$0.694 \pm 0.031$** `[0.651, 0.736]` | $0.063 \pm 0.046$ `[0.021, 0.142]` | $0.243 \pm 0.070$ `[0.122, 0.299]` | **$0.2968 \pm 0.0566$** `[0.2258, 0.3535]` | **$0.8443 \pm 0.4246$** `[0.2436, 1.1726]` | $0.5720 \pm 0.0564$ / $0.8647 \pm 0.1798$ | $0.3126 \pm 0.0400$ / $0.5462 \pm 0.2645$ | `[0.5798, 0.8545]` (neg $115\text{–}134 / 256$) |

*(Important statistical note: In Table 1, $\pm$ denotes the $5$-trial sample standard deviation [`ddof=1`], **not** a $95\%$ confidence interval. With $n = 5$ trials, Table 1 serves strictly as an **existence proof / counterexample** demonstrating severe false-positive inflation under zero signal, rather than a precision estimate of null quantiles or false-positive rates.)*

Table 1 falsifies any standalone use of normalized `DENS` `down`, `W-NN`, `col_NN`, `raw_NN`, or `DB` without amplitude gating:
* Zero-signal 8-bit uniform noise achieves `DENS down = 0.585 ± 0.051` (matching `Toy-ARX` $R = 1$'s `0.577`), `W-NN = 0.3130 ± 0.0424` (spanning `Toy-ARX` $R = 3$'s `0.2543` and $R = 4$'s `0.3556`), and `DB` up to **`1.3888`** in Trial 1—**strictly exceeding** the `1.3711` value of `Toy-ARX` $R = 3$ that was previously cited as headline evidence of irreversible ARX circulation.
* Zero-signal 16-bit uniform noise achieves `DENS down = 0.694 ± 0.031` (exceeding `SPECK32` $R = 2$'s `0.629`), alongside `W-NN = 0.2968 ± 0.0566` and `DB = 0.8443 ± 0.4246`.

### 3.2 Analytical Mechanism of the Pure-Noise False Positive

Why does pure uniform random noise look like a strongly downward-biased, non-normal, detailed-balance-violating operator? Under uniform independent outputs on $\{0, 1\}^L$, each non-DC empirical Walsh coefficient $\widehat{w}_{A,i}(m)$ ($m \neq 0$) has mean $0$ and variance $1/N$, and distinct masks are uncorrelated ($\mathrm{Cov}(\widehat{w}(m), \widehat{w}(m')) = -2^{-L}/N \approx 0$ for $m \neq m'$). Hence for shell $H_j$ ($|H_j| = 2^j$), the unclipped sum $K_{\text{tot,raw}}(j, i) = \sum_{m \in H_j} \widehat{w}_{A,i}(m)\widehat{w}_{B,i}(m)$ has mean $0$ and second moment $\mathbb{E}[K_{\text{tot,raw}}(j, i)^2] \approx 2^j / N^2$.

1. **DoF-dependent noise standard deviation:** Dividing by $2^j$ yields per-mode density noise $Z_{j,i} := K_{\text{dens,raw}}(j, i)$ with zero mean and standard deviation
   $$\mathrm{Std}(Z_{j,i}) \approx \frac{2^{-j/2}}{N}, \qquad \sqrt{\mathbb{E}\bigl[\|K_{\text{dens,raw}}^{\text{noise}}\|_F^2\bigr]} \approx \frac{\sqrt{L\bigl(2 - 2^{-(L-1)}\bigr)}}{N},$$
   giving analytical Frobenius noise RMS $1.996 \times 10^{-5}$ for $L = 8$ and $2.828 \times 10^{-5}$ for $L = 16$ at $N = 200{,}000$.
2. **Clipping-induced low-$j$ drift:** Applying $\max(0, Z_{j,i})$ converts zero-mean symmetric fluctuations of scale $2^{-j/2}/N$ into strictly positive expectations $\mathbb{E}[\max(0, Z_{j,i})] \propto 2^{-j/2}/N$. Because row weight decays exponentially with $j$ ($1, 2^{-1/2}, 2^{-1}, \dots$) uniformly across all columns $i$, upper-right entries ($j < i$, counted as `down`) carry far larger expected mass than lower-left entries ($j > i$, counted as `up`), creating an automatic spurious downward bias (`down` $\approx 0.585$ at $L = 8$, $\approx 0.694$ at $L = 16$).
3. **Scale erasure by column normalization:** Finally, dividing each column by its sum cancels the $1/N$ prefactor completely, turning microscopic $O(1/N)$ half-normal random variables (with $\approx 50\%$ zeroed entries) into a macroscopic sparse random stochastic matrix $M$ with large random asymmetries (`W-NN` $\approx 0.30$, `DB` $\approx 0.84\text{–}0.95$).

---

## 4. Amplitude-Aware Reanalysis Across All 15 Cipher Conditions

To separate genuine cipher response structure from the normalization artifact of Section 3, Table 2 reports **all 15 `(cipher, round)` conditions without omission**, pairing the normalized `DENS` metrics with the unnormalized Frobenius norm $\|K_{\text{dens,raw}}\|_F$ (computed directly from the saved `K_tot_raw` matrices in `paperB_audit_sensitivity_log.json`), the weakest clipped column sum $\min_i \sum_j K_{\text{dens,clip}}(j, i)$, negative entry counts, and clipping distortion (`relFro_tot`, `relFro_dens`).

### Table 2: Complete Unnormalized Signal Amplitude, Clipping Distortion, and `DENS` Operator Metrics Across All 15 Conditions ($N = 200{,}000$)

| Cipher | $R$ | $\|K_{\text{dens,raw}}\|_F$ | $\min_i \sum_j K_{\text{dens,clip}}(j,i)$ | Neg Entries | `relFro_tot` / `relFro_dens` | `DENS` `down` / `diag` / `up` | `raw_NN` / `col_NN` | `DENS` `W-NN` | `DENS` `DB` | `IPR` / $\mu$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Toy-ARX** ($L=8$) | $1$ | $6.1609 \times 10^{0}$ | $2.8873 \times 10^{0}$ | $3 / 64$ | $0.000001$ / $0.000003$ | $0.577$ / $0.210$ / $0.213$ | $0.6248$ / $0.3487$ | $0.0492$ | $0.6605$ | $0.1829$ / $3.15$ |
| **Toy-ARX** ($L=8$) | $2$ | $2.2752 \times 10^{0}$ | $6.5182 \times 10^{-1}$ | $10 / 64$ | $0.000007$ / $0.000007$ | $0.643$ / $0.281$ / $0.076$ | $0.9569$ / $0.6667$ | $0.1982$ | $0.3129$ | $0.3609$ / $2.09$ |
| **Toy-ARX** ($L=8$) | $3$ | $3.9623 \times 10^{-1}$ | $2.9457 \times 10^{-3}$ | $6 / 64$ | $0.000019$ / $0.000025$ | $0.766$ / $0.031$ / $0.203$ | $1.0670$ / $0.6538$ | $0.2543$ | $1.3711$ | $0.3545$ / $2.21$ |
| **Toy-ARX** ($L=8$) | $4$ | $2.8459 \times 10^{-3}$ | $4.3266 \times 10^{-5}$ | $4 / 64$ | $0.000597$ / $0.002132$ | $0.452$ / $0.099$ / $0.449$ | $1.3967$ / $0.6347$ | $0.3556$ | $0.6205$ | $0.3514$ / $2.56$ |
| **Pure-Carry** ($L=8$) | $1$ | $6.1609 \times 10^{0}$ | $2.8858 \times 10^{0}$ | $5 / 64$ | $0.000001$ / $0.000001$ | $0.577$ / $0.210$ / $0.213$ | $0.6249$ / $0.3487$ | $0.0494$ | $0.6602$ | $0.1828$ / $3.15$ |
| **Pure-Carry** ($L=8$) | $2$ | $6.0174 \times 10^{0}$ | $1.6343 \times 10^{0}$ | $2 / 64$ | $0.000000$ / $0.000002$ | $0.628$ / $0.271$ / $0.102$ | $0.7090$ / $0.3826$ | $0.0969$ | $0.4600$ | $0.2845$ / $2.36$ |
| **Pure-Carry** ($L=8$) | $3$ | $6.0924 \times 10^{0}$ | $2.3858 \times 10^{0}$ | $1 / 64$ | $0.000000$ / $0.000003$ | $0.640$ / $0.252$ / $0.107$ | $0.6718$ / $0.4413$ | $0.1098$ | $0.1928$ | $0.2967$ / $2.39$ |
| **Pure-Carry** ($L=8$) | $4$ | $6.0002 \times 10^{0}$ | $1.0556 \times 10^{0}$ | $4 / 64$ | $0.000006$ / $0.000001$ | $0.657$ / $0.331$ / $0.013$ | $0.7201$ / $0.3457$ | $0.1699$ | $0.0569$ | $0.4390$ / $1.83$ |
| **Toy-SPN** ($L=8$) | $1$ | $2.8057 \times 10^{0}$ | $1.1247 \times 10^{0}$ | $5 / 64$ | $0.000001$ / $0.000005$ | $0.488$ / $0.079$ / $0.433$ | $0.9153$ / $0.6717$ | $0.2140$ | $0.6152$ | $0.4255$ / $1.91$ |
| **Toy-SPN** ($L=8$) | $2$ | $2.3799 \times 10^{-2}$ | $2.7512 \times 10^{-3}$ | $7 / 64$ | $0.000065$ / $0.000279$ | $0.494$ / $0.140$ / $0.366$ | $1.2889$ / $0.6321$ | $0.1211$ | $0.3293$ | $0.4010$ / $3.44$ |
| **Toy-SPN** ($L=8$) | $3$ | $8.2188 \times 10^{-5}$ | $1.3196 \times 10^{-5}$ | $8 / 64$ | $0.014751$ / $0.140460$ | $0.399$ / $0.313$ / $0.288$ | $0.7046$ / $0.3968$ | $0.2222$ | $0.5030$ | $0.3834$ / $2.08$ |
| **SPECK32** ($L=16$) | $1$ | $1.6000 \times 10^{1}$ | $1.6000 \times 10^{1}$ | $0 / 256$ | $0.000000$ / $0.000000$ | $0.469$ / $0.062$ / $0.469$ | $0.0000$ / $0.0000$ | $0.0000$ | $0.0000$ | $0.8265$ / $1.00$ |
| **SPECK32** ($L=16$) | $2$ | $1.2114 \times 10^{1}$ | $5.5624 \times 10^{0}$ | $6 / 256$ | $0.000002$ / $0.000002$ | $0.629$ / $0.104$ / $0.267$ | $0.6374$ / $0.3519$ | $0.0152$ | $0.6818$ | $0.1147$ / $6.50$ |
| **SPECK32** ($L=16$) | $3$ | $5.6216 \times 10^{0}$ | $1.4170 \times 10^{0}$ | $15 / 256$ | $0.000007$ / $0.000002$ | $0.768$ / $0.158$ / $0.074$ | $0.7945$ / $0.6182$ | $0.1535$ | $0.3239$ | $0.2121$ / $4.31$ |
| **SPECK32** ($L=16$) | $4$ | $2.5321 \times 10^{0}$ | $1.4821 \times 10^{-1}$ | $15 / 256$ | $0.000050$ / $0.000003$ | $0.779$ / $0.205$ / $0.015$ | $0.9489$ / $0.6749$ | $0.1767$ | $0.0638$ | $0.2801$ / $4.21$ |

*(Analytical pure-noise Frobenius RMS baselines: $1.996 \times 10^{-5}$ for $L = 8$; $2.828 \times 10^{-5}$ for $L = 16$. At `Toy-SPN` $R = 3$, pre-clipping `L1`-normalized `DENS` `down` is $0.353$ vs. post-clipping $0.399$; on all other $14$ conditions, pre- and post-clipping `L1`-normalized `down` agree within $\le 0.001$.)*

### 4.1 What Does Not Survive Audit: Retraction of the `Toy-ARX` Circulation Claim

Examining `Toy-ARX` alongside Table 1 exposes how signal attenuation interacts with column normalization:
* From $R = 1$ to $R = 4$, `Toy-ARX` $\|K_{\text{dens,raw}}\|_F$ drops by **$2{,}164.8\times$** (approx. $2{,}165\times$), from $6.1609$ to $2.8459 \times 10^{-3}$.
* At $R = 4$, `Toy-ARX` is **not** globally pure noise: $\|K_{\text{dens,raw}}^{(4)}\|_F = 2.8459 \times 10^{-3}$ is still **$142.6\times$** (approx. $143\times$) larger than the $L = 8$ analytical noise RMS ($1.996 \times 10^{-5}$), and `relFro_dens = 0.002132` is much smaller than pure noise (`0.55–0.88`), because perturbations injected near the MSB (`maxCol = 4.13e-3`) still retain detectable differential bias. However, perturbations injected into strongly mixed input bits have already decayed near the noise floor: the weakest column sum in $K_{\text{dens,clip}}^{(4)}$ is **$4.3266 \times 10^{-5}$** (within $O(1)$ of single-column noise). Column normalization gives that near-noise column the exact same unit total weight ($1.0$) as a high-SNR column $95\times$ stronger, pulling `down` down to `0.452` (despite unnormalized `K_dens_raw` still having `down = 0.864`!) and pushing `W-NN` to `0.3556`—inside the $L = 8$ pure-noise band `[0.2741, 0.3809]`.
* Similarly, `Toy-SPN` at $R = 3$ has attenuated to $\|K_{\text{dens,raw}}^{(3)}\|_F = 8.2188 \times 10^{-5}$ ($\approx 4.1\times$ noise RMS, weakest column $1.3196 \times 10^{-5}$, `relFro_dens = 0.140460`), so its `W-NN = 0.2222` and `DB = 0.5030` reflect low-SNR clipping distortion rather than S-box transport geometry.
* Furthermore, comparing `Toy-ARX` and `SPECK32` refutes the claim that bitwise rotations universally maintain high `DB`: `SPECK32` uses full ARX rotations ($\mathrm{ror}_{16}(\cdot, 7), \mathrm{rol}_{16}(\cdot, 2)$), yet its `DENS` `DB` falls monotonically from `0.6818` ($R = 2$) to `0.3239` ($R = 3$) to **`0.0638`** ($R = 4$). Thus, **both** the standalone validity of high `W-NN`/`DB` and the universal "rotations $\implies$ persistent high `DB`" law are retracted.

### 4.2 What Survives Audit at High Signal-to-Noise Ratio

Restricting interpretation strictly to high-SNR regimes where every column sum exceeds the pure-noise scale by orders of magnitude ($\min_i \sum_j K_{\text{dens,clip}}(j, i) \ge 0.148$, `relFro_dens` $\le 2.5 \times 10^{-5}$), two genuine empirical contrasts stand well outside the Table 1 noise ranges:
1. **High-SNR `DB` collapse in `Pure-Carry` ($R = 1 \to 4$):** Without rotations, `Pure-Carry` suffers virtually zero global signal decay across four rounds ($\|K_{\text{dens,raw}}\|_F = 6.1609 \to 6.0002$, $\approx 3.0 \times 10^5\times$ above noise RMS; weakest column $\ge 1.0556$). In this completely noise-free regime, upward density vanishes (`up`: `0.213 → 0.102 → 0.107 → 0.013`), localization `IPR` rises (`0.1828 → 0.4390`), and `DB` drops monotonically (`0.6602 → 0.4600 → 0.1928 → 0.0569`)—nearly an order of magnitude *below* the minimum 8-bit pure-noise trial (`0.5529`).
2. **High-SNR downward density concentration and upward suppression in `SPECK32` ($R = 2 \to 4$) vs. `Toy-SPN` ($R = 1, 2$):** At $R = 3$ and $R = 4$, `SPECK32` retains $\|K_{\text{dens,raw}}\|_F = 5.6216$ and $2.5321$ ($\approx 1.99 \times 10^5\times$ and $8.95 \times 10^4\times$ above 16-bit noise RMS, weakest column $1.4170$ and $0.1482$), with `DENS` `down = 0.768` and `0.779` (and unnormalized $K_{\text{dens,raw}}$ downward fraction `0.812` and `0.821`) while upward weight collapses to `up = 0.074` and **`0.015`** (vs. 16-bit pure noise `up = 0.243 ± 0.070` and high-SNR `Toy-SPN` $R = 1, 2$ `up = 0.433, 0.366`, `down = 0.488, 0.494`). Here, downward per-mode density concentration reflects 2-adic lower-bit preservation combined with rapid carry randomization of high-$j$ shells, rather than an artifact of noise clipping.

---

## 5. Numerical Validity, Threshold Sensitivity, and Failure of Semigroup Closure

### 5.1 Stochastic Matrix Integrity and $\varepsilon$-Threshold Insensitivity (Audit Items 3 & 4)

Across all $15$ cipher/round conditions and both `TOT` and `DENS` modes (`paperB_audit_sensitivity_log.json`):
* **Zero degenerate columns & exact leading eigenvalue:** `num_zero_columns = 0` everywhere; column sums of $M$ equal $1.0$ to machine precision; leading eigenvalue $\lambda_1 = 1.0 + 0.0i$ with zero phase-aligned eigenvector imaginary part (`max|Im(v)| = 0.0`).
* **Positive spectral gap & machine-precision stationary vector:** In `DENS`, $|\lambda_2| \in [0.0000, 0.7863]$ (spectral gap $1 - |\lambda_2| \in [0.2137, 1.0000]$), stationary residual $\|M\pi - \pi\|_2 \in [4.39 \times 10^{-17}, 1.38 \times 10^{-11}]$, and minimum stationary weight $\min_j \pi_j \ge 6.82 \times 10^{-5}$ (`SPECK32` $R = 4$ `DENS`; $\ge 1.53 \times 10^{-5}$ in `TOT`).
* **Zero $\varepsilon$-clipping sensitivity:** Varying $\varepsilon \in \{10^{-15}, 10^{-12}, 10^{-9}, 10^{-6}\}$ in $\pi_s = \max(\pi, \varepsilon)$ clips **`0` entries** in every condition (since $\min \pi_j > 10^{-5} > 10^{-6}$), yielding maximum spread **`0.000000`** for both `W-NN` and `DB` across all four orders of magnitude.
* **Exact baseline reproduction:** Every single baseline metric in `paperB_audit_sensitivity_log.json` matches `results/raw/paperB_validationB_log.json` with maximum absolute difference **`0.000000`**.

### 5.2 Failure of 1-Step Markov Semigroup Closure

Even in high-SNR rounds where estimation noise is negligible, testing whether the round-$R$ normalized operator equals the $R$-th power of the 1-round operator, $M^{(R)} \stackrel{?}{=} (M^{(1)})^R$, reveals large deviations across all four systems.

#### Table 3: Semigroup Closure Relative Error $\|M^{(R)} - (M^{(1)})^R\|_F / \|M^{(R)}\|_F$ and Cosine Similarity

| Cipher | `DENS` Rel. Error ($R = 2, 3, 4$) | `TOT` Rel. Error ($R = 2, 3, 4$) | `DENS` Cosine Sim. ($R = 2, 3, 4$) | Implication |
| :--- | :---: | :---: | :---: | :--- |
| **Pure-Carry** | $0.5296,\; 0.5576,\; 0.6647$ | $0.5258,\; 0.7245,\; 0.8513$ | $0.8499,\; 0.8314,\; 0.7520$ | Partial qualitative alignment; 1-step Markov closure fails ($>52\%$ error) |
| **Toy-ARX** | $0.7248,\; 0.8249,\; 0.8217$ | $0.7332,\; 0.9313,\; 0.6516$ | $0.6990,\; 0.5714,\; 0.5755$ | Strong non-closure from $R = 2$ onward |
| **Toy-SPN** | $0.7314,\; 0.7770$ ($R = 2, 3$) | $0.3193,\; 0.3981$ ($R = 2, 3$) | $0.6820,\; 0.6320$ ($R = 2, 3$) | Strong non-closure in `DENS` |
| **SPECK32** | $0.4637,\; 0.8329,\; 0.9224$ | $0.3220,\; 0.6385,\; 1.0278$ | $0.8860,\; 0.5535,\; 0.3862$ | Severe breakdown by $R = 3, 4$ (also reflecting $M^{(1)} = J_{16}/16$ projection) |

Table 3 confirms that $M^{(R)}$ **cannot** be treated as the $R$-step propagator of a closed Markov chain on $L$ dyadic states: coarse-graining $2^{2w}$ two-word differential states into $L$ single-window MSB shells discards both the unobserved second word and intra-shell Walsh phases. (Note that idealized synthetic lattice benchmarks explored in preliminary notes, such as reflecting/periodic Hatano–Nelson or Markov chains `[TODO: 文献原本照合後に書誌情報を追記]`, are exact semigroups by construction and therefore serve only as linear-algebraic reference toys for `W-NN` vs. `DB`, not as dynamical models of multi-round ciphers; those synthetic lattice scripts were not re-executed in the present audit.)

---

## 6. Methodological Recommendations and Limitations

1. **Mandatory Pure-Noise Controls and Column-SNR Gating:** Any operator metric computed on column-normalized, nonnegativity-clipped spectral matrices must be paired with (a) matched-sample-size uniform noise controls, (b) unnormalized matrix norms $\|K_{\text{dens,raw}}\|_F$, and (c) per-column SNR thresholds (masking or regularizing columns whose unnormalized sum approaches the analytical noise scale $\sim 1/N$ before normalization).
2. **Signed Unnormalized Diagnostics Preferred Near Thermalization:** Because unclipped $K_{\text{dens,raw}}$ has zero mean under pure noise without low-$j$ clipping drift, directional asymmetries near the thermalization boundary should be tested directly on unnormalized $K_{\text{dens,raw}}$ (with bootstrap or split-sample confidence intervals) rather than on column-normalized $M_{\text{dens}}$.
3. **Single-Bit Input / Single-Window Output Scope:** Our empirical matrices probe only $L$ single-bit input differences on one word and observe an $L$-bit output projection across $R \le 4$ rounds at fixed $N = 200{,}000$; they do not characterize multi-bit input differentials or deeper rounds ($R \ge 5$).

---

## References

* `[TODO: 文献原本照合後に書誌情報を追記]` — Primary bibliographic entries for 2-adic T-functions and modular-addition differential properties, non-Hermitian matrix non-normality, reversible Markov chains and detailed-balance currents, and SPECK32/64 specifications are deferred pending direct primary-source verification.
