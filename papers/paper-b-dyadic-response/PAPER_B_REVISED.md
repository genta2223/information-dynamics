# Non-Normal Dyadic Response Geometry in ARX Ciphers: Signal Structure, Normalization Bias, and Limits of Coarse-Grained Transport Interpretation

**Status:** `TECHNICAL_TEXT_FROZEN | LITERATURE_AUDIT_COMPLETED_V1 | FULL_REPRODUCTION_NOT_COMPLETED`  
**Manuscript File:** `papers/paper-b-dyadic-response/PAPER_B_REVISED.md` (Technical Freeze Edition)  
**Primary Evidence Artifacts:** `results/audit_revisions/paperB_audit_sensitivity_log.json`, `experiments/audit_revisions/val_b_audit_sensitivity.py`  
**Archived Baseline Artifacts:** `results/raw/paperB_validationB_log.json`, `experiments/original_extracted/val_b_dyadic.py`

---

## Abstract

Coarse-grained dyadic response matrices summarize how single-bit input differences at bit position $i$ populate Walsh–Hadamard dyadic shells $j = \mathrm{MSB}(m)$ after $R$ rounds of an iterated cipher. A natural candidate pipeline converts split-sample squared-Walsh per-mode density matrices $K_{\text{dens}}^{(R)}$ into normalized matrices $M^{(R)}$ via nonnegativity clipping $\max(0, \cdot)$ and regularized column normalization, and evaluates downward weight ($j < i$), $\pi$-weighted similarity non-normality (`W-NN`), and detailed-balance residuals (`DB`) as candidate indicators of 2-adic directional response.

In this paper, we evaluate this pipeline against zero-signal uniform random controls alongside complete unnormalized amplitude and numerical-stability diagnostics across `Toy-ARX` ($w = 8$), `Pure-Carry` ($w = 8$, rotations removed), `Toy-SPN` ($w = 8$), and `SPECK32` ($w = 16$) at $N = 200{,}000$ sample pairs. Our central result demonstrates that normalized `down`, `W-NN`, and `DB` cannot be interpreted as standalone indicators of cipher-intrinsic irreversible transport without amplitude gating: passing **zero-signal uniform random outputs** ($5$ independent control trials at $N = 200{,}000$) through the identical split-sample Walsh product, $\max(0, \cdot)$ clipping, $2^{-j}$ degree-of-freedom scaling, and column normalization produces strong noise-induced apparent structure—yielding `DENS down = 0.585 ± 0.051`, `W-NN = 0.3130 ± 0.0424`, and `DB = 0.9521 ± 0.3483` (sample mean $\pm$ SD; maximum trial `DB = 1.3888`, exceeding `Toy-ARX` $R = 3$'s `1.3711`) for $L = 8$, and `DENS down = 0.694 ± 0.031`, `W-NN = 0.2968 ± 0.0566`, and `DB = 0.8443 ± 0.4246` for $L = 16$. We establish analytically that under i.i.d. uniform noise, unclipped per-mode density entries have exact variance $\mathrm{Var}(Z_{j,i}) = 2^{-j} / N^2$ and exact clipped upper bound $\mathbb{E}[\max(0, Z_{j,i})] \le \frac{2^{-j/2}}{2N}$, creating a low-$j$ upward-triangle weight skew whose $1/N$ scale is erased by column normalization.

Accordingly, we set aside standalone interpretations of elevated `W-NN` or `DB` as sufficient evidence of irreversible circulation and discard any universal claim that bitwise rotations sustain high `DB`. Pairing normalized diagnostics with unnormalized Frobenius norms $\|K_{\text{dens,raw}}^{(R)}\|_F$ and per-column sums across all $15$ `(cipher, round)` conditions distinguishes two regimes within the tested setting:
1. **Signal attenuation and weak-column amplification (`Toy-ARX` $R = 1 \to 4$, `Toy-SPN` $R = 1 \to 3$):** In `Toy-ARX`, $\|K_{\text{dens,raw}}^{(R)}\|_F$ decays by $2{,}165\times$ from $6.1609$ ($R = 1$) to $2.8459 \times 10^{-3}$ ($R = 4$). Although global $\|K_{\text{dens,raw}}^{(4)}\|_F$ remains $\approx 143\times$ above the analytical $L = 8$ pure-noise RMS ($1.996 \times 10^{-5}$), its weakest clipped column sum drops to $4.33 \times 10^{-5} \approx 8.65 / N$; because column normalization weights weak and strong columns equally and finite-sample clipping distortion grows (`Toy-SPN` $R = 3$ `relFro_dens` $= 0.140460$), normalized `W-NN` and `DB` in these attenuated rounds cannot be uniquely attributed to cipher-intrinsic transport from normalized metrics alone.
2. **High-amplitude reference conditions (`Pure-Carry` $R = 1 \to 4$, `SPECK32` $R = 2 \to 4$):** In high-amplitude, clipping-insensitive regimes ($\|K_{\text{dens,raw}}\|_F \in [6.00, 6.16]$, $\min\text{Col} \ge 1.0556$ in `Pure-Carry`; $\|K_{\text{dens,raw}}\|_F \in [2.53, 12.11]$, $\min\text{Col} \ge 0.1482$ in `SPECK32` $R = 2\dots 4$, with `relFro_dens` $\le 3 \times 10^{-6}$), we observe distinct structural trends well separated from the null controls: `Pure-Carry` exhibits monotonic `DB` reduction ($0.6602 \to 0.0569$, below the $5$-trial $L = 8$ noise range $[0.5529, 1.3888]$), whereas `SPECK32` ($R = 3, 4$) exhibits strong downward density concentration (`down = 0.768, 0.779`; `up = 0.074, 0.015`) accompanied by *decreasing* `DB` ($0.6818 \to 0.3239 \to 0.0638$) despite active rotations.

Numerical stability checks across all $15$ conditions verify zero degenerate columns, stationary-vector residuals $\|M\pi - \pi\|_2 \le 1.38 \times 10^{-11}$, zero sensitivity (`0.000000`) across floor thresholds $\varepsilon \in [10^{-15}, 10^{-6}]$, and large 1-step Markov semigroup closure errors ($0.4637\text{–}0.9224$ in `DENS`), demonstrating that $M^{(R)}$ is a round-$R$ coarse-grained response summary rather than an autonomous Markov propagator.

---

## 1. Introduction

Modular addition modulo $2^w$ is triangular (1-Lipschitz in the 2-adic metric), with differential carry propagation progressing strictly from least significant bit (LSB, bit $0$) toward most significant bit (MSB, bit $w - 1$) [2]. In Addition–Rotation–XOR (ARX) constructions such as SPECK [6]—in contrast to substitution–permutation networks (SPNs) built from small S-boxes and bit permutations [5]—cyclic bit rotations couple high and low bit positions across rounds. Motivated heuristically by non-Hermitian / non-normal operator diagnostics [1, 3] and probability-current / detailed-balance characterizations of non-equilibrium Markov chains [4], one may probe each input bit $i \in \{0, \dots, L-1\}$ with a single-bit XOR perturbation $e_i$, aggregate the output difference's squared Walsh–Hadamard (Boolean Fourier) spectrum [7] into dyadic shells $H_j = \{m \in \{1, \dots, 2^L - 1\} : \mathrm{MSB}(m) = j\}$ ($|H_j| = 2^j$), normalize each column to unit sum (up to numerical regularization), and evaluate directional and non-normality summaries on the resulting $L \times L$ matrix $M^{(R)}$.

A critical methodological question, however, is how such a nonlinear, scale-normalizing estimator behaves under finite sample size $N$: **elementwise nonnegativity clipping $\max(0, \cdot)$ followed by $2^{-j}$ shell-size scaling and column normalization alters zero-mean sampling noise non-uniformly across rows and erases absolute signal amplitude.** Without explicit null controls and unnormalized amplitude tracking, noise-induced apparent structure in attenuated rounds can easily be mistaken for cipher-intrinsic dynamics.

In this work (`experiments/audit_revisions/val_b_audit_sensitivity.py`, saved in `results/audit_revisions/paperB_audit_sensitivity_log.json`), we combine exact second-moment noise analysis, matched-sample-size uniform random control experiments, unnormalized matrix norm tracking, numerical sensitivity checks on $\pi$, and 1-step semigroup closure tests across `Toy-ARX`, `Pure-Carry`, `Toy-SPN`, and `SPECK32`. This framework cleanly delineates which normalized metrics suffer spurious noise-induced inflation under attenuation and which high-amplitude directional signatures remain well resolved.

---

## 2. Response Matrix Construction and Precise Metric Definitions

### 2.1 Split-Sample Clipped Response Matrices ($K_{\text{tot}}$ and $K_{\text{dens}}$)

Fix an observation width $L \in \{8, 16\}$ and sample size $N = 200{,}000$. For each cipher and round $R$, two independent batches $A$ and $B$ of $N$ i.i.d. uniform state-key pairs are drawn (`seed_A = 29000 + R`, `seed_B = 39000 + R`). For each single-bit input perturbation index $i \in \{0, \dots, L-1\}$:
* In the 16-bit two-word ciphers (`Toy-ARX`, `Pure-Carry`, `Toy-SPN`, $w = 8, L = 8$), the input perturbation is $\Delta m = 1 \ll i$ (perturbing the lower 8-bit word $y$), and the observed output difference is the lower 8-bit word $\Delta y^{(R)} = (c_0 \oplus c_1) \mathbin{\&} \texttt{0xFF} \in \{0, \dots, 255\}$.
* In `SPECK32` ($w = 16, L = 16$), the input perturbation is $\Delta y^{(0)} = 1 \ll i$ ($\Delta x^{(0)} = 0$), and the observed 16-bit output quantity is $\Delta_{\text{obs}}^{(R)} = \mathrm{ror}_{16}\bigl(\Delta x^{(R)} \oplus \Delta y^{(R)}, 2\bigr) \in \{0, \dots, 65535\}$.

Let $\hat{p}_{A,i}, \hat{p}_{B,i} \in \mathbb{R}^{2^L}$ be the empirical histograms of the observed output difference on batches $A$ and $B$, and let $\widehat{w}_{A,i} = \mathrm{FWHT}(\hat{p}_{A,i})$ and $\widehat{w}_{B,i} = \mathrm{FWHT}(\hat{p}_{B,i})$ be their unnormalized Fast Walsh–Hadamard Transforms ($\widehat{w}(m) = \frac{1}{N}\sum_{n=1}^N (-1)^{\langle m, d_n \rangle}$). The **unclipped split-sample total-energy response matrix** $K_{\text{tot,raw}}^{(R)} \in \mathbb{R}^{L \times L}$ is defined by
$$K_{\text{tot,raw}}^{(R)}(j, i) := \sum_{m = 2^j}^{2^{j+1}-1} \widehat{w}_{A,i}(m)\,\widehat{w}_{B,i}(m) \qquad (0 \le i, j \le L - 1).$$
Because batches $A$ and $B$ are independent, $\mathbb{E}[K_{\text{tot,raw}}^{(R)}(j, i)] = \sum_{m \in H_j} c_{m,i}^2 \ge 0$ is an **unbiased** estimator of the true dyadic-shell squared correlation energy.

In finite samples, $K_{\text{tot,raw}}^{(R)}(j, i)$ takes negative values whenever true shell energy is small compared to sampling fluctuations. To construct nonnegative matrices, the pipeline applies elementwise **nonnegativity clipping** followed by dyadic degree-of-freedom ($|H_j| = 2^j$) scaling:
$$K_{\text{tot,clip}}^{(R)}(j, i) := \max\!\bigl(0,\, K_{\text{tot,raw}}^{(R)}(j, i)\bigr), \qquad K_{\text{dens,raw}}^{(R)}(j, i) := 2^{-j} K_{\text{tot,raw}}^{(R)}(j, i), \qquad K_{\text{dens,clip}}^{(R)}(j, i) := 2^{-j} K_{\text{tot,clip}}^{(R)}(j, i).$$

* **Nonnegativity Clipping Bias and Distortion Metrics:** Because $\mathbb{E}[\max(0, Z)] > \max(0, \mathbb{E}[Z]) = 0$ for any zero-mean random variable $Z$ with positive variance, $K_{\text{tot,clip}}^{(R)}$ and $K_{\text{dens,clip}}^{(R)}$ are **biased nonnegative estimators** (referred to below as **nonnegativity-clipped split-sample response matrices**). We quantify clipping distortion via the relative Frobenius differences
  $$\mathrm{relFro}_{\text{tot}} := \frac{\|K_{\text{tot,clip}} - K_{\text{tot,raw}}\|_F}{\|K_{\text{tot,raw}}\|_F + 10^{-15}}, \qquad \mathrm{relFro}_{\text{dens}} := \frac{\|K_{\text{dens,clip}} - K_{\text{dens,raw}}\|_F}{\|K_{\text{dens,raw}}\|_F + 10^{-15}}.$$

### 2.2 Regularized Column Normalization and $\pi$-Weighted Similarity Diagnostics

Given a nonnegative clipped matrix $K \in \{K_{\text{tot,clip}}^{(R)}, K_{\text{dens,clip}}^{(R)}\}$, regularized column normalization defines
$$M(:, i) := \frac{K(:, i)}{\sum_{j=0}^{L-1} K(j, i) + 10^{-15}},$$
which makes $M$ **column-stochastic up to numerical regularization (`+1e-15` in the denominator)** whenever column sums of $K$ are positive. Let $\pi \in \mathbb{R}_{\ge 0}^L$ be the normalized modulus of the leading right eigenvector of $M$ ($\pi = |v_1| / (\sum_j |v_{1,j}| + 10^{-15})$), and set $\pi_s = \max(\pi, \varepsilon)$ (default $\varepsilon = 10^{-12}$). With $\mathrm{NN}(A) := \|A A^\top - A^\top A\|_F / (\|A\|_F^2 + 10^{-15})$, we compute:
* **Directional weights on $M$:** $\mathrm{down} = \frac{1}{\sum_{j,i} M_{j,i} + 10^{-15}} \sum_{j < i} M_{j,i}$, $\mathrm{diag} = \frac{1}{\sum_{j,i} M_{j,i} + 10^{-15}} \sum_{j = i} M_{j,i}$, $\mathrm{up} = \frac{1}{\sum_{j,i} M_{j,i} + 10^{-15}} \sum_{j > i} M_{j,i}$.
* **Raw, column, and $\pi$-weighted similarity non-normality:** $\mathrm{raw\_NN} = \mathrm{NN}(K)$, $\mathrm{col\_NN} = \mathrm{NN}(M)$, and $\mathrm{W\text{-}NN} = \mathrm{NN}(S)$ where $S = \mathrm{diag}(\pi_s)^{-1/2} M \mathrm{diag}(\pi_s)^{1/2}$. Note that $\mathrm{W\text{-}NN}$ measures non-normality remaining after **the specific diagonal similarity transformation induced by $\pi_s$** (it vanishes if $M$ is reversible with respect to $\pi_s$, but is *not* metric-invariant across arbitrary positive-definite inner products).
* **Detailed-balance residual:** $\mathrm{DB} = \|F - F^\top\|_F / (\|F\|_F + 10^{-15})$, where $F = M \mathrm{diag}(\pi)$.
* **Eigenvector participation summaries:** $\mathrm{IPR} = \frac{1}{L}\sum_{k=1}^L \sum_{j=0}^{L-1} w_{j,k}^2$ and $\mu = \frac{1}{L}\sum_{k=1}^L \sum_{j=0}^{L-1} j\, w_{j,k}$, where $w_{j,k} = |v_{j,k}|^2 / (\sum_{\ell} |v_{\ell,k}|^2 + 10^{-15})$ are squared normalized right-eigenvector components of $M$. *(Caveat on degenerate or non-normal eigenspaces: whenever $M$ possesses degenerate eigenvalues—most notably `SPECK32` $R = 1$, where $\lambda = 0$ has multiplicity $15$—or strongly ill-conditioned eigenvectors, `IPR` and $\mu$ depend on the arbitrary basis chosen within the degenerate eigenspace by the eigensolver and are not basis-invariant matrix properties.)*

* **Deterministic-Observable Sanity Check (`SPECK32` $R = 1$ Yields $J_{16}/16$, Not $I_{16}$):** In `SPECK32` at $R = 1$, $y^{(1)} = \mathrm{rol}_{16}(y^{(0)}, 2) \oplus x^{(1)}$, so $\Delta_{\text{obs}}^{(1)} = \mathrm{ror}_{16}(\Delta x^{(1)} \oplus \Delta y^{(1)}, 2) = \Delta y^{(0)} = 1 \ll i$ deterministically for all plaintexts and keys. Although $\Delta_{\text{obs}}^{(1)}$ reproduces the single-bit input difference $1 \ll i$ identically, **squaring** the Walsh coefficients erases the bit-position sign $(-1)^{\langle m, e_i \rangle} \in \{\pm 1\}$, giving $\widehat{w}_A(m)\widehat{w}_B(m) = (\pm 1)^2 = 1$ for every mask $m \neq 0$. Thus $K_{\text{tot}}(j, i) = 2^j$, $K_{\text{dens}}(j, i) = 1$ for all $(j, i)$, and $M_{\text{dens}}^{(1)} = J_{16}/16$ (up to `+1e-15` regularization) is the **rank-1 all-equal uniform matrix** ($\|K_{\text{dens,raw}}\|_F = 16$, $|\lambda_2| = 0$, $\mathrm{down} = 15/32 \approx 0.469$, $\mathrm{diag} = 1/16 \approx 0.062$, $\mathrm{up} \approx 0.469$, $\mathrm{W\text{-}NN} = 0$, $\mathrm{DB} = 0$), **not** the identity matrix $I_{16}$. Thus `SPECK32` $R = 1$ serves as a **deterministic-observable sanity check**, illustrating that squared-Walsh dyadic kernels discard sign/phase localization even on an identity mapping.

---

## 3. Null-Control Evaluation: Noise-Induced Apparent Structure in Normalized Metrics

### 3.1 Pure Uniform Random Noise Control Protocol and Results

To observe what the `DENS` and `TOT` pipeline produces in the complete absence of signal, `val_b_audit_sensitivity.py` generates i.i.d. uniform random outputs (`noise_8bit_2word` with $L = 8$, domain $256$, and `noise_16bit_2word` with $L = 16$, domain $65{,}536$) at $N = 200{,}000$ across $n = 5$ independent trials (`seeds 70000..70009` and `80000..80009`) and applies the exact same diagnostic code.

#### Table 1: Pure Uniform Random Noise Control Matrices ($N = 200{,}000$, $n = 5$ Trials; Mean $\pm$ Sample SD and `[Min, Max]`)

| Control Geometry | `DENS` `down` | `DENS` `diag` | `DENS` `up` | `DENS` `W-NN` | `DENS` `DB` | `DENS` `col_NN` / `raw_NN` | `TOT` `W-NN` / `DB` | `relFro_dens` `[Min, Max]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`noise_8bit_2word`** ($L = 8$) | **$0.585 \pm 0.051$** `[0.509, 0.651]` | $0.091 \pm 0.047$ `[0.039, 0.149]` | $0.324 \pm 0.047$ `[0.259, 0.371]` | **$0.3130 \pm 0.0424$** `[0.2741, 0.3809]` | **$0.9521 \pm 0.3483$** `[0.5529, 1.3888]` | $0.5025 \pm 0.0926$ / $0.8907 \pm 0.1520$ | $0.2884 \pm 0.0663$ / $0.7767 \pm 0.2813$ | `[0.5547, 0.8756]` (neg $23\text{–}37 / 64$) |
| **`noise_16bit_2word`** ($L = 16$) | **$0.694 \pm 0.031$** `[0.651, 0.736]` | $0.063 \pm 0.046$ `[0.021, 0.142]` | $0.243 \pm 0.070$ `[0.122, 0.299]` | **$0.2968 \pm 0.0566$** `[0.2258, 0.3535]` | **$0.8443 \pm 0.4246$** `[0.2436, 1.1726]` | $0.5720 \pm 0.0564$ / $0.8647 \pm 0.1798$ | $0.3126 \pm 0.0400$ / $0.5462 \pm 0.2645$ | `[0.5798, 0.8545]` (neg $115\text{–}134 / 256$) |

*(Statistical scope note: In Table 1, $\pm$ denotes the $5$-trial sample standard deviation [`ddof=1`], **not** a $95\%$ confidence interval. Because no pre-specified hypothesis test threshold was defined, these $5$ trials do not estimate a formal Type I false-positive rate; rather, they establish by direct counterexample that zero-signal sampling noise alone produces large spurious normalized diagnostics.)*

Table 1 demonstrates within the tested $N = 200{,}000$ setting that standalone normalized `DENS` `down`, `W-NN`, `col_NN`, `raw_NN`, and `DB` exhibit pronounced noise-induced apparent structure:
* Zero-signal 8-bit uniform outputs yield `DENS down = 0.585 ± 0.051` (comparable to `Toy-ARX` $R = 1$'s `0.577`), `W-NN = 0.3130 ± 0.0424` (spanning `Toy-ARX` $R = 3$'s `0.2543` and $R = 4$'s `0.3556`), and `DB` reaching **`1.3888`** in Trial 1—exceeding `Toy-ARX` $R = 3$'s `1.3711`.
* Zero-signal 16-bit uniform outputs yield `DENS down = 0.694 ± 0.031` (exceeding `SPECK32` $R = 2$'s `0.629`), alongside `W-NN = 0.2968 ± 0.0566` and `DB = 0.8443 ± 0.4246`.

### 3.2 Exact Second-Moment Analysis and Four-Stage Mechanism of Spurious Normalized Diagnostics

Let $D_1, \dots, D_N \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}(\{0, 1\}^L)$. For any nonzero masks $m, m' \in \{1, \dots, 2^L - 1\}$, $\mathbb{E}[(-1)^{\langle m, D_n \rangle}] = 0$ and $(-1)^{\langle m, D_n \rangle}(-1)^{\langle m', D_n \rangle} = (-1)^{\langle m \oplus m', D_n \rangle}$, whose expectation equals $1$ if $m = m'$ and **identically $0$** if $m \neq m'$ (since $m \oplus m' \neq 0$). Averaging over $N$ i.i.d. samples establishes analytically the exact Walsh covariance identity
$$\mathrm{Cov}\bigl(\widehat{w}_{A,i}(m),\, \widehat{w}_{A,i}(m')\bigr) = \frac{\delta_{m,m'}}{N} \qquad \bigl(\forall\, m, m' \in \{1, \dots, 2^L - 1\}\bigr),$$
and identically for the independent batch $B$. Separating exact analytical identities from large-shell approximations and empirical post-normalization effects explains the Table 1 behavior in four distinct steps:

1. **Exact second moments of unclipped matrices:** By independence of batches $A$ and $B$ and exact orthogonality across distinct masks $m \neq m'$, $\mathbb{E}[\widehat{w}_{A,i}(m)\widehat{w}_{B,i}(m)\widehat{w}_{A,i}(m')\widehat{w}_{B,i}(m')] = \frac{\delta_{m,m'}}{N^2}$. Summing over $|H_j| = 2^j$ modes in shell $j$ proves the exact variances
   $$\mathrm{Var}\bigl(K_{\text{tot,raw}}(j, i)\bigr) = \frac{2^j}{N^2}, \qquad \mathrm{Var}\bigl(Z_{j,i}\bigr) = \frac{2^{-j}}{N^2} \qquad \bigl(Z_{j,i} := K_{\text{dens,raw}}(j, i),\; \mathbb{E}[Z_{j,i}] = 0\bigr).$$
   Summing $\mathbb{E}[Z_{j,i}^2]$ over all $L$ columns and $L$ rows by linearity of expectation (requiring **no** independence assumption across columns $i$) yields the exact expected squared Frobenius norm
   $$\mathbb{E}\bigl[\|K_{\text{dens,raw}}^{\text{noise}}\|_F^2\bigr] = \frac{L\bigl(2 - 2^{1-L}\bigr)}{N^2},$$
   whose square root (analytical Frobenius RMS) equals $1.99609 \times 10^{-5}$ for $L = 8$ and $2.82841 \times 10^{-5}$ for $L = 16$ at $N = 200{,}000$.
2. **Exact Cauchy–Schwarz upper bound on clipped expectations:** Writing $Z_{j,i,+} := \max(0, Z_{j,i}) = \frac{1}{2}(|Z_{j,i}| + Z_{j,i})$ and using $\mathbb{E}[Z_{j,i}] = 0$, the Cauchy–Schwarz inequality $\mathbb{E}[|Z_{j,i}|] \le \sqrt{\mathbb{E}[Z_{j,i}^2]}$ establishes analytically for every shell $j \in \{0, \dots, L-1\}$ and every $N \ge 1$:
   $$\mathbb{E}\bigl[Z_{j,i,+}\bigr] \le \frac{2^{-j/2}}{2N}.$$
3. **Large-shell Gaussian approximation (approximate):** Note that for small shells (such as $j = 0$, $|H_0| = 1$), $Z_{0,i}$ is a product of two independent zero-mean asymptotically normal variables rather than Gaussian itself; for shells where both $N$ and $|H_j| = 2^j$ are large, central-limit aggregation over $2^j$ uncorrelated modes makes $Z_{j,i}$ approximately $\mathcal{N}(0, 2^{-j}/N^2)$, yielding the approximate clipped expectation
   $$\mathbb{E}\bigl[Z_{j,i,+}\bigr] \approx \frac{2^{-j/2}}{N\sqrt{2\pi}}.$$
   Thus row expectations decay exponentially with row index $j$ ($\propto 2^{-j/2}$) across every column $i$, placing systematically more mass in upper-right entries ($j < i$, counted as `down`) than in lower-left entries ($j > i$, counted as `up`).
4. **Empirical post-normalization skew and asymmetry:** Column normalization divides out the $1/N$ scale factor, transforming $O(1/N)$ clipped noise fluctuations into unit-sum columns whose empirical `down` (`0.585` at $L=8$, `0.694` at $L=16$), `W-NN` (`~0.30–0.31`), and `DB` (`~0.84–0.95`) are directly observed in Table 1.

---

## 4. Amplitude-Aware Reanalysis Across All 15 Cipher Conditions

Table 2 reports **all 15 `(cipher, round)` conditions without omission**, pairing normalized `DENS` summaries with the unnormalized Frobenius norm $\|K_{\text{dens,raw}}\|_F$ (recomputed directly from the saved `K_tot_raw` matrices in `paperB_audit_sensitivity_log.json`), the weakest clipped column sum $\min_i \sum_j K_{\text{dens,clip}}(j, i)$, negative entry counts, and clipping distortion (`relFro_tot`, `relFro_dens`).

### Table 2: Complete Unnormalized Signal Amplitude, Clipping Distortion, and `DENS` Operator Metrics Across All 15 Conditions ($N = 200{,}000$)

| Cipher | $R$ | $\lVert K_{\text{dens,raw}}\rVert_F$ | $\min_i \sum_j K_{\text{dens,clip}}(j,i)$ | Neg Entries | `relFro_tot` / `relFro_dens` | `DENS` `down` / `diag` / `up` | `raw_NN` / `col_NN` | `DENS` `W-NN` | `DENS` `DB` | `IPR` / $\mu$ |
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
| **SPECK32** ($L=16$) | $1$ | $1.6000 \times 10^{1}$ | $1.6000 \times 10^{1}$ | $0 / 256$ | $0.000000$ / $0.000000$ | $0.469$ / $0.062$ / $0.469$ | $0.0000$ / $0.0000$ | $0.0000$ | $0.0000$ | `N/A (basis-dep.)`* |
| **SPECK32** ($L=16$) | $2$ | $1.2114 \times 10^{1}$ | $5.5624 \times 10^{0}$ | $6 / 256$ | $0.000002$ / $0.000002$ | $0.629$ / $0.104$ / $0.267$ | $0.6374$ / $0.3519$ | $0.0152$ | $0.6818$ | $0.1147$ / $6.50$ |
| **SPECK32** ($L=16$) | $3$ | $5.6216 \times 10^{0}$ | $1.4170 \times 10^{0}$ | $15 / 256$ | $0.000007$ / $0.000002$ | $0.768$ / $0.158$ / $0.074$ | $0.7945$ / $0.6182$ | $0.1535$ | $0.3239$ | $0.2121$ / $4.31$ |
| **SPECK32** ($L=16$) | $4$ | $2.5321 \times 10^{0}$ | $1.4821 \times 10^{-1}$ | $15 / 256$ | $0.000050$ / $0.000003$ | $0.779$ / $0.205$ / $0.015$ | $0.9489$ / $0.6749$ | $0.1767$ | $0.0638$ | $0.2801$ / $4.21$ |

*(*Footnote on `SPECK32` $R = 1$ `IPR` / $\mu$:* Because $M_{\text{dens}}^{(1)} = J_{16}/16$ has rank $1$, its zero eigenvalue has multiplicity $15$; the numerical values `0.8265` / `1.00` output by `np.linalg.eig` and stored in `paperB_audit_sensitivity_log.json` reflect an arbitrary solver basis for the degenerate zero eigenspace and are marked `N/A (basis-dependent; degenerate zero eigenspace)`. Analytical pure-noise Frobenius RMS baselines: $1.996 \times 10^{-5}$ for $L = 8$; $2.828 \times 10^{-5}$ for $L = 16$. At `Toy-SPN` $R = 3$, pre-clipping `L1`-normalized `DENS` `down` is $0.353$ vs. post-clipping $0.399$; on all other $14$ conditions, pre- and post-clipping `L1`-normalized `down` agree within $\le 0.001$.)*

### 4.1 Attenuated Conditions and Ambiguity Under Weak-Column Amplification

Comparing `Toy-ARX` and `Toy-SPN` against Table 1 clarifies why normalized metrics become ambiguous as signal amplitude attenuates:
* From $R = 1$ to $R = 4$, `Toy-ARX` $\|K_{\text{dens,raw}}\|_F$ decays by **$2{,}164.8\times$** (approx. $2{,}165\times$), from $6.1609$ to $2.8459 \times 10^{-3}$.
* At $R = 4$, `Toy-ARX` still retains genuine differential signal globally ($\|K_{\text{dens,raw}}^{(4)}\|_F = 2.8459 \times 10^{-3}$ is $\approx 142.6\times$ above the $L = 8$ analytical noise RMS $1.996 \times 10^{-5}$, with strongest column sum $4.13 \times 10^{-3}$ and `relFro_dens = 0.002132`). At the same time, its weakest clipped column sum falls to **$4.3266 \times 10^{-5} \approx 8.65 / N$** (only a few multiples of the single-column noise scale). Because column normalization rescales that weak column to unit weight alongside columns nearly $100\times$ stronger—shifting `down` to `0.452` (versus `0.864` on unnormalized $K_{\text{dens,raw}}^{(4)}$) while `W-NN` reaches `0.3556` (overlapping the $L = 8$ pure-noise range `[0.2741, 0.3809]`)—the resulting normalized `W-NN` and `DB` values cannot be uniquely attributed to cipher-intrinsic transport from normalized metrics alone.
* Similarly, in `Toy-SPN` at $R = 3$, $\|K_{\text{dens,raw}}^{(3)}\|_F$ drops to $8.2188 \times 10^{-5}$ ($\approx 4.1\times$ noise RMS, minimum column sum $1.3196 \times 10^{-5} \approx 2.64 / N$) and clipping alters the density matrix by `relFro_dens = 0.140460` (`down` shifting from `0.353` pre-clip to `0.399` post-clip). We do not assert that zero S-box structure remains at `Toy-SPN` $R = 3$; rather, weak-column amplification and finite-sample clipping distortion prevent unambiguous structural attribution from column-normalized `W-NN` (`0.2222`) or `DB` (`0.5030`).
* Furthermore, comparing `Toy-ARX` and `SPECK32` refutes any universal rule that bitwise rotations maintain large `DB`: `SPECK32` includes full ARX rotations ($\mathrm{ror}_{16}(\cdot, 7), \mathrm{rol}_{16}(\cdot, 2)$), yet its `DENS` `DB` decreases monotonically from `0.6818` ($R = 2$) to `0.3239` ($R = 3$) to **`0.0638`** ($R = 4$).

### 4.2 High-Amplitude Reference Conditions

Rather than imposing a post-hoc universal SNR cutoff across heterogeneous block sizes, we examine high-amplitude reference conditions by reporting their individual unnormalized amplitudes and clipping sensitivities directly:
1. **Monotonic `DB` reduction in `Pure-Carry` ($R = 1 \to 4$):** Without rotations, `Pure-Carry` remains in a high-amplitude, clipping-insensitive regime across all four rounds ($\|K_{\text{dens,raw}}\|_F \in [6.0002, 6.1609]$, $\approx 3.0 \times 10^5\times$ above $L = 8$ noise RMS; minimum column sum $\ge 1.0556$; `relFro_dens` $\le 3 \times 10^{-6}$). Within this tested regime, upward density decreases (`up`: `0.213 → 0.102 → 0.107 → 0.013`), `IPR` increases (`0.1828 → 0.4390`), and `DB` decreases monotonically (`0.6602 → 0.4600 → 0.1928 → 0.0569`), reaching nearly an order of magnitude below the $5$-trial $L = 8$ pure-noise range (`[0.5529, 1.3888]`).
2. **Downward density concentration and upward suppression in `SPECK32` ($R = 2 \to 4$) vs. `Toy-SPN` ($R = 1, 2$):** In `SPECK32` at $R = 2, 3, 4$, unnormalized amplitudes remain large ($\|K_{\text{dens,raw}}\|_F = 12.1142, 5.6216, 2.5321$, i.e., $8.95 \times 10^4\times$ to $4.28 \times 10^5\times$ above $L = 16$ noise RMS, with minimum column sums $5.5624, 1.4170, 0.1482$ and `relFro_dens` $\le 3 \times 10^{-6}$). At $R = 3, 4$, we observe `DENS` `down = 0.768, 0.779` (unnormalized $K_{\text{dens,raw}}$ downward fraction `0.812, 0.821`) and strong upward suppression `up = 0.074, 0.015` (contrasting with $L = 16$ pure noise `up = 0.243 ± 0.070` and with `Toy-SPN` $R = 1, 2$, where $\|K_{\text{dens,raw}}\|_F = 2.8057, 2.3799 \times 10^{-2}$ and `up = 0.433, 0.366`, `down = 0.488, 0.494`). Within these high-amplitude rounds, downward per-mode density concentration reflects 2-adic lower-bit preservation combined with rapid carry randomization of high-$j$ shells rather than noise clipping.

---

## 5. Numerical Validity, Threshold Sensitivity, and Failure of Semigroup Closure

### 5.1 Stochastic Matrix Integrity and $\varepsilon$-Threshold Insensitivity

Across all $15$ cipher/round conditions and both `TOT` and `DENS` modes (`paperB_audit_sensitivity_log.json`):
* **Zero degenerate columns & regularized column sums:** `num_zero_columns = 0` everywhere; $M$ is column-stochastic up to the `+1e-15` denominator regularization (`M_col_sum` $= 1.0$ to floating-point precision where column sums are $O(1)$, and $1 - O(10^{-11})$ on the smallest column $4.33 \times 10^{-5}$); the leading eigenvalue satisfies $\lambda_1 = 1.0 + 0.0i$ up to regularization with zero phase-aligned eigenvector imaginary part (`max|Im(v)| = 0.0`).
* **Positive spectral gap & stationary residual:** In `DENS`, $|\lambda_2| \in [0.0000, 0.7863]$ (spectral gap $1 - |\lambda_2| \in [0.2137, 1.0000]$), stationary residual $\|M\pi - \pi\|_2 \in [4.39 \times 10^{-17}, 1.38 \times 10^{-11}]$, and minimum stationary entry $\min_j \pi_j \ge 6.82 \times 10^{-5}$ (`SPECK32` $R = 4$ `DENS`; $\ge 1.53 \times 10^{-5}$ in `TOT`).
* **Zero $\varepsilon$-floor sensitivity:** Varying $\varepsilon \in \{10^{-15}, 10^{-12}, 10^{-9}, 10^{-6}\}$ in $\pi_s = \max(\pi, \varepsilon)$ clips **`0` entries** in every condition (since $\min \pi_j > 10^{-5} > 10^{-6}$), yielding maximum spread **`0.000000`** for both `W-NN` and `DB` across all four thresholds.
* **Agreement with archived baseline log:** An external comparison against the archived Validation B summary values (`results/raw/paperB_validationB_log.json`) found agreement at the stored numerical precision (`0.000000` maximum absolute difference across all $15$ conditions).

### 5.2 Failure of 1-Step Markov Semigroup Closure

Even in high-amplitude rounds where clipping distortion is $\le 3 \times 10^{-6}$, testing whether the round-$R$ normalized matrix equals the $R$-th power of the 1-round matrix, $M^{(R)} \stackrel{?}{=} (M^{(1)})^R$, reveals large discrepancies across all four systems.

#### Table 3: Semigroup Closure Relative Error $\lVert M^{(R)} - (M^{(1)})^R\rVert_F / \lVert M^{(R)}\rVert_F$ and Cosine Similarity

| Cipher | `DENS` Rel. Error ($R = 2, 3, 4$) | `TOT` Rel. Error ($R = 2, 3, 4$) | `DENS` Cosine Sim. ($R = 2, 3, 4$) | Implication |
| :--- | :---: | :---: | :---: | :--- |
| **Pure-Carry** | $0.5296,\; 0.5576,\; 0.6647$ | $0.5258,\; 0.7245,\; 0.8513$ | $0.8499,\; 0.8314,\; 0.7520$ | Partial qualitative alignment; 1-step Markov closure fails ($>52\%$ error) |
| **Toy-ARX** | $0.7248,\; 0.8249,\; 0.8217$ | $0.7332,\; 0.9313,\; 0.6516$ | $0.6990,\; 0.5714,\; 0.5755$ | Strong non-closure from $R = 2$ onward |
| **Toy-SPN** | $0.7314,\; 0.7770$ ($R = 2, 3$) | $0.3193,\; 0.3981$ ($R = 2, 3$) | $0.6820,\; 0.6320$ ($R = 2, 3$) | Strong non-closure in `DENS` |
| **SPECK32** | $0.4637,\; 0.8329,\; 0.9224$ | $0.3220,\; 0.6385,\; 1.0278$ | $0.8860,\; 0.5535,\; 0.3862$ | Breakdown by $R = 3, 4$ (compounded by rank-1 $M^{(1)} = J_{16}/16$) |

Table 3 demonstrates that $M^{(R)}$ **cannot** be interpreted as the $R$-step transition matrix of an autonomous Markov chain on $L$ dyadic states: coarse-graining $2^{2w}$ two-word differential states into $L$ single-window MSB shells discards the unobserved second word as well as intra-shell Walsh phases [7]. (Idealized asymmetric lattice hopping models [1] or autonomous non-equilibrium Markov jump processes [4] mentioned as heuristic analogies in exploratory notes satisfy semigroup closure by construction and therefore serve only as linear-algebraic reference examples [3] rather than dynamical models of multi-round ciphers; synthetic lattice scripts from exploratory notes were not re-executed in the present study.)

---

## 6. Related Work, Methodological Recommendations, and Limitations

### 6.1 Related Work and Positioning

Our analysis intersects three established areas while imposing strict finite-sample statistical controls:
1. **Differential Properties of Modular Addition, ARX, and SPN Primitives:** Exact differential probabilities of modular addition modulo $2^w$ are governed by carry chains moving from LSB toward MSB [2]. We compare an unrotated carry baseline (`Pure-Carry`), a 16-bit toy ARX construction (`Toy-ARX`), a 16-bit S-box/bit-permutation baseline (`Toy-SPN`, using the 4-bit PRESENT S-box structure [5]), and round-reduced `SPECK32` ($w = 16$) [6] through dyadic shells of the Boolean Fourier / Walsh–Hadamard transform [7].
2. **Non-Normal Operators and Detailed-Balance Diagnostics:** Non-Hermitian localization models [1], departure-from-normality and pseudospectral theory [3], and steady-state probability-current / detailed-balance formulations of irreversible Markov chains [4] assume access to an exact deterministic or autonomous generator. Our pure-noise counterexamples (Table 1) and second-moment bounds (Section 3.2) show that applying these operator summaries naively to nonnegativity-clipped, degree-of-freedom-scaled, column-normalized empirical Walsh matrices induces severe low-$j$ upward-triangle noise skew and erases $1/N$ amplitude attenuation, while Table 3 shows that coarse-grained round-$R$ cipher response matrices violate 1-step Markov semigroup closure.

### 6.2 Methodological Recommendations and Scope Boundaries

1. **Mandatory Null Controls and Per-Column Amplitude Reporting:** Any operator diagnostic computed on column-normalized, nonnegativity-clipped spectral matrices should be accompanied by matched-sample-size uniform noise controls, unnormalized Frobenius norms $\|K_{\text{dens,raw}}\|_F$, and minimum unnormalized column sums so that weak-column amplification is immediately visible.
2. **Unclipped Signed Diagnostics Near Thermalization:** Because unclipped $K_{\text{dens,raw}}$ has exact zero mean under uniform noise without $\max(0, \cdot)$ low-$j$ drift, directional asymmetries in low-amplitude rounds should be analyzed directly on unnormalized $K_{\text{dens,raw}}$ with multi-seed confidence intervals rather than on column-normalized $M_{\text{dens}}$.
3. **Scope of Probed Perturbations and Sample Size:** Our empirical matrices probe only $L$ single-bit input differences on one word and observe an $L$-bit output projection across $R \le 4$ rounds at a single sample size $N = 200{,}000$ (single deterministic seed pair per round for cipher runs, $5$ trials for uniform noise controls); multi-bit input differentials, larger-$N$ scaling laws, and multi-seed cipher variance are not established here.

---

## 7. Conclusion

1. **Analytically Established Results:** Under i.i.d. uniform random outputs on $\{0, 1\}^L$, we proved the exact empirical Walsh covariance $\mathrm{Cov}(\widehat{w}(m), \widehat{w}(m')) = \delta_{m,m'}/N$ ($m, m' \neq 0$), the exact unclipped variances $\mathrm{Var}(K_{\text{tot,raw}}(j, i)) = 2^j / N^2$ and $\mathrm{Var}(K_{\text{dens,raw}}(j, i)) = 2^{-j} / N^2$, the exact Frobenius second moment $\mathbb{E}\|K_{\text{dens,raw}}^{\text{noise}}\|_F^2 = L(2 - 2^{1-L}) / N^2$, and the exact Cauchy–Schwarz clipped bound $\mathbb{E}[\max(0, Z_{j,i})] \le \frac{2^{-j/2}}{2N}$, showing how degree-of-freedom division, nonnegativity clipping, and scale-erasing column normalization combine to bias low-$j$ rows under zero signal. We also showed analytically why `SPECK32` $R = 1$ yields the rank-1 uniform matrix $J_{16}/16$ rather than $I_{16}$.
2. **Empirically Observed and Verified Results:** Five-trial uniform noise controls at $N = 200{,}000$ demonstrated large spurious normalized metrics (`DENS down = 0.585 ± 0.051`, `W-NN = 0.3130 ± 0.0424`, `DB = 0.9521 ± 0.3483` up to `1.3888` at $L = 8$; `down = 0.694 ± 0.031`, `W-NN = 0.2968 ± 0.0566`, `DB = 0.8443 ± 0.4246` at $L = 16$), refuting standalone transport interpretations of elevated `W-NN` and `DB`. Across all $15$ cipher conditions, numerical checks verified zero degenerate columns, $\|M\pi - \pi\|_2 \le 1.38 \times 10^{-11}$, `0.000000` spread across $\varepsilon \in [10^{-15}, 10^{-6}]$, and failure of 1-step Markov semigroup closure (`0.4637–0.9224` `DENS` relative error). In high-amplitude, clipping-insensitive conditions, we observed monotonic `DB` reduction in `Pure-Carry` (`0.6602 → 0.0569`) and strong downward density concentration with *decreasing* `DB` in `SPECK32` $R = 2 \to 4$ (`down = 0.629 → 0.779`, `up = 0.267 → 0.015`, `DB = 0.6818 → 0.0638`).
3. **Unestablished and Retracted Claims:** Standalone attribution of `Toy-ARX` $R = 3, 4$ or `Toy-SPN` $R = 3$ normalized `W-NN` / `DB` values to cipher-intrinsic irreversible circulation is retracted due to weak-column amplification and clipping distortion; no universal law linking bitwise rotations to sustained high `DB` holds; and autonomous Markovian multi-round transport on coarse-grained dyadic shells remains unestablished.

---

## References

1. N. Hatano and D. R. Nelson, "Localization Transitions in Non-Hermitian Quantum Mechanics," *Physical Review Letters*, vol. 77, no. 3, pp. 570–573, 1996 (arXiv:cond-mat/9603165, DOI: 10.1103/PhysRevLett.77.570).
2. H. Lipmaa and S. Moriai, "Efficient Algorithms for Computing Differential Properties of Addition," in *Fast Software Encryption (FSE 2001)*, LNCS 2355, pp. 336–350, Springer, 2002 (IACR ePrint 2001/001).
3. L. N. Trefethen and M. Embree, *Spectra and Pseudospectra: The Behavior of Nonnormal Matrices and Operators*, Princeton University Press, 2005 (ISBN 978-0-691-11946-5).
4. R. K. P. Zia and B. Schmittmann, "Probability currents as principal characteristics in the statistical mechanics of non-equilibrium steady states," *Journal of Statistical Mechanics: Theory and Experiment*, vol. 2007, no. 07, P07012, 2007 (arXiv:cond-mat/0701763, DOI: 10.1088/1742-5468/2007/07/P07012).
5. A. Bogdanov, L. R. Knudsen, G. Leander, C. Paar, A. Poschmann, M. J. B. Robshaw, Y. Seurin, and C. Vikkelsoe, "PRESENT: An Ultra-Lightweight Block Cipher," in *Cryptographic Hardware and Embedded Systems (CHES 2007)*, LNCS 4727, pp. 450–466, Springer, 2007.
6. R. Beaulieu, D. Shors, J. Smith, S. Treatman-Clark, B. Weeks, and L. Wingers, "The SIMON and SPECK Families of Lightweight Block Ciphers," IACR Cryptology ePrint Archive, Paper 2013/404, 2013 (and *DAC 2015*).
7. R. O'Donnell, *Analysis of Boolean Functions*, Cambridge University Press, 2014 (DOI: 10.1017/CBO9781139814782; corrected edition arXiv:2105.10386).
