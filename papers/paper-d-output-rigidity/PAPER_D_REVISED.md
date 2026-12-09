# Post-Saturation Output-Margin Rigidity, Probabilistic Calibration Barriers, and Task-Dependent Feature Adaptation in Two-Layer ReLU Parity Transfer

**Status:** `TECHNICAL_TEXT_FROZEN | LITERATURE_AUDIT_COMPLETED_V1 | FULL_REPRODUCTION_NOT_COMPLETED`  
**Manuscript File:** `papers/paper-d-output-rigidity/PAPER_D_REVISED.md` (Technical Freeze Edition)  
**Primary Evidence Artifacts:** `results/audit_revisions/paperD_audit_revised_log.json`, `experiments/audit_revisions/val_d2_plus_audit_revised.py`  
**Supporting Baseline Artifacts:** `results/raw/paperD_validationD2_log.json`, `experiments/original_extracted/val_d2_causal.py`, `experiments/original_extracted/val_d2_plus_calibration.py`

---

## Abstract

After a neural classifier reaches a near-Bayes accuracy threshold on an initial noisy task, continued optimization substantially reorganizes both its output logits and hidden representations (**post-saturation consolidation**). Using a controlled 12-bit parity transfer benchmark where population cross-entropy and Kullback–Leibler (KL) divergence from the Bayes conditional predictor (population excess log loss) are evaluated exactly across all $2^{12} = 4{,}096$ input states (zero test-set sampling variance), we separate warm-start output-logit barriers from hidden-layer feature adaptation using two-sided $95\%$ Student-$t$ confidence intervals (`scipy.stats.t`).

First, in a **deconfounded noise-rate sweep** fixing downstream task noise at $\varepsilon_{\text{new}} = 0.15$ while varying source-task label noise across $\varepsilon_{\text{old}} \in \{0.05, 0.15, 0.30\}$ ($10$ independent seeds per level), continued source training (`CP2` $\to$ `CP4`) reduces source-task population excess log loss to $0.00182\text{–}0.00243$ and drives mean absolute output logits close to the analytical Bayes optimum $a(\varepsilon_{\text{old}}) = \log\frac{1-\varepsilon_{\text{old}}}{\varepsilon_{\text{old}}}$. Upon switching to a task with clean-label correlation $\gamma \in \{-1, 0\}$, observed initial population excess log losses at `CP4` match the exact analytical barrier $\mathrm{KL}_{\text{init}}(\varepsilon_{\text{old}}, \varepsilon_{\text{new}}, \gamma) = \frac{1+\gamma}{2} D_{\text{same}} + \frac{1-\gamma}{2} D_{\text{flip}}$ within $< 0.7\%$ relative difference across all six conditions. Under fixed $\varepsilon_{\text{new}} = 0.15$, cleaner source tasks ($\varepsilon_{\text{old}}: 0.30 \to 0.05$) exhibit $21.4\times$ larger post-saturation warm-start transfer penalty on `Conflicting` ($-0.0187 \to -0.3990$) and $9.0\times$ larger penalty on `Partial-Orth` ($-0.0220 \to -0.1972$), while direction-preserving head scaling (`Shrink`, $c = 0.05$) recovers $84.2\%\text{–}97.1\%$ of the head-reinitialization gain.

Second, within a $2 \times 2$ fixed-NTK explicit Euler numerical integration on a 256-point probe set ($\varepsilon = 0.15$, step-size halving sensitivity $< 0.05\%$), exact per-seed factorial decomposition $A - D = M + K + I$ demonstrates that initial logit shrinkage ($M > 0$) is the dominant source of transfer improvement within the **frozen-NTK linearized model**, whereas shrinking the body kernel alone ($K < 0$) slows adaptation, complemented by a positive nonlinear interaction ($I > 0$). Randomizing head direction at matched norm (`NormMatchedRand`) reduces initial mean $|z|$ ($1.7205 \to 0.7652$) while preserving $\mathrm{Tr}(K_{\text{body}})$ ($6243.9 \to 6970.7$, vs. $15.6$ under `Shrink`).

Third, a **25-independent-seed evaluation** of our operational finite-horizon Feature Adaptation Benefit ($\Delta\mathrm{FAB}$, comparing `FrozenReset` minus `FullReset` discrete mean excess loss from `CP2` to `CP4` at $\varepsilon = 0.15$, including held-out-seed replication across $20$ previously unused random seeds) demonstrates an opposing shift on the tested orthogonal parity tasks: consolidation increases $\mathrm{FAB}$ on the 3-bit-overlapping task `Partial-Orth` ($\Delta\mathrm{FAB} = +0.00769 \pm 0.00166$, $95\%$ CI $[+0.00603, +0.00935]$, $p = 1.16 \times 10^{-9}$; 20 previously unused seeds: $+0.00808$, $95\%$ CI $[+0.00608, +0.01007]$; sign test $25/0$) while decreasing $\mathrm{FAB}$ on the disjoint-support task `Disjoint-Orth` ($\Delta\mathrm{FAB} = -0.00776 \pm 0.00257$, $95\%$ CI $[-0.01033, -0.00519]$, $p = 1.95 \times 10^{-6}$; 20 previously unused seeds: $-0.00713$, $95\%$ CI $[-0.00976, -0.00451]$; sign test $3/22$), with paired between-task difference $D = +0.01545 \pm 0.00308$ ($95\%$ CI $[+0.01238, +0.01853]$, $p = 2.45 \times 10^{-10}$).

---

## 1. Introduction and Scope

Continual and transfer learning systems frequently fine-tune a network after it has already approached peak classification accuracy on a source task. Recent continual-learning and warm-start studies have examined how extended training affects downstream adaptability, discussing mechanisms such as warm-start degradation, primacy bias, readout-layer degeneration, feature rank or spectral contraction, and loss of plasticity [6, 7, 8, 9, 10, 11, 12, 13].

A central methodological challenge in diagnosing post-saturation transfer penalties is that three distinct effects co-occur when a consolidated checkpoint (`CP4`) is compared against an early near-threshold checkpoint (`CP2`):
1. **Probabilistic output-logit growth on the source task:** Under binary cross-entropy (BCE) with symmetric label noise $\varepsilon_{\text{old}} \in (0, 1/2)$, classification accuracy reaches its Bayes ceiling as soon as logits have the correct sign, whereas BCE loss continues to decrease until logits approach the finite Bayes-optimal magnitude $a(\varepsilon_{\text{old}}) = \log\frac{1-\varepsilon_{\text{old}}}{\varepsilon_{\text{old}}}$ (in contrast to unbounded margin growth on noiseless separable data [4], and distinct from post-saturation confidence miscalibration [2]).
2. **Readout-induced body-kernel scaling:** In a two-layer network $f(x) = w_2^\top \phi(W_1 x + b_1) + b_2$, scaling or reinitializing the readout weights $w_2$ alters initial output logits $z_0(x)$ and simultaneously modifies the first-layer (body) Neural Tangent Kernel [3, 5]; specifically, for fixed hidden parameters $(W_1, b_1)$ and fixed readout direction under uniform scaling $w_2 \to c w_2$, the body kernel scales quadratically as $K_{\text{body}}(c w_2) = c^2 K_{\text{body}}(w_2)$.
3. **Hidden-representation reorganization:** Continued optimization alters the hidden features $\Phi(x) = \phi(W_1 x + b_1)$ themselves (for instance, contracting empirical feature effective rank $R_\Phi$ [1, 7, 12]), which can alter downstream learning even after the readout head is completely reinitialized.

In this paper, we separate these three effects within an exact-population 12-bit parity benchmark (`ParityMLP`, width $256$, Adam $\mathrm{lr} = 4 \times 10^{-3}$). All primary statistical quantities in `results/audit_revisions/paperD_audit_revised_log.json` are reported with two-sided $95\%$ Student-$t$ confidence intervals ($t_{0.975, n-1} \cdot \mathrm{SE}$), deconfounded source-vs.-target noise sweeps, step-size-checked explicit Euler integrations, and 25-seed evaluation (including held-out-seed replication across $20$ previously unused random seeds) of the feature-adaptation contrast.

---

## 2. Exact-Population Benchmark and Statistical Protocol

### 2.1 Complete $2^{12}$ Hypercube Enumeration and Tasks

Let $\mathcal{X} = \{-1, +1\}^{12}$ ($|\mathcal{X}| = 4{,}096$). Every state $x \in \mathcal{X}$ is enumerated deterministically in GPU memory (`X_ALL`), eliminating finite-test-set sampling noise. Clean target functions $s_T \colon \mathcal{X} \to \{-1, +1\}$ are degree-4 parities:
* **Source task (`Old`):** $s_{\text{Old}}(x) = x_0 x_1 x_2 x_3$.
* **Partially shared orthogonal task (`Partial-Orth`):** $s_{\text{Partial-Orth}}(x) = x_0 x_1 x_2 x_4$ (shares $3$ of $4$ active bits with `Old`; exact population correlation $\gamma = \mathbb{E}_x[s_{\text{Old}}(x) s_{\text{Partial-Orth}}(x)] = 0$).
* **Disjoint-support orthogonal task (`Disjoint-Orth`):** $s_{\text{Disjoint-Orth}}(x) = x_4 x_5 x_6 x_7$ (shares $0$ active bits with `Old`; $\gamma = 0$).
* **Sign-inverted task (`Conflicting`):** $s_{\text{Conflicting}}(x) = -s_{\text{Old}}(x)$ ($\gamma = -1$).

For any task $T$ with symmetric label-flip noise $\varepsilon \in (0, 1/2)$, the true conditional probability is $q_{T,\varepsilon}(x) = \mathbb{P}(Y = 1 \mid X = x) = 1 - \varepsilon$ if $s_T(x) = +1$ and $\varepsilon$ if $s_T(x) = -1$. Given model logits $z(x) = f_\theta(x)$, the exact population BCE loss and exact **population excess log loss** (equivalently, **population KL divergence from the Bayes conditional predictor**) are
$$\mathcal{L}_{T,\varepsilon}(\theta) = \frac{1}{4096} \sum_{x \in \mathcal{X}} \Bigl[-q_{T,\varepsilon}(x)\log\sigma(z(x)) - \bigl(1 - q_{T,\varepsilon}(x)\bigr)\log\sigma(-z(x))\Bigr],$$
$$\mathrm{KL}_{T,\varepsilon}(\theta) = \mathcal{L}_{T,\varepsilon}(\theta) - h(\varepsilon) = \frac{1}{4096} \sum_{x \in \mathcal{X}} \mathrm{KL}\!\Bigl(\mathrm{Bern}\bigl(q_{T,\varepsilon}(x)\bigr) \,\Big\|\, \mathrm{Bern}\bigl(\sigma(z(x))\bigr)\Bigr) \ge 0,$$
where $h(\varepsilon) = -\varepsilon\log\varepsilon - (1-\varepsilon)\log(1-\varepsilon)$ is the Bayes-optimal cross-entropy floor (Bayes accuracy $1 - \varepsilon$). (Note that $\mathrm{KL}_{T,\varepsilon}(\theta)$ measures pointwise conditional probability divergence from $q_{T,\varepsilon}(x)$ rather than binned empirical reliability-diagram miscalibration.)

### 2.2 Architecture, Checkpoints (`CP2` vs. `CP4`), and Transfer Metric

We train a two-layer ReLU network `ParityMLP` ($d_{\text{in}} = 12$, hidden width $256$, scalar output with biases) on online minibatches of size $1{,}024$ drawn uniformly from $\mathcal{X}$ with noisy Bernoulli labels sampled from $q_{\text{Old},\varepsilon_{\text{old}}}$, using Adam ($\mathrm{lr} = 4 \times 10^{-3}$). Population metrics are evaluated every $10$ gradient steps:
* **Near-threshold checkpoint (`CP2`):** Operationally defined as the first 10-step evaluation $t_{\text{CP2}}$ at which exact population accuracy on `Old` reaches $(1 - \varepsilon_{\text{old}}) - 0.01$ ($1$ percentage point below the Bayes accuracy ceiling).
* **Consolidated checkpoint (`CP4`):** Exactly $t_{\text{CP4}} = t_{\text{CP2}} + 220$ steps of continued training on `Old` (`+200` steps in the supporting 6-intervention baseline `val_d2_causal.py`).

During downstream transfer to a target task $T$ with noise rate $\varepsilon_{\text{new}}$, we apply a readout intervention at step $0$, initialize a fresh Adam optimizer ($\mathrm{lr} = 4 \times 10^{-3}$), and train for $100$ steps (batch size $1{,}024$), recording exact population excess log loss $\mathrm{KL}_{T,\varepsilon_{\text{new}}}(\theta_t)$ at the $11$ discrete grid points $t \in \{0, 10, 20, \dots, 100\}$. Our transfer cost metric is the **discrete mean excess loss**:
$$\overline{\mathrm{KL}}_{0:100} := \frac{1}{11} \sum_{k=0}^{10} \mathrm{KL}_{T,\varepsilon_{\text{new}}}\bigl(\theta_{10k}\bigr)$$
(lower values indicate faster adaptation toward the Bayes floor). Defining performance score $S = -\overline{\mathrm{KL}}_{0:100}$, the consolidation transfer gain under intervention $\mathcal{I}$ is $\Delta_{\mathcal{I}} := S(\mathrm{CP4}, \mathcal{I}) - S(\mathrm{CP2}, \mathcal{I}) = -\bigl(\overline{\mathrm{KL}}_{0:100}(\mathrm{CP4}, \mathcal{I}) - \overline{\mathrm{KL}}_{0:100}(\mathrm{CP2}, \mathcal{I})\bigr)$, so $\Delta_{\text{Full}} < 0$ (where `Full` denotes unmodified warm-start `Original`) quantifies post-saturation negative transfer.

### 2.3 Statistical Reporting Convention

Every confidence interval in `paperD_audit_revised_log.json` is a two-sided $95\%$ Student-$t$ interval $\bar{x} \pm t_{0.975, n-1} \cdot (s / \sqrt{n})$ with sample standard deviation $s$ (`ddof=1`, under the standard independent Gaussian seed/paired-difference model), accompanied by degrees of freedom $\mathrm{df} = n - 1$, two-sided $t$-test $p$-values, and distribution-free exact two-sided binomial sign tests for the 25-seed $\Delta\mathrm{FAB}$ replication.

---

## 3. Generalized Initial KL Barrier and Deconfounded Noise-Rate Sweep (Part 1)

### 3.1 Analytical Generalized Initial KL Divergence Under Separate Source and Target Noise

Suppose a source predictor matches the exact Bayes conditional distribution on `Old` with noise rate $\varepsilon_{\text{old}} \in (0, 1/2)$, so its output logit is $z^*(x) = a \, s_{\text{Old}}(x)$ where $a = \log\frac{1 - \varepsilon_{\text{old}}}{\varepsilon_{\text{old}}} > 0$ and $\sigma(z^*(x)) = 1 - \varepsilon_{\text{old}}$ when $s_{\text{Old}}(x) = +1$ (and $\varepsilon_{\text{old}}$ when $s_{\text{Old}}(x) = -1$). When evaluated at step $0$ on a target task $T$ with noise rate $\varepsilon_{\text{new}} \in (0, 1/2)$ and clean-label correlation $\gamma = \frac{1}{4096}\sum_{x \in \mathcal{X}} s_{\text{Old}}(x) s_T(x) \in [-1, 1]$, a fraction $\frac{1+\gamma}{2}$ of states satisfy $s_T(x) = s_{\text{Old}}(x)$ and a fraction $\frac{1-\gamma}{2}$ satisfy $s_T(x) = -s_{\text{Old}}(x)$. By symmetry of binary KL divergence under simultaneous bit-flip, we establish analytically the exact initial population excess log loss
$$\mathrm{KL}_{\text{init}}(\varepsilon_{\text{old}}, \varepsilon_{\text{new}}, \gamma) = \frac{1 + \gamma}{2}\, D_{\text{same}}(\varepsilon_{\text{new}} \parallel \varepsilon_{\text{old}}) + \frac{1 - \gamma}{2}\, D_{\text{flip}}(\varepsilon_{\text{new}} \parallel \varepsilon_{\text{old}}),$$
where
$$D_{\text{same}}(\varepsilon_{\text{new}} \parallel \varepsilon_{\text{old}}) = (1 - \varepsilon_{\text{new}})\log\frac{1 - \varepsilon_{\text{new}}}{1 - \varepsilon_{\text{old}}} + \varepsilon_{\text{new}}\log\frac{\varepsilon_{\text{new}}}{\varepsilon_{\text{old}}},$$
$$D_{\text{flip}}(\varepsilon_{\text{new}} \parallel \varepsilon_{\text{old}}) = (1 - \varepsilon_{\text{new}})\log\frac{1 - \varepsilon_{\text{new}}}{\varepsilon_{\text{old}}} + \varepsilon_{\text{new}}\log\frac{\varepsilon_{\text{new}}}{1 - \varepsilon_{\text{old}}}.$$
Equivalently, substituting $\log(1 + e^{\pm a}) = \pm \frac{a}{2} + \log(2\cosh(a/2))$ expresses the same barrier directly in terms of the source logit magnitude $a$:
$$\mathrm{KL}_{\text{init}}(a, \varepsilon_{\text{new}}, \gamma) = \log\bigl(2\cosh(a/2)\bigr) - \frac{(1 - 2\varepsilon_{\text{new}})\gamma a}{2} - h(\varepsilon_{\text{new}}).$$
In the special case $\varepsilon_{\text{old}} = \varepsilon_{\text{new}} = \varepsilon$, $D_{\text{same}} = 0$ and $D_{\text{flip}} = (1 - 2\varepsilon)\log\frac{1-\varepsilon}{\varepsilon}$, recovering $\mathrm{KL}_{\text{init}} = \frac{1-\gamma}{2}(1 - 2\varepsilon)\log\frac{1-\varepsilon}{\varepsilon}$. Fixing $\varepsilon_{\text{new}}$ while varying $\varepsilon_{\text{old}}$ prevents confounding source logit scale with changes in target-task label noise and target entropy $h(\varepsilon_{\text{new}})$.

### 3.2 Primary Deconfounded Sweep: Fixed $\varepsilon_{\text{new}} = 0.15$, Varying $\varepsilon_{\text{old}} \in \{0.05, 0.15, 0.30\}$ ($10$ Seeds)

Table 1 reports the primary deconfounded sweep (`Part 1A` in `paperD_audit_revised_log.json`, $n = 10$ independent seeds per $\varepsilon_{\text{old}}$, $\mathrm{df} = 9, t_{0.975,9} = 2.2622$). Here `Shrink` scales $(w_2, b_2) \leftarrow 0.05\,(w_2, b_2)$, `HeadReInit` initializes $w_2 \sim \mathcal{U}(-1/\sqrt{256}, 1/\sqrt{256})$ with $b_2 = 0$, interaction gains are $\mathrm{Inter}_{\text{Reset}} = \Delta_{\text{Reset}} - \Delta_{\text{Full}}$ and $\mathrm{Inter}_{\text{Shrink}} = \Delta_{\text{Shrink}} - \Delta_{\text{Full}}$, and per-seed shrinkage recovery ratio is $R_{\text{rec}} = \mathrm{Inter}_{\text{Shrink}} / \mathrm{Inter}_{\text{Reset}} \times 100\%$.

#### Table 1: Deconfounded Source-Noise Sweep at Fixed Target Noise $\varepsilon_{\text{new}} = 0.15$ ($n = 10$ Seeds, Mean $\pm$ $95\%$ Student-$t$ CI)

| $\varepsilon_{\text{old}}$ ($\varepsilon_{\text{new}}=0.15$) | Theory $a(\varepsilon_{\text{old}})$ | Obs `CP4` $\mathbb{E}\lvert z\rvert$ | Source Excess KL (`CP2` $\to$ `CP4`) | `CP4` Init KL `Conflicting` (Obs vs. Theory) | `CP4` Init KL `Partial-Orth` (Obs vs. Theory) | $\Delta_{\text{Full}}$ (`Conflicting` / `Partial-Orth`) | Shrink Recovery $R_{\text{rec}}$ (`Conflicting` / `Partial-Orth`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$0.05$** | $2.9444$ | $2.9533 \pm 0.0173$ | $0.2902 \to 0.00182$ | $2.1402 \pm 0.0139$ vs. $2.1314$ ($0.42\%$) | $1.1060 \pm 0.0083$ vs. $1.1008$ ($0.47\%$) | $-0.3990 \pm 0.0157$ / $-0.1972 \pm 0.0059$ | $97.10\% \pm 0.32\%$ / $92.81\% \pm 2.35\%$ |
| **$0.15$** | $1.7346$ | $1.7352 \pm 0.0147$ | $0.1485 \to 0.00236$ | $1.2170 \pm 0.0104$ vs. $1.2142$ ($0.23\%$) | $0.6098 \pm 0.0052$ vs. $0.6071$ ($0.44\%$) | $-0.1548 \pm 0.0122$ / $-0.0854 \pm 0.0051$ | $95.58\% \pm 0.45\%$ / $85.99\% \pm 3.78\%$ |
| **$0.30$** | $0.8473$ | $0.8352 \pm 0.0078$ | $0.0305 \to 0.00243$ | $0.6499 \pm 0.0044$ vs. $0.6542$ ($0.65\%$) | $0.3583 \pm 0.0018$ vs. $0.3576$ ($0.20\%$) | $-0.0187 \pm 0.0059$ / $-0.0220 \pm 0.0056$ | $87.59\% \pm 3.14\%$ / $84.18\% \pm 12.31\%$ |

*(Reference matched-noise sweep `Part 1B`, $\varepsilon_{\text{old}} = \varepsilon_{\text{new}} \in \{0.05, 0.15, 0.30\}$, $n = 5$ seeds, $\mathrm{df} = 4$: `Conflicting` $\Delta_{\text{Full}}$ is $-0.4385 \pm 0.0268$, $-0.1545 \pm 0.0268$, $-0.0265 \pm 0.0071$; `Partial-Orth` $\Delta_{\text{Full}}$ is $-0.2196 \pm 0.0302$, $-0.0765 \pm 0.0163$, $-0.0160 \pm 0.0035$.)*

Three empirical conclusions follow within the tested parity setting from Table 1:
1. **Transfer Resistance Despite Improved Source-Task Probabilistic Fit:** From `CP2` to `CP4`, source-task population excess log loss decreases by $12\times\text{–}159\times$ to $0.00182\text{–}0.00243$ (a close finite-step approach to the Bayes conditional predictor, rather than exact zero divergence), and mean $|z|$ approaches $a(\varepsilon_{\text{old}})$ closely. Across all six `(eps_old, task)` conditions, observed `CP4` initial population excess log loss agrees with $\mathrm{KL}_{\text{init}}(\varepsilon_{\text{old}}, 0.15, \gamma)$ within $0.20\%\text{–}0.65\%$. This demonstrates within the tested parity setting that degradation of source-task accuracy or probabilistic fit is **not** a necessary condition for warm-start transfer resistance (**Calibration–Adaptability Trade-Off**).
2. **Deconfounded Magnification Across Source Noise Rates (and Its Observational Scope):** With the downstream task held fixed at $\varepsilon_{\text{new}} = 0.15$, lowering source label noise from $\varepsilon_{\text{old}} = 0.30$ to $\varepsilon_{\text{old}} = 0.05$ increases warm-start negative transfer $-\Delta_{\text{Full}}$ by **$21.4\times$** ($21.36\times$, from $0.0187$ to $0.3990$) on `Conflicting` and by **$9.0\times$** ($8.98\times$, from $0.0220$ to $0.1972$) on `Partial-Orth`. Because varying $\varepsilon_{\text{old}}$ also alters the source optimization trajectory and hidden features (probe feature rank $R_\Phi$ at `CP4` is $18.89 \pm 0.44$ at $\varepsilon_{\text{old}} = 0.05$, $21.18 \pm 0.56$ at $\varepsilon_{\text{old}} = 0.15$, and $24.54 \pm 0.45$ at $\varepsilon_{\text{old}} = 0.30$), this magnification across $\varepsilon_{\text{old}}$ is an observational regime comparison rather than a single-variable causal intervention on logit scale alone; within-checkpoint isolation is provided by the readout interventions of Section 4.
3. **Observed Range of Shrinkage Recovery ($84\%\text{–}97\%$):** Direction-preserving `Shrink` ($c = 0.05$) recovers between **$84.18\%$** (`Partial-Orth` at $\varepsilon_{\text{old}} = 0.30$, $95\%$ CI $[71.88\%, 96.49\%]$) and **$97.10\%$** (`Conflicting` at $\varepsilon_{\text{old}} = 0.05$, $95\%$ CI $[96.78\%, 97.42\%]$) of the `HeadReInit` interaction gain (`85.99%`, $95\%$ CI $[82.21\%, 89.77\%]$ on `Partial-Orth` at $\varepsilon_{\text{old}} = 0.15$).

---

## 4. $2 \times 2$ Fixed-NTK Explicit Euler Decomposition and Readout Interventions (Part 2)

### 4.1 Explicit Euler Integration on the 256-Point Probe Set and Step-Size Sensitivity

At a fixed checkpoint `CP4`, scaling $(w_2, b_2) \to c(w_2, b_2)$ ($c = 0.05$) simultaneously scales initial logits $z_0 \to c z_0$ and scales the first-layer body NTK $K_{\text{body}}(c w_2) = c^2 K_{\text{body}}(w_2)$ while leaving $K_{\text{head}} = \Phi \Phi^\top + 1$ unchanged. To separate these two factors within a frozen-NTK linearized model, we extract $(z_0, K_{\text{head}}, K_{\text{body}})$ at `CP4` ($\varepsilon = 0.15$, $n = 5$ seeds, $\mathrm{df} = 4, t_{0.975,4} = 2.7764$) on the fixed 256-point probe subset `X_PROBE` and integrate $\frac{dz}{dt} = -K\bigl(\sigma(z) - q_{\text{probe}}\bigr)$ via **explicit Euler numerical integration** with step size $\Delta t = 0.8 / \lambda_{\max}(K_{\text{head}} + K_{\text{body}})$ for $N_{\text{steps}} = 200$ steps, recording discrete mean excess loss across steps $0, \dots, 200$ for the four combinations:
* $A$ (`Orig`): $(z_0,\; K_{\text{head}} + K_{\text{body}})$;
* $B$ (`PureMargin`): $(c z_0,\; K_{\text{head}} + K_{\text{body}})$;
* $C$ (`PureKernel`): $(z_0,\; K_{\text{head}} + c^2 K_{\text{body}})$;
* $D$ (`BothShrink`): $(c z_0,\; K_{\text{head}} + c^2 K_{\text{body}})$.

**Step-size halving check ($\Delta t$ vs. $\Delta t / 2$):** Re-integrating over the same horizon $T = 200\,\Delta t$ with halved step size $\Delta t / 2$ ($400$ steps) yields a maximum absolute difference across $A, B, C, D$ and all $5$ seeds of $0.000169$ (**$0.0484\%$** maximum relative difference; $0.000527$ on the matched 201-point subgrid) for `Conflicting`, and $0.000060$ (**$0.0178\%$** maximum relative difference; $0.000182$ on the matched subgrid) for `Partial-Orth`. The observed sensitivity to step-size halving was small relative to the factorial effect sizes.

### 4.2 Exact Three-Term Factorial Identity $A - D = M + K + I$

For every seed, total discrete-mean-excess-loss reduction $A - D$ decomposes identically into three additive components:
$$A - D = M + K + I, \qquad M := A - B, \qquad K := A - C, \qquad I := (A - D) - M - K = B + C - A - D,$$
where $M$ is the pure initial-margin reduction effect at full kernel, $K$ is the pure body-kernel shrinkage effect at unshrunk initial logits, and $I$ is the nonlinear $2 \times 2$ interaction.

#### Table 2: $2 \times 2$ Fixed-NTK Explicit Euler Decomposition on 256-Point Probe Set ($\varepsilon = 0.15$ at `CP4`, $n = 5$ Seeds, Mean $\pm$ $95\%$ Student-$t$ CI)

| Quantity (Discrete Mean Excess Loss) | `Conflicting` (Mean $\pm$ $95\%$ $t$-CI) | `Conflicting` $95\%$ Interval | `Partial-Orth` (Mean $\pm$ $95\%$ $t$-CI) | `Partial-Orth` $95\%$ Interval |
| :--- | :---: | :---: | :---: | :---: |
| $A$: `Orig` $(z_0, K_{\text{full}})$ | $0.38189 \pm 0.02246$ | $[0.35943, 0.40435]$ | $0.35329 \pm 0.01027$ | $[0.34302, 0.36357]$ |
| $B$: `PureMargin` $(c z_0, K_{\text{full}})$ | $0.09875 \pm 0.00448$ | $[0.09427, 0.10323]$ | $0.22666 \pm 0.00235$ | $[0.22430, 0.22901]$ |
| $C$: `PureKernel` $(z_0, K_c)$ | $0.46217 \pm 0.02240$ | $[0.43977, 0.48457]$ | $0.40338 \pm 0.00946$ | $[0.39392, 0.41285]$ |
| $D$: `BothShrink` $(c z_0, K_c)$ | $0.11895 \pm 0.00420$ | $[0.11475, 0.12315]$ | $0.24932 \pm 0.00159$ | $[0.24773, 0.25091]$ |
| **Total Gain** $A - D$ | $+0.26294 \pm 0.01833$ | $[+0.24462, +0.28127]$ | $+0.10397 \pm 0.00899$ | $[+0.09498, +0.11296]$ |
| **Pure Margin Effect** $M = A - B$ | **$+0.28314 \pm 0.01801$** | $[+0.26513, +0.30115]$ | **$+0.12663 \pm 0.00861$** | $[+0.11802, +0.13524]$ |
| **Pure Kernel Effect** $K = A - C$ | **$-0.08028 \pm 0.00381$** | $[-0.08409, -0.07646]$ | **$-0.05009 \pm 0.00386$** | $[-0.05395, -0.04623]$ |
| **Nonlinear Interaction** $I = B + C - A - D$ | **$+0.06008 \pm 0.00301$** | $[+0.05707, +0.06309]$ | **$+0.02743 \pm 0.00201$** | $[+0.02542, +0.02944]$ |

Table 2 explains algebraically why $M / (A - D)$ exceeds $100\%$ ($107.71\% \pm 0.80\%$ on `Conflicting`, $121.92\% \pm 3.49\%$ on `Partial-Orth`): $M > 0$, $K < 0$, and $I > 0$ carry opposing signs. **Within this $2 \times 2$ frozen-NTK factorial model, initial logit-margin shrinkage ($M > 0$) is the dominant source of transfer improvement, whereas attenuating $K_{\text{body}}$ alone ($K < 0$) degrades adaptation speed, partially offset by a positive interaction ($I > 0$) when both are shrunk together.**

### 4.3 `NormMatchedRand` Diagnostic and Six-Intervention Context

Direct evaluation at `CP4` ($\varepsilon = 0.15$, $n = 5$ seeds, $95\%$ $t$-CI) clarifies why `NormMatchedRand` (replacing $w_2$ by a random vector of identical norm $\|w_2\|_2$ and setting $b_2 = 0$) avoids warm-start stalling:
* `Original`: initial population $\mathbb{E}|z| = 1.7205 \pm 0.0135$, probe $\mathrm{Tr}(K_{\text{body}}) = 6243.9 \pm 434.6$;
* `Shrink` ($c = 0.05$): initial $\mathbb{E}|z| = 0.0860 \pm 0.0007$, probe $\mathrm{Tr}(K_{\text{body}}) = 15.6 \pm 1.1$ ($0.25\%$ of `Original`);
* `NormMatchedRand`: initial $\mathbb{E}|z| = 0.7652 \pm 0.1983$, probe $\mathrm{Tr}(K_{\text{body}}) = 6970.7 \pm 502.2$ ($111.6\%$ of `Original`).

Breaking coherent alignment between $w_2$ and the consolidated source feature direction reduces initial $|z|$ by more than half while preserving full body-kernel trace (consistent with the supporting 10-seed log `paperD_validationD2_log.json`, where at `CP4` `Partial-Orth` mean excess loss is $0.2382$ for `Original`, $0.1502$ for `Shrink`, $0.1490$ for `NormMatchedRand`, $0.1513$ for `ZeroHead`, and $0.1405$ for `HeadReInit`; note that stored CIs in that earlier 10-seed file used $1.96 \cdot \mathrm{SE}$ rather than $t_{0.975,9} = 2.2622 \cdot \mathrm{SE}$).

---

## 5. 25-Seed Evaluation of Task-Dependent Feature Adaptation ($\Delta\mathrm{FAB}$, Part 3)

### 5.1 Operational Definition of $\mathrm{FAB}$ and $\Delta\mathrm{FAB}$

To measure how post-saturation consolidation (`CP2` $\to$ `CP4` at $\varepsilon = 0.15$) alters hidden-layer adaptability *after* removing warm-start readout logits, we compare two matched head-reset protocols initialized with identical readout parameters on each seed (`val_d2_plus_audit_revised.py`):
* **`FrozenReset`:** Reinitialize readout weights $w_2 \sim \mathcal{U}(-1/\sqrt{256}, 1/\sqrt{256})$ and set readout bias $b_2 = 0$ (zero initialization), freeze first-layer parameters $(W_1, b_1)$, and train only $(w_2, b_2)$ with Adam ($\mathrm{lr} = 4 \times 10^{-3}$) for $100$ steps.
* **`FullReset` (`HeadReInit`):** Apply the identical initialization $w_2 \sim \mathcal{U}(-1/\sqrt{256}, 1/\sqrt{256})$ and $b_2 = 0$, and train all parameters $(W_1, b_1, w_2, b_2)$ with Adam ($\mathrm{lr} = 4 \times 10^{-3}$) for $100$ steps.

We define the operational finite-horizon **Feature Adaptation Benefit** at checkpoint $\mathrm{CP} \in \{\mathrm{CP2}, \mathrm{CP4}\}$ and its consolidation shift as
$$\mathrm{FAB}(\mathrm{CP}) := \overline{\mathrm{KL}}_{0:100}(\mathrm{CP}, \mathrm{FrozenReset}) - \overline{\mathrm{KL}}_{0:100}(\mathrm{CP}, \mathrm{FullReset}), \qquad \Delta\mathrm{FAB} := \mathrm{FAB}(\mathrm{CP4}) - \mathrm{FAB}(\mathrm{CP2}).$$
Because lower $\overline{\mathrm{KL}}_{0:100}$ is better, $\mathrm{FAB}(\mathrm{CP}) > 0$ quantifies how much 100-step excess loss is reduced by allowing first-layer gradient updates relative to linear readout training on frozen features.

### 5.2 25-Seed Results, Held-Out-Seed Replication ($20$ New Seeds), and `FrozenReset` Shifts

In our initial 5-seed exploratory run (seeds $0\text{–}4$, $\mathrm{df} = 4, t_{\text{crit}} = 2.7764$), `Disjoint-Orth` yielded $\Delta\mathrm{FAB} = -0.01026 \pm 0.01068$ ($95\%$ Student-$t$ CI $[-0.02093, +0.00042]$, $p = 0.0560$), crossing zero under Student-$t$ intervals. We therefore executed a held-out-seed replication under the identical task protocol across $20$ previously unused random seeds (seeds $5\text{–}24$), providing $n = 25$ independent seeds in total (`Part 3` in `paperD_audit_revised_log.json`). Table 3 reports all $25$ seeds, the $20$ previously unused seeds alone, two-sided exact binomial sign tests, and the paired between-task contrast $D_i = \Delta\mathrm{FAB}_i(\text{Partial-Orth}) - \Delta\mathrm{FAB}_i(\text{Disjoint-Orth})$.

#### Table 3: 25-Seed Evaluation and 20-Held-Out-Seed Replication of $\mathrm{FAB}$ and $\Delta\mathrm{FAB}$ at $\varepsilon = 0.15$ (Two-Sided $95\%$ Student-$t$ CIs)

| Metric / Subset | `Partial-Orth` ($3$ Shared Bits, $\gamma = 0$) | `Disjoint-Orth` ($0$ Shared Bits, $\gamma = 0$) | Paired Contrast $D = \text{Partial} - \text{Disjoint}$ |
| :--- | :---: | :---: | :---: |
| **`FrozenReset` `CP2` ($n=25$)** | $0.269510 \pm 0.000520$ | $0.271380 \pm 0.000265$ | — |
| **`FrozenReset` `CP4` ($n=25$)** | $0.270175 \pm 0.000534$ | $0.271943 \pm 0.000324$ | — |
| **`FrozenReset` Shift (`CP4` $-$ `CP2`, $n=25$)** | $+0.000665 \pm 0.000341$ ($[+0.000324, +0.001006]$, $p = 4.98 \times 10^{-4}$) | $+0.000563 \pm 0.000187$ ($[+0.000376, +0.000750]$, $p = 1.97 \times 10^{-6}$) | — |
| **`FullReset` `CP2` ($n=25$)** | $0.147658 \pm 0.002754$ | $0.185068 \pm 0.003321$ | — |
| **`FullReset` `CP4` ($n=25$)** | $0.140629 \pm 0.002659$ | $0.193390 \pm 0.004118$ | — |
| **`FullReset` Shift (`CP4` $-$ `CP2`, $n=25$)** | **$-0.007029 \pm 0.001722$** ($[-0.008752, -0.005307]$, $p = 1.25 \times 10^{-8}$) | **$+0.008322 \pm 0.002686$** ($[+0.005636, +0.011007]$, $p = 1.30 \times 10^{-6}$) | — |
| **`FAB(CP2)` ($n=25$)** | $+0.121851 \pm 0.002407$ | $+0.086312 \pm 0.003239$ | — |
| **`FAB(CP4)` ($n=25$)** | $+0.129546 \pm 0.002289$ | $+0.078553 \pm 0.004017$ | — |
| **$\Delta\mathrm{FAB}$ — All 25 Seeds ($\mathrm{df}=24, t_{\text{crit}}=2.0639$)** | **$+0.00769 \pm 0.00166$** ($95\%$ CI $[+0.00603, +0.00935]$, $t = +9.565, p = 1.16 \times 10^{-9}$) | **$-0.00776 \pm 0.00257$** ($95\%$ CI $[-0.01033, -0.00519]$, $t = -6.228, p = 1.95 \times 10^{-6}$) | **$+0.01545 \pm 0.00308$** ($95\%$ CI $[+0.01238, +0.01853]$, $t = +10.361, p = 2.45 \times 10^{-10}$) |
| **$\Delta\mathrm{FAB}$ — 20 Held-Out Seeds ($\mathrm{df}=19, t_{\text{crit}}=2.0930$)** | **$+0.00808 \pm 0.00199$** ($95\%$ CI $[+0.00608, +0.01007]$, $t = +8.490, p = 6.86 \times 10^{-8}$) | **$-0.00713 \pm 0.00262$** ($95\%$ CI $[-0.00976, -0.00451]$, $t = -5.695, p = 1.72 \times 10^{-5}$) | **$+0.01521 \pm 0.00345$** ($95\%$ CI $[+0.01177, +0.01866]$, $t = +9.241, p = 1.85 \times 10^{-8}$) |
| **Exact Two-Sided Sign Test (Pos / Neg)** | **$25 / 0$** ($p = 5.96 \times 10^{-8}$); held-out 20: $20 / 0$ ($p = 1.91 \times 10^{-6}$) | **$3 / 22$** ($p = 1.57 \times 10^{-4}$); held-out 20: $2 / 18$ ($p = 4.02 \times 10^{-4}$) | **$25 / 0$** ($p = 5.96 \times 10^{-8}$); held-out 20: $20 / 0$ ($p = 1.91 \times 10^{-6}$) |

*(Note: Unrounded 6-decimal 25-seed means in `paperD_audit_revised_log.json` are $\Delta\mathrm{FAB} = +0.007695 \pm 0.001660$ for `Partial-Orth`, $-0.007759 \pm 0.002571$ for `Disjoint-Orth`, and `FullReset` shift $-0.007029$ [difference of rounded means $-0.007029$, raw difference mean $-0.007030$]; probe effective rank $R_\Phi$ across the same 25 seeds contracts from $26.71 \pm 0.31$ at `CP2` to $21.35 \pm 0.29$ at `CP4`, $\Delta R_\Phi = -5.36 \pm 0.29$, $95\%$ CI $[-5.65, -5.07]$, $p = 4.04 \times 10^{-23}$.)*

Two quantitative observations in Table 3 clarify the underlying components:
1. **Small Non-Zero Degradation in `FrozenReset`:** Across $25$ seeds, `FrozenReset` is not strictly flat from `CP2` to `CP4`; it exhibits a small excess-loss increase of $+0.000665$ on `Partial-Orth` and $+0.000563$ on `Disjoint-Orth` (both $95\%$ CIs exclude $0$, hovering near the zero-logit reference $\log 2 - h(0.15) = 0.270438$).
2. **`FullReset` Dominates the Opposite-Sign Shift on the Tested Tasks:** The `FullReset` shifts from `CP2` to `CP4`—an improvement of $-0.007029$ on `Partial-Orth` versus a degradation of $+0.008322$ on `Disjoint-Orth`—are an order of magnitude larger than the `FrozenReset` shifts ($10.6\times$ and $14.8\times$) and opposite in sign. Thus, on the tested partially overlapping and disjoint parity tasks, the opposing signs of $\Delta\mathrm{FAB}$ arise primarily from opposite shifts in `FullReset` adaptation speed when hidden weights are updated. Meanwhile, in absolute magnitude at $\varepsilon = 0.15$, the warm-start readout penalty removed by resetting or shrinking the head ($\mathrm{Inter}_{\text{Reset}} = +0.0935$ on `Partial-Orth` in Table 1; $+0.0675$ on `Disjoint-Orth` in `paperD_validationD2_log.json`) remains roughly an order of magnitude larger than these hidden-layer `FullReset` shifts ($\approx 0.007\text{–}0.008$).

---

## 6. Related Work and Positioning

We position our findings relative to four lines of continual-learning, representation-rank, calibration, and linearized-dynamics literature:
1. **Warm-Start Readout Resistance, Plasticity Loss, and Head Resetting:** Prior studies of warm-starting and continual learning have analyzed parameter shrink-and-perturb [6], primacy bias and periodic layer resets [8], optimization and representation mechanisms of plasticity loss [9, 10, 11], and unified learning-dynamics analyses of readout degeneration and partial recovery via readout resetting [13]. Complementing Ren et al. [13]—rather than contradicting readout-degeneration accounts in settings where source performance or representations deteriorate—our controlled noisy parity experiments show that severe warm-start output-margin transfer resistance also arises while source-task probabilistic fit is actively **improving** toward the exact Bayes conditional predictor ($a(\varepsilon_{\text{old}}) = \log\frac{1-\varepsilon_{\text{old}}}{\varepsilon_{\text{old}}}$), demonstrating that degraded source-task accuracy or probabilistic fit is not a prerequisite for readout-level transfer barriers.
2. **Effective Rank, Spectral Collapse, and Task-Dependent Feature Adaptation:** Spectral and effective-dimensionality diagnostics based on singular-value entropy [1] have been widely linked to implicit under-parameterization and capacity loss in deep reinforcement and continual learning [7, 10, 12]. While we likewise observe consistent contraction of probe hidden-feature effective rank [1] from `CP2` to `CP4` ($R_\Phi: 26.71 \to 21.35$, $\Delta R_\Phi = -5.36$) alongside slower `FullReset` adaptation on the disjoint-support task `Disjoint-Orth` ($\Delta\mathrm{FAB} = -0.00776$), the **same** consolidated checkpoints exhibit faster `FullReset` adaptation on the 3-bit-overlapping task `Partial-Orth` ($\Delta\mathrm{FAB} = +0.00769$). Thus, scalar effective-rank contraction alone does not uniquely determine the sign of finite-horizon downstream feature adaptation across differing source–target support overlaps.
3. **Probabilistic Calibration vs. Margin Growth Under Label Noise:** In overparameterized networks trained on noiseless separable data, cross-entropy minimization drives logit norms to infinity along max-margin directions [4], frequently producing overconfident miscalibration on finite datasets [2]. By contrast, under symmetric population label noise $\varepsilon_{\text{old}} \in (0, 1/2)$, exact conditional probability calibration to $1 - \varepsilon_{\text{old}}$ pins the population BCE minimizer at the finite logit magnitude $a(\varepsilon_{\text{old}})$, yielding our closed-form initial excess-loss barrier $\mathrm{KL}_{\text{init}}(\varepsilon_{\text{old}}, \varepsilon_{\text{new}}, \gamma)$ upon task switch without source miscalibration.
4. **Frozen-NTK Linearized Factorial Decomposition:** Neural Tangent Kernel theory and linearized wide-network dynamics [3, 5] govern local output evolution around a reference parameter state via $\frac{dz}{dt} = -K(\sigma(z) - q)$. We use a fixed-checkpoint $2 \times 2$ frozen-NTK explicit Euler integration strictly as a controlled local diagnostic at `CP4` to separate initial logit scale ($z_0 \to c z_0$) from quadratic readout-induced body-kernel attenuation ($K_{\text{body}}(c w_2) = c^2 K_{\text{body}}(w_2)$).

---

## 7. Limitations and Scope Boundaries

1. **Operational Finite-Horizon Nature of $\mathrm{FAB}$ and $\Delta\mathrm{FAB}$:** $\mathrm{FAB}$ and $\Delta\mathrm{FAB}$ are operational finite-budget metrics specific to two-layer width-256 ReLU `ParityMLP`, fresh Adam optimization ($\mathrm{lr} = 4 \times 10^{-3}$, batch size $1{,}024$, $100$ steps), uniform readout weight reinitialization $\mathcal{U}(-1/\sqrt{256}, 1/\sqrt{256})$ with zero bias $b_2 = 0$, and first-layer freezing.
2. **Operational Definition of `CP2` and Scope of Saved Checkpoint Fields:** `CP2` is defined operationally by a discrete 10-step threshold rule (`old_acc >= (1 - eps_old) - 0.01`) rather than true gradient stationarity. While `train_old_task_checkpoints` verifies this accuracy threshold at runtime, the flattened `per_seed_raw_records` table saved in `paperD_audit_revised_log.json` archives `cp_step`, `old_kl`, `mean_abs_logit`, and `R_Phi` at `CP2`/`CP4` without persisting the scalar `old_acc` column in each transfer row (supporting `old_acc` summaries at $\varepsilon = 0.15$ appear in `paperD_validationD2_log.json`: `84.95%` at `CP2`, `85.00%` at `CP4`).
3. **Non-Equivalence Between $R_\Phi$ Contraction and Causal Plasticity Loss:** Here $R_\Phi$ measures the exponential Shannon entropy of squared singular values of the column-centered $256 \times 256$ probe activation matrix. Because identical checkpoints with $\Delta R_\Phi = -5.36$ yield $\Delta\mathrm{FAB} > 0$ on `Partial-Orth` and $\Delta\mathrm{FAB} < 0$ on `Disjoint-Orth`, scalar effective-rank contraction alone does not determine the sign of downstream adaptation change, and a direct causal link between $\Delta R_\Phi < 0$ and the `Disjoint-Orth` slowdown remains unestablished.
4. **Observational $\varepsilon_{\text{old}}$ Sweep vs. Frozen-NTK Linearization:** Varying $\varepsilon_{\text{old}}$ at fixed $\varepsilon_{\text{new}} = 0.15$ eliminates target-noise confounding but modifies hidden representations alongside output logits. Conversely, the $2 \times 2$ explicit Euler factorial decomposition isolates $z_0$ versus $K_{\text{body}}$ at fixed `CP4`, but only within a frozen-NTK 256-probe gradient-flow approximation rather than full stochastic Adam training.
5. **Tested Task Scope:** Our experiments test two specific $L^2$-orthogonal degree-4 parity targets (`Partial-Orth` with $3$ shared bits and `Disjoint-Orth` with $0$ shared bits) plus sign-inverted `Conflicting` on 12-bit inputs ($4{,}096$ states); generalization across arbitrary variable-overlap ratios, deeper architectures, or natural datasets is not established here.

---

## 8. Conclusion

1. **Analytically Established Results:** For a Bayes-optimal source predictor with noise rate $\varepsilon_{\text{old}} \in (0, 1/2)$ and logit magnitude $a = \log\frac{1-\varepsilon_{\text{old}}}{\varepsilon_{\text{old}}}$ evaluated on a target task with noise rate $\varepsilon_{\text{new}} \in (0, 1/2)$ and clean correlation $\gamma \in [-1, 1]$, we derived the exact initial population excess log loss $\mathrm{KL}_{\text{init}} = \frac{1+\gamma}{2} D_{\text{same}}(\varepsilon_{\text{new}} \parallel \varepsilon_{\text{old}}) + \frac{1-\gamma}{2} D_{\text{flip}}(\varepsilon_{\text{new}} \parallel \varepsilon_{\text{old}}) = \log(2\cosh(a/2)) - \frac{(1-2\varepsilon_{\text{new}})\gamma a}{2} - h(\varepsilon_{\text{new}})$, together with the exact per-seed $2 \times 2$ factorial decomposition $A - D = M + K + I$ and fixed-direction body-kernel scaling $K_{\text{body}}(c w_2) = c^2 K_{\text{body}}(w_2)$.
2. **Empirically Observed and Verified Results:** Within the 4,096-state exact-population 12-bit parity benchmark, deconfounded sweeps at fixed $\varepsilon_{\text{new}} = 0.15$ ($10$ seeds) demonstrated that post-saturation training (`CP2` $\to$ `CP4`) reduces source population excess log loss to $0.00182\text{–}0.00243$, matches $\mathrm{KL}_{\text{init}}$ within $< 0.7\%$ at task switch, increases warm-start negative transfer by $21.4\times$ (`Conflicting`) and $9.0\times$ (`Partial-Orth`) as $\varepsilon_{\text{old}}$ decreases from $0.30$ to $0.05$, and yields $84.2\%\text{–}97.1\%$ recovery under `Shrink` ($c = 0.05$). In the 256-probe frozen-NTK explicit Euler model (halving sensitivity $< 0.05\%$), initial margin reduction ($M > 0$) dominated total gain while pure body-kernel shrinkage ($K < 0$) slowed adaptation. Across $25$ independent seeds at $\varepsilon = 0.15$ (and replicated across the $20$ previously unused held-out seeds alone), we observed opposing shifts in operational Feature Adaptation Benefit on the tested orthogonal parity tasks: $\Delta\mathrm{FAB} = +0.00769 \pm 0.00166$ ($95\%$ CI $[+0.00603, +0.00935]$) on `Partial-Orth` versus $-0.00776 \pm 0.00257$ ($95\%$ CI $[-0.01033, -0.00519]$) on `Disjoint-Orth`.
3. **Unestablished Questions:** Isolating logit-norm effects across different $\varepsilon_{\text{old}}$ regimes without co-varying hidden representations during full Adam training, establishing whether $R_\Phi$ contraction causally drives the `Disjoint-Orth` slowdown, and extending these findings beyond two-layer 12-bit parity tasks to deep architectures and natural data remain open for future study.

---

## References

1. O. Roy and M. Vetterli, "The Effective Rank: A Measure of Effective Dimensionality," in *Proceedings of the 15th European Signal Processing Conference (EUSIPCO 2007)*, pp. 606–610, 2007.
2. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in *Proceedings of the 34th International Conference on Machine Learning (ICML 2017)*, PMLR 70, pp. 1321–1330, 2017 (arXiv:1706.04599).
3. A. Jacot, F. Gabriel, and C. Hongler, "Neural Tangent Kernel: Convergence and Generalization in Neural Networks," in *Advances in Neural Information Processing Systems (NeurIPS 2018)*, vol. 31, 2018.
4. D. Soudry, E. Hoffer, M. S. Nacson, S. Gunasekar, and N. Srebro, "The Implicit Bias of Gradient Descent on Separable Data," *Journal of Machine Learning Research*, vol. 19, no. 70, pp. 1–57, 2018.
5. J. Lee, L. Xiao, S. S. Schoenholz, Y. Bahri, R. Novak, J. Sohl-Dickstein, and J. Pennington, "Wide Neural Networks of Any Depth Evolve as Linear Models Under Gradient Descent," in *Advances in Neural Information Processing Systems (NeurIPS 2019)*, vol. 32, 2019 (arXiv:1902.06720).
6. J. T. Ash and R. P. Adams, "On Warm-Starting Neural Network Training," in *Advances in Neural Information Processing Systems (NeurIPS 2020)*, vol. 33, 2020.
7. A. Kumar, R. Agarwal, D. Ghosh, and S. Levine, "Implicit Under-Parameterization Inhibits Data-Efficient Deep Reinforcement Learning," in *International Conference on Learning Representations (ICLR 2021)*, 2021 (arXiv:2010.14498).
8. E. Nikishin, M. Schwarzer, P. D'Oro, P.-L. Bacon, and A. Courville, "The Primacy Bias in Deep Reinforcement Learning," in *Proceedings of the 39th International Conference on Machine Learning (ICML 2022)*, PMLR 162, 2022 (arXiv:2205.07802).
9. C. Lyle, Z. Zheng, E. Nikishin, B. Avila Pires, R. Pascanu, and W. Dabney, "Understanding Plasticity in Neural Networks," in *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*, PMLR 202, 2023 (arXiv:2303.01486).
10. S. Dohare, J. F. Hernandez-Garcia, Q. Lan, P. Rahman, A. R. Mahmood, and R. S. Sutton, "Loss of plasticity in deep continual learning," *Nature*, vol. 632, no. 8026, pp. 768–774, 2024.
11. C. Lyle, Z. Zheng, K. Khetarpal, H. van Hasselt, R. Pascanu, J. Martens, and W. Dabney, "Disentangling the Causes of Plasticity Loss in Neural Networks," in *Conference on Lifelong Learning Agents (CoLLAs 2024)*, 2024 (arXiv:2402.18762).
12. A. Prakash, N. He, K. Guo, S. Tiwari, T. Serapio, R. Y. Tao, A. Greenwald, and G. Konidaris, "Spectral Collapse Drives Loss of Plasticity in Deep Continual Learning," in *International Conference on Machine Learning (ICML 2026)*, 2026 (arXiv:2509.22335).
13. Y. Ren, W. Deng, G. Hong, C. Lyle, and Y. Gal, "Learning Dynamics of Continual Learning: A Unified View of Data Attribution, Forgetting, and Plasticity Loss," arXiv:2609.33620, 2026.
