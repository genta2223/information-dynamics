# Post-Saturation Output-Margin Rigidity, Probabilistic Calibration Barriers, and Task-Dependent Feature Adaptation in Two-Layer ReLU Parity Transfer

**Status:** Audit-Revised Manuscript (`PAPER_D_REVISED.md`, Round 2 Statistical & Causal Revision)  
**Primary Audited Evidence:** `results/audit_revisions/paperD_audit_revised_log.json`, `experiments/audit_revisions/val_d2_plus_audit_revised.py`  
**Supporting Baseline Artifacts:** `results/raw/paperD_validationD2_log.json`, `experiments/original_extracted/val_d2_causal.py`, `experiments/original_extracted/val_d2_plus_calibration.py`

---

## Abstract

After a neural classifier reaches its asymptotic accuracy plateau on an initial noisy task, continued optimization substantially reorganizes both its output logits and hidden representations (**post-saturation consolidation**). Using a controlled 12-bit parity transfer benchmark where population cross-entropy and Kullback–Leibler (KL) divergence are evaluated exactly across all $2^{12} = 4{,}096$ input states (zero test-set sampling variance), we separate warm-start output-logit barriers from hidden-layer feature adaptation using exact Student-$t$ $95\%$ confidence intervals (`scipy.stats.t`).

First, in a **deconfounded noise-rate sweep** fixing the downstream task noise at $\varepsilon_{\text{new}} = 0.15$ while varying old-task label noise across $\varepsilon_{\text{old}} \in \{0.05, 0.15, 0.30\}$ ($10$ independent seeds per level), post-saturation training (`CP2` $\to$ `CP4`) reduces old-task population KL error to $0.00182\text{–}0.00243$ and drives mean absolute output logits close to the analytical Bayes optimum $a(\varepsilon_{\text{old}}) = \log\frac{1-\varepsilon_{\text{old}}}{\varepsilon_{\text{old}}}$. Upon switching to a task with clean-label correlation $\gamma \in \{-1, 0\}$, observed initial excess KL losses at `CP4` match the exact generalized analytical barrier $\mathrm{KL}_{\text{init}}(\varepsilon_{\text{old}}, \varepsilon_{\text{new}}, \gamma) = \frac{1+\gamma}{2} D_{\text{same}} + \frac{1-\gamma}{2} D_{\text{flip}}$ within $< 0.7\%$ relative error across all six conditions. Under fixed $\varepsilon_{\text{new}} = 0.15$, cleaner old tasks ($\varepsilon_{\text{old}}: 0.30 \to 0.05$) exhibit $21.4\times$ larger post-saturation warm-start transfer penalty on `Conflicting` ($-0.0187 \to -0.3990$) and $9.0\times$ larger penalty on `Partial-Orth` ($-0.0220 \to -0.1972$), while direction-preserving head scaling (`Shrink`, $c = 0.05$) recovers $84.2\%\text{–}97.1\%$ of the head-reinitialization gain.

Second, within a $2 \times 2$ fixed-NTK explicit Euler numerical integration on a 256-point probe set ($\varepsilon = 0.15$, step-size halving sensitivity $< 0.05\%$), exact per-seed factorial decomposition $A - D = M + K + I$ shows that initial logit shrinkage ($M > 0$) is the dominant source of transfer improvement within the frozen-feature linearized model, whereas shrinking the body kernel alone ($K < 0$) slows adaptation, complemented by a positive nonlinear interaction ($I > 0$). Randomizing head direction at matched norm (`NormMatchedRand`) reduces initial mean $|z|$ ($1.7205 \to 0.7652$) while preserving $\mathrm{Tr}(K_{\text{body}})$ ($6243.9 \to 6970.7$, vs. $15.6$ under `Shrink`).

Third, a **25-independent-seed evaluation** of our operational finite-horizon Feature Adaptation Benefit ($\Delta\mathrm{FAB}$, comparing `FrozenReset` minus `FullReset` discrete mean excess loss from `CP2` to `CP4` at $\varepsilon = 0.15$) confirms an opposing task-dependent shift: consolidation increases $\mathrm{FAB}$ on the 3-bit-overlapping orthogonal task `Partial-Orth` ($\Delta\mathrm{FAB} = +0.00769 \pm 0.00166$, $95\%$ CI $[+0.00603, +0.00935]$, $p = 1.16 \times 10^{-9}$; new 20 seeds alone: $+0.00808$, $95\%$ CI $[+0.00608, +0.01007]$; sign test $25/0$) while decreasing $\mathrm{FAB}$ on the disjoint-support orthogonal task `Disjoint-Orth` ($\Delta\mathrm{FAB} = -0.00776 \pm 0.00257$, $95\%$ CI $[-0.01033, -0.00519]$, $p = 1.95 \times 10^{-6}$; new 20 seeds alone: $-0.00713$, $95\%$ CI $[-0.00976, -0.00451]$; sign test $3/22$), with paired between-task difference $D = +0.01545 \pm 0.00308$ ($95\%$ CI $[+0.01238, +0.01853]$, $p = 2.45 \times 10^{-10}$).

---

## 1. Introduction and Scope

Continual and transfer learning systems frequently fine-tune a network after it has already saturated classification accuracy on a source task. Recent continual-learning studies have examined how extended training affects downstream adaptability, discussing mechanisms such as readout-layer degradation, feature rank contraction, and loss of plasticity `[TODO: 文献原本照合後に書誌情報を追記 — e.g., Dohare et al.; Prakash et al.; Ren et al.]`.

A central methodological challenge in diagnosing post-saturation transfer penalties is that three distinct effects co-occur when a consolidated checkpoint (`CP4`) is compared against a just-saturated checkpoint (`CP2`):
1. **Probabilistic output-logit growth on the source task:** Under binary cross-entropy (BCE) with symmetric label noise $\varepsilon_{\text{old}} \in (0, 1/2)$, classification accuracy saturates as soon as logits have the correct sign, whereas BCE loss continues to decrease until logits approach the finite Bayes-optimal magnitude $a(\varepsilon_{\text{old}}) = \log\frac{1-\varepsilon_{\text{old}}}{\varepsilon_{\text{old}}}$.
2. **Readout-induced body-kernel scaling:** In a two-layer network $f(x) = w_2^\top \phi(W_1 x + b_1) + b_2$, scaling or reinitializing the readout weights $w_2$ simultaneously alters the initial output logits $z_0(x)$ and scales the first-layer (body) Neural Tangent Kernel $K_{\text{body}} \propto \|w_2\|_2^2$.
3. **Hidden-representation reorganization:** Continued optimization alters the hidden features $\Phi(x) = \phi(W_1 x + b_1)$ themselves (for instance, contracting empirical feature effective rank $R_\Phi$), which can affect downstream learning even after the readout head is completely reinitialized.

In this paper, we disentangle these three effects in an exact-population 12-bit parity benchmark (`ParityMLP`, width $256$, Adam $\mathrm{lr} = 4 \times 10^{-3}$). Following a rigorous research-integrity audit, all primary statistical claims are reported with exact two-sided $95\%$ Student-$t$ confidence intervals ($t_{0.975, n-1} \cdot \mathrm{SE}$), deconfounded source-vs.-target noise sweeps, step-size-audited explicit Euler integrations, and 25-seed out-of-sample replication of the feature-adaptation dissociation.

---

## 2. Exact-Population Benchmark and Statistical Protocol

### 2.1 Complete $2^{12}$ Hypercube Enumeration and Tasks

Let $\mathcal{X} = \{-1, +1\}^{12}$ ($|\mathcal{X}| = 4{,}096$). Every state $x \in \mathcal{X}$ is enumerated deterministically in GPU memory (`X_ALL`), eliminating finite-test-set sampling noise. Clean target functions $s_T \colon \mathcal{X} \to \{-1, +1\}$ are degree-4 parities:
* **Source task (`Old`):** $s_{\text{Old}}(x) = x_0 x_1 x_2 x_3$.
* **Partially shared orthogonal task (`Partial-Orth`):** $s_{\text{Partial-Orth}}(x) = x_0 x_1 x_2 x_4$ (shares $3$ of $4$ active bits with `Old`; exact population correlation $\gamma = \mathbb{E}_x[s_{\text{Old}}(x) s_{\text{Partial-Orth}}(x)] = 0$).
* **Disjoint-support orthogonal task (`Disjoint-Orth`):** $s_{\text{Disjoint-Orth}}(x) = x_4 x_5 x_6 x_7$ (shares $0$ active bits with `Old`; $\gamma = 0$).
* **Sign-inverted task (`Conflicting`):** $s_{\text{Conflicting}}(x) = -s_{\text{Old}}(x)$ ($\gamma = -1$).

For any task $T$ with symmetric label-flip noise $\varepsilon \in (0, 1/2)$, the true conditional probability is $q_{T,\varepsilon}(x) = \mathbb{P}(Y = 1 \mid X = x) = 1 - \varepsilon$ if $s_T(x) = +1$ and $\varepsilon$ if $s_T(x) = -1$. Given model logits $z(x) = f_\theta(x)$, the exact population BCE loss and exact population KL calibration error are
$$\mathcal{L}_{T,\varepsilon}(\theta) = \frac{1}{4096} \sum_{x \in \mathcal{X}} \Bigl[-q_{T,\varepsilon}(x)\log\sigma(z(x)) - \bigl(1 - q_{T,\varepsilon}(x)\bigr)\log\sigma(-z(x))\Bigr],$$
$$\mathrm{KL}_{T,\varepsilon}(\theta) = \mathcal{L}_{T,\varepsilon}(\theta) - h(\varepsilon) = \frac{1}{4096} \sum_{x \in \mathcal{X}} \mathrm{KL}\!\Bigl(\mathrm{Bern}\bigl(q_{T,\varepsilon}(x)\bigr) \,\Big\|\, \mathrm{Bern}\bigl(\sigma(z(x))\bigr)\Bigr) \ge 0,$$
where $h(\varepsilon) = -\varepsilon\log\varepsilon - (1-\varepsilon)\log(1-\varepsilon)$ is the Bayes-optimal cross-entropy floor (Bayes accuracy $1 - \varepsilon$).

### 2.2 Architecture, Checkpoints (`CP2` vs. `CP4`), and Transfer Metric

We train a two-layer ReLU network `ParityMLP` ($d_{\text{in}} = 12$, hidden width $256$, scalar output with biases) on online minibatches of size $1{,}024$ drawn uniformly from $\mathcal{X}$ with noisy Bernoulli labels sampled from $q_{\text{Old},\varepsilon_{\text{old}}}$, using Adam ($\mathrm{lr} = 4 \times 10^{-3}$). Population metrics are evaluated every $10$ gradient steps:
* **Just-saturated checkpoint (`CP2`):** The first evaluation step $t_{\text{CP2}}$ at which exact population accuracy on `Old` reaches $(1 - \varepsilon_{\text{old}}) - 0.01$ (within $1$ percentage point of the Bayes ceiling).
* **Consolidated checkpoint (`CP4`):** Exactly $t_{\text{CP4}} = t_{\text{CP2}} + 220$ steps of continued training on `Old` (`+200` steps in the earlier 6-intervention baseline `val_d2_causal.py`).

During downstream transfer to a target task $T$ with noise rate $\varepsilon_{\text{new}}$, we apply a readout intervention at step $0$, initialize a fresh Adam optimizer ($\mathrm{lr} = 4 \times 10^{-3}$), and train for $100$ steps (batch size $1{,}024$), recording exact population excess KL loss $\mathrm{KL}_{T,\varepsilon_{\text{new}}}(\theta_t)$ at the $11$ discrete grid points $t \in \{0, 10, 20, \dots, 100\}$. Our transfer cost metric is the **discrete mean excess loss**:
$$\overline{\mathrm{KL}}_{0:100} := \frac{1}{11} \sum_{k=0}^{10} \mathrm{KL}_{T,\varepsilon_{\text{new}}}\bigl(\theta_{10k}\bigr)$$
(lower values indicate faster adaptation toward the Bayes floor). Defining performance score $S = -\overline{\mathrm{KL}}_{0:100}$, the consolidation transfer gain under intervention $\mathcal{I}$ is $\Delta_{\mathcal{I}} := S(\mathrm{CP4}, \mathcal{I}) - S(\mathrm{CP2}, \mathcal{I}) = -\bigl(\overline{\mathrm{KL}}_{0:100}(\mathrm{CP4}, \mathcal{I}) - \overline{\mathrm{KL}}_{0:100}(\mathrm{CP2}, \mathcal{I})\bigr)$, so $\Delta_{\text{Full}} < 0$ (where `Full` denotes unmodified warm-start `Original`) quantifies post-saturation negative transfer.

### 2.3 Statistical Reporting Convention

Every confidence interval in the audited experiments (`paperD_audit_revised_log.json`) is an exact two-sided $95\%$ Student-$t$ interval $\bar{x} \pm t_{0.975, n-1} \cdot (s / \sqrt{n})$ with sample standard deviation $s$ (`ddof=1`), accompanied by degrees of freedom $\mathrm{df} = n - 1$ and two-sided one-sample/paired $t$-test $p$-values.

---

## 3. Generalized Initial KL Barrier and Deconfounded Noise-Rate Sweep (Part 1)

### 3.1 Analytical Generalized Initial KL Divergence Under Separate Source and Target Noise

Suppose a source predictor has reached exact Bayes-optimal calibration on `Old` with noise rate $\varepsilon_{\text{old}} \in (0, 1/2)$, so its output logit is $z^*(x) = a \, s_{\text{Old}}(x)$ where $a = \log\frac{1 - \varepsilon_{\text{old}}}{\varepsilon_{\text{old}}} > 0$ and $\sigma(z^*(x)) = 1 - \varepsilon_{\text{old}}$ when $s_{\text{Old}}(x) = +1$ (and $\varepsilon_{\text{old}}$ when $s_{\text{Old}}(x) = -1$). When evaluated at step $0$ on a target task $T$ with noise rate $\varepsilon_{\text{new}} \in (0, 1/2)$ and clean-label correlation $\gamma = \frac{1}{4096}\sum_{x \in \mathcal{X}} s_{\text{Old}}(x) s_T(x) \in [-1, 1]$, a fraction $\frac{1+\gamma}{2}$ of states have $s_T(x) = s_{\text{Old}}(x)$ and a fraction $\frac{1-\gamma}{2}$ have $s_T(x) = -s_{\text{Old}}(x)$. By symmetry of binary KL divergence under simultaneous bit-flip, the exact population initial excess KL barrier is
$$\mathrm{KL}_{\text{init}}(\varepsilon_{\text{old}}, \varepsilon_{\text{new}}, \gamma) = \frac{1 + \gamma}{2}\, D_{\text{same}}(\varepsilon_{\text{new}} \parallel \varepsilon_{\text{old}}) + \frac{1 - \gamma}{2}\, D_{\text{flip}}(\varepsilon_{\text{new}} \parallel \varepsilon_{\text{old}}),$$
where
$$D_{\text{same}}(\varepsilon_{\text{new}} \parallel \varepsilon_{\text{old}}) = (1 - \varepsilon_{\text{new}})\log\frac{1 - \varepsilon_{\text{new}}}{1 - \varepsilon_{\text{old}}} + \varepsilon_{\text{new}}\log\frac{\varepsilon_{\text{new}}}{\varepsilon_{\text{old}}},$$
$$D_{\text{flip}}(\varepsilon_{\text{new}} \parallel \varepsilon_{\text{old}}) = (1 - \varepsilon_{\text{new}})\log\frac{1 - \varepsilon_{\text{new}}}{\varepsilon_{\text{old}}} + \varepsilon_{\text{new}}\log\frac{\varepsilon_{\text{new}}}{1 - \varepsilon_{\text{old}}}.$$
Equivalently, substituting $\log(1 + e^{\pm a}) = \pm \frac{a}{2} + \log(2\cosh(a/2))$ expresses the same barrier directly in terms of the source logit magnitude $a$:
$$\mathrm{KL}_{\text{init}}(a, \varepsilon_{\text{new}}, \gamma) = \log\bigl(2\cosh(a/2)\bigr) - \frac{(1 - 2\varepsilon_{\text{new}})\gamma a}{2} - h(\varepsilon_{\text{new}}).$$
In the special case $\varepsilon_{\text{old}} = \varepsilon_{\text{new}} = \varepsilon$, $D_{\text{same}} = 0$ and $D_{\text{flip}} = (1 - 2\varepsilon)\log\frac{1-\varepsilon}{\varepsilon}$, recovering $\mathrm{KL}_{\text{init}} = \frac{1-\gamma}{2}(1 - 2\varepsilon)\log\frac{1-\varepsilon}{\varepsilon}$. Decoupling $\varepsilon_{\text{old}}$ from $\varepsilon_{\text{new}}$ is essential because changing $\varepsilon_{\text{new}}$ simultaneously alters the target task's gradient SNR and Bayes entropy $h(\varepsilon_{\text{new}})$.

### 3.2 Primary Deconfounded Sweep: Fixed $\varepsilon_{\text{new}} = 0.15$, Varying $\varepsilon_{\text{old}} \in \{0.05, 0.15, 0.30\}$ ($10$ Seeds)

Table 1 reports the primary deconfounded sweep (`Part 1A` in `paperD_audit_revised_log.json`, $n = 10$ independent seeds per $\varepsilon_{\text{old}}$, $\mathrm{df} = 9, t_{0.975,9} = 2.2622$). Here `Shrink` scales $(w_2, b_2) \leftarrow 0.05\,(w_2, b_2)$, `HeadReInit` reinitializes $w_2 \sim \mathcal{U}(-1/\sqrt{256}, 1/\sqrt{256}), b_2 = 0$, interaction gains are $\mathrm{Inter}_{\text{Reset}} = \Delta_{\text{Reset}} - \Delta_{\text{Full}}$ and $\mathrm{Inter}_{\text{Shrink}} = \Delta_{\text{Shrink}} - \Delta_{\text{Full}}$, and per-seed shrinkage recovery ratio is $R_{\text{rec}} = \mathrm{Inter}_{\text{Shrink}} / \mathrm{Inter}_{\text{Reset}} \times 100\%$.

#### Table 1: Deconfounded Source-Noise Sweep at Fixed Target Noise $\varepsilon_{\text{new}} = 0.15$ ($n = 10$ Seeds, Mean $\pm$ $95\%$ Student-$t$ CI)

| $\varepsilon_{\text{old}}$ ($\varepsilon_{\text{new}}=0.15$) | Theory $a(\varepsilon_{\text{old}})$ | Obs `CP4` $\mathbb{E}\|z\|$ | Old-Task KL (`CP2` $\to$ `CP4`) | `CP4` Init KL `Conflicting` (Obs vs. Theory) | `CP4` Init KL `Partial-Orth` (Obs vs. Theory) | $\Delta_{\text{Full}}$ (`Conflicting` / `Partial-Orth`) | Shrink Recovery $R_{\text{rec}}$ (`Conflicting` / `Partial-Orth`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$0.05$** | $2.9444$ | $2.9533 \pm 0.0173$ | $0.2902 \to 0.00182$ | $2.1402 \pm 0.0139$ vs. $2.1314$ ($0.42\%$) | $1.1060 \pm 0.0083$ vs. $1.1008$ ($0.47\%$) | $-0.3990 \pm 0.0157$ / $-0.1972 \pm 0.0059$ | $97.10\% \pm 0.32\%$ / $92.81\% \pm 2.35\%$ |
| **$0.15$** | $1.7346$ | $1.7352 \pm 0.0147$ | $0.1485 \to 0.00236$ | $1.2170 \pm 0.0104$ vs. $1.2142$ ($0.23\%$) | $0.6098 \pm 0.0052$ vs. $0.6071$ ($0.44\%$) | $-0.1548 \pm 0.0122$ / $-0.0854 \pm 0.0051$ | $95.58\% \pm 0.45\%$ / $85.99\% \pm 3.78\%$ |
| **$0.30$** | $0.8473$ | $0.8352 \pm 0.0078$ | $0.0305 \to 0.00243$ | $0.6499 \pm 0.0044$ vs. $0.6542$ ($0.65\%$) | $0.3583 \pm 0.0018$ vs. $0.3576$ ($0.20\%$) | $-0.0187 \pm 0.0059$ / $-0.0220 \pm 0.0056$ | $87.59\% \pm 3.14\%$ / $84.18\% \pm 12.31\%$ |

*(Reference matched-noise sweep `Part 1B`, $\varepsilon_{\text{old}} = \varepsilon_{\text{new}} \in \{0.05, 0.15, 0.30\}$, $n = 5$ seeds, $\mathrm{df} = 4$: `Conflicting` $\Delta_{\text{Full}}$ is $-0.4385 \pm 0.0268$, $-0.1545 \pm 0.0268$, $-0.0265 \pm 0.0071$; `Partial-Orth` $\Delta_{\text{Full}}$ is $-0.2196 \pm 0.0302$, $-0.0765 \pm 0.0163$, $-0.0160 \pm 0.0035$.)*

Three precise conclusions follow from Table 1:
1. **High-Precision Approach to Bayes Calibration (Refuting "Readout Degeneration"):** From `CP2` to `CP4`, old-task population KL error drops by $12\times\text{–}159\times$ to $0.00182\text{–}0.00243$ (a close finite-sample/finite-step approximation to the Bayes predictor, rather than exact zero error), and mean $|z|$ approaches $a(\varepsilon_{\text{old}})$ closely. Across all six `(eps_old, task)` pairs, observed `CP4` initial excess KL matches the generalized theoretical formula $\mathrm{KL}_{\text{init}}(\varepsilon_{\text{old}}, 0.15, \gamma)$ within $0.20\%\text{–}0.65\%$ relative difference.
2. **Deconfounded Magnification Across Source Noise Rates (and Its Causal Scope):** Even with the downstream task strictly identical ($\varepsilon_{\text{new}} = 0.15$), reducing source label noise from $\varepsilon_{\text{old}} = 0.30$ to $\varepsilon_{\text{old}} = 0.05$ magnifies warm-start negative transfer $-\Delta_{\text{Full}}$ by **$21.4\times$** ($21.36\times$, from $0.0187$ to $0.3990$) on `Conflicting` and by **$9.0\times$** ($8.98\times$, from $0.0220$ to $0.1972$) on `Partial-Orth`. Importantly, however, varying $\varepsilon_{\text{old}}$ is an observational sweep across source training regimes rather than an isolated intervention on logit norm alone: hidden representations also shift across $\varepsilon_{\text{old}}$ (probe feature rank $R_\Phi$ at `CP4` is $18.89 \pm 0.44$ at $\varepsilon_{\text{old}} = 0.05$, $21.18 \pm 0.56$ at $\varepsilon_{\text{old}} = 0.15$, and $24.54 \pm 0.45$ at $\varepsilon_{\text{old}} = 0.30$). Direct causal isolation of readout rigidity at a fixed checkpoint therefore requires the within-checkpoint interventions of Section 4.
3. **Corrected Range of Shrinkage Recovery ($84\%\text{–}97\%$):** Direction-preserving `Shrink` ($c = 0.05$) recovers between **$84.18\%$** (`Partial-Orth` at $\varepsilon_{\text{old}} = 0.30$, $95\%$ CI $[71.88\%, 96.49\%]$) and **$97.10\%$** (`Conflicting` at $\varepsilon_{\text{old}} = 0.05$, $95\%$ CI $[96.78\%, 97.42\%]$) of the `HeadReInit` interaction gain (`85.99%` with $95\%$ CI $[82.21\%, 89.77\%]$ on `Partial-Orth` at $\varepsilon_{\text{old}} = 0.15$). Thus, shrinkage consistently accounts for the large majority—roughly $84\%\text{–}97\%$, not universally $> 90\%$—of head-reset recovery.

---

## 4. $2 \times 2$ Fixed-NTK Explicit Euler Decomposition and Readout Interventions (Part 2)

### 4.1 Explicit Euler Integration on the 256-Point Probe Set and Step-Size Sensitivity

Because `Shrink` scales $(w_2, b_2) \to c(w_2, b_2)$ ($c = 0.05$), it simultaneously scales initial logits $z_0 \to c z_0$ and attenuates the first-layer body NTK $K_{\text{body}} \to c^2 K_{\text{body}}$ while leaving the readout NTK $K_{\text{head}} = \Phi \Phi^\top + 1$ unchanged. To separate these two effects within a well-defined frozen-kernel approximation, we extract $(z_0, K_{\text{head}}, K_{\text{body}})$ at `CP4` ($\varepsilon = 0.15$, $n = 5$ seeds, $\mathrm{df} = 4, t_{0.975,4} = 2.7764$) on the fixed 256-point probe subset `X_PROBE` and integrate the fixed-NTK cross-entropy gradient flow $\frac{dz}{dt} = -K\bigl(\sigma(z) - q_{\text{probe}}\bigr)$ via **explicit Euler numerical integration** with step size $\Delta t = 0.8 / \lambda_{\max}(K_{\text{head}} + K_{\text{body}})$ for $N_{\text{steps}} = 200$ steps, recording the discrete mean excess loss across steps $0, \dots, 200$ for the four factorial combinations:
* $A$ (`Orig`): $(z_0,\; K_{\text{head}} + K_{\text{body}})$;
* $B$ (`PureMargin`): $(c z_0,\; K_{\text{head}} + K_{\text{body}})$;
* $C$ (`PureKernel`): $(z_0,\; K_{\text{head}} + c^2 K_{\text{body}})$;
* $D$ (`BothShrink`): $(c z_0,\; K_{\text{head}} + c^2 K_{\text{body}})$.

**Numerical discretization audit ($\Delta t$ vs. $\Delta t / 2$):** Re-integrating over the identical physical horizon $T = 200\,\Delta t$ with halved step size $\Delta t / 2$ ($400$ steps) yields a maximum absolute difference across $A, B, C, D$ and all $5$ seeds of $0.000169$ (**$0.0484\%$** maximum relative difference; $0.000527$ on the matched 201-point subgrid) for `Conflicting`, and $0.000060$ (**$0.0178\%$** maximum relative difference; $0.000182$ on the matched subgrid) for `Partial-Orth`, confirming negligible Euler discretization error.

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

Table 2 clarifies why simple main-effect ratios $M / (A - D)$ exceed $100\%$ ($107.71\% \pm 0.80\%$ on `Conflicting`, $121.92\% \pm 3.49\%$ on `Partial-Orth`): $M$, $K$, and $I$ have opposing signs ($M > 0$, $K < 0$, $I > 0$). Rather than claiming that margin is "$100\%$ of the causal effect in full network training" (which uses Adam with evolving hidden weights rather than frozen-NTK gradient flow), the rigorous statement supported by Table 2 is: **within the $2 \times 2$ fixed-NTK factorial model, initial logit-margin shrinkage ($M > 0$) is the dominant beneficial driver of transfer acceleration, whereas attenuating $K_{\text{body}}$ alone ($K < 0$) strictly degrades adaptation speed, partially cushioned by a positive interaction ($I > 0$) once logits are already shrunk.**

### 4.3 `NormMatchedRand` Diagnostic and Six-Intervention Context

Direct inspection at `CP4` ($\varepsilon = 0.15$, $n = 5$ seeds, $95\%$ $t$-CI) explains the behavior of `NormMatchedRand` (replacing $w_2$ by a random vector of identical Euclidean norm $\|w_2\|_2$ with $b_2 = 0$):
* `Original`: initial population $\mathbb{E}|z| = 1.7205 \pm 0.0135$, probe $\mathrm{Tr}(K_{\text{body}}) = 6243.9 \pm 434.6$;
* `Shrink` ($c = 0.05$): initial $\mathbb{E}|z| = 0.0860 \pm 0.0007$, probe $\mathrm{Tr}(K_{\text{body}}) = 15.6 \pm 1.1$ ($0.25\%$ of `Original`);
* `NormMatchedRand`: initial $\mathbb{E}|z| = 0.7652 \pm 0.1983$, probe $\mathrm{Tr}(K_{\text{body}}) = 6970.7 \pm 502.2$ ($111.6\%$ of `Original`).

Because a random readout direction in $\mathbb{R}^{256}$ breaks coherent alignment with the consolidated old-task feature mode while setting $b_2 = 0$, `NormMatchedRand` cuts the initial logit barrier by more than half without paying the $400\times$ `Shrink` penalty on $\mathrm{Tr}(K_{\text{body}})$ (consistent with the 10-seed baseline `paperD_validationD2_log.json`, where at `CP4` `Partial-Orth` mean excess loss is $0.2382$ for `Original`, $0.1502$ for `Shrink`, $0.1490$ for `NormMatchedRand`, $0.1513$ for `ZeroHead`, and $0.1405$ for `HeadReInit`; note that CIs in that earlier 10-seed baseline log used $1.96 \cdot \mathrm{SE}$ rather than $t_{0.975,9} = 2.2622 \cdot \mathrm{SE}$).

---

## 5. 25-Seed Replication of Task-Dependent Feature Adaptation ($\Delta\mathrm{FAB}$, Part 3)

### 5.1 Operational Definition of $\mathrm{FAB}$ and $\Delta\mathrm{FAB}$

To test how post-saturation consolidation (`CP2` $\to$ `CP4` at $\varepsilon = 0.15$) affects hidden representations *after* eliminating warm-start readout logits, we compare two matched head-reset protocols using identical initial head weights on each seed:
* **`FrozenReset`:** Reinitialize $(w_2, b_2)$ via standard Kaiming uniform initialization, freeze first-layer parameters $(W_1, b_1)$, and train only $(w_2, b_2)$ with Adam ($\mathrm{lr} = 4 \times 10^{-3}$) for $100$ steps.
* **`FullReset` (`HeadReInit`):** Apply the exact same initial reinitialization to $(w_2, b_2)$ and train all parameters $(W_1, b_1, w_2, b_2)$ with Adam ($\mathrm{lr} = 4 \times 10^{-3}$) for $100$ steps.

We define the operational finite-horizon **Feature Adaptation Benefit** at checkpoint $\mathrm{CP} \in \{\mathrm{CP2}, \mathrm{CP4}\}$ and its consolidation shift as
$$\mathrm{FAB}(\mathrm{CP}) := \overline{\mathrm{KL}}_{0:100}(\mathrm{CP}, \mathrm{FrozenReset}) - \overline{\mathrm{KL}}_{0:100}(\mathrm{CP}, \mathrm{FullReset}), \qquad \Delta\mathrm{FAB} := \mathrm{FAB}(\mathrm{CP4}) - \mathrm{FAB}(\mathrm{CP2}).$$
Because lower $\overline{\mathrm{KL}}_{0:100}$ is better, $\mathrm{FAB}(\mathrm{CP}) > 0$ measures how much 100-step excess loss is reduced by allowing hidden-layer gradient updates relative to linear readout probing on frozen features, and $\Delta\mathrm{FAB} > 0$ (resp. $< 0$) indicates that consolidation from `CP2` to `CP4` increases (resp. decreases) this finite-horizon feature-adaptation gain.

### 5.2 25-Seed Results, Out-of-Sample New-20-Seed Replication, and Exact `FrozenReset` Shifts

In our initial 5-seed exploratory run (seeds $0\text{–}4$, $\mathrm{df} = 4, t_{\text{crit}} = 2.7764$), `Disjoint-Orth` had $\Delta\mathrm{FAB} = -0.01026 \pm 0.01068$ ($95\%$ Student-$t$ CI $[-0.02093, +0.00042]$, $p = 0.0560$), narrowly crossing zero under strict $t$-intervals. We therefore executed $20$ completely new independent seeds (seeds $5\text{–}24$) for a total of $n = 25$ independent seeds (`Part 3` in `paperD_audit_revised_log.json`). Table 3 reports the complete breakdown across all $25$ seeds, the $20$ new out-of-sample seeds alone, two-sided exact binomial sign tests, and the paired between-task contrast $D_i = \Delta\mathrm{FAB}_i(\text{Partial-Orth}) - \Delta\mathrm{FAB}_i(\text{Disjoint-Orth})$.

#### Table 3: 25-Seed and New-20-Seed Audit of $\mathrm{FAB}$ and $\Delta\mathrm{FAB}$ at $\varepsilon = 0.15$ (Exact Student-$t$ $95\%$ CIs)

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
| **$\Delta\mathrm{FAB}$ — New 20 Seeds Only ($\mathrm{df}=19, t_{\text{crit}}=2.0930$)** | **$+0.00808 \pm 0.00199$** ($95\%$ CI $[+0.00608, +0.01007]$, $t = +8.490, p = 6.86 \times 10^{-8}$) | **$-0.00713 \pm 0.00262$** ($95\%$ CI $[-0.00976, -0.00451]$, $t = -5.695, p = 1.72 \times 10^{-5}$) | **$+0.01521 \pm 0.00345$** ($95\%$ CI $[+0.01177, +0.01866]$, $t = +9.241, p = 1.85 \times 10^{-8}$) |
| **Exact Two-Sided Sign Test (Pos / Neg)** | **$25 / 0$** ($p = 5.96 \times 10^{-8}$); new 20: $20 / 0$ ($p = 1.91 \times 10^{-6}$) | **$3 / 22$** ($p = 1.57 \times 10^{-4}$); new 20: $2 / 18$ ($p = 4.02 \times 10^{-4}$) | **$25 / 0$** ($p = 5.96 \times 10^{-8}$); new 20: $20 / 0$ ($p = 1.91 \times 10^{-6}$) |

*(Note: Unrounded 6-decimal 25-seed means in `paperD_audit_revised_log.json` are $\Delta\mathrm{FAB} = +0.007695 \pm 0.001660$ for `Partial-Orth`, $-0.007759 \pm 0.002571$ for `Disjoint-Orth`, and `FullReset` shift $-0.007029$ [exact difference of rounded means $-0.007029$, raw difference mean $-0.007030$ due to 6th-decimal rounding]; probe effective rank $R_\Phi$ across the same 25 seeds contracts from $26.71 \pm 0.31$ at `CP2` to $21.35 \pm 0.29$ at `CP4`, $\Delta R_\Phi = -5.36 \pm 0.29$, $95\%$ CI $[-5.65, -5.07]$, $p = 4.04 \times 10^{-23}$.)*

Two audit-clarified points in Table 3 deserve explicit emphasis:
1. **`FrozenReset` Is Slightly Degraded Rather Than Strictly Flat:** At $n = 25$, `FrozenReset` does **not** remain identically constant from `CP2` to `CP4`; it exhibits a small but statistically non-zero degradation (excess loss increase) of $+0.000665$ on `Partial-Orth` and $+0.000563$ on `Disjoint-Orth` (both $95\%$ CIs exclude $0$). Because degree-4 parities are $L^2$-orthogonal to `Old`, frozen first-layer features provide very limited linear separability at both checkpoints (`FrozenReset` excess loss $\approx 0.270\text{–}0.272$, near the trivial zero-logit excess loss $\log 2 - h(0.15) = 0.693147 - 0.422709 = 0.270438$), and consolidation slightly reduces residual random-feature projections.
2. **`FullReset` Drives the Opposite-Sign Dissociation:** The `FullReset` shifts from `CP2` to `CP4`—an improvement of $-0.00703$ on `Partial-Orth` versus a degradation of $+0.00832$ on `Disjoint-Orth`—are **more than an order of magnitude larger** than the `FrozenReset` shifts ($10.6\times$ and $14.8\times$, respectively) and opposite in sign to each other. Thus, the opposing signs of $\Delta\mathrm{FAB}$ are governed overwhelmingly by changes in `FullReset` adaptation speed when hidden weights are allowed to update. Furthermore, even in absolute magnitudes at $\varepsilon = 0.15$, the warm-start readout penalty removed by resetting or shrinking the head ($\mathrm{Inter}_{\text{Reset}} = +0.0935$ on `Partial-Orth` in Table 1; $+0.0675$ on `Disjoint-Orth` in `paperD_validationD2_log.json`) is roughly an order of magnitude larger than the hidden-layer `FullReset` shifts ($\approx 0.007\text{–}0.008$).

---

## 6. Related Work and Positioning

We position our findings cautiously relative to three lines of work in continual learning and post-saturation dynamics (exact bibliographic metadata marked `[TODO]` pending primary-source verification):
1. **Readout Rigidity vs. Readout Degeneration:** Recent work on warm-start continual learning has highlighted output-head pathologies and benefits of head resetting or shrinking `[TODO: 文献原本照合後に書誌情報を追記 — e.g., Ren et al.]`. Our exact-population parity benchmark demonstrates a clean setting in which warm-start resistance arises **not** from degraded source-task accuracy or miscalibration, but as an unavoidable mathematical consequence of approaching Bayes-optimal probabilistic calibration ($a(\varepsilon_{\text{old}}) = \log\frac{1-\varepsilon_{\text{old}}}{\varepsilon_{\text{old}}}$), governed at task switch by the exact initial KL formula $\mathrm{KL}_{\text{init}}(\varepsilon_{\text{old}}, \varepsilon_{\text{new}}, \gamma)$.
2. **Feature Rank Contraction and Loss of Plasticity:** Studies on plasticity loss in continual learning associate prolonged training and representation rank contraction with reduced downstream learnability `[TODO: 文献原本照合後に書誌情報を追記 — e.g., Dohare et al.; Prakash et al.]`. While we likewise observe a highly consistent contraction of probe hidden-feature effective rank from `CP2` to `CP4` ($R_\Phi: 26.71 \to 21.35$, $\Delta R_\Phi = -5.36$) alongside slower `FullReset` learning on `Disjoint-Orth` ($\Delta\mathrm{FAB} = -0.00776$), the **identical** consolidated checkpoints (`CP4`) yield *faster* `FullReset` learning on `Partial-Orth` ($\Delta\mathrm{FAB} = +0.00769$), showing that consolidated representations can simultaneously help overlapping-variable tasks and hinder disjoint-variable tasks.
3. **Implicit Bias and Post-Saturation Margin Growth:** In noiseless separable classification, cross-entropy training drives logit norms to infinity; under symmetric label noise $\varepsilon_{\text{old}} > 0$, population BCE possesses a finite minimizer $a(\varepsilon_{\text{old}})$ `[TODO: 文献原本照合後に書誌情報を追記]`, providing an analytically tractable finite-margin regime for studying calibration–adaptability trade-offs.

---

## 7. Limitations and Scope Boundaries

1. **Operational Finite-Horizon Nature of $\mathrm{FAB}$ and $\Delta\mathrm{FAB}$:** $\mathrm{FAB}$ and $\Delta\mathrm{FAB}$ are operational metrics contingent on our specific architecture (two-layer width-256 ReLU `ParityMLP`), optimizer (fresh Adam with $\mathrm{lr} = 4 \times 10^{-3}$, batch size $1{,}024$), finite adaptation horizon ($100$ steps), Kaiming head reinitialization scale, and first-layer freezing rule. They should not be interpreted as architecture- or optimizer-invariant universal capacities.
2. **Non-Equivalence Between $R_\Phi$ Contraction and Causal Plasticity Loss:** Here $R_\Phi$ denotes the exponential Shannon entropy of squared singular values of the column-centered hidden activation matrix $\Phi \in \mathbb{R}^{256 \times 256}$ on the fixed 256-point probe set. Because the exact same `CP2` $\to$ `CP4` checkpoints with $\Delta R_\Phi = -5.36$ produce $\Delta\mathrm{FAB} > 0$ on `Partial-Orth` and $\Delta\mathrm{FAB} < 0$ on `Disjoint-Orth`, scalar effective-rank contraction alone does not determine the sign of downstream adaptation change. Moreover, we have not performed direct surgical interventions on the singular spectrum of $\Phi$ at fixed sub-circuit alignment; hence, a direct causal link between $\Delta R_\Phi < 0$ and the `Disjoint-Orth` degradation ($\Delta\mathrm{FAB} < 0$) remains unestablished.
3. **Observational Nature of the $\varepsilon_{\text{old}}$ Sweep vs. Fixed-NTK Linearization:** As noted in Section 3.2, varying $\varepsilon_{\text{old}}$ at fixed $\varepsilon_{\text{new}} = 0.15$ eliminates target-task noise confounding, but still alters the entire source training trajectory (including hidden features $W_1, b_1$, not solely $|z|$). Conversely, the $2 \times 2$ explicit Euler factorial experiment in Section 4 isolates $z_0$ vs. $K_{\text{body}}$ cleanly at fixed `CP4`, but does so under frozen-NTK continuous-time-discretized gradient flow on $256$ probe states rather than full-parameter stochastic Adam updates.
4. **Synthetic Low-Dimensional Parity Domain:** All experiments are conducted on 12-bit Boolean parities ($4{,}096$ states) with a single hidden layer, chosen to permit exact zero-variance population KL evaluation and transparent sub-circuit overlap (`3` shared bits vs. `0` shared bits). Whether analogous quantitative trade-offs hold in deep convolutional/transformer architectures or natural multi-class datasets with heterogeneous label uncertainty remains an open empirical question.

---

## References

* `[TODO: 文献原本照合後に書誌情報を追記]` — Primary bibliographic citations for post-saturation continual learning, readout resetting/shrinkage, plasticity loss and spectral/rank collapse (e.g., Dohare et al.; Prakash et al.; Ren et al.), and Neural Tangent Kernel parameterization are deferred pending direct primary-source verification.
