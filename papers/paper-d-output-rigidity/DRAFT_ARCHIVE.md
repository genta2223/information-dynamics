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

