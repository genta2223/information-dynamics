# Information Dynamics: Symmetry, Observation Bias, Basis Learnability, and Post-Saturation Adaptability

**Manuscript Governance Status (Papers A–D):**  
`TECHNICAL_TEXT_FROZEN | LITERATURE_AUDIT_COMPLETED_V1 | FULL_REPRODUCTION_NOT_COMPLETED`  
*(Preprint technical freeze completed; primary-source bibliography audit v1 completed across 42 citations; standalone mathematical & saved-artifact verification passes locally, while full end-to-end external GPU re-execution of every training script is not yet completed.)*

---

## Conceptual Arc Across Four Independent Studies

Rather than claiming a single grand unified physical theory, this repository organizes **four self-contained, quantitatively audited technical studies** motivated by a four-stage methodological question—from exact discrete dynamics to observer bias, coordinate learnability, and continual transfer adaptability:

1. **Reality — Paper A (Exact Quotient Symmetry Under Nonlinearity):**  
   *When does an algebraic symmetry of a linearized skeleton survive full nonlinear modular carries?* We prove necessary and sufficient conditions for $\mathbb{F}_4$-structured XOR linearizations ($B^2 + B + I_{2w} = 0 \iff P = Q \land P^2 = I_w$) and prove an exact probability-$1$, key-independent 2-bit period-3 differential quotient surviving full $\bmod\, 2^w$ carries in symmetric involutive ARX rounds.
2. **Observation — Paper B (Coarse-Grained Spectral Operators & Normalization Bias):**  
   *When we summarize multi-round cipher responses with coarse-grained Walsh–Hadamard dyadic matrices, what is real structure and what is observer bias?* Using zero-signal uniform random controls and exact second-moment bounds, we show that nonnegativity clipping ($\max(0,\cdot)$), $2^{-j}$ degree-of-freedom scaling, and column normalization manufacture large spurious non-normality (`W-NN`) and detailed-balance (`DB`) values near the noise floor, and we separate attenuated weak-column regimes from high-amplitude 2-adic carry structure.
3. **Learnability — Paper C (Coordinate-Basis Barriers in Short-Budget Neural Distinguishers):**  
   *When statistical bias genuinely exists in an 8-bit cipher output window, why do shallow neural networks learn some tasks in 40 steps and stall near $50\%$ on others?* Using a strict Train/Validation/Test split ($5$ seeds, Student-$t$ CIs), we analyze the $271\times$ degree-1-to-degree-3 eigenvalue drop of the two-layer ReLU NTK on $\{-1,+1\}^8$ and test information-preserving bijective coordinate transforms $L \in \mathrm{GL}(8, \mathbb{F}_2)$.
4. **Adaptability — Paper D (Post-Saturation Output-Margin Rigidity & Task-Dependent Feature Consolidation):**  
   *Once a neural network has already learned a noisy source task to near-Bayes accuracy, how does continued training help or hurt adaptation to a new task?* On an exact-population $2^{12} = 4{,}096$-state parity benchmark, we separate finite Bayes output-logit barriers ($\mathrm{KL}_{\text{init}}(\varepsilon_{\text{old}}, \varepsilon_{\text{new}}, \gamma)$) from readout-induced body-NTK scaling ($c^2 K_{\text{body}}$) and demonstrate opposite-sign 25-seed shifts in operational Feature Adaptation Benefit ($\Delta\mathrm{FAB}$) between partially overlapping and disjoint-support orthogonal tasks despite identical effective-rank contraction ($R_\Phi$).

For a claim-by-claim breakdown separating **technical proof/experiment status** from **academic novelty tier**, see **[`NOVELTY_LEDGER.md`](NOVELTY_LEDGER.md)**.

---

## Papers Overview (42 Primary-Source Verified Citations Total)

| Paper | Title & Role | Markdown Manuscript | LaTeX & BibTeX Source | Standalone Verifier | Verified Refs | Status |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| **Paper A** *(Reality)* | *Exact Carry-Independent $C_3$ Quotient Dynamics in Involutive ARX Constructions: Linear Skeletons, Nonlinear Differential Invariants, and Marginal Energy Floors* | [`PAPER_A_REVISED.md`](papers/paper-a-c3/PAPER_A_REVISED.md) | [`paper_a.tex`](papers/paper-a-c3/latex/paper_a.tex) / [`references.bib`](papers/paper-a-c3/latex/references.bib) | [`verify_c3.py`](verification/verify_c3.py) | 12 | `TECHNICAL_TEXT_FROZEN` `LITERATURE_AUDIT_COMPLETED_V1` |
| **Paper B** *(Observation)* | *Non-Normal Dyadic Response Geometry in ARX Ciphers: Signal Structure, Normalization Bias, and Limits of Coarse-Grained Transport Interpretation* | [`PAPER_B_REVISED.md`](papers/paper-b-dyadic-response/PAPER_B_REVISED.md) | [`paper_b.tex`](papers/paper-b-dyadic-response/latex/paper_b.tex) / [`references.bib`](papers/paper-b-dyadic-response/latex/references.bib) | [`verify_transport.py`](verification/verify_transport.py) | 7 | `TECHNICAL_TEXT_FROZEN` `LITERATURE_AUDIT_COMPLETED_V1` |
| **Paper C** *(Learnability)* | *Pre-Training Walsh–NTK Spectral Alignment and Bijective $\mathrm{GL}(8, \mathbb{F}_2)$ Basis Realignment in Short-Budget Neural Differential Distinguishers* | [`PAPER_C_REVISED.md`](papers/paper-c-neural-learnability/PAPER_C_REVISED.md) | [`paper_c.tex`](papers/paper-c-neural-learnability/latex/paper_c.tex) / [`references.bib`](papers/paper-c-neural-learnability/latex/references.bib) | [`verify_learnability.py`](verification/verify_learnability.py) | 10 | `TECHNICAL_TEXT_FROZEN` `LITERATURE_AUDIT_COMPLETED_V1` |
| **Paper D** *(Adaptability)* | *Post-Saturation Output-Margin Rigidity, Probabilistic Calibration Barriers, and Task-Dependent Feature Adaptation in Two-Layer ReLU Parity Transfer* | [`PAPER_D_REVISED.md`](papers/paper-d-output-rigidity/PAPER_D_REVISED.md) | [`paper_d.tex`](papers/paper-d-output-rigidity/latex/paper_d.tex) / [`references.bib`](papers/paper-d-output-rigidity/latex/references.bib) | [`verify_calibration.py`](verification/verify_calibration.py), [`verify_statistics.py`](verification/verify_statistics.py) | 13 | `TECHNICAL_TEXT_FROZEN` `LITERATURE_AUDIT_COMPLETED_V1` |

---

## Obtaining Compiled PDFs

### Option 1: Download from GitHub Actions Artifacts
Every push affecting `papers/**/latex/**` triggers the **[`Build Paper PDFs`](.github/workflows/build-pdfs.yml)** GitHub Actions workflow (`xu-cheng/latex-action@v3` with `-halt-on-error` and unresolved-reference checks). Open the latest successful workflow run under the **Actions** tab and download the **`compiled-papers-pdf`** artifact containing:
- `paper_a.pdf`
- `paper_b.pdf`
- `paper_c.pdf`
- `paper_d.pdf`

### Option 2: Compile Locally with TeX Live / MiKTeX
Each `papers/<paper-dir>/latex/` folder is self-contained and uses only standard arXiv-compatible LaTeX packages (`article`, `amsmath`, `amssymb`, `amsthm`, `booktabs`, `graphicx`, `geometry`, `lmodern`, `microtype`, `xurl`, `hyperref`):

```bash
cd papers/paper-a-c3/latex
pdflatex paper_a.tex && bibtex paper_a && pdflatex paper_a.tex && pdflatex paper_a.tex
```
*(Repeat analogously for `paper_b`, `paper_c`, and `paper_d`, or run `latexmk -pdf -interaction=nonstopmode -halt-on-error paper_a.tex`.)*

---

## Verification Quickstart & Reproducibility Scope

### Quick Local Verification (CPU, < 5 Seconds, Requires `python >= 3.10` and `numpy`)

```bash
python verification/verify_c3.py
python verification/verify_transport.py
python verification/verify_learnability.py
python verification/verify_calibration.py
python verification/verify_statistics.py
```
*(On Windows where `python` is not on `PATH`, substitute `py` for `python`.)*

### Honest Reproducibility Scope
- **Completed (Level 1 & Level 2 — Algebraic Proofs, Randomized Checks & Saved-Data Re-Computation):**
  - `verify_c3.py` exhaustively verifies Theorem 1 over $\mathbb{F}_2$, runs $589{,}824$ independent random-per-round-key nonlinear ARX quotient transitions for Theorem 2 (`0` violations), and checks `results/raw/paperA_validationA_log.json`.
  - `verify_transport.py`, `verify_learnability.py`, `verify_calibration.py`, and `verify_statistics.py` recompute analytical NTK eigenvalues ($\mu_1 / \mu_3 \approx 271.2\times$), recompute Pearson correlations from raw task arrays, verify analytical Bayes KL barriers $\mathrm{KL}_{\text{init}}$, and check arithmetic / factorial identities on saved JSON logs (failing explicitly if any required JSON file is absent).
  - Full per-seed raw arrays, unclipped/clipped $L \times L$ response matrices, and all $20$ $\mathrm{GL}(8, \mathbb{F}_2)$ binary matrices + 256-entry lookup tables from the revised audit experiments are archived in `results/audit_revisions/` (`paperB_audit_sensitivity_log.json`, `paperC_audit_revised_log.json`, `paperD_audit_revised_log.json`), generated by the standalone Colab GPU scripts in `experiments/audit_revisions/`.
- **Not Yet Completed (`FULL_REPRODUCTION_NOT_COMPLETED`):**
  - Full clean-room, third-party GPU re-execution of all simulation and training scripts from scratch (and multi-seed re-execution of Paper A's single-seed $N = 200{,}000$ Monte Carlo log `val_a_c3.py`) has not yet been completed.

---

## Repository Layout

```text
information-dynamics/
├── README.md                          # Project overview, status, build & verification guide
├── NOVELTY_LEDGER.md                  # Claim-by-claim technical proof vs. novelty classification (A-01..D-04)
├── CITATION.cff                       # Citation metadata (MIT License)
├── .github/workflows/build-pdfs.yml   # Automated LaTeX/BibTeX PDF compilation & reference check
├── papers/
│   ├── paper-a-c3/                    # Paper A: PAPER_A_REVISED.md, latex/{paper_a.tex, references.bib}, DRAFT_ARCHIVE.md
│   ├── paper-b-dyadic-response/       # Paper B: PAPER_B_REVISED.md, latex/{paper_b.tex, references.bib}, DRAFT_ARCHIVE.md
│   ├── paper-c-neural-learnability/   # Paper C: PAPER_C_REVISED.md, latex/{paper_c.tex, references.bib}, DRAFT_ARCHIVE.md
│   └── paper-d-output-rigidity/       # Paper D: PAPER_D_REVISED.md, latex/{paper_d.tex, references.bib}, DRAFT_ARCHIVE.md
├── experiments/
│   ├── audit_revisions/               # Self-contained Colab GPU scripts for revised Paper B, C, D audit suites
│   └── original_extracted/            # Read-only baseline scripts extracted verbatim from the original notebook
├── results/
│   ├── audit_revisions/               # Multi-seed logs with Student-t CIs, null controls, and per-seed raw records
│   └── raw/                           # Baseline validation JSON logs
├── verification/                      # Fast standalone verification scripts (verify_c3, transport, learnability, calibration, statistics)
├── manifests/claims.json              # Baseline claim manifest
├── demos/note_toy_rsa/                # Standalone pedagogical 16-bit Toy-RSA demo for Note article (independent of Papers A–D)
└── archive/                           # Read-only SHA-256-verified historical audit snapshots (preserved verbatim)
```

### Companion Pedagogical Demo (`demos/note_toy_rsa/`)
See **[`demos/note_toy_rsa/README.md`](demos/note_toy_rsa/README.md)** for a standalone visual demonstration prepared for an accompanying Note article. Using 16-bit textbook Toy-RSA ($N = 64{,}507$), it illustrates coordinate-basis learnability (`Raw 49.70%` / `GL(16, F2) 50.19%` vs. `Secret CRT 84.19%` / `Decrypted 100.00%`) alongside Paper B's pure-noise normalization bias (`Pure Noise W-NN = 0.300, DB = 0.849` vs. `SPECK32 R=4 W-NN = 0.177, DB = 0.064`), strictly outside the formal claims of Papers A–D.

---

## 日本語概要（Japanese Overview）

本リポジトリは、離散暗号力学系とニューラルネットワークの学習・転移力学を横断する **4 本の独立した技術プレプリント（Paper A〜D）** と、それらの実験データ・検証コード・監査スナップショットを「原本改変ゼロ・過大主張ゼロ」の方針で公開・保全するプロジェクトです。

- **4 段階の問題意識**（※単一の「万物理論」を主張するものではなく、4 つの独立研究をつなぐ方法論的な問いです）：
  1. **Paper A（Reality / 実在する対称性）**：線形骨格の周期 3 対称性（Theorem 1）が、非線形モジュラ加算のキャリーを入れてもなお「任意の共通ラウンド鍵のもとで確率 1 で生き残る 2 ビット商力学」（Theorem 2）を生む条件を厳密に証明（標準非対合 ARX 暗号への攻撃ではなく、対称対合設計が持つ構造的退化の分類）。
  2. **Paper B（Observation / 観測器のバイアス）**：Walsh–Hadamard ダイアディック殻応答行列において、非負クリッピング `max(0, ·)`・自由度除算 $2^{-j}$・列正規化を組み合わせると、**信号ゼロの一様乱数ノイズだけから高い非正規性（`W-NN`）や詳細釣り合い破れ（`DB`）が偽陽性として生成される**ことを対照実験と厳密二次モーメント解析で実証し、信号強度を併記して高 SNR 構造（`Pure-Carry`, `SPECK32 R=2..4`）と減衰領域を切り分け。
  3. **Paper C（Learnability / 座標基底と短予算学習可能性）**：8-bit 出力差分窓に対する浅い ReLU MLP 識別器が、高次 Walsh マスク優位な問題で停滞する現象を 2 層 ReLU NTK 固有値の急減（$d=1 \to 3$ で約 $271$ 分の $1$）と情報保存全単射基底変換 $\mathrm{GL}(8,\mathbb{F}_2)$（厳密 3 分割・5 シード Student-$t$ 95% CI）で診断。
  4. **Paper D（Adaptability / 飽和後出力マージン剛性と特徴適応の符号反転）**：$2^{12}=4{,}096$ 全状態厳密評価の 12-bit パリティ転移ベンチマークにおいて、旧タスクの確率当てはまりが Bayes 最適へ改善し続ける過程で生じる初期 KL 障壁 $\mathrm{KL}_{\text{init}}(\varepsilon_{\text{old}}, \varepsilon_{\text{new}}, \gamma)$ を定式化・実証し、さらに 25 独立シード（うち新規 20 シードのホールドアウト追試を含む）により、同一の特徴有効ランク収縮（$R_\Phi: 26.71 \to 21.35$）のもとでも変数重複のある直交タスク（`Partial-Orth`: $\Delta\mathrm{FAB} > 0$）と重複のない直交タスク（`Disjoint-Orth`: $\Delta\mathrm{FAB} < 0$）で特徴適応変化が逆符号になることを確認。
- **現在の管理ステータス**：全 4 論文とも `TECHNICAL_TEXT_FROZEN | LITERATURE_AUDIT_COMPLETED_V1 | FULL_REPRODUCTION_NOT_COMPLETED`（技術本文凍結・全 42 件の一次文献書誌照合完了・保存データおよび代数定理の独立検証スクリプト完備／第三者による全 GPU 学習のゼロからの独立再実行は未完了）。各主張の新規性区分は [`NOVELTY_LEDGER.md`](NOVELTY_LEDGER.md)、Note 記事連動の 16-bit Toy-RSA 解説デモは [`demos/note_toy_rsa/`](demos/note_toy_rsa/README.md) を参照してください。
