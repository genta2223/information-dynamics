# 暗号解析探索ログ一覧：Step 2.5〜3.5 ＆ Exp 1〜16 統合インデックス

- **対象ディレクトリ**: `/content/drive/MyDrive/crypto/toy_hash_20261208/` (`G:\マイドライブ\crypto\toy_hash_20261208\`)
- **収録範囲**:
  - 基礎差分探索（`step25`, `step3`, `step35`）
  - 3 大ファミリー相転移・機械学習・複素スペクトル・トポロジー（`exp1`〜`exp8`）
  - Parseval 集中度・V 字スペクトル凝縮・実戦暗号スケールアップ・最終記憶 3 点セット（`exp9`〜`exp12`）
  - 統一情報緩和スイート（L 字情報相空間・自由度正規化 2-adic 重心輸送・全カット Schmidt エントロピー・BBP 相転移・Exact DMD）＆ 実戦暗号 2-adic スケール法則（`exp13`〜`exp14`）
  - **新規追加：Coherent Memory Energy（Split-Sample 交差内積）による観測器バイアス分離・Haar=Walsh=1D-FFT 厳密等価性・2D 2-adic 地図・5 系統 Data Collapse（`exp15`）＆ 階層保存 vs 階層混合 4 ミニマルモデル・Bit-Reverse 対合トラップ・Toy-AES / 公式 Keccak-$f[25]$ 横断状態方程式（`exp16`）**
  - **合計**: 全 21 JSON ログ ＋ 18 PNG プロット
- **最終更新**: 2026-12-08 (JST)

---

## 1. 全 21 JSON ログ ＆ プロット総合カタログ

| フェーズ | ログファイル (`*.json`) | 対応プロット (`*.png`) | 対象暗号 / 状態幅 | 主題とコア指標 |
| :--- | :--- | :--- | :--- | :--- |
| **Step 2.5** | `step25_multiround_collision_log.json` | — | Toy-SPN 弱鍵 (16-bit DM) | 手動関連鍵差分 (`dm == dk` で 1 段目相殺)：`R=2` (`0x5000`, $2^{-2}$), `R=3` (`0x0005`, $2^{-5}$) 衝突実証 |
| **Step 3** | `step3_milp_differential_log.json` | — | Toy-SPN 弱鍵 (16-bit DM) | HiGHS MILP 厳密 DDT 探索：`R=3` で重み `4.0 bits` (`0x0B00/0x0200`) 発見、`R=5, 6` は 60s 時間切れ |
| **Step 3.5** | `step35_security_bound_log.json` | — | Toy-SPN 弱鍵 (16-bit DM) | 2 段階 MILP（最小アクティブ S-box 下界＋`w <= 15` カット）：`R=5` (`13b`), `R=6` (`14b`) 厳密解突破 |
| **Exp 1** | `exp1_phase_transition_log.json` | `exp1_phase_transition_plot.png` | Toy-SPN 弱鍵 (16-bit DM) | OR-Tools CP-SAT 相転移：`R=2..6` (`2, 4, 9, 13, 14b`) → **`R=7..9` `PROVEN_SAFE (> 15 bits)`** |
| **Exp 2** | `exp2_strong_ks_log.json` | `exp2_before_after_plot.png` | Toy-SPN 強化鍵 (16-bit DM) | 鍵スケジュールへ毎段 1 S-box 追加：`R=2..5` (`4, 7, 9, 13b`) → **`R=6` `PROVEN_SAFE`（1 段前倒し防御）** |
| **Exp 3** | `exp3_linear_parity_log.json` | `exp3_linear_parity_plot.png` | Toy-SPN 弱鍵 (16-bit DM) | 線形解読（$\mathbb{F}_2$ パリティ LAT, コスト $2W$）：`R=2..4` (`4, 8, 12b`) → **`R=5..9` `PROVEN_SAFE (> 14b)`** |
| **Exp 4** | `exp4_algebraic_mimc_log.json` | `exp4_algebraic_mimc_plot.png` | Toy-MiMC ($\mathbb{F}_{65537}$) | 雪崩効果は `R=1` で `50.29%` だが、`R=1..10` ($\deg=3^R < p-1$) で **NTT 多項式補間により秘密鍵一撃復元**。`R=11` エイリアシング崩壊で安全化 |
| **Exp 4B** | `exp4b_poseidon_hades_log.json` | `exp4b_poseidon_hades_plot.png` | Toy-Poseidon ($\mathbb{F}_{65537}^3$) | HADES (`2F+(R-4)P+2F`) vs 部分空間スキップ攻撃 `(0, x, 16383x)`：Partial-only は 2 段素通り陥落、HADES は S-box 42% 削減で `R=11` 完全防御 |
| **Exp 5** | `exp5_arx_carry_log.json` | `exp5_arx_carry_plot.png` | Toy-ARX (16-bit DM) | Lipmaa–Moriai CP-SAT：固定鍵は `R=2..5` (`6, 9, 12, 14b`) 解発見・`R=9` `PROVEN_SAFE`。関連鍵は `dm=0, dk=0xFFFF` で全ラウンド重み `0` 完全衝突 |
| **Exp 6** | `exp6_boundary_resnet_log.json` | `exp6_boundary_comparison_plot.png` | SPN 強化鍵 ＆ Toy-ARX | Gohr 型 4ch ResNet：SPN 強化鍵は `R=5` (`51.66%, +10.5σ`) 迄突破、Toy-ARX (`0x0080`) は `R=4` (`80.00%, +189.8σ`) 迄突破 |
| **Exp 6B** | `exp6b_staged_ensemble_log.json` | `exp6b_staged_ensemble_plot.png` | Toy-ARX (`dm=0x0080`) | 公開 1 段巻き戻し `dy_{R-1}` ＋ 転移 ResNet ＋ LightGBM：`R=5` を `50.57%` → **`64.52% (+91.8σ)`** へ突破（`R=6` で減衰） |
| **Exp 7** | `exp7_generator_breach_log.json` | `exp7_generator_breach_plot.png` | Toy-ARX (`dm=0x2801` 発見) | 進化的 Generator が旧 `0x0080` 比 **33.4 倍**強い `dm=0x2801` を自動発見：**`R=6` を Ensemble `53.33% (+29.8σ)` で突破**、`R=7` も LGB 単独 `51.14% (+10.2σ)` 検知 |
| **Exp 8** | `exp8_complex_topology_log.json` | `exp8_complex_topology_plot.png` | Toy-ARX (`dm=0x2801`) | **8A**: 1 段巻戻し空間の WHT (`0x0109`, `SNR=11.58x`) ＆ 複素 2D-FFT (`(128,112)`, `10.45x`) で **`R=7` 明確突破 → `R=8` 崩壊**。<br>**8B**: 65,536 頂点トポロジーは `R=3〜4` で Flajolet–Odlyzko 理論値収束（不動点のみ DM 不変量 `1.00`） |
| **Exp 9** | `exp9_parseval_concentration_log.json` | `exp9_parseval_concentration_plot.png` | Toy-ARX (`dm=0x2801`, `N=4M`) | 上位バイト Feedforward 補正 (`de = h0 ^ h1 ^ dm`) 確認 ＋ **Parseval 等式誤差 $\le 2.8\times 10^{-14}$** ＋ 総エネルギー $E_{\mathrm{net}}$ と正規化有効モード数 $N_{\mathrm{eff}}/\text{Rand}$ の **V 字凝縮 (`R=6` 極小 `0.0368`)** 発見 |
| **Exp 10** | `exp10_vcurve_universality_log.json` | `exp10_vcurve_universality_plot.png` | SPN (弱/強) ＆ ARX (2 差分) (`N=2M`) | **4 構成すべてで熱化直前の「V 字スペクトル凝縮（$N_{\mathrm{eff}}$ 極小化）」が普遍的に出現**することを確認（V 字底 `R=4〜6` → 熱化 `R=6〜8`） |
| **Exp 11** | `exp11_real_ciphers_log.json` | `exp11_real_ciphers_plot.png` | **SPECK32/64** ＆ **SHA-256** (`N=2M`) | 実戦暗号へのスケールアップ：**SPECK32/64** (Gohr 差分 `0x0040/0x0000`) で `R=6` に劇的な V 字底 (`Neff=0.0009`) → `R=8` 熱化、**Reduced SHA-256** (`W[0]` MSB 反転) で `word a` が `R=3` (`0.0013`)→`R=4` 熱化、`word e` が `R=4` (`0.0100`)→`R=5` 熱化を観測 |
| **Exp 12** | `exp12_last_memory_trio_log.json` | `exp12_last_memory_trio_plot.png` | Toy-ARX ＆ SPN 強化鍵 (`N=100k〜4M`) | 「熱化直前の最後の記憶」3 点検証：<br>**12E**: 標本数 $N$ スケーリングと最小散逸モデル比較<br>**12B**: 2-adic Haar 詳細エネルギー階層（未正規化では ARX `R=7` で `bit 3` に `60.8%` 局在）<br>**12C**: $256\times 256$ テンソル Schmidt (SVD) 有効ランク（単調エンタングルメント増大 `0.007 → 1.000`） |
| **Exp 13** | `exp13_unified_relaxation_log.json` | `exp13_unified_relaxation_plot.png` | Toy-ARX vs Toy-SPN 強化鍵 (`N=4M`) | 統一情報緩和スイート 5 本立て：**13A** L 字情報相空間軌道・**13B** 自由度正規化 ($D_j / 2^j$) 2-adic 重心輸送・**13C** 全カット Schmidt エントロピー・**13D** BBP 外れ値消失相転移・**13E** Exact DMD 長寿命固有モード (`0x0109`, `3.26 bits/round`) |
| **Exp 14** | `exp14_real_ciphers_2adic_bbp_log.json` | `exp14_real_ciphers_2adic_bbp_plot.png` | **SPECK32/64** ＆ **SHA-256** (`N=4M`) | 実戦暗号の 2-adic 絶対 LSB シェルター法則（SPECK `R=7` で `bit 1` に `97.4%` 凝縮）＆ 実戦暗号の L 字軌道・BBP 相転移 (`R=8` / `R=4, 5` 外れ値消失) |
| **Exp 15** `[NEW]` | `exp15_coherent_shelter_collapse_log.json` | `exp15_coherent_shelter_collapse_plot.png` | SPECK32/64, SHA-256, Toy-ARX, Toy-SPN | **15A**: クリップ付き $\mu_{\mathrm{Haar}}$ の帰無仮説バイアス解明（純ノイズでも平均 `4.94` へ低ビット偏倚）＋ **Split-Sample 交差内積（Coherent Memory Energy）** による真偽分離（SPECK `R=7` `b1` は **`+13,438σ` の本物**、`R=8` は **`-1.19σ` の純ノイズ**！）<br>**15B**: **Haar = Walsh = 1D-FFT スケール別エネルギー厳密一致（誤差 `5.9e-17`）** ＆ 2D 2-adic 地図ピーク `(dx_R=b0, dy_{R-1}=b3)`<br>**15F**: 横軸 $\log_{10}\mathrm{SNR}_E$ による **5 系統マスター曲線 Data Collapse（状態方程式）** |
| **Exp 16** `[NEW]` | `exp16_mechanism_families_log.json` | `exp16_mechanism_families_plot.png` | 4 ミニマルモデル ＋ Toy-AES ($\mathrm{GF}(2^4)$) ＋ **公式 Keccak-$f[25]$** | **16A**: 2-adic 階層保存 vs 階層混合の機構実験（`rot(0,0)` の LSB 永久凍結・`rot(1,1) → rot(3,2)` の緩和加速・**`Bit-Reverse` 毎段反転の対合再帰トラップ発見**）<br>**16B**: ARX・SPN・**Toy-AES (MDS MixColumns)**・**公式 Keccak-$f[25]$ ($\theta,\rho,\pi,\chi,\iota$)** の異種 4 ファミリー Data Collapse と Coherent 2-adic 重心プロファイル比較 |

---

## 2. Phase 1〜2（Step 2.5〜Exp 8）：暗号ファミリー別・攻撃階層の確立（要点）

1. **第 1 層（単一入力・大域統計の収束：`R = 1〜4`）**: 1-bit 反転の雪崩効果（MiMC `R=1`, ARX `R=2〜3`, SPN `R=4`）と 65,536 頂点 Functional Graph のトポロジー（`R=3〜4` で Flajolet–Odlyzko 理論値収束；不動点数のみ DM 全単射不変量 `1.00`）は早期に飽和する。
2. **第 2 層（CP-SAT 単一経路境界：`R = 5〜7` / 代数次数境界：`R = 11`）**: 単一トレイル CP-SAT では SPN 線形 `R=5`、強化鍵差分 `R=6`、弱鍵差分 `R=7` で `PROVEN_SAFE`。$\mathbb{F}_{65537}$ 代数系（MiMC / Poseidon HADES）は `R=10` まで NTT 多項式補間で鍵復元され、`R=11` ($\deg \ge p-1$) で安全化する。
3. **第 3 層（公開 1 段巻き戻し ＋ 進化的 Generator ＋ ML 識別器：`R = 5〜6` 突破、`R = 7` 予兆）**: Toy-ARX で公開逆算 `dy_{R-1}` と進化的 Generator が発見した最弱差分 `dm=0x2801`（旧 `0x0080` 比エネルギー 33.4 倍）により、`R=6` を Ensemble `53.33% (+29.8σ)` で突破し、`R=7` も LightGBM 単独 `51.14% (+10.2σ)` で検知。
4. **第 4 層（差分-線形 WHT ＆ 複素トーラス 2D-FFT スペクトル境界：`R = 7` 突破 → `R = 8` 熱化）**: 1 段巻き戻し分布の WHT (`mask=0x0109`, `SNR=11.58x`) と複素 2D-FFT (`freq=(128,112)`, `10.45x`) が `R=7` を明確突破し、`R=8` でノイズ床へ崩壊。

---

## 3. Phase 3〜4（Exp 9〜14）：V 字スペクトル凝縮・L 字相空間・BBP 相転移・実戦暗号スケールアップ（要点）

- **V 字スペクトル凝縮と L 字情報相空間軌道（`Exp 9〜13A`）**: 正規化有効モード数 $X = \widetilde{N}_{\mathrm{eff}}$ とテンソル SVD 有効ランク $Y = \widetilde{R}_{\mathrm{eff}}$ の平面上で、すべての反復暗号は「低もつれ ($Y \approx 0.01$) のまま少数固有モードへ極限凝縮する水平圧縮フェーズ（V 字の谷：Toy-ARX `R=6`, SPECK32/64 `R=6`, SHA-256 `R=3, 4`）」から「最後の 1〜2 段で Volume Law へ急上昇する垂直熱化フェーズ」を経て `(1, 1)` に達する **L 字軌道**を描く。
- **ランダム行列 BBP 相転移と Exact DMD（`Exp 13D/E, 14B`）**: 熱化ラウンドは、偏差行列の特異値が BBP ノイズ上端以下へ沈み **突出特異値（Outliers）が `0` 個になる瞬間**として一意に定まり（Toy-ARX `R=8`, SPECK32/64 `R=8`, SHA-256 `a: R=4` / `e: R=5`）、熱化直前の長寿命モードは Exact DMD（第 1 固有値 $|\lambda_1| = 0.1044$, `3.26 bits/round`, マスク `0x0109`）として抽出される。
- **2-adic 絶対 LSB シェルター現象と残された監査課題（`Exp 14A` → `Exp 15A` へ）**: `Exp 14A` で 16-bit ワードの SPECK32/64 でも自由度正規化重心 $\mu_{\mathrm{Haar}}$ が `R=6` (`0.700`), `R=7` (`0.981`, `bit 1` に `97.4%`)、さらに熱化後の `R=8` でも見かけ上 `1.355` と低ビット値を示したため、「`R=7` と `R=8` のどこまでが真の暗号記憶で、どこからが自由度重み $1/2^j$ による観測器ノイズバイアスか？」を厳密に分離する必要が生じた。これが `Exp 15` の出発点となった。

---

## 4. Phase 5（新規追加 Exp 15〜16）：観測器バイアスの完全除去・基底等価性・普遍状態方程式（Data Collapse）・2-adic 階層混合メカニズム

---

### 4.1 `Exp 15`：Coherent Memory Energy・3 基底厳密等価性・5 系統 Data Collapse（`exp15_coherent_shelter_collapse_log.json`）

#### (1) `Exp 15A`：クリップ付き $\mu_{\mathrm{Haar}}$ の帰無仮説バイアス発見と「Split-Sample Coherent Memory Energy」による決着
- **観測器バイアスの定量化 (`exp15a_null_mu_stats`)**:
  - 完全一様乱数（信号ゼロの純ノイズ、`N = 2,000,000`）に対して自由度正規化・ゼロクリップ付き $\mu_{\mathrm{Haar}} \in [0, 15]$ を 200 回試行したところ、理論中央値 `7.5` ではなく **`mean = 4.942`, `median = 3.745`, 下位 5% 点 `p05 = 0.677`, `p10 = 1.056`** へ強く LSB 側に偏ることが判明した（理由：スケール $j$ の自由度は $2^j$ 個あるため、単一サンプルから $(D_j - \text{noise})/2^j$ を計算して負値を 0 にクリップすると、分散が $1/2^{j/2}$ で大きい `bit 0, 1, 2` の正側揺らぎが支配的に残るため）。したがって **`Exp 14` の SPECK32/64 `R=8` で見えた $\mu_{\mathrm{Haar}} = 1.355$ は帰無分布の `p10` 圏内の純粋な観測器ノイズアーチファクト**であった！
- **解決策：独立 2 標本交差内積（Coherent Memory Energy）**:
  - データを独立な 2 半分 $A, B$（各 $N_A = N_B = 2{,}000{,}000$）に分割し、自己二乗ではなく **スケール別スペクトル偏差の交差内積 $\langle \delta \hat{p}_A, \delta \hat{p}_B \rangle_j$** から不偏 $Z$ スコア（帰無仮説下で全ビット厳密に平均 `0`・標準偏差 `1` の標準正規分布）を構成した結果、**真の LSB シェルター記憶と熱化ノイズが 10,000 倍以上のコントラストで完全分離**された：

| 対象暗号 (独立分割 $N_A=N_B=2\text{M}$) | Round `R` | 下位スケール Coherent $Z$ スコア (`b0`, `b1`, `b2`, `b3`) | 全体 / 下位統合 Coherent $Z$ | 最大ビット `(bit, Z)` | 厳密判定 |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **SPECK32/64** (`0x0040/0x0000`, 16b `dy_{R-1}`) | **`R=6`** | `b0: +250,905σ`, **`b1: +698,787σ`**, `b2: +1.39σ`, `b3: +1,196σ` (他 `b8: +50,272σ`) | `z_lo4 = +320,818.6σ` | **`b1 (+698,786.7σ)`** | **圧倒的 LSB コヒーレント記憶** |
| | **`R=7`** | `b0: +159.9σ`, **`b1: +13,438.1σ`**, `b2: -0.88σ`, `b3: +40.5σ` (他 `b10: +40.3σ`) | **`z_lo4 = +4,977.3σ`** | **`b1 (+13,438.1σ)`** | **真の絶対 LSB シェルター実証！** |
| | **`R=8`** | `b0: -0.06σ`, `b1: -1.19σ`, `b2: -0.05σ`, `b3: -0.28σ` | **`z_lo4 = -0.68σ`** | `b11 (+1.12σ)` | **全 16 スケール $|Z| \le 1.73\sigma$（完全熱化！）** |
| | **`R=9`** | `b0: -0.22σ`, `b1: +0.32σ`, `b2: +0.38σ`, `b3: +0.18σ` | `z_lo4 = +0.39σ` | `b7 (+1.42σ)` | **完全熱化（残響ゼロ）** |
| **Toy-ARX** (`dm=0x2801`, 8b `dy_{R-1}`) | **`R=6`** | `b0: +3,208σ`, **`b1: +8,669σ`**, `b2: +118σ`, `b3: +2,841σ` (`b6: +1,441σ`) | `z_16b = +1,596.9σ` | **`b1 (+8,668.6σ)`** | **低ビット中心のコヒーレント凝縮** |
| | **`R=7`** | **`b0: +68.0σ`**, `b1: -0.67σ`, `b2: +6.54σ`, **`b3: +155.1σ`** | **`z_16b = +81.54σ`** | **`b3 (+155.14σ)`** | **`b3` ＆ `b0` に真の最終記憶！** |
| | **`R=8`** | `b0: +0.88σ`, `b1: +0.12σ`, `b2: -0.40σ`, `b3: +2.63σ` | `z_16b = +2.31σ` | `b3 (+2.63σ)` | **実質ノイズ床（$< 3\sigma$）** |

#### (2) `Exp 15B`：3 大直交基底（Haar = Walsh = 1D-FFT）のスケール別エネルギー厳密一致と 2D 2-adic 地図
- **数学的・数値的厳密等価性**: 16-bit 空間の各 2-adic スケール部分空間 $V_j$（次元 $2^j$）において、2-adic Haar ウェーブレット詳細エネルギー・Walsh–Hadamard (WHT) ダイアディック帯域エネルギー・複素 1D-FFT の 2 べき約数周波数シェルエネルギーを比較した結果、実暗号分布（`R=7`）上で
  $$\max |\mathrm{Haar} - \mathrm{Walsh}| = 5.919 \times 10^{-17}, \qquad \max |\mathrm{Haar} - \text{1D-FFT}| = 5.909 \times 10^{-17}$$
  と **倍精度浮動小数点の機械イプシロン限界で厳密一致**することを確認（同じ 2-adic 商群フィルトレーションの単なるユニタリ基底変換であるため、スケール階層エネルギーは基底選択に一切依存しない普遍量である）。
- **2D 2-adic 直積エネルギー地図 ($V_i \otimes V_j$)**: Toy-ARX `R=7` の $9 \times 9$ スケール地図において、1 自由度あたり最大正味エネルギー密度のピークセルは **`(dx_R = b0, dy_{R-1} = b3)`（密度 `0.0003882`）** となり、`Exp 8A` で個別に見つけていた WHT `mask = 0x0109`（上位 `0x01` = `b0`, 下位 `0x09` $\in V_3$）および複素 2D-FFT `freq = (128, 112)`（$\omega_1=128 \leftrightarrow b_0$, $\omega_2=112=7\times 16 \leftrightarrow b_3$）を単一の 2-adic 直積セルとして完全統一した。

#### (3) `Exp 15F`：暗号熱化の「状態方程式」— 5 系統 Data Collapse
ラウンド数 $R$（暗号ごとに異なる離散時間）を消去し、**総エネルギー信号対雑音比 $\log_{10} \mathrm{SNR}_E = \log_{10}(E_{\mathrm{net}} / E_{\mathrm{noise}})$** を共通の制御変数（有効逆温度）にとると、**Toy-ARX・Toy-SPN・SPECK32/64・SHA-256 (`word a`)・SHA-256 (`word e`) の全 5 系統の $F_{\mathrm{WHT}}$ と $T_{\mathrm{SVD}}$ が単一の普遍クロスオーバー曲線上に重なる（Data Collapse）**ことを発見：
- **高 SNR 凝縮域（$\log_{10} \mathrm{SNR}_E \in [+3.5, +0.8]$）**: $T_{\mathrm{SVD}} \approx 0.01\sim 0.19$ と低もつれのまま、$F_{\mathrm{WHT}}$ が極小値（`0.0009 〜 0.27`）へ落ち込む。
- **臨界クロスオーバー点（$\log_{10} \mathrm{SNR}_E \approx 0 \sim -0.6$）**: 全暗号共通で $\mathrm{SNR}_E \sim 10^{-0.5}$（正味信号エネルギーが背景標本ノイズ総量の約 $1/3$）を通過する瞬間に $T_{\mathrm{SVD}}$ が `0.53 〜 0.79`（Toy-ARX `R=7`: `SNR=-0.50, T=0.79`; Toy-SPN `R=6`: `SNR=-0.62, T=0.68`; SPECK `R=7`: `SNR=-0.51, T=0.53`; SHA-256 `e` `R=4`: `SNR=+0.20, T=0.10`）へ急立ち上がりする。
- **熱平衡飽和域（$\log_{10} \mathrm{SNR}_E \le -2.2$）**: 全 5 系統とも $(F_{\mathrm{WHT}}, T_{\mathrm{SVD}}) = (1.000 \pm 0.005,\; 1.000 \pm 0.004)$ へ完全に収束。

---

### 4.2 `Exp 16`：2-adic 階層保存 vs 階層混合メカニズムと異種 4 ファミリー比較（`exp16_mechanism_families_log.json`）

#### (1) `Exp 16A`：なぜ LSB シェルターが生まれ、どうすれば壊れるのか？（4 ミニマルモデル対照実験、`dm=0x0001`, $N = 2\times 10^6$）
8-bit × 2 ワードの純粋置換（フィードフォワードなし）上で、ビット回転（2-adic 階層混合演算）だけを 4 通りに変化させた対照実験により、LSB シェルターの物理的生成条件と**予想外の設計トラップ**が明らかになった：

| ミニマルモデル | 2-adic 階層に対する作用 | `R=5` 時点の $\log_{10} E_{\mathrm{net}}$ | `R=6` 時点の Coherent 最大 $Z$ | `R=7` 時点の Coherent 重心 $\mu_{\mathrm{coh}, y}$ (最大 $Z$) | メカニズム結論 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Pure Carry (`rot 0, 0`)** | **階層完全保存**（加算キャリーは下位→上位への一方向のみ） | `+1.891` | `+1,414,214σ` | **`0.014`** (`b0 = +1,000,000σ` 固定!) | **永久凍結トラップ**：LSB `b0` はキャリー入力を一切受けないため、何ラウンド回しても相関 `1.0` で永久に熱化しない |
| **2. Weak Mix (`rot 1, 1`)** | **弱階層混合**（毎段 1 bit ずつ隣接スケールへシフト） | `+0.449` | `+464.3σ` | **`1.938`** (`b2 = +44.54σ` 残存) | ゆっくりと高位→低位へ輸送され、`R=7` でもまだ `44.5σ` の有意な低ビット記憶が残る |
| **3. Standard ARX (`rot 3, 2`)** | **非共役・強階層混合**（互いに素に近い `3` と `2` の非対称回転） | `-1.454` (`b0: +42.8σ`) | **`+2.20σ` (熱化完了!)** | **`NOISE`** (`+0.73σ`, `F_wht=1.008`) | 異なるスケール間を効率よくかき混ぜ、**`R=5` で最後の LSB 記憶 (`\mu=0.259`) を吐き出して `R=6` で完全熱化** |
| **4. Bit-Reverse Mix (`BITREV8`)** | **毎段 MSB $\leftrightarrow$ LSB 完全反転**（一見「最強の階層破壊」に見える対合） | **`+2.630` (最悪!)** | **`+1,000,000σ`** | **`0.101`** (`b0 = +1,000,000σ` 凍結!) | **【対合再帰トラップ発見】** ビット反転は対合（$\mathrm{rev}^2 = \mathrm{id}$）であるため、偶数ラウンドごとに元の LSB が再び LSB へ戻ってきてしまい、`Pure Carry` 以上に熱化が阻害される（`R=7` でも `E_net = 108.5`）！ |

> **暗号設計上の重要教訓**: 2-adic シェルターを素早く解消するには、単に「LSB と MSB を入れ替える対称・対合演算（Bit-Reverse）」を入れては逆効果（周期 2 の往復共鳴トラップ）であり、**SPECK や ChaCha のように「ワード長と互いに素・かつ左右非対称な巡回シフト（`rot 3, 2` や `rot 7, 2`）」によって 2-adic 階層を非可逆に巡回混合することが不可欠**である。

#### (2) `Exp 16B`：Toy-AES（$\mathrm{GF}(2^4)$ MDS）および公式最小 Keccak-$f[25]$ を加えた異種 4 ファミリー比較
ARX と単純ビット転置 SPN に加え、**有限体 MDS 行列拡散を持つ `Toy-AES (GF16)`**（4 ニブル PRESENT S-box ＋ ShiftRows ＋ $\mathrm{GF}(2^4)$ MixColumns `[[3,2],[2,3]]`）と、**SHA-3 公式仕様の最小置換 `Keccak-f[25]`**（$5\times 5\times 1$ レーン、$\theta, \rho, \pi, \chi, \iota$ 完全実装、下位 16-bit 射影観測）を同一の Split-Sample Coherent 2-adic ＆ Data Collapse 枠組みで比較：

| 暗号ファミリー ($N = 2\times 10^6$) | 拡散・非線形機構 | 熱化直前ラウンドと $\log_{10}\mathrm{SNR}_E$ | 熱化直前の $(F_{\mathrm{WHT}}, T_{\mathrm{SVD}})$ | **Coherent 2-adic 重心 $\mu_{\mathrm{coh, lo8}}$ の軌跡** (`R=1/2 → 熱化直前`) | 完全熱化ラウンド (`max |Z| < 3σ`) |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **1. Toy-ARX** (`dm=0x2801`) | モジュラ加算キャリー ＋ 非対称回転 `(3,2)` | **`R=7`** (`-0.526`) | `(0.471, 0.797)` | `4.34 (R3) → 2.64 → 1.53 → 1.01 (R6) → 1.79 (R7, +86.1σ)`<br>**【下方ドリフト：LSB シェルター凝縮】** | **`R = 8`** (`maxZ = +2.96σ`) |
| **2. Toy-SPN** (`0x5000/0x8000`) | 4-bit S-box ＋ 16-bit ビット転置 P-box | **`R=6`** (`-0.608`) | `(0.778, 0.668)` | `2.28 (R2) → 2.66 → 2.73 → 2.64 → 2.19 (R6, +32.2σ)`<br>**【水平一定滞留：スケール等方減衰】** | **`R = 7`** (`maxZ = +2.73σ`) |
| **3. Toy-AES ($\mathrm{GF}(2^4)$)** | S-box ＋ ShiftRows ＋ **MDS MixColumns** | **`R=4`** (`-0.155`) | `(0.311, 0.457)` | `2.78 (R1) → 5.04 (R2) → 1.19 (R3) → 2.39 (R4, +178.4σ)`<br>**【ニブル代数混合：SPN より 2 段高速熱化】** | **`R = 5`** (`maxZ = +1.69σ`) |
| **4. 公式 Keccak-$f[25]$** (SHA-3 最小核) | $\theta$ 列パリティ大域拡散 ＋ $\rho,\pi$ 置換 ＋ $\chi$ 2次非線形 | **`R=3`** (`-0.669`) | `(0.893, 0.969)` | `2.00 (R1) → 3.45 (R2, +42937σ) → 5.54 (R3, b7=+20.3σ)`<br>**【上方ドリフト：低ビット保護ゼロ・最速 4 段熱化！】** | **`R = 4`** (`maxZ = +1.59σ`) |

---

## 5. Exp 1〜16 全体の到達点（暗号情報緩和の 5 大結論）

1. **多層安全境界の完全地図化（`Exp 1〜8`）**: 大域統計・トポロジー（`R=2〜4`）$\ll$ CP-SAT 単一トレイル境界（`R=5〜7`）$<$ 公開巻き戻し＋Generator＋ML/WHT/複素 FFT 境界（Toy-ARX / SPECK32/64 で `R=7` 突破 → `R=8` 熱化）。
2. **3 基底厳密等価性（`Exp 15B`）**: 2-adic Haar 詳細エネルギー・Walsh–Hadamard 帯域エネルギー・複素 1D-FFT 約数シェルエネルギーは機械精度（`5.9e-17`）で恒等的に等しく、暗号のマルチスケール緩和は直交基底の選び方に依らない 2-adic フィルトレーション固有の幾何現象である。
3. **普遍状態方程式（Data Collapse）と L 字/BBP 相転移（`Exp 9〜15F, 16B`）**: ARX・SPN・SPECK32/64・SHA-256・Toy-AES・Keccak-$f[25]$ の全 7 系統において、$\log_{10}\mathrm{SNR}_E$ を横軸にとるとスペクトル凝縮度 $F_{\mathrm{WHT}}$ とテンソルもつれ $T_{\mathrm{SVD}}$ が単一のマスター曲線（$\mathrm{SNR}_E \sim 10^{0}\to 10^{-1}$ で L 字コーナーから Volume Law へ急転移し BBP 外れ値特異値が消失する曲線）へ収束する。
4. **Coherent Memory Energy による真の「絶対 LSB シェルター」証明（`Exp 14A, 15A`）**: 独立分割標本の交差内積により単一標本クリップ重心の帰無バイアスを完全除去した結果、SPECK32/64 の `R=7` では `bit 1` に **`+13,438σ`** の本物のコヒーレント記憶が集中する一方、`R=8` では全 16 スケールで **`|Z| <= 1.73σ`** へ完全消滅することが厳密に証明された。
5. **暗号設計ファミリー別の 2-adic 重心輸送則と対合トラップ（`Exp 16A/B`）**:
   - **ARX 系（Toy-ARX, SPECK, SHA-256）**: キャリーの一方向性により Coherent 重心が LSB 側（$\mu \to 0.7\sim 1.8$）へ下方ドリフトする。これを防ぐには非対称・非共役な巡回シフトが必須であり、安易な `Bit-Reverse`（対合）は周期 2 の共鳴トラップを引き起こす。
   - **SPN / AES / Keccak 系**: S-box・MDS・$\theta$ パリティ拡散は 2-adic 順序を持たないため LSB シェルターを作らず、SPN/AES は中位スケール滞留（$\mu \approx 2.2\sim 2.6$）、Keccak-$f[25]$ はむしろ上位側（$\mu: 2.0 \to 3.45 \to 5.54$）へ押し上げながら僅か `R=4` で最速熱化する。
