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

