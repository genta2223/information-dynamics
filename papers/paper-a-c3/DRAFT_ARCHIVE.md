## 1. Paper A ドラフト

### Paper A (Revised Draft — Peer-Review Upgraded)
**Exact Carry-Independent $C_3$ Dynamics in Involutive ARX Constructions: Linear Skeletons and Nonlinear Differential Invariants**
* **更新日** : 2026-12-09（チャッピー査読講評反映・Theorem 2 商力学一般化版）
* **ステータス** : Theorem 1 & 2 厳密証明・全 4 商状態確率 1 検証・Validation A 完了
* **対応実験** : Exp 17B, Exp 20C, Exp 21B, Exp 24A, Validation A (paperA_validationA_log.json), Quotient Exactness Verification

---

#### Abstract
We analyze a generalized family of two-word $w$-bit ARX-like round functions of the form $$x^{(r+1)} = \big(P(x^{(r)}) + y^{(r)} \bmod 2^w\big) \oplus rk^{(r)}, \qquad y^{(r+1)} = Q(y^{(r)}) \oplus x^{(r+1)},$$ where $P, Q \in \mathrm{GL}(w, \mathbb{F}_2)$ are invertible linear operators. We establish two exact, word-length-independent theorems—one governing the global XOR-linearized skeleton and one surviving **full nonlinear modular carries** under arbitrary common round-varying keys—and validate their spectral signatures via Dynamic Mode Decomposition (DMD).

Empirical tests on 8-bit nonlinear ARX variants ($N=200{,}000$) confirm exact probability-1 quotient dynamics across all 4 initial states, 9 rounds, and random per-round keys, alongside a sharp empirical dichotomy: all four involutive variants exhibit strong $C_3$ recurrence ($C_3 \in [+0.605, +0.919]$, normalized DMD $|\lambda_{C_3}| \in [0.733, 0.902]$ near $\pm 120^\circ$) and plateau at the exact floor $E(12) \approx 3.92 \times 10^{-3} \approx 2^{-8}$, whereas breaking either $P=Q$ or $P^2=I$ collapses $C_3$ to noise ($[-0.020, +0.072]$) and $E(R)$ to the Monte Carlo floor ($\sim 10^{-5}$).

---

#### 1. Introduction & Structural Separation of Theorems 1 and 2
Standard ARX ciphers (e.g., SPECK, ChaCha) combine modular addition $\bmod\, 2^w$ with asymmetric non-involutive bit rotations. Here we characterize the exact algebraic and differential degeneracy that arises whenever the bit permutations are involutions ($P^2 = I$).
To maintain strict mathematical precision, we separate the global linearized skeleton (Theorem 1) from the exact nonlinear quotient factor (Theorem 2):

| Property | Theorem 1 (Linearized Skeleton) | Theorem 2 (Full Nonlinear ARX) |
| ------ | ------ | ------ |
| System | XOR-linearized 2-word update $B(P,Q)$ | Full nonlinear ARX with modular addition $\bmod\, 2^w$ |
| Mathematical Object | Global $\mathbb{F}_4^w$-module action on $\mathbb{F}_2^{2w}$ | Exact 2-dimensional $C_3$ quotient dynamical system $(u_r, v_r)$ |
| Periodicity | All $2^{2w}-1$ nonzero states have exact period 3 | Quotient state $(u_r, v_r)$ has exact period 3 (or fixed at $(0,0)$) |
| Modular Carries | Absent | Fully present (strictly canceled in quotient variables) |
| Round Key Schedule | Constant affine key preserves $F^3(v)=v$ | Arbitrary common round-varying key schedule $\{rk^{(r)}\}$ |

---

#### 2. Theorem 1: Necessary and Sufficient Classification of Period-3 Linearizations [T / N?]
Consider the XOR-linearized update $x' = Px + y$, $y' = Qy + x'$, represented by $B(P, Q) = \begin{pmatrix} P & I \\ P & Q + I \end{pmatrix} \in \mathrm{GL}(2w, \mathbb{F}_2)$.
##### Theorem 1
*For $P, Q \in \mathrm{GL}(w, \mathbb{F}_2)$, $B(P, Q)^2 + B(P, Q) + I_{2w} = 0$ over $\mathbb{F}_2$ if and only if $P = Q$ and $P^2 = I_w$.*
**Proof.** Over characteristic $2$, $(Q+I)^2 = Q^2 + I$, so direct block multiplication yields $$B^2 + B + I_{2w} = \begin{pmatrix} P^2 + I & P + Q \\ P^2 + QP & P + Q^2 + Q + I \end{pmatrix}.$$ Vanishing of the upper-right block forces $P = Q$, and vanishing of the upper-left block forces $P^2 = I$. Conversely, $P = Q$ and $P^2 = I$ annihilate all four blocks identically. $\blacksquare$

##### Corollaries
* **$\mathbb{F}_4^w$-Module Structure** : Since $t^2+t+1$ is irreducible over $\mathbb{F}_2$, $\mathbb{F}_2[B] \cong \mathbb{F}_4$. Nonzero states have no fixed points and partition into $(2^{2w}-1)/3$ disjoint period-3 orbits.
* **Constant-Key Affine Invariance** : For any constant $c \in \mathbb{F}_2^{2w}$, $F(v) = Bv + c$ satisfies $F^3(v) = B^3 v + (B^2+B+I)c = v$.

---

#### 3. Theorem 2: Exact Carry-Independent $C_3$ Factor of Full Nonlinear ARX [T / N?]
Consider the full nonlinear round function with a bit-permutation involution $P$ ($P^2 = I$) and arbitrary common round key $rk^{(r)}$ applied to a pair of states $(x^{(r)}, y^{(r)})$ and $(\tilde{x}^{(r)}, \tilde{y}^{(r)})$ with XOR differences $\Delta x^{(r)} = x^{(r)} \oplus \tilde{x}^{(r)}$ and $\Delta y^{(r)} = y^{(r)} \oplus \tilde{y}^{(r)}$ : $$x^{(r+1)} = \big(P(x^{(r)}) + y^{(r)} \bmod 2^w\big) \oplus rk^{(r)}, \qquad y^{(r+1)} = P(y^{(r)}) \oplus x^{(r+1)}.$$
##### Theorem 2 (Exact Carry-Independent $C_3$ Quotient Factor)
*Let $P$ be any bit-permutation involution ($P^2 = I$) on $w$-bit words, and set $a = P(0)$ (so $P(a) = 0$; $a=0$ is permitted). Define the 2-bit quotient state $$u_r = \Delta y^{(r)}_0, \qquad v_r = \Delta x^{(r)}_a \oplus \Delta y^{(r)}_a.$$ Then for any pair of input states, any common round-varying key schedule $\{rk^{(r)}\}_{r \ge 0}$, and any round $r \ge 0$, $$\begin{pmatrix} u_{r+1} \\ v_{r+1} \end{pmatrix} = \begin{pmatrix} 1 & 1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} u_r \\ v_r \end{pmatrix} \pmod 2 \qquad \text{(with probability } 1\text{)}.$$ Because $A = \begin{pmatrix} 1 & 1 \\ 1 & 0 \end{pmatrix}$ satisfies $A^2 + A + I = 0$ and $A^3 = I$ over $\mathbb{F}_2$, we have $(u_{r+3}, v_{r+3}) = (u_r, v_r)$ identically for all $r \ge 0$.*

**Proof.** At bit $0$, modular addition $\bmod\, 2^w$ has zero carry-in, and the common round key $rk^{(r)}$ cancels in the XOR difference: $$\Delta x^{(r+1)}_0 = \Delta(P(x^{(r)}))_0 \oplus \Delta y^{(r)}_0 = \Delta x^{(r)}_a \oplus \Delta y^{(r)}_0,$$ $$\Delta y^{(r+1)}_0 = \Delta(P(y^{(r)}))_0 \oplus \Delta x^{(r+1)}_0 = \Delta y^{(r)}_a \oplus \Delta x^{(r)}_a \oplus \Delta y^{(r)}_0 = u_r \oplus v_r.$$ At bit $a = P(0)$, the second round equation $y^{(r+1)} = P(y^{(r)}) \oplus x^{(r+1)}$ implies $\Delta y^{(r+1)}_a = \Delta(P(y^{(r)}))_a \oplus \Delta x^{(r+1)}_a = \Delta y^{(r)}_0 \oplus \Delta x^{(r+1)}_a$. Rearranging cancels $\Delta x^{(r+1)}_a$ (and hence **every nonlinear carry** entering bit $a$): $$v_{r+1} = \Delta x^{(r+1)}_a \oplus \Delta y^{(r+1)}_a = \Delta y^{(r)}_0 = u_r.$$ Thus $(u_{r+1}, v_{r+1}) = (u_r \oplus v_r, u_r)$ holds deterministically for all inputs and all $a \in \{0, \dots, w-1\}$. $\blacksquare$

##### Corollaries
* **Corollary 2.1 (Probability-1 Differential Invariant Subspace)** : Whenever the initial difference satisfies $(u_0, v_0) = (0, 0)$ (i.e., $\Delta y^{(0)}_0 = 0$ and $\Delta x^{(0)}_a = \Delta y^{(0)}_a$), we have $\Delta y^{(r)}_0 = 0$ and $\Delta x^{(r)}_a = \Delta y^{(r)}_a$ with probability $1$ for all $r \ge 0$.
* **Corollary 2.2 (Deterministic Period-3 Quotient Cycle)** : For any nonzero initial quotient state, $(u_r, v_r)$ cycles deterministically through $(0,1) \to (1,0) \to (1,1) \to (0,1)$ with probability $1$, immune to all nonlinear carries.
* **Corollary 2.3 (Exact Parseval Energy Floor & Conditional Thermalization)** : Let $Y = \Delta y^{(r)} \in \mathbb{F}_2^w$ and define the squared $L^2$ deviation energy $E_Y(r) = \sum_{y \in \mathbb{F}_2^w} (p(y) - 2^{-w})^2 = 2^{-w} \sum_{m \neq 0} |c_m|^2$, where $c_m = \mathbb{E}[(-1)^{\langle m, Y \rangle}]$. Under $(u_0, v_0) = (0, 0)$, $Y_0 = 0$ holds with probability $1$, forcing $|c_1| = 1$ and hence $E_Y(r) \ge 2^{-w}$ for all $r \ge 0$. Approaching $E_Y(r) \to 2^{-w}$ signifies **Conditional Thermalization** (uniformization strictly within the constrained even-difference subspace rather than global thermalization).

---

#### 4. Empirical Verification (Validation A & Exact Quotient Test)
##### 4.1 Exact Quotient Verification (All 4 States $\times$ 9 Rounds $\times$ 20k Random Per-Round Keys)
Direct simulation on 8-bit nonlinear ARX for Identity (a=0), Bit-Reverse (a=7), Nibble-Swap (a=4), and Rand-Invol (a=5) across all 4 initial quotient states $\{(0,0),(0,1),(1,0),(1,1)\}$, 9 rounds, and $20{,}000$ independent per-round random keys confirms **100.000% exact probability-1 agreement** with Theorem 2 in all cases.

##### 4.2 Necessary & Sufficient Condition Dichotomy (Validation A, $N=200\text{k}$, Varying Keys, $\Delta x = \texttt{0x01}, \Delta y = 0$)
| Cipher Variant | Alg. Order of $B$ | $P=Q \land P^2=I$ | Autocorr $C_3$ | Autocorr $C_6$ | Raw DMD $C_3$ | Norm DMD $C_3$ | $E(R=12)$ |
| ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| **Identity** ($a=0$, $(u_0,v_0)=(0,1)$) | 3 | **True** | +0.605 | +0.689 | 0.308 (+112.7°) | 0.733 (+115.6°) | 7.9e-3 (3-cycle) |
| **Bit-Reverse** ($a=7$, $(0,0)$) | 3 | **True** | **+0.919** | +0.679 | 0.608 (+118.9°) | **0.902 (+118.7°)** | **4.07e-3** ($\approx 2^{-8}$) |
| **Nibble-Swap** ($a=4$, $(0,0)$) | 3 | **True** | **+0.860** | +0.720 | 0.393 (+125.0°) | **0.805 (+123.1°)** | **3.92e-3** ($\approx 2^{-8}$) |
| **Rand-Invol** ($a=5$, $(0,0)$) | 3 | **True** | **+0.864** | +0.664 | 0.458 (+125.9°) | **0.883 (+122.4°)** | **3.92e-3** ($\approx 2^{-8}$) |
| Mixed ($P \neq Q$ : Rev/Nib) | 6 | False | +0.072 | +0.232 | NONE | 0.609 (+131.6°) | ~1.0e-5 (noise) |
| Same rot2 ($P^2 \neq I$) | 6 | False | +0.017 | +0.004 | 0.122 (+112.6°) | NONE | ~1.0e-5 (noise) |
| Standard ARX (rot3, rot2) | 24 | False | -0.020 | -0.034 | NONE | NONE | ~1.0e-5 (noise) |

* Note how Theorem 2 explains even the subtle difference between Identity and the other three involutions for $\Delta x = \texttt{0x01}, \Delta y = 0$ : for Identity ($a=0$), $(u_0, v_0) = (0, 1)$ is **nonzero**, driving a permanent 3-cycle in $E(R)$, whereas for Bit-Reverse/Nibble-Swap/Rand-Invol ($a \neq 0$), $(u_0, v_0) = (0, 0)$ locks into the permanent invariant subspace with exact Parseval floor $2^{-8} = 3.906 \times 10^{-3}$ (400× above the Monte Carlo noise floor).

---

#### 5. Supporting Combinatorial Lemma (2-adic Hierarchy $\times$ Bit-Reverse Compatibility) [T / A-N?]
On $\mathbb{F}_2^w$ ($w$ even), the Jordan principal angles between Walsh dyadic level projection $H_j$ ($\mathrm{MSB}(m)=j$) and $Q_+ = \frac{1}{2}(I + U_{P_{\text{rev}}})$ are strictly quantized to $\{0^\circ, 45^\circ, 90^\circ\}$. Lower levels ($j < w/2$) have $\dim(H_j \cap Q_+) = 0$ (exact $45^\circ$ uncertainty barrier), while upper levels ($r = j - w/2 \ge 0$) satisfy the exact triangular-number law $\dim(H_j \cap Q_+) = 2^r(2^r+1)/2$.

---

