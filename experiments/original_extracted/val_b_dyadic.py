import os
import json
import math
import time
import datetime
import numpy as np
import torch
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
t0 = time.time()

# =====================================================================
# 1. 高速 FWHT & 4 暗号系統の実装 (Toy-ARX, Pure Carry, Toy-SPN, SPECK32/64)
# =====================================================================
def fwht_np(a: np.ndarray) -> np.ndarray:
    h = 1; out = a.astype(np.float64, copy=True); n = len(out)
    while h < n:
        out = out.reshape(-1, 2, h)
        x, y = out[:, 0, :].copy(), out[:, 1, :].copy()
        out[:, 0, :], out[:, 1, :] = x + y, x - y
        out = out.reshape(n); h <<= 1
    return out

# 4-bit PRESENT S-box (Toy-SPN 対照群用)
SBOX4 = torch.tensor([0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
                      0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2], dtype=torch.int32, device=device)

def spn8_eval(msg, key, rounds=2):
    x, y = (msg >> 8) & 0xFF, msg & 0xFF
    k0, k1 = (key >> 8) & 0xFF, key & 0xFF
    for r in range(rounds):
        sh = r % 8
        k1r = ((k1 << sh) | (k1 >> (8 - sh))) & 0xFF if sh > 0 else k1
        rk = (k0 ^ k1r ^ ((0x37 * (r + 1)) & 0xFF)) & 0xFF
        x = x ^ rk
        # 2x 4-bit S-box on x and y
        x = (SBOX4[(x >> 4) & 0xF] << 4) | SBOX4[x & 0xF]
        y = (SBOX4[(y >> 4) & 0xF] << 4) | SBOX4[y & 0xF]
        # Cross-word bit permutation (SPN diffusion)
        nx = (((x << 3) | (x >> 5)) & 0xFF) ^ y
        ny = (((y << 5) | (y >> 3)) & 0xFF) ^ nx
        x, y = nx, ny
    return (x << 8) | y

def arx8_eval(msg, key, rounds=2, pure_carry=False):
    x, y = (msg >> 8) & 0xFF, msg & 0xFF
    k0, k1 = (key >> 8) & 0xFF, key & 0xFF
    for r in range(rounds):
        sh = r % 8
        k1r = ((k1 << sh) | (k1 >> (8 - sh))) & 0xFF if sh > 0 else k1
        rk = (k0 ^ k1r ^ ((0x37 * (r + 1)) & 0xFF)) & 0xFF
        if pure_carry:
            x = ((x + y) & 0xFF) ^ rk
            y = y ^ x
        else:
            x = ((((x >> 3) | (x << 5)) & 0xFF) + y) & 0xFF ^ rk
            y = (((y << 2) | (y >> 6)) & 0xFF) ^ x
    return (x << 8) | y

def ror16_t(x, r): return ((x >> r) | ((x << (16 - r)) & 0xFFFF)) & 0xFFFF
def rol16_t(x, r): return (((x << r) & 0xFFFF) | (x >> (16 - r))) & 0xFFFF

def speck32_eval(x0, y0, keys, rounds=3):
    k0 = keys[0].clone()
    l = [keys[1].clone(), keys[2].clone(), keys[3].clone()]
    rk = [k0.clone()]
    for i in range(rounds - 1):
        nl = ((ror16_t(l[i], 7) + k0) & 0xFFFF) ^ i
        k0 = rol16_t(k0, 2) ^ nl
        l.append(nl); rk.append(k0.clone())
    x, y = x0.clone(), y0.clone()
    for r in range(rounds):
        x = ((ror16_t(x, 7) + y) & 0xFFFF) ^ rk[r]
        y = rol16_t(y, 2) ^ x
    return x, y

# =====================================================================
# 2. 行列診断ツール (生行列 vs 列正規化 / 総エネルギー vs 密度)
# =====================================================================
def non_norm(A: np.ndarray) -> float:
    return float(np.linalg.norm(A @ A.T - A.T @ A, "fro") / (np.linalg.norm(A, "fro") ** 2 + 1e-15))

def diagnose_kernel(K_raw: np.ndarray):
    L = K_raw.shape[0]
    raw_nn = non_norm(K_raw)
    M = K_raw / (K_raw.sum(axis=0, keepdims=True) + 1e-15)
    col_nn = non_norm(M)

    eigs, vecs = np.linalg.eig(M)
    idx1 = int(np.argmax(np.real(eigs)))
    pi = np.abs(vecs[:, idx1]); pi /= (pi.sum() + 1e-15)
    pi_s = np.maximum(pi, 1e-12)
    S = np.diag(1.0 / np.sqrt(pi_s)) @ M @ np.diag(np.sqrt(pi_s))
    w_nn = non_norm(S)

    F_mat = M @ np.diag(pi)
    J_mat = F_mat - F_mat.T
    db = float(np.linalg.norm(J_mat, "fro") / (np.linalg.norm(F_mat, "fro") + 1e-15))
    j_norm = float(np.linalg.norm(J_mat, "fro"))

    # Down (j < i), Diag (j == i), Up (j > i)
    tot = M.sum() + 1e-15
    dn = sum(M[j, i] for j in range(L) for i in range(j + 1, L)) / tot
    dg = sum(M[j, j] for j in range(L)) / tot
    up = sum(M[j, i] for j in range(L) for i in range(j)) / tot

    # Mean IPR of right eigenvectors
    w = np.abs(vecs) ** 2; w /= (w.sum(axis=0, keepdims=True) + 1e-15)
    ipr = float(np.mean(np.sum(w ** 2, axis=0)))
    mu = float(np.mean(np.sum(np.arange(L)[:, None] * w, axis=0)))
    return {
        "raw_NN": round(raw_nn, 4), "col_NN": round(col_nn, 4), "W_NN": round(w_nn, 4),
        "DB": round(db, 4), "J_norm": round(j_norm, 4),
        "down": round(float(dn), 3), "diag": round(float(dg), 3), "up": round(float(up), 3),
        "IPR": round(ipr, 4), "mu": round(mu, 2), "M": M,
    }

@torch.no_grad()
def measure_cipher_response(cipher_name: str, R: int, N: int = 200_000):
    gA = torch.Generator(device=device).manual_seed(29000 + R)
    gB = torch.Generator(device=device).manual_seed(39000 + R)
    if cipher_name == "SPECK32":
        L = 16
        dofs = np.array([1 << j for j in range(L)], dtype=np.float64)
        xA = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
        yA = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
        ksA = torch.randint(0, 65536, (4, N), dtype=torch.int32, device=device, generator=gA)
        xB = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
        yB = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
        ksB = torch.randint(0, 65536, (4, N), dtype=torch.int32, device=device, generator=gB)
        cxA0, cyA0 = speck32_eval(xA, yA, ksA, R)
        cxB0, cyB0 = speck32_eval(xB, yB, ksB, R)
        K_tot = np.zeros((L, L), dtype=np.float64)
        for i in range(L):
            cxA1, cyA1 = speck32_eval(xA, yA ^ (1 << i), ksA, R)
            cxB1, cyB1 = speck32_eval(xB, yB ^ (1 << i), ksB, R)
            dA = ror16_t((cxA0 ^ cxA1) ^ (cyA0 ^ cyA1), 2)
            dB = ror16_t((cxB0 ^ cxB1) ^ (cyB0 ^ cyB1), 2)
            wA = fwht_np(torch.bincount(dA, minlength=65536).double().cpu().numpy() / N)
            wB = fwht_np(torch.bincount(dB, minlength=65536).double().cpu().numpy() / N)
            K_tot[:, i] = np.array([max(0.0, float((wA * wB)[1 << j : 1 << (j + 1)].sum())) for j in range(L)])
    else:
        L = 8
        dofs = np.array([1 << j for j in range(L)], dtype=np.float64)
        mA = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
        kA = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
        mB = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
        kB = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
        eval_fn = (lambda m, k: spn8_eval(m, k, R)) if cipher_name == "Toy-SPN" else \
                  (lambda m, k: arx8_eval(m, k, R, pure_carry=(cipher_name == "Pure-Carry")))
        cA0 = eval_fn(mA, kA); cB0 = eval_fn(mB, kB)
        K_tot = np.zeros((L, L), dtype=np.float64)
        for i in range(L):
            dm = 1 << i
            dA = (cA0 ^ eval_fn(mA ^ dm, kA)) & 0xFF
            dB = (cB0 ^ eval_fn(mB ^ dm, kB)) & 0xFF
            wA = fwht_np(torch.bincount(dA, minlength=256).double().cpu().numpy() / N)
            wB = fwht_np(torch.bincount(dB, minlength=256).double().cpu().numpy() / N)
            K_tot[:, i] = np.array([max(0.0, float((wA * wB)[1 << j : 1 << (j + 1)].sum())) for j in range(L)])

    K_dens = K_tot / dofs[:, None]
    return K_tot, K_dens

# =====================================================================
# 3. Validation B-1 & B-2: 4 暗号系統 × R=1,2,3,4 × (Total Energy vs Mode Density)
# =====================================================================
print("=== Validation B-1 & B-2: Normalization Invariance (Total vs. Density, Raw vs. Col-Stoch) & Round Stability ===")
ciphers = ["Toy-ARX", "Pure-Carry", "Toy-SPN", "SPECK32"]
rounds_map = {"Toy-ARX": [1, 2, 3, 4], "Pure-Carry": [1, 2, 3, 4], "Toy-SPN": [1, 2, 3], "SPECK32": [1, 2, 3, 4]}

all_diag = {}
M_store = {}

for cname in ciphers:
    all_diag[cname] = {}
    M_store[cname] = {}
    print(f"\n--- {cname} ---")
    for R in rounds_map[cname]:
        K_tot, K_dens = measure_cipher_response(cname, R, N=200_000)
        d_tot  = diagnose_kernel(K_tot)
        d_dens = diagnose_kernel(K_dens)
        M_store[cname][R] = {"M_tot": d_tot.pop("M"), "M_dens": d_dens.pop("M")}
        all_diag[cname][R] = {"tot": d_tot, "dens": d_dens}
        print(f"  R={R} | TOT : RawNN={d_tot['raw_NN']:.3f} ColNN={d_tot['col_NN']:.3f} W-NN={d_tot['W_NN']:.3f} DB={d_tot['DB']:.3f} (dn={d_tot['down']:.2f}, up={d_tot['up']:.2f})")
        print(f"      | DENS: RawNN={d_dens['raw_NN']:.3f} ColNN={d_dens['col_NN']:.3f} W-NN={d_dens['W_NN']:.3f} DB={d_dens['DB']:.3f} (dn={d_dens['down']:.2f}, up={d_dens['up']:.2f}, IPR={d_dens['IPR']:.3f})")

# =====================================================================
# 4. Validation B-3: 半群閉包性テスト (Markov 反復 M_1^R vs 実測 M_R)
#    および 1-step 有効作用素の限界 (Mori-Zwanzig 記憶項の必要性定量化!)
# =====================================================================
print("\n=== Validation B-3: Semigroup Closure Test ||M^(R) - (M^(1))^R||_F / ||M^(R)||_F ===")
closure_res = {}
for cname in ciphers:
    closure_res[cname] = {}
    M1_d = M_store[cname][1]["M_dens"]
    M1_t = M_store[cname][1]["M_tot"]
    errs_d, errs_t, cos_d = {}, {}, {}
    for R in rounds_map[cname]:
        if R == 1: continue
        MR_d = M_store[cname][R]["M_dens"]
        MR_t = M_store[cname][R]["M_tot"]
        M1R_d = np.linalg.matrix_power(M1_d, R)
        M1R_t = np.linalg.matrix_power(M1_t, R)
        e_d = float(np.linalg.norm(MR_d - M1R_d, "fro") / (np.linalg.norm(MR_d, "fro") + 1e-15))
        e_t = float(np.linalg.norm(MR_t - M1R_t, "fro") / (np.linalg.norm(MR_t, "fro") + 1e-15))
        cs_d = float(np.sum(MR_d * M1R_d) / (np.linalg.norm(MR_d, "fro") * np.linalg.norm(M1R_d, "fro") + 1e-15))
        errs_d[R] = round(e_d, 4); errs_t[R] = round(e_t, 4); cos_d[R] = round(cs_d, 4)
    closure_res[cname] = {"rel_err_dens": errs_d, "rel_err_tot": errs_t, "cos_sim_dens": cos_d}
    print(f"  {cname:10s} | Closure RelErr (DENS): {errs_d} | Cosine Sim (M_R vs M_1^R): {cos_d}")

print(f"\nTotal Validation B elapsed: {time.time() - t0:.2f}s")

# =====================================================================
# 5. Paper B 用 4 パネル可視化 (2x2)
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2))
c_cols = {"Toy-ARX": "crimson", "Pure-Carry": "teal", "Toy-SPN": "steelblue", "SPECK32": "purple"}

# Panel 1: 総エネルギー (TOT) vs モード密度 (DENS) での詳細釣り合い残差 DB (R=2 比較)
ax = axes[0, 0]
xp = np.arange(len(ciphers)); wb = 0.28
db_tot_r2  = [all_diag[c][2]["tot"]["DB"]  for c in ciphers]
db_dens_r2 = [all_diag[c][2]["dens"]["DB"] for c in ciphers]
wnn_dens_r2 = [all_diag[c][2]["dens"]["W_NN"] for c in ciphers]
ax.bar(xp - wb, db_tot_r2,  width=wb, color="navy", alpha=0.85, label="DB Residual (Total Energy)")
ax.bar(xp,      db_dens_r2, width=wb, color="crimson", alpha=0.85, label="DB Residual (Mode Density)")
ax.bar(xp + wb, wnn_dens_r2, width=wb, color="darkorange", alpha=0.85, label="π-Weighted Non-Norm (Density)")
ax.set_xticks(xp); ax.set_xticklabels(ciphers, fontsize=9)
ax.set_ylabel("Magnitude (R=2)")
ax.set_title("1. Normalization Invariance: Type II Circulation Survives Both TOT & DENS")
ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

# Panel 2: 方向性の分離 — Total Energy Down% vs Mode Density Down% (R=2)
ax = axes[0, 1]
dn_tot_r2  = [all_diag[c][2]["tot"]["down"] * 100  for c in ciphers]
dn_dens_r2 = [all_diag[c][2]["dens"]["down"] * 100 for c in ciphers]
ax.bar(xp - 0.18, dn_tot_r2,  width=0.36, color="steelblue", alpha=0.85, label="Total Energy Downward % (j < i)")
ax.bar(xp + 0.18, dn_dens_r2, width=0.36, color="crimson", alpha=0.85, label="Per-Mode Density Downward % (j < i)")
ax.axhline(50.0, color="gray", ls="--", lw=1.2)
ax.set_xticks(xp); ax.set_xticklabels(ciphers, fontsize=9)
ax.set_ylabel("Downward Response Fraction (%)")
ax.set_title("2. Total Energy vs. Per-Mode Density Bias (Separating 2^j DoF Factor!)")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)

# Panel 3: ラウンド推移 (R=1..4) における π-重み付き非正規度 W-NN (DENS)
ax = axes[1, 0]
for cname in ciphers:
    rs = rounds_map[cname]
    wnns = [all_diag[cname][r]["dens"]["W_NN"] for r in rs]
    ax.plot(rs, wnns, color=c_cols[cname], marker="o", lw=2.3, label=cname)
ax.set_xticks([1, 2, 3, 4])
ax.set_xlabel("Round R"); ax.set_ylabel("π-Weighted Non-Normality (Mode Density)")
ax.set_title("3. Round Evolution of Metric-Invariant Non-Normality (Type II)")
ax.legend(fontsize=8.5); ax.grid(alpha=0.25)

# Panel 4: 半群閉包性テスト — Cosine Similarity <M^(R), (M^(1))^R> (Markov 閉包の限界!)
ax = axes[1, 1]
for cname in ciphers:
    rs = sorted(closure_res[cname]["cos_sim_dens"].keys())
    sims = [closure_res[cname]["cos_sim_dens"][r] for r in rs]
    ax.plot(rs, sims, color=c_cols[cname], marker="s", lw=2.3, label=cname)
ax.axhline(1.0, color="gray", ls="--", lw=1.2, label="Exact Markov Closure (1.0)")
ax.set_xticks([2, 3, 4]); ax.set_ylim(0.0, 1.08)
ax.set_xlabel("Round R"); ax.set_ylabel("Cosine Similarity <M^(R), (M^(1))^R>")
ax.set_title("4. Semigroup Closure Test: Effective Operator vs. Exact Markov Chain")
ax.legend(fontsize=8); ax.grid(alpha=0.25)

plt.suptitle("Paper B (Validation B): Normalization Audit, Round Stability & Semigroup Closure of ARX Dyadic Kernels", fontsize=12.3, fontweight="bold")
plt.tight_layout()

try:
    out_dir = "/content/drive/MyDrive/crypto/toy_hash_20261208"
    if os.path.exists(out_dir):
        with open(os.path.join(out_dir, "paperB_validationB_log.json"), "w", encoding="utf-8") as f:
            json.dump({
                "experiment": "crypto_paperB_validationB_dyadic_response",
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "diagnostics": all_diag, "semigroup_closure": closure_res,
            }, f, indent=2)
        plt.savefig(os.path.join(out_dir, "paperB_validationB_plot.png"), dpi=150)
        print(f"[Saved] {out_dir}/paperB_validationB_log.json")
except Exception as e:
    print("Drive save skipped:", e)
plt.show()
