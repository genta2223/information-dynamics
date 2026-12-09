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
# 1. ビット置換ルックアップテーブル (w=8, 256要素を GPU 上へ配置)
# =====================================================================
def make_lut_t(bit_perm):
    lut = np.zeros(256, dtype=np.int64)
    for x in range(256):
        y = 0
        for b in range(8):
            if (x >> b) & 1:
                y |= (1 << bit_perm[b])
        lut[x] = y
    return torch.tensor(lut, dtype=torch.int64, device=device)

def f2_perm_mat(bit_perm):
    M = np.zeros((8, 8), dtype=int)
    for b, dst in enumerate(bit_perm):
        M[dst, b] = 1
    return M

def check_nec_suff(bpP, bpQ):
    P, Q = f2_perm_mat(bpP), f2_perm_mat(bpQ)
    I = np.eye(8, dtype=int)
    B = np.vstack([np.hstack([P, I]), np.hstack([P, (Q + I) % 2])]) % 2
    B2 = (B @ B) % 2
    nnz_poly = int(np.sum((B2 + B + np.eye(16, dtype=int)) % 2))
    # 位数計算
    cur = B.copy(); ord_b = -1
    for k in range(1, 65):
        if np.array_equal(cur, np.eye(16, dtype=int)):
            ord_b = k; break
        cur = (cur @ B) % 2
    return (nnz_poly == 0), ord_b

perms = {
    "id":   list(range(8)),
    "rev":  list(range(7, -1, -1)),
    "nib":  [(b + 4) % 8 for b in range(8)],
    "rinv": [5, 6, 7, 3, 4, 0, 1, 2],  # (0,5),(1,6),(2,7) 互換, 3,4 不動
    "rot2": [(b + 2) % 8 for b in range(8)],
    "rot3": [(b - 3) % 8 for b in range(8)],
}
luts = {k: make_lut_t(v) for k, v in perms.items()}

# =====================================================================
# 2. 非線形 ARX の Raw DMD / Normalized DMD / 絶対エネルギー / 自己相関 (GPU)
# =====================================================================
@torch.no_grad()
def eval_nonlinear_arx(kP, kQ, key_mode="varying", N=200_000, R_max=15, seed=2801):
    lutP, lutQ = luts[kP], luts[kQ]
    g = torch.Generator(device=device).manual_seed(seed)
    x0 = torch.randint(0, 256, (N,), dtype=torch.int64, device=device, generator=g)
    y0 = torch.randint(0, 256, (N,), dtype=torch.int64, device=device, generator=g)
    x1 = x0 ^ 0x01  # 初期差分 dx=0x01, dy=0x00
    y1 = y0.clone()
    k0 = torch.randint(0, 256, (N,), dtype=torch.int64, device=device, generator=g)
    k1 = torch.randint(0, 256, (N,), dtype=torch.int64, device=device, generator=g)

    raw_vecs, norm_vecs, energies = [], [], []
    for r in range(R_max + 1):
        px = torch.bincount(x0 ^ x1, minlength=256).double().cpu().numpy() / N - (1.0 / 256.0)
        py = torch.bincount(y0 ^ y1, minlength=256).double().cpu().numpy() / N - (1.0 / 256.0)
        v = np.concatenate([px, py])
        e = float(np.dot(v, v))
        energies.append(e)
        raw_vecs.append(v)
        norm_vecs.append(v / (math.sqrt(e) + 1e-15))

        if r < R_max:
            if key_mode == "zero":
                rk = 0
            elif key_mode == "const":
                rk = k0
            else:
                sh = r % 8
                k1r = ((k1 << sh) | (k1 >> (8 - sh))) & 0xFF if sh > 0 else k1
                rk = (k0 ^ k1r ^ ((0x37 * (r + 1)) & 0xFF)) & 0xFF
            x0 = ((lutP[x0] + y0) & 0xFF) ^ rk
            y0 = lutQ[y0] ^ x0
            x1 = ((lutP[x1] + y1) & 0xFF) ^ rk
            y1 = lutQ[y1] ^ x1

    # 自己相関 C_1..C_9 (R=1..R_max-lag の平均)
    autocorr = {}
    for lag in range(1, 10):
        vals = [float(np.dot(norm_vecs[r], norm_vecs[r + lag])) for r in range(1, R_max - lag + 1)]
        autocorr[lag] = round(float(np.mean(vals)), 4)

    # Raw DMD & Normalized DMD (R=1..R_max, rank=4 で 0° と ±120° 共役対を確実に捕捉)
    def run_dmd(vecs, r_cut=4):
        X = np.column_stack(vecs[1:])
        U, S, Vt = np.linalg.svd(X[:, :-1], full_matrices=False)
        rk = min(r_cut, int(np.sum(S > 1e-10)))
        A_t = (U[:, :rk].T @ X[:, 1:]) @ Vt[:rk, :].T @ np.diag(1.0 / S[:rk])
        ev = sorted(np.linalg.eigvals(A_t), key=lambda z: abs(z), reverse=True)
        return [{"re": round(float(z.real), 4), "im": round(float(z.imag), 4),
                 "abs": round(float(abs(z)), 4), "deg": round(float(np.degrees(np.angle(z))), 2)} for z in ev]

    raw_dmd = run_dmd(raw_vecs, 4)
    nrm_dmd = run_dmd(norm_vecs, 4)

    # ±120° 付近 (|angle| in [105°, 135°]) の最大複素固有値半径を抽出
    def best_c3_mode(ev_list):
        cands = [z for z in ev_list if 105.0 <= abs(z["deg"]) <= 135.0]
        if not cands:
            return None
        return max(cands, key=lambda z: z["abs"])

    return {
        "autocorr": autocorr,
        "energies": [float(f"{x:.4e}") for x in energies],
        "raw_dmd": raw_dmd,
        "norm_dmd": nrm_dmd,
        "raw_c3_mode": best_c3_mode(raw_dmd),
        "norm_c3_mode": best_c3_mode(nrm_dmd),
    }

# =====================================================================
# 3. 7 モデル完全比較 (必要十分条件 成立 4 種 vs 破れ 3 種)
# =====================================================================
models = [
    ("Identity",     "id",   "id",   True),
    ("Bit-Reverse",  "rev",  "rev",  True),
    ("Nibble-Swap",  "nib",  "nib",  True),
    ("Rand-Invol",   "rinv", "rinv", True),
    ("Mixed (P≠Q)",  "rev",  "nib",  False),
    ("Same rot2",    "rot2", "rot2", False),
    ("Std ARX",      "rot3", "rot2", False),
]

print("=== Validation A-1: Necessary & Sufficient Condition Test on Nonlinear 8-bit ARX (N=200k, Varying Key) ===")
res_models = {}
for name, kP, kQ, expected_c3 in models:
    alg_ok, ord_b = check_nec_suff(perms[kP], perms[kQ])
    out = eval_nonlinear_arx(kP, kQ, key_mode="varying", N=200_000, R_max=15)
    out["algebraic_B2_B_I_zero"] = alg_ok
    out["algebraic_ord_B"] = ord_b
    res_models[name] = out
    rc3 = out["raw_c3_mode"]
    nc3 = out["norm_c3_mode"]
    r_str = f"|λ|={rc3['abs']:.3f} ({rc3['deg']:+.1f}°)" if rc3 else "NONE"
    n_str = f"|λ|={nc3['abs']:.3f} ({nc3['deg']:+.1f}°)" if nc3 else "NONE"
    print(f"  {name:13s} | Alg ord={ord_b:2d} (C3={str(alg_ok):5s}) | C3={out['autocorr'][3]:+.3f}, C6={out['autocorr'][6]:+.3f} | "
          f"Raw-C3: {r_str:19s} | Norm-C3: {n_str}")

# =====================================================================
# 4. 鍵スケジュール依存性チェック (Zero Key vs Const Key vs Varying Key)
# =====================================================================
print("\n=== Validation A-2: Key Schedule Sensitivity (Zero vs. Const Affine vs. Round-Varying Key) ===")
res_keys = {}
for mname, kP, kQ in [("Bit-Reverse", "rev", "rev"), ("Nibble-Swap", "nib", "nib"), ("Rand-Invol", "rinv", "rinv")]:
    res_keys[mname] = {}
    for km in ["zero", "const", "varying"]:
        out = eval_nonlinear_arx(kP, kQ, key_mode=km, N=200_000, R_max=15)
        rc3 = out["raw_c3_mode"]
        nc3 = out["norm_c3_mode"]
        res_keys[mname][km] = {
            "C3": out["autocorr"][3], "C6": out["autocorr"][6],
            "E_R6": out["energies"][6], "E_R12": out["energies"][12],
            "raw_c3_abs": rc3["abs"] if rc3 else 0.0,
            "norm_c3_abs": nc3["abs"] if nc3 else 0.0,
        }
        print(f"  {mname:12s} [{km:7s}] | C3={out['autocorr'][3]:+.3f} | E(R=6)={out['energies'][6]:.2e}, E(R=12)={out['energies'][12]:.2e} | "
              f"Raw|λ_C3|={res_keys[mname][km]['raw_c3_abs']:.3f} | Norm|λ_C3|={res_keys[mname][km]['norm_c3_abs']:.3f}")

print(f"\nTotal Validation A elapsed: {time.time() - t0:.2f}s")

# =====================================================================
# 5. Paper A 用 4 パネル図 (2x2)
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))
th = np.linspace(0, 2 * np.pi, 300)

# Panel 1: 必要十分条件 (P=Q & P^2=I) 成立 4 種 vs 破れ 3 種の周期 3 自己相関 C_3 & C_6
ax = axes[0, 0]
mnames = [m[0] for m in models]
c3s = [res_models[m]["autocorr"][3] for m in mnames]
c6s = [res_models[m]["autocorr"][6] for m in mnames]
x = np.arange(len(mnames)); w = 0.36
cols_c3 = ["teal" if res_models[m]["algebraic_B2_B_I_zero"] else "crimson" for m in mnames]
ax.bar(x - w/2, c3s, width=w, color=cols_c3, alpha=0.90, label="Period-3 Autocorr C3")
ax.bar(x + w/2, c6s, width=w, color=cols_c3, alpha=0.45, hatch="//", label="Period-6 Autocorr C6")
ax.axvline(3.5, color="black", ls="--", lw=1.4)
ax.text(1.5, 0.96, "P=Q & P²=I (Exact F₄ Linear Core)", ha="center", fontsize=8.5, fontweight="bold", color="teal")
ax.text(5.0, 0.96, "Condition Broken", ha="center", fontsize=8.5, fontweight="bold", color="crimson")
ax.set_xticks(x); ax.set_xticklabels(mnames, fontsize=8, rotation=15)
ax.set_ylim(-0.1, 1.08); ax.set_ylabel("Normalized Autocorrelation")
ax.set_title("1. Necessary & Sufficient Condition on Nonlinear ARX (N=200k)")
ax.legend(fontsize=8, loc="upper right"); ax.grid(axis="y", alpha=0.25)

# Panel 2: Raw DMD vs Normalized DMD 複素スペクトル比較 (Nibble-Swap & Rand-Invol & Bit-Reverse)
ax = axes[0, 1]
ax.plot(np.cos(th), np.sin(th), color="lightgray", ls="--", lw=1.2)
for deg_g in [0, 120, -120]:
    ax.plot([0, math.cos(math.radians(deg_g))], [0, math.sin(math.radians(deg_g))], color="lightgray", ls=":", lw=1.0)
for mname, col, mk in [("Bit-Reverse", "teal", "o"), ("Nibble-Swap", "darkorange", "^"), ("Rand-Invol", "purple", "s")]:
    n_ev = res_models[mname]["norm_dmd"]
    r_ev = res_models[mname]["raw_dmd"]
    ax.scatter([z["re"] for z in n_ev], [z["im"] for z in n_ev], color=col, marker=mk, s=85, alpha=0.90, label=f"{mname} (Norm DMD)")
    ax.scatter([z["re"] for z in r_ev], [z["im"] for z in r_ev], facecolors="none", edgecolors=col, marker=mk, s=95, lw=1.8, label=f"{mname} (Raw DMD)")
ax.set_aspect("equal", "box"); ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15)
ax.set_xlabel("Re(λ)"); ax.set_ylabel("Im(λ)")
ax.set_title("2. Raw DMD (Open) vs. Normalized DMD (Filled)\n(Amplitude Decay vs. Shape Recurrence Separated!)")
ax.legend(fontsize=7.0, loc="lower left", ncol=2); ax.grid(alpha=0.25)

# Panel 3: 絶対偏差エネルギー E(R) = ||v_R||² のラウンド推移 (log, 成立群 vs 破れ群)
ax = axes[1, 0]
rs = list(range(1, 16))
st_map = {
    "Identity": ("gray", ":"), "Bit-Reverse": ("teal", "-"), "Nibble-Swap": ("darkorange", "-"),
    "Rand-Invol": ("purple", "-"), "Mixed (P≠Q)": ("crimson", "--"), "Same rot2": ("navy", "--"), "Std ARX": ("black", "-.")
}
for mname in mnames:
    col, ls = st_map[mname]
    ax.plot(rs, res_models[mname]["energies"][1:], color=col, ls=ls, lw=2.2, label=mname)
ax.set_yscale("log")
ax.set_xlabel("Round R"); ax.set_ylabel("Absolute Deviation Energy E(R) = ||v_R||² [log]")
ax.set_title("3. Absolute Energy Decay: Involutive C3 Slows Thermalization")
ax.legend(fontsize=7.5, loc="lower left", ncol=2); ax.grid(alpha=0.25)

# Panel 4: ラグ別自己相関 C_1..C_9 (周期 3 の波が成立群のみにクッキリ現れる!)
ax = axes[1, 1]
lags = list(range(1, 10))
for mname in ["Identity", "Bit-Reverse", "Nibble-Swap", "Rand-Invol", "Mixed (P≠Q)", "Std ARX"]:
    col, ls = st_map[mname]
    ax.plot(lags, [res_models[mname]["autocorr"][l] for l in lags], color=col, ls=ls, marker="o", ms=4, lw=2.2, label=mname)
for lp in [3, 6, 9]:
    ax.axvline(lp, color="teal", ls=":", lw=1.0, alpha=0.5)
ax.axhline(0, color="gray", ls=":", lw=1.0)
ax.set_xlabel("Round Lag k"); ax.set_ylabel("Direction Autocorrelation C_k")
ax.set_title("4. Lag Profile C_k: Sharp Period-3 Peaks ONLY When P=Q & P²=I")
ax.legend(fontsize=7.5, loc="upper right", ncol=2); ax.grid(alpha=0.25)

plt.suptitle("Paper A (Validation A): Involutive ARX C3 Classification, Raw vs. Norm DMD & Key Sensitivity", fontsize=12.5, fontweight="bold")
plt.tight_layout()

try:
    out_dir = "/content/drive/MyDrive/crypto/toy_hash_20261208"
    if os.path.exists(out_dir):
        with open(os.path.join(out_dir, "paperA_validationA_log.json"), "w", encoding="utf-8") as f:
            json.dump({
                "experiment": "crypto_paperA_validationA_involutive_c3",
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "models": res_models, "key_sensitivity": res_keys,
            }, f, indent=2)
        plt.savefig(os.path.join(out_dir, "paperA_validationA_plot.png"), dpi=150)
        print(f"[Saved] {out_dir}/paperA_validationA_log.json")
except Exception as e:
    print("Drive save skipped:", e)
plt.show()
