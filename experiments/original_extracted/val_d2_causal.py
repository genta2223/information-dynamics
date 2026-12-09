import os
import copy
import json
import math
import time
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
t0 = time.time()

# =====================================================================
# 1. 12-bit 全 4,096 状態の厳密列挙 (テスト標本ノイズ = 厳密 0!)
# =====================================================================
D_IN = 12
NOISE_P = 0.15  # 対称ラベルノイズ -> 母集団 Bayes 最適精度 = 85.0%
N_ALL = 1 << D_IN  # 4096

all_ints = torch.arange(N_ALL, device=device)
shifts = torch.arange(D_IN, device=device)
X_ALL = (2.0 * ((all_ints[:, None] >> shifts[None, :]) & 1).float() - 1.0)  # (4096, 12)

def task_clean(X: torch.Tensor, name: str) -> torch.Tensor:
    p_old = X[:, 0] * X[:, 1] * X[:, 2] * X[:, 3]
    if name == "Old":           return p_old
    if name == "Partial-Orth":  return X[:, 0] * X[:, 1] * X[:, 2] * X[:, 4]
    if name == "Disjoint-Orth": return X[:, 4] * X[:, 5] * X[:, 6] * X[:, 7]
    if name == "Conflicting":   return -p_old
    raise ValueError(name)

# 全 4,096 状態における真の条件付き確率 P(Y=1 | X)
P_TRUE = {}
for tname in ["Old", "Partial-Orth", "Disjoint-Orth", "Conflicting"]:
    yc = task_clean(X_ALL, tname)
    P_TRUE[tname] = torch.where(yc > 0, 1.0 - NOISE_P, NOISE_P)

# 母集団 Bayes 最適期待交差エントロピー (下限)
BAYES_LOSS = -(NOISE_P * math.log(NOISE_P) + (1.0 - NOISE_P) * math.log(1.0 - NOISE_P))

@torch.no_grad()
def exact_pop_metrics(model: nn.Module, task_name: str):
    """全 4,096 状態上の厳密母集団期待 BCE 損失・期待正解率・ロジット標準偏差"""
    z = model(X_ALL)
    pt = P_TRUE[task_name]
    # E_Y[BCE(z, Y)] = -pt * log_sigmoid(z) - (1-pt) * log_sigmoid(-z)
    loss = float((-pt * F.logsigmoid(z) - (1.0 - pt) * F.logsigmoid(-z)).mean().item())
    pred_pos = (z > 0).float()
    acc = float((pred_pos * pt + (1.0 - pred_pos) * (1.0 - pt)).mean().item())
    return loss, acc, float(z.abs().mean().item())

# =====================================================================
# 2. モデル & 中心化 層別 NTK (K_head, K_body) + 隠れ特徴有効ランク R_Phi
# =====================================================================
class ParityMLP(nn.Module):
    def __init__(self, d_in=12, width=256):
        super().__init__()
        self.fc1 = nn.Linear(d_in, width)
        self.fc2 = nn.Linear(width, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))).squeeze(-1)

# 256 点の固定プローブ集合 (中心化 NTK ＆ 特徴スペクトル用)
g_pr = torch.Generator(device=device).manual_seed(9001)
probe_idx = torch.randperm(N_ALL, device=device, generator=g_pr)[:256]
X_PROBE = X_ALL[probe_idx]
F_PROBE = {t: task_clean(X_PROBE, t).cpu().numpy() for t in ["Old", "Partial-Orth", "Disjoint-Orth", "Conflicting"]}

@torch.no_grad()
def analyze_decomposed_geometry(model: ParityMLP):
    W1, b1 = model.fc1.weight, model.fc1.bias
    W2 = model.fc2.weight.squeeze(0)
    Z1 = X_PROBE @ W1.T + b1
    Phi = torch.relu(Z1)                        # (M, H) 隠れ特徴行列
    G1 = (Z1 > 0).float()

    K_head = (Phi @ Phi.T + 1.0).double().cpu().numpy()
    GW = G1 * W2[None, :]
    K_body = ((GW @ GW.T) * (X_PROBE @ X_PROBE.T + 1.0)).double().cpu().numpy()
    K_tot  = K_head + K_body

    M = len(X_PROBE)
    H_c = np.eye(M) - np.ones((M, M)) / M

    def spec_stats(K_mat, f_vec):
        Kc = H_c @ K_mat @ H_c
        ev = np.maximum(0.0, np.linalg.eigvalsh(Kc))[::-1]
        tr = float(np.sum(ev)) + 1e-15
        p = ev / tr; p = p[p > 1e-15]
        r_eff = float(math.exp(-np.sum(p * np.log(p))))
        w4 = float(np.sum(ev[:4]) / tr)
        fc = f_vec - np.mean(f_vec)
        fc = fc / (np.linalg.norm(fc) + 1e-15)
        align = float((fc @ (Kc @ fc)) / tr)
        return r_eff, w4, align, tr

    # 隠れ特徴行列 Phi (中心化) の有効ランク R_Phi
    Phi_np = Phi.double().cpu().numpy()
    Phi_c = Phi_np - Phi_np.mean(axis=0, keepdims=True)
    sv_phi = np.linalg.svd(Phi_c, compute_uv=False)
    p_phi = (sv_phi ** 2) / (np.sum(sv_phi ** 2) + 1e-15); p_phi = p_phi[p_phi > 1e-15]
    r_phi = float(math.exp(-np.sum(p_phi * np.log(p_phi))))

    r_tot, w4_tot, a_old_tot, tr_tot = spec_stats(K_tot, F_PROBE["Old"])
    _, _, a_old_head, tr_head = spec_stats(K_head, F_PROBE["Old"])
    _, _, a_old_body, tr_body = spec_stats(K_body, F_PROBE["Old"])

    return {
        "R_NTK_c": round(r_tot, 2), "W4_c": round(w4_tot, 4), "R_Phi": round(r_phi, 2),
        "A_old_c": round(a_old_tot, 5), "A_head_c": round(a_old_head, 5), "A_body_c": round(a_old_body, 5),
        "head_frac": round(tr_head / (tr_tot + 1e-15), 4),
        "w2_norm": round(float(torch.norm(W2).item()), 4),
    }

# =====================================================================
# 3. 出力ヘッド介入 6 条件 (方向 vs マージン vs カーネルの厳密分離)
# =====================================================================
def apply_head_intervention(model: ParityMLP, interv: str, shrink_c: float = 0.05, seed: int = 0):
    g = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        if interv == "Original":
            pass
        elif interv == "Shrink":
            model.fc2.weight.mul_(shrink_c)
            model.fc2.bias.mul_(shrink_c)
        elif interv == "NormMatchedRand":
            w_norm = torch.norm(model.fc2.weight)
            rand_w = torch.randn(model.fc2.weight.shape, device=device, generator=g)
            model.fc2.weight.copy_(rand_w * (w_norm / (torch.norm(rand_w) + 1e-12)))
            model.fc2.bias.zero_()
        elif interv == "ZeroHead":
            model.fc2.weight.zero_()
            model.fc2.bias.zero_()
        elif interv == "HeadReInit":
            # 標準 Kaiming 初期化 (fan_in = 256)
            bound = 1.0 / math.sqrt(model.fc2.weight.shape[1])
            model.fc2.weight.uniform_(-bound, bound, generator=g)
            model.fc2.bias.zero_()
        elif interv == "SignFlip":
            model.fc2.weight.neg_()
            model.fc2.bias.neg_()
        else:
            raise ValueError(interv)

def run_transfer_exact(state_dict, task_name: str, interv: str, shrink_c=0.05, steps=100, seed=0):
    m = ParityMLP(D_IN, 256).to(device)
    m.load_state_dict(copy.deepcopy(state_dict))
    apply_head_intervention(m, interv, shrink_c=shrink_c, seed=seed + 777)

    # 最適化器は全介入条件で完全に同一規約の新規 Adam を使用
    opt = torch.optim.Adam(m.parameters(), lr=4e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator(device=device).manual_seed(seed + 1000)

    pt_all = P_TRUE[task_name]
    losses = []
    l0, a0, _ = exact_pop_metrics(m, task_name)
    losses.append(l0)
    acc_at_40 = a0

    for st in range(1, steps + 1):
        idx = torch.randint(0, N_ALL, (1024,), device=device, generator=g)
        xb = X_ALL[idx]
        yb = (torch.rand(1024, device=device, generator=g) < pt_all[idx]).float()
        opt.zero_grad()
        loss_fn(m(xb), yb).backward()
        opt.step()
        if st % 10 == 0:
            l_now, a_now, _ = exact_pop_metrics(m, task_name)
            losses.append(l_now)
            if st == 40:
                acc_at_40 = a_now

    # 過剰損失 AUC = mean(Loss(t) - BAYES_LOSS) (小さいほど速く最適解へ到達!)
    excess_auc = float(np.mean(losses) - BAYES_LOSS)
    return excess_auc, acc_at_40, losses[-1] - BAYES_LOSS

# =====================================================================
# 4. 10 独立シード本実験 (CP2 vs CP4 x 3 タスク x 6 介入 + Shrink スイープ)
# =====================================================================
N_SEEDS = 10
TASKS = ["Partial-Orth", "Conflicting", "Disjoint-Orth"]
INTERVS = ["Original", "Shrink", "NormMatchedRand", "ZeroHead", "HeadReInit", "SignFlip"]
SHRINK_CS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]

cp_geom_log = {"CP2": [], "CP4": []}
auc_store = {t: {cp: {iv: [] for iv in INTERVS} for cp in ["CP2", "CP4"]} for t in TASKS}
acc40_store = {t: {cp: {iv: [] for iv in INTERVS} for cp in ["CP2", "CP4"]} for t in TASKS}
shrink_sweep = {t: {c: [] for c in SHRINK_CS} for t in ["Partial-Orth", "Conflicting"]}  # CP4 上でのスイープ

print(f"=== Running Validation D2 ({N_SEEDS} Independent Seeds, Exact 4096-State Population Loss) ===")
for sd in range(N_SEEDS):
    torch.manual_seed(8000 + sd)
    base = ParityMLP(D_IN, 256).to(device)
    opt_b = torch.optim.Adam(base.parameters(), lr=4e-3)
    loss_fn_b = nn.BCEWithLogitsLoss()
    g_b = torch.Generator(device=device).manual_seed(8100 + sd)
    pt_old = P_TRUE["Old"]

    cp2_sd, cp4_sd = None, None
    st_cp2 = None
    for st in range(1, 501):
        idx = torch.randint(0, N_ALL, (1024,), device=device, generator=g_b)
        xb = X_ALL[idx]
        yb = (torch.rand(1024, device=device, generator=g_b) < pt_old[idx]).float()
        opt_b.zero_grad()
        loss_fn_b(base(xb), yb).backward()
        opt_b.step()
        if st % 10 == 0:
            l_o, a_o, z_abs = exact_pop_metrics(base, "Old")
            if cp2_sd is None and a_o >= 0.840:
                cp2_sd = copy.deepcopy(base.state_dict())
                st_cp2 = st
                gm = analyze_decomposed_geometry(base)
                gm.update({"step": st, "old_acc": round(a_o * 100, 2), "mean_abs_z": round(z_abs, 3)})
                cp_geom_log["CP2"].append(gm)
            if cp2_sd is not None and st == st_cp2 + 200:
                cp4_sd = copy.deepcopy(base.state_dict())
                gm = analyze_decomposed_geometry(base)
                gm.update({"step": st, "old_acc": round(a_o * 100, 2), "mean_abs_z": round(z_abs, 3)})
                cp_geom_log["CP4"].append(gm)
                break

    if cp4_sd is None:
        cp4_sd = copy.deepcopy(base.state_dict())
        l_o, a_o, z_abs = exact_pop_metrics(base, "Old")
        gm = analyze_decomposed_geometry(base)
        gm.update({"step": st, "old_acc": round(a_o * 100, 2), "mean_abs_z": round(z_abs, 3)})
        cp_geom_log["CP4"].append(gm)

    # 3 タスク x 2 CP x 6 介入
    for tname in TASKS:
        for cp_tag, sd_dict in [("CP2", cp2_sd), ("CP4", cp4_sd)]:
            for iv in INTERVS:
                auc, a40, _ = run_transfer_exact(sd_dict, tname, iv, shrink_c=0.05, steps=100, seed=9000 + sd * 31)
                auc_store[tname][cp_tag][iv].append(auc)
                acc40_store[tname][cp_tag][iv].append(a40 * 100.0)
    # CP4 上での Shrink スイープ (c = 0.01 .. 1.00)
    for tname in ["Partial-Orth", "Conflicting"]:
        for c_val in SHRINK_CS:
            auc, _, _ = run_transfer_exact(cp4_sd, tname, "Shrink", shrink_c=c_val, steps=100, seed=9500 + sd * 31)
            shrink_sweep[tname][c_val].append(auc)

# =====================================================================
# 5. 集計・95% 信頼区間・交互作用検定 (Interaction = ΔReset - ΔFull)
# =====================================================================
def mean_ci95(arr):
    a = np.array(arr, dtype=np.float64)
    m = float(np.mean(a))
    se = float(np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
    return m, 1.96 * se

print("\n=== Centered NTK & Feature Geometry (10-Seed Mean: CP2_JustSat -> CP4_LateCond) ===")
for k in ["old_acc", "mean_abs_z", "w2_norm", "R_Phi", "R_NTK_c", "W4_c", "A_old_c", "A_head_c", "A_body_c", "head_frac"]:
    m2, _ = mean_ci95([x[k] for x in cp_geom_log["CP2"]])
    m4, _ = mean_ci95([x[k] for x in cp_geom_log["CP4"]])
    print(f"  {k:11s}: CP2 = {m2:8.4f}  ->  CP4 = {m4:8.4f}")

print("\n=== Excess Loss AUC (Lower is Better!) across 6 Head Interventions @ CP4 (10-Seed Mean ± 95% CI) ===")
summary_table = {}
for tname in TASKS:
    summary_table[tname] = {}
    print(f"\n--- {tname} ---")
    for iv in INTERVS:
        m2, ci2 = mean_ci95(auc_store[tname]["CP2"][iv])
        m4, ci4 = mean_ci95(auc_store[tname]["CP4"][iv])
        a40_4, _ = mean_ci95(acc40_store[tname]["CP4"][iv])
        summary_table[tname][iv] = {"CP2_auc": round(m2, 4), "CP4_auc": round(m4, 4), "CP4_ci95": round(ci4, 4), "CP4_acc40": round(a40_4, 2)}
        print(f"  {iv:15s} | CP2 AUC={m2:.4f}±{ci2:.4f} | CP4 AUC={m4:.4f}±{ci4:.4f} (Acc@40={a40_4:5.1f}%)")

    # 交互作用検定 (性能スコア S = -ExcessAUC -> 正が改善)
    d_full  = -(np.array(auc_store[tname]["CP4"]["Original"])   - np.array(auc_store[tname]["CP2"]["Original"]))
    d_reset = -(np.array(auc_store[tname]["CP4"]["HeadReInit"]) - np.array(auc_store[tname]["CP2"]["HeadReInit"]))
    d_shrk  = -(np.array(auc_store[tname]["CP4"]["Shrink"])     - np.array(auc_store[tname]["CP2"]["Shrink"]))
    inter_reset = d_reset - d_full
    inter_shrk  = d_shrk  - d_full
    mf, cf = mean_ci95(d_full); mr, cr = mean_ci95(d_reset); mi, ci = mean_ci95(inter_reset); ms, cs = mean_ci95(inter_shrk)
    summary_table[tname]["interaction"] = {
        "d_full": round(mf, 4), "d_reset": round(mr, 4),
        "inter_reset_mean": round(mi, 4), "inter_reset_ci95": round(ci, 4),
        "inter_shrink_mean": round(ms, 4), "inter_shrink_ci95": round(cs, 4),
    }
    print(f"  >> Paired Interaction (S=-AUC, CP4-CP2): ΔFull={mf:+.4f}±{cf:.4f}, ΔReset={mr:+.4f}±{cr:.4f} | "
          f"Inter(Reset-Full)={mi:+.4f}±{ci:.4f} | Inter(Shrink-Full)={ms:+.4f}±{cs:.4f}")

print(f"\nTotal Validation D2 elapsed: {time.time() - t0:.2f}s")

# =====================================================================
# 6. 4 パネル可視化 (2x2)
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.4))

# Panel 1: CP4 における 6 介入の Excess Loss AUC 比較 (仮説 M vs D vs J 決着!)
ax = axes[0, 0]
iv_plot = ["Original", "Shrink", "NormMatchedRand", "ZeroHead", "HeadReInit", "SignFlip"]
x_t = np.arange(len(TASKS))
wb = 0.13
iv_cols = {"Original": "crimson", "Shrink": "teal", "NormMatchedRand": "darkorange",
           "ZeroHead": "gray", "HeadReInit": "navy", "SignFlip": "purple"}
for i, iv in enumerate(iv_plot):
    ms = [summary_table[t][iv]["CP4_auc"] for t in TASKS]
    cs = [summary_table[t][iv]["CP4_ci95"] for t in TASKS]
    ax.bar(x_t + (i - 2.5) * wb, ms, yerr=cs, width=wb, capsize=2, color=iv_cols[iv], alpha=0.88, label=iv)
ax.set_xticks(x_t); ax.set_xticklabels(TASKS, fontsize=9)
ax.set_ylabel("Excess Population Loss AUC (Lower = Faster Transfer)")
ax.set_title("1. Causal Decomposition @ CP4: Direction vs. Margin vs. Kernel (10 Seeds)")
ax.legend(fontsize=7.5, ncol=2); ax.grid(axis="y", alpha=0.25)

# Panel 2: CP4 上での Shrink 係数 c スイープ (方向固定でノルムだけ縮めるとどうなるか!)
ax = axes[0, 1]
for tname, col, mk in [("Partial-Orth", "darkorange", "o"), ("Conflicting", "purple", "s")]:
    ms = [mean_ci95(shrink_sweep[tname][c])[0] for c in SHRINK_CS]
    cs = [mean_ci95(shrink_sweep[tname][c])[1] for c in SHRINK_CS]
    ax.errorbar(SHRINK_CS, ms, yerr=cs, color=col, marker=mk, lw=2.3, capsize=3, label=f"{tname}: Shrink (c·w, c·b)")
    # HeadReInit の水準を横線で比較
    hr_m = summary_table[tname]["HeadReInit"]["CP4_auc"]
    ax.axhline(hr_m, color=col, ls="--", lw=1.4, alpha=0.75, label=f"{tname}: HeadReInit ({hr_m:.3f})")
ax.set_xscale("log")
ax.set_xlabel("Shrink Factor c (1.0 = Original, 0.01 = 1% Margin) [log]")
ax.set_ylabel("Excess Population Loss AUC @ CP4")
ax.set_title("2. Margin Shrinkage Sweep (Fixed Direction, Varying Norm c)")
ax.legend(fontsize=7.6); ax.grid(alpha=0.25)

# Panel 3: 交互作用プロット (ΔFull vs ΔReset vs ΔShrink from CP2 to CP4, 95% CI)
ax = axes[1, 0]
xp = np.arange(len(TASKS)); wb3 = 0.25
df_m = [summary_table[t]["interaction"]["d_full"] for t in TASKS]
dr_m = [summary_table[t]["interaction"]["d_reset"] for t in TASKS]
ir_m = [summary_table[t]["interaction"]["inter_reset_mean"] for t in TASKS]
ir_c = [summary_table[t]["interaction"]["inter_reset_ci95"] for t in TASKS]
is_m = [summary_table[t]["interaction"]["inter_shrink_mean"] for t in TASKS]
is_c = [summary_table[t]["interaction"]["inter_shrink_ci95"] for t in TASKS]
ax.bar(xp - wb3, df_m, width=wb3, color="crimson", alpha=0.85, label="ΔFull (CP4 - CP2, + = Better)")
ax.bar(xp,       dr_m, width=wb3, color="navy",    alpha=0.85, label="ΔReset (CP4 - CP2, + = Better)")
ax.bar(xp + wb3, ir_m, yerr=ir_c, width=wb3, capsize=3, color="teal", alpha=0.90, label="Interaction (ΔReset - ΔFull) ±95%CI")
ax.axhline(0, color="black", lw=1.0)
ax.set_xticks(xp); ax.set_xticklabels(TASKS, fontsize=9)
ax.set_ylabel("Transfer Gain Δ(-Excess AUC)")
ax.set_title("3. Consolidation × Intervention Interaction (10-Seed Paired Test)")
ax.legend(fontsize=7.6); ax.grid(axis="y", alpha=0.25)

# Panel 4: 中心化 NTK 層別分解 (CP2 -> CP4: A_old_c, A_head_c, A_body_c, Mean|z|, R_Phi)
ax = axes[1, 1]
metrics_p4 = [("Mean |z|", "mean_abs_z"), ("||w_head||", "w2_norm"), ("R_Phi/10", "R_Phi"), ("W4_c×10", "W4_c"), ("A_head×100", "A_head_c"), ("A_body×100", "A_body_c")]
scales_p4  = [1.0, 1.0, 0.1, 10.0, 100.0, 100.0]
x4 = np.arange(len(metrics_p4)); w4b = 0.35
v2 = [mean_ci95([x[k] for x in cp_geom_log["CP2"]])[0] * sc for (_, k), sc in zip(metrics_p4, scales_p4)]
v4 = [mean_ci95([x[k] for x in cp_geom_log["CP4"]])[0] * sc for (_, k), sc in zip(metrics_p4, scales_p4)]
ax.bar(x4 - w4b/2, v2, width=w4b, color="steelblue", alpha=0.88, label="CP2 (Just Saturated)")
ax.bar(x4 + w4b/2, v4, width=w4b, color="crimson",   alpha=0.88, label="CP4 (Late Consolidated)")
ax.set_xticks(x4); ax.set_xticklabels([lbl for lbl, _ in metrics_p4], fontsize=8, rotation=15)
ax.set_ylabel("Scaled Geometric Quantity")
ax.set_title("4. Centered Layer-Wise Geometry: Margin Growth vs. Centered NTK")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)

plt.suptitle("Paper D (Validation D2): Output Direction–Margin–Kernel Causal Decomposition (10 Seeds, Exact 4096-State Pop.)", fontsize=12.0, fontweight="bold")
plt.tight_layout()

try:
    out_dir = "/content/drive/MyDrive/crypto/toy_hash_20261208"
    if os.path.exists(out_dir):
        with open(os.path.join(out_dir, "paperD_validationD2_log.json"), "w", encoding="utf-8") as f:
            json.dump({
                "experiment": "crypto_paperD_validationD2_causal_decomp",
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "n_seeds": N_SEEDS, "bayes_loss": round(BAYES_LOSS, 5),
                "cp_geom_summary": {cp: {k: round(mean_ci95([x[k] for x in cp_geom_log[cp]])[0], 5)
                                         for k in cp_geom_log[cp][0].keys()} for cp in ["CP2", "CP4"]},
                "summary_table": summary_table,
                "shrink_sweep_mean": {t: {str(c): round(mean_ci95(shrink_sweep[t][c])[0], 4) for c in SHRINK_CS}
                                      for t in ["Partial-Orth", "Conflicting"]},
            }, f, indent=2)
        plt.savefig(os.path.join(out_dir, "paperD_validationD2_plot.png"), dpi=150)
        print(f"[Saved] {out_dir}/paperD_validationD2_log.json")
except Exception as e:
    print("Drive save skipped:", e)
plt.show()
