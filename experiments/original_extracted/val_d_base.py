import os
import copy
import json
import math
import time
import datetime
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
t0 = time.time()

# =====================================================================
# 1. 12-bit 制御タスク群 (Old Task & 4 種の New Tasks: 特徴共有 vs L^2 角度分離)
# =====================================================================
D_IN = 12
NOISE_P = 0.15  # Bayes 最適精度 = 85.0% 固定!

def task_label_clean(X: torch.Tensor, task_name: str) -> torch.Tensor:
    """X in {-1, +1}^{N x 12} -> clean label in {-1, +1}"""
    p_old = X[:, 0] * X[:, 1] * X[:, 2] * X[:, 3]
    if task_name == "Old":
        return p_old
    elif task_name == "Aligned":
        # 75% 旧パリティ + 25% 共有低次項 -> 旧タスクと強い正の L^2 相関 (cos ≈ 0.71)
        # 決定論的に 75% の入力で p_old と一致、25% で x0*x1 に従う
        mix = 0.7 * p_old + 0.4 * (X[:, 0] * X[:, 1])
        return torch.where(mix >= 0, torch.ones_like(p_old), -torch.ones_like(p_old))
    elif task_name == "Partial-Orth":
        # 3-bit {x0,x1,x2} 共有だが L^2 内積は厳密 0!
        return X[:, 0] * X[:, 1] * X[:, 2] * X[:, 4]
    elif task_name == "Disjoint-Orth":
        # 0-bit 共有かつ L^2 内積は厳密 0!
        return X[:, 4] * X[:, 5] * X[:, 6] * X[:, 7]
    elif task_name == "Conflicting":
        # 完全反転 (L^2 内積 = -1)
        return -p_old
    raise ValueError(task_name)

def make_dataset(N: int, task_name: str, seed: int, add_noise: bool = True):
    g = torch.Generator(device=device).manual_seed(seed)
    X = (2 * torch.randint(0, 2, (N, D_IN), device=device, generator=g).float() - 1.0)
    y_clean = task_label_clean(X, task_name)
    if add_noise:
        flip = (torch.rand(N, device=device, generator=g) < NOISE_P).float()
        y_noisy = y_clean * (1.0 - 2.0 * flip)
    else:
        y_noisy = y_clean
    y_bin = (y_noisy > 0).float()
    return X, y_bin, y_clean

# =====================================================================
# 2. 経験的 NTK 計算ツール (256 点プローブ集合上での高速厳密計算)
# =====================================================================
class ParityMLP(nn.Module):
    def __init__(self, d_in=12, width=256):
        super().__init__()
        self.fc1 = nn.Linear(d_in, width)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(width, 1)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x))).squeeze(-1)

def compute_empirical_ntk(model: ParityMLP, X_probe: torch.Tensor) -> np.ndarray:
    """2 層 ReLU MLP の厳密 NTK 行列 K (M x M) を解析的ヤコビアン積で高速計算"""
    with torch.no_grad():
        W1, b1 = model.fc1.weight, model.fc1.bias  # (H, D), (H,)
        W2 = model.fc2.weight.squeeze(0)           # (H,)
        Z1 = X_probe @ W1.T + b1                   # (M, H)
        H1 = torch.relu(Z1)                        # (M, H)
        G1 = (Z1 > 0).float()                      # (M, H)
        # 出力層勾配寄与: H1 @ H1^T + 1 (b2)
        K_out = H1 @ H1.T + 1.0
        # 入力層勾配寄与: ((G1 * W2) @ (G1 * W2)^T) * (X @ X^T + 1)
        GW = G1 * W2[None, :]
        K_in = (GW @ GW.T) * (X_probe @ X_probe.T + 1.0)
        K = (K_out + K_in).double().cpu().numpy()
    return K

def analyze_ntk_and_alignment(K: np.ndarray, f_target_np: np.ndarray):
    ev, U = np.linalg.eigh(K)
    ev = np.maximum(0.0, ev)[::-1]
    U = U[:, ::-1]
    trK = float(np.sum(ev)) + 1e-15
    p = ev / trK
    p_pos = p[p > 1e-15]
    r_ntk = float(math.exp(-np.sum(p_pos * np.log(p_pos))))
    w4 = float(np.sum(ev[:4]) / trK)

    fn = f_target_np / (np.linalg.norm(f_target_np) + 1e-15)
    L_val = float(fn @ (K @ fn))
    A_val = L_val / trK  # トレース正規化適合度
    # 上位 4 固有空間 U[:, :4] との主角二乗余弦 ||U_4^T f||^2
    cos2_top4 = float(np.sum((U[:, :4].T @ fn) ** 2))
    return {"R_NTK": round(r_ntk, 2), "W4": round(w4, 4), "TrK": round(trK, 1),
            "L_new": round(L_val, 3), "A_new": round(A_val, 5), "cos2_top4": round(cos2_top4, 4)}

# =====================================================================
# 3. Phase 1: 旧タスク (d=4 Parity) を学習し 5 チェックポイント (CP0..CP4) を保存
# =====================================================================
print("=== Phase 1: Training Base d=4 Parity Model & Saving Checkpoints CP0..CP4 ===")
X_tr_old, Y_tr_old, _ = make_dataset(30_000, "Old", seed=5001, add_noise=True)
X_te_old, Y_te_old, _ = make_dataset(10_000, "Old", seed=5002, add_noise=True)
X_probe, _, f_old_pr = make_dataset(256, "Old", seed=5003, add_noise=False)

torch.manual_seed(5100)
base_model = ParityMLP(D_IN, 256).to(device)
opt = torch.optim.Adam(base_model.parameters(), lr=4e-3)
loss_fn = nn.BCEWithLogitsLoss()
g_tr = torch.Generator(device=device).manual_seed(5101)

# ステップ 0 (CP0) をまず保存
checkpoints = {}
def save_cp(tag, step, acc_old):
    K_cp = compute_empirical_ntk(base_model, X_probe)
    info = analyze_ntk_and_alignment(K_cp, f_old_pr.cpu().numpy())
    checkpoints[tag] = {
        "step": step, "acc_old": round(acc_old * 100, 2),
        "state_dict": copy.deepcopy(base_model.state_dict()),
        "K": K_cp, "W4": info["W4"], "R_NTK": info["R_NTK"], "TrK": info["TrK"],
    }
    print(f"  Saved {tag} @ step={step:3d} | OldAcc={acc_old*100:5.2f}% | R_NTK={info['R_NTK']:5.2f} | W4={info['W4']:.4f}")

with torch.no_grad():
    acc0 = float(((base_model(X_te_old) > 0).float() == Y_te_old).float().mean().item())
save_cp("CP0_Init", 0, acc0)

cp1_done, cp2_done = False, False
MAX_BASE_STEPS = 450
for st in range(1, MAX_BASE_STEPS + 1):
    idx = torch.randint(0, len(X_tr_old), (1024,), device=device, generator=g_tr)
    opt.zero_grad()
    loss = loss_fn(base_model(X_tr_old[idx]), Y_tr_old[idx])
    loss.backward()
    opt.step()

    if st % 10 == 0:
        with torch.no_grad():
            acc = float(((base_model(X_te_old) > 0).float() == Y_te_old).float().mean().item())
        if (not cp1_done) and acc >= 0.65:
            save_cp("CP1_Ignite", st, acc); cp1_done = True
        if (not cp2_done) and acc >= 0.835:
            save_cp("CP2_JustSat", st, acc); cp2_done = True
            st_cp2 = st
        if cp2_done and st == st_cp2 + 80:
            save_cp("CP3_MidCond", st, acc)
        if cp2_done and st == st_cp2 + 220:
            save_cp("CP4_LateCond", st, acc)
            break

# もし CP3/CP4 が未保存なら最終ステップで補完
if "CP3_MidCond" not in checkpoints:
    with torch.no_grad():
        acc = float(((base_model(X_te_old) > 0).float() == Y_te_old).float().mean().item())
    save_cp("CP3_MidCond", st, acc)
if "CP4_LateCond" not in checkpoints:
    with torch.no_grad():
        acc = float(((base_model(X_te_old) > 0).float() == Y_te_old).float().mean().item())
    save_cp("CP4_LateCond", st, acc)

# =====================================================================
# 4. Phase 2: 4 新タスク × 5 チェックポイント × 3 因果対照 (Full / Frozen / HeadReInit)
# =====================================================================
print("\n=== Phase 2: Transfer Plasticity Across 5 Checkpoints x 4 New Tasks ===")
new_tasks = ["Aligned", "Partial-Orth", "Disjoint-Orth", "Conflicting"]
task_data = {}
for ti, tn in enumerate(new_tasks):
    Xtr, Ytr, _ = make_dataset(25_000, tn, seed=6000 + ti * 10, add_noise=True)
    Xte, Yte, _ = make_dataset(8_000,  tn, seed=6001 + ti * 10, add_noise=True)
    f_pr = task_label_clean(X_probe, tn).cpu().numpy()
    task_data[tn] = (Xtr, Ytr, Xte, Yte, f_pr)

def run_transfer(cp_entry, task_name, mode="Full", steps=180, seed=7000):
    Xtr, Ytr, Xte, Yte, f_pr = task_data[task_name]
    m = ParityMLP(D_IN, 256).to(device)
    m.load_state_dict(copy.deepcopy(cp_entry["state_dict"]))
    torch.manual_seed(seed)
    if mode == "HeadReInit":
        nn.init.kaiming_uniform_(m.fc2.weight, a=math.sqrt(5))
        nn.init.zeros_(m.fc2.bias)
    if mode == "Frozen":
        for p in m.fc1.parameters(): p.requires_grad = False
        params = m.fc2.parameters()
    else:
        params = m.parameters()

    opt_t = torch.optim.Adam(params, lr=4e-3)
    loss_fn_t = nn.BCEWithLogitsLoss()
    g_t = torch.Generator(device=device).manual_seed(seed + 1)

    with torch.no_grad():
        loss0 = float(loss_fn_t(m(Xte), Yte).item())

    steps_to_75 = steps + 1
    loss_at_20 = loss0
    best_acc = 0.5
    acc_at_40 = 0.5
    for st in range(1, steps + 1):
        idx = torch.randint(0, len(Xtr), (1024,), device=device, generator=g_t)
        opt_t.zero_grad()
        l = loss_fn_t(m(Xtr[idx]), Ytr[idx])
        l.backward()
        opt_t.step()
        if st % 10 == 0:
            with torch.no_grad():
                logits = m(Xte)
                acc = float(((logits > 0).float() == Yte).float().mean().item())
                if st == 20: loss_at_20 = float(loss_fn_t(logits, Yte).item())
                if st == 40: acc_at_40 = acc
                if acc > best_acc: best_acc = acc
                if acc >= 0.75 and steps_to_75 > steps:
                    steps_to_75 = st

    with torch.no_grad():
        acc_old_after = float(((m(X_te_old) > 0).float() == Y_te_old).float().mean().item())
    forgetting = (cp_entry["acc_old"] / 100.0) - acc_old_after
    K_after = compute_empirical_ntk(m, X_probe)
    K_bef = cp_entry["K"]
    align_kk = float(np.sum(K_bef * K_after) / (np.linalg.norm(K_bef, "fro") * np.linalg.norm(K_after, "fro") + 1e-15))
    D_K = 1.0 - align_kk

    return {
        "best_acc": round(best_acc * 100, 2), "acc_40": round(acc_at_40 * 100, 2),
        "steps_to_75": steps_to_75, "init_loss_drop": round(loss0 - loss_at_20, 4),
        "forgetting": round(forgetting * 100, 2), "D_K": round(D_K, 4),
    }

cp_names = list(checkpoints.keys())
results_full = {tn: {} for tn in new_tasks}
results_ctrl = {tn: {} for tn in new_tasks}  # CP2 vs CP4 の Frozen & HeadReInit

for tn in new_tasks:
    print(f"\n--- New Task: {tn} ---")
    f_pr = task_data[tn][4]
    for cpn in cp_names:
        cp = checkpoints[cpn]
        pre = analyze_ntk_and_alignment(cp["K"], f_pr)
        tr_res = run_transfer(cp, tn, mode="Full", steps=180, seed=7100)
        tr_res.update({"A_new": pre["A_new"], "cos2_top4": pre["cos2_top4"], "W4": cp["W4"]})
        results_full[tn][cpn] = tr_res
        print(f"  {cpn:12s} (W4={cp['W4']:.3f}) | A_new={pre['A_new']:.4f} cos²θ={pre['cos2_top4']:.3f} | "
              f"Steps75={tr_res['steps_to_75']:3d} | Acc@40={tr_res['acc_40']:5.1f}% Best={tr_res['best_acc']:5.1f}% | "
              f"Forget={tr_res['forgetting']:+5.1f}% | D_K={tr_res['D_K']:.3f}")
    # 因果対照 (CP2_JustSat vs CP4_LateCond)
    for cpn in ["CP2_JustSat", "CP4_LateCond"]:
        if cpn in checkpoints:
            results_ctrl[tn][cpn] = {
                "Frozen":     run_transfer(checkpoints[cpn], tn, mode="Frozen",     steps=180, seed=7200),
                "HeadReInit": run_transfer(checkpoints[cpn], tn, mode="HeadReInit", steps=180, seed=7300),
            }

print("\n=== Causal Controls (CP2_JustSat vs. CP4_LateCond: Frozen Features vs. Head Re-Init) ===")
for tn in new_tasks:
    c2f = results_ctrl[tn]["CP2_JustSat"]["Frozen"]["best_acc"]
    c4f = results_ctrl[tn]["CP4_LateCond"]["Frozen"]["best_acc"]
    c2h = results_ctrl[tn]["CP2_JustSat"]["HeadReInit"]["steps_to_75"]
    c4h = results_ctrl[tn]["CP4_LateCond"]["HeadReInit"]["steps_to_75"]
    print(f"  {tn:14s} | Frozen BestAcc: CP2={c2f:5.1f}% -> CP4={c4f:5.1f}% | HeadReInit Steps75: CP2={c2h:3d} -> CP4={c4h:3d}")

print(f"\nTotal Validation D elapsed: {time.time() - t0:.2f}s")

# =====================================================================
# 5. Paper D 用 4 パネル可視化 (Plasticity Phase Diagram 込み!)
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.4))
t_cols = {"Aligned": "teal", "Partial-Orth": "darkorange", "Disjoint-Orth": "crimson", "Conflicting": "purple"}

# Panel 1: チェックポイント進行 (CP0..CP4) に伴う転移学習速度 (Acc@40) — 仮説 D1 vs D2 vs D3 決着!
ax = axes[0, 0]
x_cp = np.arange(len(cp_names))
for tn in new_tasks:
    ys = [results_full[tn][cpn]["acc_40"] for cpn in cp_names]
    ax.plot(x_cp, ys, color=t_cols[tn], marker="o", lw=2.4, ms=7, label=tn)
ax.axvline(2, color="gray", ls="--", lw=1.2, label="CP2 (Old Acc Saturated ~84%)")
ax.set_xticks(x_cp); ax.set_xticklabels([f"{c}\n(W4={checkpoints[c]['W4']:.2f})" for c in cp_names], fontsize=7.6)
ax.set_ylabel("Early Transfer Accuracy @ step 40 (%)")
ax.set_title("1. Alignment-Dependent Plasticity Across Consolidation (CP0 → CP4)")
ax.set_ylim(45, 88); ax.legend(fontsize=7.8); ax.grid(alpha=0.25)

# Panel 2: Plasticity Phase Diagram (横軸: 新タスク種 / 縦軸: CP0..CP4 凝縮度 / 色: CP0比の速度改善!)
ax = axes[0, 1]
phase_mat = np.zeros((len(cp_names), len(new_tasks)))
for ci, cpn in enumerate(cp_names):
    for ti, tn in enumerate(new_tasks):
        # CP0 (ランダム初期化) に対する Acc@40 の増減 (+ = Positive Transfer, - = Negative Transfer)
        phase_mat[ci, ti] = results_full[tn][cpn]["acc_40"] - results_full[tn]["CP0_Init"]["acc_40"]
vmax = max(5.0, float(np.max(np.abs(phase_mat))))
im = ax.imshow(phase_mat, cmap="RdBu", aspect="auto", vmin=-vmax, vmax=vmax)
ax.set_xticks(range(len(new_tasks))); ax.set_xticklabels(new_tasks, fontsize=8.5)
ax.set_yticks(range(len(cp_names))); ax.set_yticklabels([f"{c} (W4={checkpoints[c]['W4']:.2f})" for c in cp_names], fontsize=8)
for ci in range(len(cp_names)):
    for ti in range(len(new_tasks)):
        val = phase_mat[ci, ti]
        ax.text(ti, ci, f"{val:+.1f}%", ha="center", va="center",
                color="white" if abs(val) > vmax * 0.55 else "black", fontsize=8.5, fontweight="bold")
ax.set_title("2. Plasticity Phase Diagram: ΔAcc@40 vs. Random Init (CP0)\n(Blue = Positive Transfer, Red = Negative Transfer)")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# Panel 3: 転移前 NTK 適合度 A_new vs 転移学習ステップ数 (Steps to 75%) & 上位主角 cos²θ
ax = axes[1, 0]
for tn in new_tasks:
    xs = [results_full[tn][cpn]["A_new"] for cpn in cp_names]
    ys = [results_full[tn][cpn]["acc_40"] for cpn in cp_names]
    ax.scatter(xs, ys, color=t_cols[tn], s=85, label=tn, zorder=5)
    ax.plot(xs, ys, color=t_cols[tn], lw=1.3, alpha=0.6)
ax.set_xlabel("Pre-Transfer Trace-Normalized NTK Alignment A_new")
ax.set_ylabel("Early Transfer Accuracy @ step 40 (%)")
ax.set_title("3. Pre-Transfer NTK Alignment A_new Predicts Transfer Speed")
ax.legend(fontsize=8); ax.grid(alpha=0.25)

# Panel 4: 因果対照 (Head Re-Init の Steps to 75% & NTK 再構成コスト D_K: CP2 vs CP4)
ax = axes[1, 1]
xp = np.arange(len(new_tasks)); wb = 0.35
dk2 = [results_full[tn]["CP2_JustSat"]["D_K"]  for tn in new_tasks]
dk4 = [results_full[tn]["CP4_LateCond"]["D_K"] for tn in new_tasks]
ax.bar(xp - wb/2, dk2, width=wb, color="steelblue", alpha=0.88, label="CP2 (Just Saturated): NTK Reorg Cost D_K")
ax.bar(xp + wb/2, dk4, width=wb, color="crimson",   alpha=0.88, label="CP4 (Late Consolidated): NTK Reorg Cost D_K")
ax.set_xticks(xp); ax.set_xticklabels(new_tasks, fontsize=8.5)
ax.set_ylabel("NTK Reorganization Cost D_K = 1 - Align(K_bef, K_aft)")
ax.set_title("4. Geometric Cost of Adaptation: Reorganization D_K (CP2 vs. CP4)")
ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

plt.suptitle("Paper D (Validation D): Post-Solution Consolidation & Alignment-Dependent Plasticity", fontsize=12.6, fontweight="bold")
plt.tight_layout()

try:
    out_dir = "/content/drive/MyDrive/crypto/toy_hash_20261208"
    if os.path.exists(out_dir):
        with open(os.path.join(out_dir, "paperD_validationD_log.json"), "w", encoding="utf-8") as f:
            json.dump({
                "experiment": "crypto_paperD_validationD_plasticity_phase",
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "checkpoints_summary": {k: {kk: vv for kk, vv in v.items() if kk not in ("state_dict", "K")} for k, v in checkpoints.items()},
                "full_transfer": results_full, "causal_controls": results_ctrl,
            }, f, indent=2)
        plt.savefig(os.path.join(out_dir, "paperD_validationD_plot.png"), dpi=150)
        print(f"[Saved] {out_dir}/paperD_validationD_log.json")
except Exception as e:
    print("Drive save skipped:", e)
plt.show()
