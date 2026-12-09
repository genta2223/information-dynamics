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
# 1. 12-bit 全 4,096 状態の厳密列挙 (テスト標本ノイズ = 厳密 0)
# =====================================================================
D_IN = 12
N_ALL = 1 << D_IN  # 4096
all_ints = torch.arange(N_ALL, device=device)
shifts = torch.arange(D_IN, device=device)
X_ALL = (2.0 * ((all_ints[:, None] >> shifts[None, :]) & 1).float() - 1.0)

def task_clean(X: torch.Tensor, name: str) -> torch.Tensor:
    p_old = X[:, 0] * X[:, 1] * X[:, 2] * X[:, 3]
    if name == "Old":           return p_old
    if name == "Partial-Orth":  return X[:, 0] * X[:, 1] * X[:, 2] * X[:, 4]
    if name == "Disjoint-Orth": return X[:, 4] * X[:, 5] * X[:, 6] * X[:, 7]
    if name == "Conflicting":   return -p_old
    raise ValueError(name)

CLEAN_ALL = {t: task_clean(X_ALL, t) for t in ["Old", "Partial-Orth", "Disjoint-Orth", "Conflicting"]}

def make_p_true(eps: float):
    return {t: torch.where(CLEAN_ALL[t] > 0, 1.0 - eps, eps) for t in CLEAN_ALL}

def bayes_ce_loss(eps: float) -> float:
    return -(eps * math.log(eps) + (1.0 - eps) * math.log(1.0 - eps))

def bayes_opt_logit(eps: float) -> float:
    return math.log((1.0 - eps) / eps)

@torch.no_grad()
def exact_pop_stats(model: nn.Module, pt: torch.Tensor, b_loss: float):
    """全 4,096 状態での厳密 KL 校正誤差 (= Excess BCE), 期待正解率, 平均絶対ロジット"""
    z = model(X_ALL)
    loss = float((-pt * F.logsigmoid(z) - (1.0 - pt) * F.logsigmoid(-z)).mean().item())
    kl_excess = max(0.0, loss - b_loss)  # 厳密恒等式: E[BCE(z, q)] - H(q) = E[KL(Bern(q) || Bern(sigmoid(z)))]
    pred_pos = (z > 0).float()
    acc = float((pred_pos * pt + (1.0 - pred_pos) * (1.0 - pt)).mean().item())
    return kl_excess, acc, float(z.abs().mean().item())

# =====================================================================
# 2. モデル・介入・層別 NTK (固定プローブ 256 点)
# =====================================================================
class ParityMLP(nn.Module):
    def __init__(self, d_in=12, width=256):
        super().__init__()
        self.fc1 = nn.Linear(d_in, width)
        self.fc2 = nn.Linear(width, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))).squeeze(-1)

g_pr = torch.Generator(device=device).manual_seed(9101)
PROBE_IDX = torch.randperm(N_ALL, device=device, generator=g_pr)[:256]
X_PROBE = X_ALL[PROBE_IDX]

@torch.no_grad()
def get_layerwise_ntk_and_logits(model: ParityMLP):
    W1, b1 = model.fc1.weight, model.fc1.bias
    W2 = model.fc2.weight.squeeze(0)
    Z1 = X_PROBE @ W1.T + b1
    Phi = torch.relu(Z1)
    G1 = (Z1 > 0).float()
    z0 = model(X_PROBE).double().cpu().numpy()
    K_head = (Phi @ Phi.T + 1.0).double().cpu().numpy()
    GW = G1 * W2[None, :]
    K_body = ((GW @ GW.T) * (X_PROBE @ X_PROBE.T + 1.0)).double().cpu().numpy()
    return z0, K_head, K_body

def apply_intervention(model: ParityMLP, interv: str, shrink_c=0.05, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        if interv == "Original":
            pass
        elif interv == "Shrink":
            model.fc2.weight.mul_(shrink_c)
            model.fc2.bias.mul_(shrink_c)
        elif interv == "NormMatchedRand":
            w_norm = torch.norm(model.fc2.weight)
            rw = torch.randn(model.fc2.weight.shape, device=device, generator=g)
            model.fc2.weight.copy_(rw * (w_norm / (torch.norm(rw) + 1e-12)))
            model.fc2.bias.zero_()
        elif interv in ("HeadReInit", "FrozenReset"):
            bound = 1.0 / math.sqrt(model.fc2.weight.shape[1])
            model.fc2.weight.uniform_(-bound, bound, generator=g)
            model.fc2.bias.zero_()
        else:
            raise ValueError(interv)

def run_transfer(state_dict, pt_new: torch.Tensor, b_loss: float, interv: str,
                 shrink_c=0.05, steps=100, seed=0):
    m = ParityMLP(D_IN, 256).to(device)
    m.load_state_dict(copy.deepcopy(state_dict))
    apply_intervention(m, interv, shrink_c=shrink_c, seed=seed + 555)

    if interv == "FrozenReset":
        for p in m.fc1.parameters(): p.requires_grad = False
        params = m.fc2.parameters()
    else:
        params = m.parameters()

    opt = torch.optim.Adam(params, lr=4e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator(device=device).manual_seed(seed + 1000)

    kl0, a0, z0_abs = exact_pop_stats(m, pt_new, b_loss)
    kls = [kl0]
    for st in range(1, steps + 1):
        idx = torch.randint(0, N_ALL, (1024,), device=device, generator=g)
        xb = X_ALL[idx]
        yb = (torch.rand(1024, device=device, generator=g) < pt_new[idx]).float()
        opt.zero_grad()
        loss_fn(m(xb), yb).backward()
        opt.step()
        if st % 10 == 0:
            kl_now, _, _ = exact_pop_stats(m, pt_new, b_loss)
            kls.append(kl_now)
    return float(np.mean(kls)), kl0, z0_abs

def run_2x2_fixed_ntk_ode(z0_np, K_head, K_body, q_probe_np, b_loss, c=0.05, n_steps=200):
    """固定 NTK 交差エントロピー勾配流 dz/dt = -eta * K * (sigmoid(z) - q) の 2x2 厳密因子分解"""
    K_full = K_head + K_body
    K_shrk = K_head + (c ** 2) * K_body
    lam_max = float(np.linalg.eigvalsh(K_full)[-1])
    dt = 0.8 / (lam_max + 1e-12)  # 安定かつ高速なステップ幅

    def sim(z_init, K_mat):
        z = z_init.copy()
        kls = []
        for _ in range(n_steps + 1):
            # 安定な sigmoid と過剰 KL
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            ce = -q_probe_np * np.log(np.clip(sig, 1e-12, 1.0)) - (1.0 - q_probe_np) * np.log(np.clip(1.0 - sig, 1e-12, 1.0))
            kls.append(max(0.0, float(np.mean(ce) - b_loss)))
            z = z - dt * (K_mat @ (sig - q_probe_np))
        return float(np.mean(kls))

    return {
        "A_Orig":       sim(z0_np,     K_full),
        "B_PureMargin": sim(c * z0_np, K_full),
        "C_PureKernel": sim(z0_np,     K_shrk),
        "D_BothShrink": sim(c * z0_np, K_shrk),
    }

def mean_ci95(arr):
    a = np.array(arr, dtype=np.float64)
    m = float(np.mean(a))
    se = float(np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
    return m, 1.96 * se

# =====================================================================
# 3. 本実験実行: Part 1 (ε 掃引 0.05, 0.15, 0.30) + Part 2 (2x2 ODE & NormMatchedRand) + Part 3 (ΔFAB)
# =====================================================================
N_SEEDS = 5
EPS_LIST = [0.05, 0.15, 0.30]

part1_log = {}
part2_ode = {t: {"A_Orig": [], "B_PureMargin": [], "C_PureKernel": [], "D_BothShrink": []} for t in ["Conflicting", "Partial-Orth"]}
part2_nmr = {"Orig_z0": [], "Shrink_z0": [], "NMR_z0": [], "Orig_trBody": [], "Shrink_trBody": [], "NMR_trBody": []}
part3_fab = {t: {"CP2_FAB": [], "CP4_FAB": [], "dFAB": [], "CP2_Frz": [], "CP4_Frz": [], "CP2_Ful": [], "CP4_Ful": []} for t in ["Disjoint-Orth", "Partial-Orth"]}

print(f"=== Validation D2-Plus ({N_SEEDS} Seeds, Exact 4096-State Population KL) ===")

for eps in EPS_LIST:
    p_true = make_p_true(eps)
    b_loss = bayes_ce_loss(eps)
    z_star = bayes_opt_logit(eps)
    kl_th_conf = (1.0 - 2.0 * eps) * z_star
    kl_th_orth = 0.5 * kl_th_conf
    target_cp2_acc = (1.0 - eps) - 0.01  # Bayes 上限の 1pt 手前で CP2 固定!

    ep_res = {
        "z_star": round(z_star, 4), "kl_th_conf": round(kl_th_conf, 4), "kl_th_orth": round(kl_th_orth, 4),
        "cp2_z": [], "cp4_z": [], "cp2_kl_old": [], "cp4_kl_old": [],
        "cp4_kl0_conf": [], "cp4_kl0_orth": [],
        "Conflicting":  {"dFull": [], "dReset": [], "inter_reset": [], "inter_shrink": [], "rec_ratio": []},
        "Partial-Orth": {"dFull": [], "dReset": [], "inter_reset": [], "inter_shrink": [], "rec_ratio": []},
    }

    for sd in range(N_SEEDS):
        torch.manual_seed(9200 + int(eps * 1000) + sd)
        base = ParityMLP(D_IN, 256).to(device)
        opt_b = torch.optim.Adam(base.parameters(), lr=4e-3)
        loss_fn_b = nn.BCEWithLogitsLoss()
        g_b = torch.Generator(device=device).manual_seed(9300 + int(eps * 1000) + sd)
        pt_old = p_true["Old"]

        cp2_sd, cp4_sd, st_cp2 = None, None, None
        max_steps = 650 if eps == 0.30 else 500
        for st in range(1, max_steps + 1):
            idx = torch.randint(0, N_ALL, (1024,), device=device, generator=g_b)
            xb = X_ALL[idx]
            yb = (torch.rand(1024, device=device, generator=g_b) < pt_old[idx]).float()
            opt_b.zero_grad()
            loss_fn_b(base(xb), yb).backward()
            opt_b.step()
            if st % 10 == 0:
                kl_o, a_o, z_o = exact_pop_stats(base, pt_old, b_loss)
                if cp2_sd is None and a_o >= target_cp2_acc:
                    cp2_sd = copy.deepcopy(base.state_dict()); st_cp2 = st
                    ep_res["cp2_z"].append(z_o); ep_res["cp2_kl_old"].append(kl_o)
                if cp2_sd is not None and st == st_cp2 + 220:
                    cp4_sd = copy.deepcopy(base.state_dict())
                    ep_res["cp4_z"].append(z_o); ep_res["cp4_kl_old"].append(kl_o)
                    break

        if cp4_sd is None:
            cp4_sd = copy.deepcopy(base.state_dict())
            kl_o, a_o, z_o = exact_pop_stats(base, pt_old, b_loss)
            ep_res["cp4_z"].append(z_o); ep_res["cp4_kl_old"].append(kl_o)

        # Part 1: Conflicting & Partial-Orth の転移テスト (Original / Shrink / HeadReInit)
        for tn in ["Conflicting", "Partial-Orth"]:
            auc2_o, _, _    = run_transfer(cp2_sd, p_true[tn], b_loss, "Original",   seed=9400 + sd * 17)
            auc4_o, kl0_4, _ = run_transfer(cp4_sd, p_true[tn], b_loss, "Original",   seed=9400 + sd * 17)
            auc2_s, _, _    = run_transfer(cp2_sd, p_true[tn], b_loss, "Shrink",     seed=9400 + sd * 17)
            auc4_s, _, _    = run_transfer(cp4_sd, p_true[tn], b_loss, "Shrink",     seed=9400 + sd * 17)
            auc2_r, _, _    = run_transfer(cp2_sd, p_true[tn], b_loss, "HeadReInit", seed=9400 + sd * 17)
            auc4_r, _, _    = run_transfer(cp4_sd, p_true[tn], b_loss, "HeadReInit", seed=9400 + sd * 17)

            if tn == "Conflicting": ep_res["cp4_kl0_conf"].append(kl0_4)
            else:                   ep_res["cp4_kl0_orth"].append(kl0_4)

            df = -(auc4_o - auc2_o)
            dr = -(auc4_r - auc2_r)
            ds = -(auc4_s - auc2_s)
            ir = dr - df
            ish = ds - df
            ep_res[tn]["dFull"].append(df); ep_res[tn]["dReset"].append(dr)
            ep_res[tn]["inter_reset"].append(ir); ep_res[tn]["inter_shrink"].append(ish)
            ep_res[tn]["rec_ratio"].append(ish / (ir + 1e-12) * 100.0)

        # Part 2 & Part 3 は中心条件 eps=0.15 で詳細分解
        if abs(eps - 0.15) < 1e-6:
            m4 = ParityMLP(D_IN, 256).to(device); m4.load_state_dict(copy.deepcopy(cp4_sd))
            z0_pr, K_head, K_body = get_layerwise_ntk_and_logits(m4)
            for tn in ["Conflicting", "Partial-Orth"]:
                q_pr = p_true[tn][PROBE_IDX].double().cpu().numpy()
                ode_out = run_2x2_fixed_ntk_ode(z0_pr, K_head, K_body, q_pr, b_loss, c=0.05, n_steps=200)
                for k_ode in ode_out: part2_ode[tn][k_ode].append(ode_out[k_ode])

            # NormMatchedRand パラドックス直接計測 (初期 mean |z| と Tr(K_body))
            for iv_tag, k_z, k_tr in [("Original", "Orig_z0", "Orig_trBody"),
                                      ("Shrink", "Shrink_z0", "Shrink_trBody"),
                                      ("NormMatchedRand", "NMR_z0", "NMR_trBody")]:
                mt = ParityMLP(D_IN, 256).to(device); mt.load_state_dict(copy.deepcopy(cp4_sd))
                apply_intervention(mt, iv_tag, shrink_c=0.05, seed=9600 + sd)
                _, _, z_abs_iv = exact_pop_stats(mt, p_true["Partial-Orth"], b_loss)
                _, _, Kb_iv = get_layerwise_ntk_and_logits(mt)
                part2_nmr[k_z].append(z_abs_iv)
                part2_nmr[k_tr].append(float(np.trace(Kb_iv)))

            # Part 3: ΔFAB = FAB(CP4) - FAB(CP2), FAB = AUC(FrozenReset) - AUC(FullReset)
            for tn in ["Disjoint-Orth", "Partial-Orth"]:
                f2, _, _ = run_transfer(cp2_sd, p_true[tn], b_loss, "FrozenReset", seed=9700 + sd * 13)
                r2, _, _ = run_transfer(cp2_sd, p_true[tn], b_loss, "HeadReInit",  seed=9700 + sd * 13)
                f4, _, _ = run_transfer(cp4_sd, p_true[tn], b_loss, "FrozenReset", seed=9700 + sd * 13)
                r4, _, _ = run_transfer(cp4_sd, p_true[tn], b_loss, "HeadReInit",  seed=9700 + sd * 13)
                fab2, fab4 = f2 - r2, f4 - r4
                part3_fab[tn]["CP2_FAB"].append(fab2); part3_fab[tn]["CP4_FAB"].append(fab4)
                part3_fab[tn]["dFAB"].append(fab4 - fab2)
                part3_fab[tn]["CP2_Frz"].append(f2); part3_fab[tn]["CP4_Frz"].append(f4)
                part3_fab[tn]["CP2_Ful"].append(r2); part3_fab[tn]["CP4_Ful"].append(r4)

    part1_log[f"eps={eps}"] = ep_res
    mz2, _ = mean_ci95(ep_res["cp2_z"]); mz4, cz4 = mean_ci95(ep_res["cp4_z"])
    mk2, _ = mean_ci95(ep_res["cp2_kl_old"]); mk4, _ = mean_ci95(ep_res["cp4_kl_old"])
    kc_obs, _ = mean_ci95(ep_res["cp4_kl0_conf"]); ko_obs, _ = mean_ci95(ep_res["cp4_kl0_orth"])
    dfc, _ = mean_ci95(ep_res["Conflicting"]["dFull"]); ishc, cshc = mean_ci95(ep_res["Conflicting"]["inter_shrink"])
    dfo, _ = mean_ci95(ep_res["Partial-Orth"]["dFull"]); isho, csho = mean_ci95(ep_res["Partial-Orth"]["inter_shrink"])
    rrc, crrc = mean_ci95(ep_res["Conflicting"]["rec_ratio"]); rro, crro = mean_ci95(ep_res["Partial-Orth"]["rec_ratio"])
    print(f"\n[ε={eps:.2f}] Theory |z*|={z_star:.3f} vs CP4 |z|={mz4:.3f}±{cz4:.3f} (CP2={mz2:.3f}) | Old KL: {mk2:.4f} -> {mk4:.4f}")
    print(f"         Init KL Barrier @ CP4: Conf obs={kc_obs:.3f} (Th={kl_th_conf:.3f}) | Orth obs={ko_obs:.3f} (Th={kl_th_orth:.3f})")
    print(f"         Conflicting : ΔFull={dfc:+.4f} | Inter(Shrink-Full)={ishc:+.4f}±{cshc:.4f} | R_rec={rrc:.1f}%±{crrc:.1f}%")
    print(f"         Partial-Orth: ΔFull={dfo:+.4f} | Inter(Shrink-Full)={isho:+.4f}±{csho:.4f} | R_rec={rro:.1f}%±{crro:.1f}%")

print("\n=== Part 2: 2x2 Fixed-NTK ODE Decomposition (ε=0.15 @ CP4: Pure Margin vs. Pure K_body) ===")
ode_summary = {}
for tn in ["Conflicting", "Partial-Orth"]:
    mA, cA = mean_ci95(part2_ode[tn]["A_Orig"])
    mB, cB = mean_ci95(part2_ode[tn]["B_PureMargin"])
    mC, cC = mean_ci95(part2_ode[tn]["C_PureKernel"])
    mD, cD = mean_ci95(part2_ode[tn]["D_BothShrink"])
    tot_gain = mA - mD
    margin_share = (mA - mB) / (tot_gain + 1e-12) * 100.0
    kernel_share = (mA - mC) / (tot_gain + 1e-12) * 100.0
    ode_summary[tn] = {"A": round(mA, 4), "B": round(mB, 4), "C": round(mC, 4), "D": round(mD, 4),
                       "margin_share_pct": round(margin_share, 1), "kernel_share_pct": round(kernel_share, 1)}
    print(f"  {tn:13s} | A(Orig)={mA:.4f} | B(PureMargin)={mB:.4f} | C(PureKernel)={mC:.4f} | D(Both)={mD:.4f}")
    print(f"                | Pure Margin Gain = {margin_share:5.1f}% of (A->D) | Pure Kernel Gain = {kernel_share:5.1f}%")

print("\n=== Part 2b: NormMatchedRand Paradox Direct Check @ CP4 (ε=0.15) ===")
for tag, kz, ktr in [("Original", "Orig_z0", "Orig_trBody"), ("Shrink(c=0.05)", "Shrink_z0", "Shrink_trBody"), ("NormMatchedRand", "NMR_z0", "NMR_trBody")]:
    mz, _ = mean_ci95(part2_nmr[kz]); mtr, _ = mean_ci95(part2_nmr[ktr])
    print(f"  {tag:16s} | Initial mean |z| = {mz:.4f} | Tr(K_body) = {mtr:8.1f}")

print("\n=== Part 3: Feature Adaptation Benefit ΔFAB = FAB(CP4) - FAB(CP2) (ε=0.15, 5 Seeds) ===")
for tn in ["Disjoint-Orth", "Partial-Orth"]:
    m2, c2 = mean_ci95(part3_fab[tn]["CP2_FAB"]); m4, c4 = mean_ci95(part3_fab[tn]["CP4_FAB"])
    md, cd = mean_ci95(part3_fab[tn]["dFAB"])
    mf2, _ = mean_ci95(part3_fab[tn]["CP2_Frz"]); mf4, _ = mean_ci95(part3_fab[tn]["CP4_Frz"])
    mr2, _ = mean_ci95(part3_fab[tn]["CP2_Ful"]); mr4, _ = mean_ci95(part3_fab[tn]["CP4_Ful"])
    print(f"  {tn:14s} | FrozenReset: {mf2:.4f}->{mf4:.4f} | FullReset: {mr2:.4f}->{mr4:.4f} | FAB: {m2:.4f}->{m4:.4f} | ΔFAB={md:+.4f}±{cd:.4f}")

print(f"\nTotal Validation D2-Plus elapsed: {time.time() - t0:.2f}s")

# =====================================================================
# 4. 4 パネル可視化 (2x2)
# =====================================================================
fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.4))

# Panel 1: Bayes 最適ロジット |z*(ε)| vs 実測 CP4 |z| & Old KL 崩壊
ax = axes[0, 0]
eps_arr = np.array(EPS_LIST)
z_th = [bayes_opt_logit(e) for e in EPS_LIST]
z_cp2 = [mean_ci95(part1_log[f"eps={e}"]["cp2_z"])[0] for e in EPS_LIST]
z_cp4 = [mean_ci95(part1_log[f"eps={e}"]["cp4_z"])[0] for e in EPS_LIST]
z_cp4_ci = [mean_ci95(part1_log[f"eps={e}"]["cp4_z"])[1] for e in EPS_LIST]
e_curve = np.linspace(0.04, 0.32, 100)
ax.plot(e_curve, np.log((1.0 - e_curve) / e_curve), color="black", ls="--", lw=2.0, label="Exact Bayes Logit |z*(ε)| = log((1-ε)/ε)")
ax.errorbar(eps_arr, z_cp4, yerr=z_cp4_ci, color="crimson", marker="o", ms=8, lw=2.2, capsize=4, label="CP4 Observed mean |z| (±95%CI)")
ax.plot(eps_arr, z_cp2, color="steelblue", marker="s", ms=7, lw=1.8, ls=":", label="CP2 (Just Saturated) mean |z|")
ax.set_xlabel("Old Task Label Noise Rate ε"); ax.set_ylabel("Mean Absolute Output Logit |z|")
ax.set_title("1. Post-Saturation Training = Exact Bayes Probabilistic Calibration")
ax.legend(fontsize=8); ax.grid(alpha=0.25)

# Panel 2: Calibration–Adaptability Trade-off (ε が小さいほど負転移 -ΔFull & Shrink 回復が急増!)
ax = axes[0, 1]
xp = np.arange(len(EPS_LIST)); wb = 0.25
df_c = [-mean_ci95(part1_log[f"eps={e}"]["Conflicting"]["dFull"])[0] for e in EPS_LIST]
sh_c = [ mean_ci95(part1_log[f"eps={e}"]["Conflicting"]["inter_shrink"])[0] for e in EPS_LIST]
df_o = [-mean_ci95(part1_log[f"eps={e}"]["Partial-Orth"]["dFull"])[0] for e in EPS_LIST]
sh_o = [ mean_ci95(part1_log[f"eps={e}"]["Partial-Orth"]["inter_shrink"])[0] for e in EPS_LIST]
ax.bar(xp - 1.5*wb, df_c, width=wb, color="purple", alpha=0.85, label="Conflicting: Penalty (-ΔFull)")
ax.bar(xp - 0.5*wb, sh_c, width=wb, color="teal",   alpha=0.85, label="Conflicting: Inter(Shrink-Full)")
ax.bar(xp + 0.5*wb, df_o, width=wb, color="crimson",alpha=0.85, label="Partial-Orth: Penalty (-ΔFull)")
ax.bar(xp + 1.5*wb, sh_o, width=wb, color="darkorange", alpha=0.85, label="Partial-Orth: Inter(Shrink-Full)")
ax.set_xticks(xp); ax.set_xticklabels([f"ε={e:.2f}\n(|z*|={bayes_opt_logit(e):.2f})" for e in EPS_LIST], fontsize=8.5)
ax.set_ylabel("Consolidation Transfer Penalty / Shrink Recovery")
ax.set_title("2. Calibration–Adaptability Trade-Off: Cleaner Task → Stronger Rigidity")
ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.25)

# Panel 3: 2x2 固定 NTK ODE 分解 (A: Orig vs B: Pure Margin vs C: Pure Kernel vs D: Both)
ax = axes[1, 0]
ode_keys = ["A_Orig", "B_PureMargin", "C_PureKernel", "D_BothShrink"]
ode_lbls = ["A: Orig\n(z₀, K)", "B: Pure Margin\n(c·z₀, K)", "C: Pure Kernel\n(z₀, K_c)", "D: Both\n(c·z₀, K_c)"]
x3 = np.arange(len(ode_keys)); w3 = 0.35
v_conf = [ode_summary["Conflicting"][k[0]] for k in ode_keys]
v_orth = [ode_summary["Partial-Orth"][k[0]] for k in ode_keys]
ax.bar(x3 - w3/2, v_conf, width=w3, color="purple",     alpha=0.88, label=f"Conflicting (Margin Share={ode_summary['Conflicting']['margin_share_pct']}%)")
ax.bar(x3 + w3/2, v_orth, width=w3, color="darkorange", alpha=0.88, label=f"Partial-Orth (Margin Share={ode_summary['Partial-Orth']['margin_share_pct']}%)")
ax.set_xticks(x3); ax.set_xticklabels(ode_lbls, fontsize=8.2)
ax.set_ylabel("Fixed-NTK ODE Excess KL AUC (Lower = Faster)")
ax.set_title("3. 2×2 Fixed-NTK Factorial Decomposition: Margin vs. K_body")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)

# Panel 4: NormMatchedRand パラドックス (Logit |z| vs Tr(K_body) の直交分離!)
ax = axes[1, 1]
iv_names = ["Original", "Shrink\n(c=0.05)", "NormMatched\nRandom"]
z_vals = [mean_ci95(part2_nmr[k])[0] for k in ["Orig_z0", "Shrink_z0", "NMR_z0"]]
tr_vals = [mean_ci95(part2_nmr[k])[0] for k in ["Orig_trBody", "Shrink_trBody", "NMR_trBody"]]
tr_norm = [v / (tr_vals[0] + 1e-12) for v in tr_vals]
x4 = np.arange(3); w4 = 0.35
ax.bar(x4 - w4/2, z_vals,  width=w4, color="crimson", alpha=0.88, label="Initial Logit Barrier mean |z|")
ax.bar(x4 + w4/2, tr_norm, width=w4, color="navy",    alpha=0.88, label="Relative Body Kernel Power Tr(K_body) / Orig")
for i in range(3):
    ax.text(i - w4/2, z_vals[i] + 0.04, f"{z_vals[i]:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="crimson")
    ax.text(i + w4/2, tr_norm[i] + 0.04, f"{tr_norm[i]*100:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="navy")
ax.set_xticks(x4); ax.set_xticklabels(iv_names, fontsize=9)
ax.set_ylim(0, max(z_vals) * 1.22)
ax.set_ylabel("Magnitude / Relative Scale")
ax.set_title("4. Resolution of NormMatchedRand Paradox:\nZeroes Logit Barrier via High-D Orthogonality While Preserving K_body!")
ax.legend(fontsize=7.8); ax.grid(axis="y", alpha=0.25)

plt.suptitle("Paper D (Validation D2-Plus): Bayes Calibration Law, 2×2 NTK Decomposition & NormMatchedRand Paradox", fontsize=12.0, fontweight="bold")
plt.tight_layout()

try:
    out_dir = "/content/drive/MyDrive/crypto/toy_hash_20261208"
    if os.path.exists(out_dir):
        save_p1 = {}
        for ek, ev in part1_log.items():
            save_p1[ek] = {
                "z_star": ev["z_star"], "kl_th_conf": ev["kl_th_conf"], "kl_th_orth": ev["kl_th_orth"],
                "cp2_z": round(mean_ci95(ev["cp2_z"])[0], 4), "cp4_z": round(mean_ci95(ev["cp4_z"])[0], 4),
                "cp2_kl_old": round(mean_ci95(ev["cp2_kl_old"])[0], 5), "cp4_kl_old": round(mean_ci95(ev["cp4_kl_old"])[0], 5),
                "cp4_kl0_conf": round(mean_ci95(ev["cp4_kl0_conf"])[0], 4), "cp4_kl0_orth": round(mean_ci95(ev["cp4_kl0_orth"])[0], 4),
                "Conflicting_R_rec": [round(x, 2) for x in mean_ci95(ev["Conflicting"]["rec_ratio"])],
                "PartialOrth_R_rec": [round(x, 2) for x in mean_ci95(ev["Partial-Orth"]["rec_ratio"])],
            }
        with open(os.path.join(out_dir, "paperD_validationD2_plus_log.json"), "w", encoding="utf-8") as f:
            json.dump({
                "experiment": "crypto_paperD_validationD2_plus_calibration_ode",
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "n_seeds": N_SEEDS, "part1_eps_sweep": save_p1,
                "part2_ode_2x2": ode_summary,
                "part2_nmr_paradox": {k: round(mean_ci95(v)[0], 4) for k, v in part2_nmr.items()},
                "part3_fab": {t: {k: round(mean_ci95(v)[0], 4) for k, v in d.items()} for t, d in part3_fab.items()},
            }, f, indent=2)
        plt.savefig(os.path.join(out_dir, "paperD_validationD2_plus_plot.png"), dpi=150)
        print(f"[Saved] {out_dir}/paperD_validationD2_plus_log.json")
except Exception as e:
    print("Drive save skipped:", e)
plt.show()
