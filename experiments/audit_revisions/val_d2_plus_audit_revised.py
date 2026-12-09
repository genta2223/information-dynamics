"""
Paper D Statistical & Causal Audit Revision Script (Single-Cell Colab GPU Ready)

Strictly reuses the exact 12-bit 4,096-state parity task definitions, 2-layer
width-256 ReLU ParityMLP architecture, checkpoint saturation rule, Adam
hyperparameters (lr=4e-3, batch_size=1024, 100 transfer steps evaluated every
10 steps), and 256-point probe NTK decomposition from:
  - experiments/original_extracted/val_d2_causal.py
  - experiments/original_extracted/val_d2_plus_calibration.py

Implements the 5 Research Integrity Audit revisions:
  1. Exact Student-t 95% confidence intervals via `scipy.stats.t.ppf(0.975, df=n-1) * se`
     (recording n, df, t_crit, se, ci95_halfwidth, and two-sided 1-sample t-test p-value).
  2. 25-independent-seed re-evaluation of Feature Adaptation Benefit (Delta_FAB) at eps=0.15
     for Partial-Orth and Disjoint-Orth (FrozenReset vs FullReset=HeadReInit, plus R_Phi at CP2/CP4),
     saving all 25 per-seed raw observations regardless of sign or significance.
  3. Deconfounded noise-rate sweep (Part 1 extension):
     (A) Decoupled sweep (primary): fixed new-task noise eps_new = 0.15, sweeping old-task noise
         eps_old in {0.05, 0.15, 0.30} (10 independent seeds each), tested against the exact
         generalized initial-KL formula:
           KL_init = ((1 + gamma) / 2) * D_same + ((1 - gamma) / 2) * D_flip.
     (B) Matched sweep (reference baseline): eps_old = eps_new in {0.05, 0.15, 0.30}
         (5 independent seeds each, reusing original seeds for direct baseline comparison).
  4. Audited 2x2 Fixed-NTK explicit Euler integration on the 256-point probe set:
     explicitly labeled as discrete mean excess loss under explicit Euler integration,
     comparing step size `dt` (n_steps=200) vs halved step size `dt/2` (n_steps=400, same horizon T)
     and recording maximum absolute and relative step-size differences across A/B/C/D.
  5. Complete persistence of per-seed raw records (`seed`, `eps_old`, `eps_new`, `task`,
     `intervention`, `cp_step`, `initial_loss`, `final_loss`, `discrete_mean_excess_loss`,
     `old_kl`, `mean_abs_logit`, `R_Phi`, `delta_fab`) to `paperD_audit_revised_log.json`,
     with automatic `google.colab.files.download(...)` guarded by `try/except ImportError`.
"""

import os
import copy
import json
import math
import time
import datetime
from pathlib import Path
import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# =====================================================================
# 1. Exact 12-bit 4,096-State Population Setup (Unmodified from Original)
# =====================================================================
D_IN = 12
N_ALL = 1 << D_IN  # 4096
all_ints = torch.arange(N_ALL, device=device)
shifts = torch.arange(D_IN, device=device)
X_ALL = 2.0 * ((all_ints[:, None] >> shifts[None, :]) & 1).float() - 1.0  # (4096, 12)


def task_clean(X: torch.Tensor, name: str) -> torch.Tensor:
    p_old = X[:, 0] * X[:, 1] * X[:, 2] * X[:, 3]
    if name == "Old":
        return p_old
    if name == "Partial-Orth":
        return X[:, 0] * X[:, 1] * X[:, 2] * X[:, 4]
    if name == "Disjoint-Orth":
        return X[:, 4] * X[:, 5] * X[:, 6] * X[:, 7]
    if name == "Conflicting":
        return -p_old
    raise ValueError(f"Unknown task: {name}")


CLEAN_ALL = {
    t: task_clean(X_ALL, t)
    for t in ["Old", "Partial-Orth", "Disjoint-Orth", "Conflicting"]
}

# Exact clean-label correlation gamma = E_x[s_old(x) * s_new(x)] over all 4,096 states
TASK_GAMMA = {
    t: float((CLEAN_ALL["Old"] * CLEAN_ALL[t]).mean().item())
    for t in ["Old", "Partial-Orth", "Disjoint-Orth", "Conflicting"]
}


def make_p_true(eps: float):
    return {t: torch.where(CLEAN_ALL[t] > 0, 1.0 - eps, eps) for t in CLEAN_ALL}


def bayes_ce_loss(eps: float) -> float:
    return -(eps * math.log(eps) + (1.0 - eps) * math.log(1.0 - eps))


def bayes_opt_logit(eps: float) -> float:
    return math.log((1.0 - eps) / eps)


def bernoulli_kl(p_target: float, p_pred: float) -> float:
    return p_target * math.log(p_target / p_pred) + (1.0 - p_target) * math.log(
        (1.0 - p_target) / (1.0 - p_pred)
    )


def generalized_theoretical_kl_init(eps_old: float, eps_new: float, gamma: float):
    """
    Generalized exact analytical initial excess KL divergence when an old-task
    Bayes-calibrated predictor (predicting 1 - eps_old on s_old = +1 and eps_old on s_old = -1)
    is evaluated on a new task with noise rate eps_new and clean correlation gamma:
      D_same = KL(Bern(1 - eps_new) || Bern(1 - eps_old))
      D_flip = KL(Bern(1 - eps_new) || Bern(eps_old))
      KL_init = ((1 + gamma) / 2) * D_same + ((1 - gamma) / 2) * D_flip
    """
    d_same = bernoulli_kl(1.0 - eps_new, 1.0 - eps_old)
    d_flip = bernoulli_kl(1.0 - eps_new, eps_old)
    kl_init = 0.5 * (1.0 + gamma) * d_same + 0.5 * (1.0 - gamma) * d_flip
    return {
        "gamma": round(gamma, 6),
        "D_same": round(d_same, 6),
        "D_flip": round(d_flip, 6),
        "KL_init_theory": round(kl_init, 6),
    }


@torch.no_grad()
def exact_pop_stats_detailed(model: nn.Module, pt: torch.Tensor, b_loss: float):
    """
    Exact 4,096-state population cross-entropy loss, KL calibration excess loss,
    expected accuracy, and mean absolute output logit.
    """
    z = model(X_ALL)
    raw_loss = float((-pt * F.logsigmoid(z) - (1.0 - pt) * F.logsigmoid(-z)).mean().item())
    kl_excess = max(0.0, raw_loss - b_loss)
    pred_pos = (z > 0).float()
    acc = float((pred_pos * pt + (1.0 - pred_pos) * (1.0 - pt)).mean().item())
    mean_abs_z = float(z.abs().mean().item())
    return {
        "loss": raw_loss,
        "kl_excess": kl_excess,
        "acc": acc,
        "mean_abs_logit": mean_abs_z,
    }


# =====================================================================
# 2. Student-t 95% CI Helper (Audit Item 1: Replaces 1.96 * se)
# =====================================================================
def t_summary_stats(arr, null_value: float = 0.0):
    """
    Computes exact Student-t 95% confidence interval and two-sided 1-sample t-test
    against `null_value` (default 0.0) using `scipy.stats.t`.
    """
    a = np.asarray(arr, dtype=np.float64)
    n = int(a.size)
    if n == 0:
        raise ValueError("Cannot compute statistics on empty array.")
    mean_val = float(np.mean(a))
    if n == 1:
        return {
            "n": 1,
            "df": 0,
            "mean": round(mean_val, 6),
            "std_sample": 0.0,
            "se": 0.0,
            "t_crit_95": None,
            "ci95_halfwidth": 0.0,
            "ci95_low": round(mean_val, 6),
            "ci95_high": round(mean_val, 6),
            "t_stat_vs_zero": None,
            "p_value_two_sided": None,
        }
    df = n - 1
    std_val = float(np.std(a, ddof=1))
    se_val = std_val / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=df))
    half = t_crit * se_val
    if se_val > 0.0:
        t_res = stats.ttest_1samp(a, popmean=null_value)
        t_stat = float(t_res.statistic)
        p_val = float(t_res.pvalue)
    else:
        t_stat = 0.0 if abs(mean_val - null_value) == 0.0 else float("inf")
        p_val = 1.0 if abs(mean_val - null_value) == 0.0 else 0.0
    return {
        "n": n,
        "df": df,
        "mean": round(mean_val, 6),
        "std_sample": round(std_val, 6),
        "se": round(se_val, 6),
        "t_crit_95": round(t_crit, 6),
        "ci95_halfwidth": round(half, 6),
        "ci95_low": round(mean_val - half, 6),
        "ci95_high": round(mean_val + half, 6),
        "t_stat_vs_zero": round(t_stat, 6) if math.isfinite(t_stat) else None,
        "p_value_two_sided": p_val,
    }


# =====================================================================
# 3. Model, Probe Geometry (R_Phi & Layerwise NTK), and Interventions
# =====================================================================
class ParityMLP(nn.Module):
    def __init__(self, d_in=12, width=256):
        super().__init__()
        self.fc1 = nn.Linear(d_in, width)
        self.fc2 = nn.Linear(width, 1)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))).squeeze(-1)


# Exact 256-point fixed probe set from val_d2_plus_calibration.py (seed 9101)
g_pr = torch.Generator(device=device).manual_seed(9101)
PROBE_IDX = torch.randperm(N_ALL, device=device, generator=g_pr)[:256]
X_PROBE = X_ALL[PROBE_IDX]


@torch.no_grad()
def compute_r_phi_probe(model: ParityMLP) -> float:
    """
    Exact hidden-feature effective rank R_Phi on the 256-point probe set
    (matching analyze_decomposed_geometry in val_d2_causal.py).
    """
    W1, b1 = model.fc1.weight, model.fc1.bias
    Phi = torch.relu(X_PROBE @ W1.T + b1).double().cpu().numpy()
    Phi_c = Phi - Phi.mean(axis=0, keepdims=True)
    sv_phi = np.linalg.svd(Phi_c, compute_uv=False)
    p_phi = (sv_phi ** 2) / (np.sum(sv_phi ** 2) + 1e-15)
    p_phi = p_phi[p_phi > 1e-15]
    return float(math.exp(-np.sum(p_phi * np.log(p_phi))))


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
        elif interv in ("HeadReInit", "FullReset", "FrozenReset"):
            bound = 1.0 / math.sqrt(model.fc2.weight.shape[1])
            model.fc2.weight.uniform_(-bound, bound, generator=g)
            model.fc2.bias.zero_()
        else:
            raise ValueError(f"Unknown intervention: {interv}")


def train_old_task_checkpoints(eps_old: float, model_seed: int, data_seed: int):
    """
    Trains ParityMLP on the Old task with noise rate `eps_old`, capturing:
      - CP2: first step (divisible by 10) where population accuracy >= (1 - eps_old) - 0.01
      - CP4: st_cp2 + 220 steps (exact protocol of val_d2_plus_calibration.py)
    Returns state_dicts and full checkpoint diagnostics including old_kl, mean_abs_logit, R_Phi.
    """
    p_true_old = make_p_true(eps_old)["Old"]
    b_loss_old = bayes_ce_loss(eps_old)
    target_cp2_acc = (1.0 - eps_old) - 0.01

    torch.manual_seed(model_seed)
    base = ParityMLP(D_IN, 256).to(device)
    opt_b = torch.optim.Adam(base.parameters(), lr=4e-3)
    loss_fn_b = nn.BCEWithLogitsLoss()
    g_b = torch.Generator(device=device).manual_seed(data_seed)

    cp2_sd, cp4_sd = None, None
    cp2_meta, cp4_meta = None, None
    st_cp2 = None
    max_steps = 650 if eps_old >= 0.30 - 1e-9 else 500

    for st in range(1, max_steps + 1):
        idx = torch.randint(0, N_ALL, (1024,), device=device, generator=g_b)
        xb = X_ALL[idx]
        yb = (torch.rand(1024, device=device, generator=g_b) < p_true_old[idx]).float()
        opt_b.zero_grad()
        loss_fn_b(base(xb), yb).backward()
        opt_b.step()

        if st % 10 == 0:
            st_pop = exact_pop_stats_detailed(base, p_true_old, b_loss_old)
            if cp2_sd is None and st_pop["acc"] >= target_cp2_acc:
                cp2_sd = copy.deepcopy(base.state_dict())
                st_cp2 = st
                cp2_meta = {
                    "cp_step": st,
                    "old_loss": round(st_pop["loss"], 6),
                    "old_kl": round(st_pop["kl_excess"], 6),
                    "old_acc": round(st_pop["acc"], 6),
                    "mean_abs_logit": round(st_pop["mean_abs_logit"], 6),
                    "R_Phi": round(compute_r_phi_probe(base), 6),
                }
            if cp2_sd is not None and st == st_cp2 + 220:
                cp4_sd = copy.deepcopy(base.state_dict())
                cp4_meta = {
                    "cp_step": st,
                    "old_loss": round(st_pop["loss"], 6),
                    "old_kl": round(st_pop["kl_excess"], 6),
                    "old_acc": round(st_pop["acc"], 6),
                    "mean_abs_logit": round(st_pop["mean_abs_logit"], 6),
                    "R_Phi": round(compute_r_phi_probe(base), 6),
                }
                break

    if cp2_sd is None:
        cp2_sd = copy.deepcopy(base.state_dict())
        st_pop = exact_pop_stats_detailed(base, p_true_old, b_loss_old)
        cp2_meta = {
            "cp_step": max_steps,
            "old_loss": round(st_pop["loss"], 6),
            "old_kl": round(st_pop["kl_excess"], 6),
            "old_acc": round(st_pop["acc"], 6),
            "mean_abs_logit": round(st_pop["mean_abs_logit"], 6),
            "R_Phi": round(compute_r_phi_probe(base), 6),
        }

    if cp4_sd is None:
        cp4_sd = copy.deepcopy(base.state_dict())
        st_pop = exact_pop_stats_detailed(base, p_true_old, b_loss_old)
        cp4_meta = {
            "cp_step": max_steps,
            "old_loss": round(st_pop["loss"], 6),
            "old_kl": round(st_pop["kl_excess"], 6),
            "old_acc": round(st_pop["acc"], 6),
            "mean_abs_logit": round(st_pop["mean_abs_logit"], 6),
            "R_Phi": round(compute_r_phi_probe(base), 6),
        }

    return cp2_sd, cp2_meta, cp4_sd, cp4_meta


def run_transfer_detailed(
    state_dict,
    pt_new: torch.Tensor,
    b_loss_new: float,
    interv: str,
    shrink_c: float = 0.05,
    steps: int = 100,
    seed: int = 0,
):
    """
    Runs 100-step Adam transfer on `pt_new` (evaluated every 10 steps on all 4,096 states,
    11 evaluation points t in {0, 10, ..., 100}) and returns initial_loss, final_loss,
    initial_kl_excess, final_kl_excess, discrete_mean_excess_loss, and initial_mean_abs_logit.
    """
    m = ParityMLP(D_IN, 256).to(device)
    m.load_state_dict(copy.deepcopy(state_dict))
    apply_intervention(m, interv, shrink_c=shrink_c, seed=seed + 555)

    if interv == "FrozenReset":
        for p in m.fc1.parameters():
            p.requires_grad = False
        params = m.fc2.parameters()
    else:
        params = m.parameters()

    opt = torch.optim.Adam(params, lr=4e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator(device=device).manual_seed(seed + 1000)

    s0 = exact_pop_stats_detailed(m, pt_new, b_loss_new)
    kls = [s0["kl_excess"]]
    last_stats = s0

    for st in range(1, steps + 1):
        idx = torch.randint(0, N_ALL, (1024,), device=device, generator=g)
        xb = X_ALL[idx]
        yb = (torch.rand(1024, device=device, generator=g) < pt_new[idx]).float()
        opt.zero_grad()
        loss_fn(m(xb), yb).backward()
        opt.step()
        if st % 10 == 0:
            last_stats = exact_pop_stats_detailed(m, pt_new, b_loss_new)
            kls.append(last_stats["kl_excess"])

    return {
        "initial_loss": round(s0["loss"], 6),
        "final_loss": round(last_stats["loss"], 6),
        "initial_kl_excess": round(s0["kl_excess"], 6),
        "final_kl_excess": round(last_stats["kl_excess"], 6),
        "discrete_mean_excess_loss": round(float(np.mean(kls)), 6),
        "initial_mean_abs_logit": round(s0["mean_abs_logit"], 6),
        "final_acc": round(last_stats["acc"], 6),
    }


# =====================================================================
# 4. Audit Item 4: 2x2 Fixed-NTK Explicit Euler Integration & dt/2 Check
# =====================================================================
def run_2x2_fixed_ntk_explicit_euler_audit(
    z0_np: np.ndarray,
    K_head: np.ndarray,
    K_body: np.ndarray,
    q_probe_np: np.ndarray,
    b_loss: float,
    c: float = 0.05,
    n_steps: int = 200,
):
    """
    256-point probe set explicit Euler numerical integration of fixed-NTK cross-entropy
    gradient flow dz/dt = -K (sigmoid(z) - q), recording discrete mean excess loss:
      - Standard step size `dt = 0.8 / (lambda_max(K_full) + 1e-12)` for `n_steps = 200`
        (horizon T = n_steps * dt)
      - Halved step size `dt_half = dt / 2` for `2 * n_steps = 400` (same physical horizon T)
    """
    K_full = K_head + K_body
    K_shrk = K_head + (c ** 2) * K_body
    lam_max = float(np.linalg.eigvalsh(K_full)[-1])
    dt = 0.8 / (lam_max + 1e-12)
    dt_half = 0.5 * dt

    def sim_euler(z_init: np.ndarray, K_mat: np.ndarray, step_dt: float, steps_count: int, stride: int = 1):
        z = z_init.copy()
        all_kls = []
        coarse_grid_kls = []
        for step_idx in range(steps_count + 1):
            sig = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            ce = -q_probe_np * np.log(np.clip(sig, 1e-12, 1.0)) - (1.0 - q_probe_np) * np.log(
                np.clip(1.0 - sig, 1e-12, 1.0)
            )
            kl_val = max(0.0, float(np.mean(ce) - b_loss))
            all_kls.append(kl_val)
            if step_idx % stride == 0:
                coarse_grid_kls.append(kl_val)
            if step_idx < steps_count:
                z = z - step_dt * (K_mat @ (sig - q_probe_np))
        return {
            "discrete_mean_excess_loss_all_steps": float(np.mean(all_kls)),
            "discrete_mean_excess_loss_matched_201_grid": float(np.mean(coarse_grid_kls)),
            "final_excess_loss_at_T": float(all_kls[-1]),
        }

    conds = [
        ("A_Orig", z0_np, K_full),
        ("B_PureMargin", c * z0_np, K_full),
        ("C_PureKernel", z0_np, K_shrk),
        ("D_BothShrink", c * z0_np, K_shrk),
    ]

    dt_res = {}
    dt_half_res = {}
    abs_diffs_all_steps = {}
    rel_diffs_all_steps = {}
    abs_diffs_matched_grid = {}

    for key, z_in, K_in in conds:
        r1 = sim_euler(z_in, K_in, dt, n_steps, stride=1)
        r2 = sim_euler(z_in, K_in, dt_half, 2 * n_steps, stride=2)
        v1 = r1["discrete_mean_excess_loss_all_steps"]
        v2 = r2["discrete_mean_excess_loss_all_steps"]
        v2_grid = r2["discrete_mean_excess_loss_matched_201_grid"]
        dt_res[key] = round(v1, 6)
        dt_half_res[key] = round(v2, 6)
        ad = abs(v1 - v2)
        rd = ad / (abs(v1) + 1e-12)
        abs_diffs_all_steps[key] = round(ad, 6)
        rel_diffs_all_steps[key] = round(rd, 6)
        abs_diffs_matched_grid[key] = round(abs(v1 - v2_grid), 6)

    def shares(d_map):
        tot = d_map["A_Orig"] - d_map["D_BothShrink"]
        m_sh = (d_map["A_Orig"] - d_map["B_PureMargin"]) / (tot + 1e-12) * 100.0
        k_sh = (d_map["A_Orig"] - d_map["C_PureKernel"]) / (tot + 1e-12) * 100.0
        return round(m_sh, 3), round(k_sh, 3)

    m_dt, k_dt = shares(dt_res)
    m_half, k_half = shares(dt_half_res)

    return {
        "method_label": "256-point probe explicit Euler numerical integration (discrete_mean_excess_loss)",
        "dt": dt,
        "dt_half": dt_half,
        "horizon_T": dt * n_steps,
        "dt_200steps": dt_res,
        "dt_half_400steps": dt_half_res,
        "margin_share_pct_dt": m_dt,
        "kernel_share_pct_dt": k_dt,
        "margin_share_pct_dt_half": m_half,
        "kernel_share_pct_dt_half": k_half,
        "abs_diff_all_steps": abs_diffs_all_steps,
        "rel_diff_all_steps": rel_diffs_all_steps,
        "abs_diff_matched_201_timepoints": abs_diffs_matched_grid,
        "max_abs_diff_across_ABCD": round(max(abs_diffs_all_steps.values()), 6),
        "max_rel_diff_across_ABCD": round(max(rel_diffs_all_steps.values()), 6),
        "max_abs_diff_matched_grid_ABCD": round(max(abs_diffs_matched_grid.values()), 6),
    }


# =====================================================================
# 5. Main Execution: Part 1 (Decoupled & Matched), Part 2 (Euler), Part 3 (25-Seed FAB)
# =====================================================================
def main():
    t0 = time.time()
    EPS_LIST = [0.05, 0.15, 0.30]
    raw_seed_records = []

    print(f"=== Paper D Statistical & Causal Audit Suite (device={device}) ===")

    # -----------------------------------------------------------------
    # PART 1A: Decoupled Noise Sweep (Primary Deconfounded Test)
    #   eps_new = 0.15 fixed; eps_old in {0.05, 0.15, 0.30}; 10 seeds each
    # -----------------------------------------------------------------
    N_SEEDS_DECOUPLED = 10
    EPS_NEW_FIXED = 0.15
    p_true_new_fixed = make_p_true(EPS_NEW_FIXED)
    b_loss_new_fixed = bayes_ce_loss(EPS_NEW_FIXED)

    print(
        f"\n--- Part 1A: Decoupled Sweep (eps_new={EPS_NEW_FIXED:.2f} fixed, "
        f"eps_old in {EPS_LIST}, {N_SEEDS_DECOUPLED} seeds each) ---"
    )
    part1a_decoupled = {}

    for eps_old in EPS_LIST:
        z_star_old = bayes_opt_logit(eps_old)
        th_conf = generalized_theoretical_kl_init(eps_old, EPS_NEW_FIXED, TASK_GAMMA["Conflicting"])
        th_orth = generalized_theoretical_kl_init(eps_old, EPS_NEW_FIXED, TASK_GAMMA["Partial-Orth"])

        cp2_z_list, cp4_z_list = [], []
        cp2_kl_old_list, cp4_kl_old_list = [], []
        cp2_rphi_list, cp4_rphi_list = [], []
        kl0_conf_obs, kl0_orth_obs = [], []
        metrics_by_task = {
            tn: {"dFull": [], "dReset": [], "dShrink": [], "inter_reset": [], "inter_shrink": [], "rec_ratio": []}
            for tn in ["Conflicting", "Partial-Orth"]
        }

        for sd in range(N_SEEDS_DECOUPLED):
            m_seed = 19200 + int(eps_old * 1000) + sd
            d_seed = 19300 + int(eps_old * 1000) + sd
            cp2_sd, cp2_meta, cp4_sd, cp4_meta = train_old_task_checkpoints(eps_old, m_seed, d_seed)

            cp2_z_list.append(cp2_meta["mean_abs_logit"])
            cp4_z_list.append(cp4_meta["mean_abs_logit"])
            cp2_kl_old_list.append(cp2_meta["old_kl"])
            cp4_kl_old_list.append(cp4_meta["old_kl"])
            cp2_rphi_list.append(cp2_meta["R_Phi"])
            cp4_rphi_list.append(cp4_meta["R_Phi"])

            for tn in ["Conflicting", "Partial-Orth"]:
                tr_seed = 19400 + int(eps_old * 1000) + sd * 17
                res_2_o = run_transfer_detailed(cp2_sd, p_true_new_fixed[tn], b_loss_new_fixed, "Original", seed=tr_seed)
                res_4_o = run_transfer_detailed(cp4_sd, p_true_new_fixed[tn], b_loss_new_fixed, "Original", seed=tr_seed)
                res_2_s = run_transfer_detailed(cp2_sd, p_true_new_fixed[tn], b_loss_new_fixed, "Shrink", seed=tr_seed)
                res_4_s = run_transfer_detailed(cp4_sd, p_true_new_fixed[tn], b_loss_new_fixed, "Shrink", seed=tr_seed)
                res_2_r = run_transfer_detailed(cp2_sd, p_true_new_fixed[tn], b_loss_new_fixed, "HeadReInit", seed=tr_seed)
                res_4_r = run_transfer_detailed(cp4_sd, p_true_new_fixed[tn], b_loss_new_fixed, "HeadReInit", seed=tr_seed)

                if tn == "Conflicting":
                    kl0_conf_obs.append(res_4_o["initial_kl_excess"])
                else:
                    kl0_orth_obs.append(res_4_o["initial_kl_excess"])

                df = -(res_4_o["discrete_mean_excess_loss"] - res_2_o["discrete_mean_excess_loss"])
                dr = -(res_4_r["discrete_mean_excess_loss"] - res_2_r["discrete_mean_excess_loss"])
                ds = -(res_4_s["discrete_mean_excess_loss"] - res_2_s["discrete_mean_excess_loss"])
                ir = dr - df
                ish = ds - df
                rr = ish / (ir + 1e-12) * 100.0

                metrics_by_task[tn]["dFull"].append(df)
                metrics_by_task[tn]["dReset"].append(dr)
                metrics_by_task[tn]["dShrink"].append(ds)
                metrics_by_task[tn]["inter_reset"].append(ir)
                metrics_by_task[tn]["inter_shrink"].append(ish)
                metrics_by_task[tn]["rec_ratio"].append(rr)

                for cp_label, cp_m, iv_name, r_obj in [
                    ("CP2", cp2_meta, "Original", res_2_o),
                    ("CP4", cp4_meta, "Original", res_4_o),
                    ("CP2", cp2_meta, "Shrink", res_2_s),
                    ("CP4", cp4_meta, "Shrink", res_4_s),
                    ("CP2", cp2_meta, "HeadReInit", res_2_r),
                    ("CP4", cp4_meta, "HeadReInit", res_4_r),
                ]:
                    raw_seed_records.append({
                        "part": "Part1A_decoupled_sweep",
                        "seed": sd,
                        "model_seed": m_seed,
                        "transfer_seed": tr_seed,
                        "eps_old": eps_old,
                        "eps_new": EPS_NEW_FIXED,
                        "checkpoint": cp_label,
                        "cp_step": cp_m["cp_step"],
                        "task": tn,
                        "intervention": iv_name,
                        "initial_loss": r_obj["initial_loss"],
                        "final_loss": r_obj["final_loss"],
                        "initial_kl_excess": r_obj["initial_kl_excess"],
                        "discrete_mean_excess_loss": r_obj["discrete_mean_excess_loss"],
                        "old_kl": cp_m["old_kl"],
                        "mean_abs_logit": cp_m["mean_abs_logit"],
                        "R_Phi": cp_m["R_Phi"],
                        "delta_fab": None,
                    })

        part1a_decoupled[f"eps_old={eps_old:.2f}_eps_new={EPS_NEW_FIXED:.2f}"] = {
            "eps_old": eps_old,
            "eps_new": EPS_NEW_FIXED,
            "n_seeds": N_SEEDS_DECOUPLED,
            "z_star_old_theory": round(z_star_old, 6),
            "generalized_kl_theory_Conflicting": th_conf,
            "generalized_kl_theory_PartialOrth": th_orth,
            "cp2_mean_abs_logit": t_summary_stats(cp2_z_list),
            "cp4_mean_abs_logit": t_summary_stats(cp4_z_list),
            "cp2_old_kl": t_summary_stats(cp2_kl_old_list),
            "cp4_old_kl": t_summary_stats(cp4_kl_old_list),
            "cp2_R_Phi": t_summary_stats(cp2_rphi_list),
            "cp4_R_Phi": t_summary_stats(cp4_rphi_list),
            "cp4_init_kl_obs_Conflicting": t_summary_stats(kl0_conf_obs),
            "cp4_init_kl_obs_PartialOrth": t_summary_stats(kl0_orth_obs),
            "Conflicting": {k: t_summary_stats(v) for k, v in metrics_by_task["Conflicting"].items()},
            "Partial-Orth": {k: t_summary_stats(v) for k, v in metrics_by_task["Partial-Orth"].items()},
        }

        s_entry = part1a_decoupled[f"eps_old={eps_old:.2f}_eps_new={EPS_NEW_FIXED:.2f}"]
        print(
            f"  [eps_old={eps_old:.2f} -> eps_new={EPS_NEW_FIXED:.2f}] "
            f"CP4 |z|={s_entry['cp4_mean_abs_logit']['mean']:.3f}±{s_entry['cp4_mean_abs_logit']['ci95_halfwidth']:.3f} "
            f"(th={z_star_old:.3f}) | "
            f"InitKL Conf obs={s_entry['cp4_init_kl_obs_Conflicting']['mean']:.4f} vs GenTh={th_conf['KL_init_theory']:.4f} | "
            f"Orth obs={s_entry['cp4_init_kl_obs_PartialOrth']['mean']:.4f} vs GenTh={th_orth['KL_init_theory']:.4f} | "
            f"Conf dFull={s_entry['Conflicting']['dFull']['mean']:+.4f}±{s_entry['Conflicting']['dFull']['ci95_halfwidth']:.4f}"
        )

    # -----------------------------------------------------------------
    # PART 1B & PART 2: Matched Sweep (eps_old = eps_new, 5 seeds)
    #   + Audited 2x2 Fixed-NTK Explicit Euler dt vs dt/2 at eps=0.15
    # -----------------------------------------------------------------
    N_SEEDS_MATCHED = 5
    print(
        f"\n--- Part 1B & Part 2: Matched Reference Sweep (eps_old=eps_new in {EPS_LIST}, "
        f"{N_SEEDS_MATCHED} seeds) + 2x2 Explicit Euler Step-Size Audit ---"
    )
    part1b_matched = {}
    part2_euler_per_seed = {"Conflicting": [], "Partial-Orth": []}
    part2_nmr_per_seed = []

    for eps in EPS_LIST:
        p_true_m = make_p_true(eps)
        b_loss_m = bayes_ce_loss(eps)
        z_star_m = bayes_opt_logit(eps)
        th_conf_m = generalized_theoretical_kl_init(eps, eps, TASK_GAMMA["Conflicting"])
        th_orth_m = generalized_theoretical_kl_init(eps, eps, TASK_GAMMA["Partial-Orth"])

        cp2_z_l, cp4_z_l = [], []
        cp2_kl_l, cp4_kl_l = [], []
        kl0_c_l, kl0_o_l = [], []
        m_tasks = {
            tn: {"dFull": [], "dReset": [], "dShrink": [], "inter_reset": [], "inter_shrink": [], "rec_ratio": []}
            for tn in ["Conflicting", "Partial-Orth"]
        }

        for sd in range(N_SEEDS_MATCHED):
            m_seed = 9200 + int(eps * 1000) + sd
            d_seed = 9300 + int(eps * 1000) + sd
            cp2_sd, cp2_meta, cp4_sd, cp4_meta = train_old_task_checkpoints(eps, m_seed, d_seed)

            cp2_z_l.append(cp2_meta["mean_abs_logit"])
            cp4_z_l.append(cp4_meta["mean_abs_logit"])
            cp2_kl_l.append(cp2_meta["old_kl"])
            cp4_kl_l.append(cp4_meta["old_kl"])

            for tn in ["Conflicting", "Partial-Orth"]:
                tr_seed = 9400 + sd * 17
                res_2_o = run_transfer_detailed(cp2_sd, p_true_m[tn], b_loss_m, "Original", seed=tr_seed)
                res_4_o = run_transfer_detailed(cp4_sd, p_true_m[tn], b_loss_m, "Original", seed=tr_seed)
                res_2_s = run_transfer_detailed(cp2_sd, p_true_m[tn], b_loss_m, "Shrink", seed=tr_seed)
                res_4_s = run_transfer_detailed(cp4_sd, p_true_m[tn], b_loss_m, "Shrink", seed=tr_seed)
                res_2_r = run_transfer_detailed(cp2_sd, p_true_m[tn], b_loss_m, "HeadReInit", seed=tr_seed)
                res_4_r = run_transfer_detailed(cp4_sd, p_true_m[tn], b_loss_m, "HeadReInit", seed=tr_seed)

                if tn == "Conflicting":
                    kl0_c_l.append(res_4_o["initial_kl_excess"])
                else:
                    kl0_o_l.append(res_4_o["initial_kl_excess"])

                df = -(res_4_o["discrete_mean_excess_loss"] - res_2_o["discrete_mean_excess_loss"])
                dr = -(res_4_r["discrete_mean_excess_loss"] - res_2_r["discrete_mean_excess_loss"])
                ds = -(res_4_s["discrete_mean_excess_loss"] - res_2_s["discrete_mean_excess_loss"])
                ir = dr - df
                ish = ds - df
                rr = ish / (ir + 1e-12) * 100.0

                m_tasks[tn]["dFull"].append(df)
                m_tasks[tn]["dReset"].append(dr)
                m_tasks[tn]["dShrink"].append(ds)
                m_tasks[tn]["inter_reset"].append(ir)
                m_tasks[tn]["inter_shrink"].append(ish)
                m_tasks[tn]["rec_ratio"].append(rr)

                for cp_label, cp_m, iv_name, r_obj in [
                    ("CP2", cp2_meta, "Original", res_2_o),
                    ("CP4", cp4_meta, "Original", res_4_o),
                    ("CP2", cp2_meta, "Shrink", res_2_s),
                    ("CP4", cp4_meta, "Shrink", res_4_s),
                    ("CP2", cp2_meta, "HeadReInit", res_2_r),
                    ("CP4", cp4_meta, "HeadReInit", res_4_r),
                ]:
                    raw_seed_records.append({
                        "part": "Part1B_matched_sweep",
                        "seed": sd,
                        "model_seed": m_seed,
                        "transfer_seed": tr_seed,
                        "eps_old": eps,
                        "eps_new": eps,
                        "checkpoint": cp_label,
                        "cp_step": cp_m["cp_step"],
                        "task": tn,
                        "intervention": iv_name,
                        "initial_loss": r_obj["initial_loss"],
                        "final_loss": r_obj["final_loss"],
                        "initial_kl_excess": r_obj["initial_kl_excess"],
                        "discrete_mean_excess_loss": r_obj["discrete_mean_excess_loss"],
                        "old_kl": cp_m["old_kl"],
                        "mean_abs_logit": cp_m["mean_abs_logit"],
                        "R_Phi": cp_m["R_Phi"],
                        "delta_fab": None,
                    })

            # Part 2: Audited 2x2 Fixed-NTK Explicit Euler on 256-point probe set (eps=0.15)
            if abs(eps - 0.15) < 1e-6:
                m4 = ParityMLP(D_IN, 256).to(device)
                m4.load_state_dict(copy.deepcopy(cp4_sd))
                z0_pr, K_head, K_body = get_layerwise_ntk_and_logits(m4)
                for tn in ["Conflicting", "Partial-Orth"]:
                    q_pr = p_true_m[tn][PROBE_IDX].double().cpu().numpy()
                    euler_audit = run_2x2_fixed_ntk_explicit_euler_audit(
                        z0_pr, K_head, K_body, q_pr, b_loss_m, c=0.05, n_steps=200
                    )
                    euler_audit["seed"] = sd
                    part2_euler_per_seed[tn].append(euler_audit)

                nmr_row = {"seed": sd}
                for iv_tag in ["Original", "Shrink", "NormMatchedRand"]:
                    mt = ParityMLP(D_IN, 256).to(device)
                    mt.load_state_dict(copy.deepcopy(cp4_sd))
                    apply_intervention(mt, iv_tag, shrink_c=0.05, seed=9600 + sd)
                    st_iv = exact_pop_stats_detailed(mt, p_true_m["Partial-Orth"], b_loss_m)
                    _, _, Kb_iv = get_layerwise_ntk_and_logits(mt)
                    nmr_row[f"{iv_tag}_mean_abs_logit"] = round(st_iv["mean_abs_logit"], 6)
                    nmr_row[f"{iv_tag}_tr_K_body"] = round(float(np.trace(Kb_iv)), 4)
                part2_nmr_per_seed.append(nmr_row)

        part1b_matched[f"eps={eps:.2f}"] = {
            "eps_old": eps,
            "eps_new": eps,
            "n_seeds": N_SEEDS_MATCHED,
            "z_star_theory": round(z_star_m, 6),
            "generalized_kl_theory_Conflicting": th_conf_m,
            "generalized_kl_theory_PartialOrth": th_orth_m,
            "cp2_mean_abs_logit": t_summary_stats(cp2_z_l),
            "cp4_mean_abs_logit": t_summary_stats(cp4_z_l),
            "cp2_old_kl": t_summary_stats(cp2_kl_l),
            "cp4_old_kl": t_summary_stats(cp4_kl_l),
            "cp4_init_kl_obs_Conflicting": t_summary_stats(kl0_c_l),
            "cp4_init_kl_obs_PartialOrth": t_summary_stats(kl0_o_l),
            "Conflicting": {k: t_summary_stats(v) for k, v in m_tasks["Conflicting"].items()},
            "Partial-Orth": {k: t_summary_stats(v) for k, v in m_tasks["Partial-Orth"].items()},
        }
        sm_e = part1b_matched[f"eps={eps:.2f}"]
        print(
            f"  [Matched eps={eps:.2f}] CP4 |z|={sm_e['cp4_mean_abs_logit']['mean']:.3f}±{sm_e['cp4_mean_abs_logit']['ci95_halfwidth']:.3f} | "
            f"Conf dFull={sm_e['Conflicting']['dFull']['mean']:+.4f}±{sm_e['Conflicting']['dFull']['ci95_halfwidth']:.4f}"
        )

    # Summarize Part 2 Explicit Euler dt vs dt/2 across seeds
    part2_summary = {
        "method_description": (
            "Explicit Euler numerical integration on 256-point probe set; "
            "metric is discrete_mean_excess_loss across time steps (compared between dt with 200 steps "
            "and dt/2 with 400 steps over identical time horizon T = 200*dt)."
        ),
        "tasks": {},
        "norm_matched_rand_check": {
            k: t_summary_stats([r[k] for r in part2_nmr_per_seed])
            for k in [
                "Original_mean_abs_logit",
                "Shrink_mean_abs_logit",
                "NormMatchedRand_mean_abs_logit",
                "Original_tr_K_body",
                "Shrink_tr_K_body",
                "NormMatchedRand_tr_K_body",
            ]
        },
        "per_seed_euler": part2_euler_per_seed,
        "per_seed_nmr": part2_nmr_per_seed,
    }
    for tn in ["Conflicting", "Partial-Orth"]:
        s_list = part2_euler_per_seed[tn]
        cond_keys = ["A_Orig", "B_PureMargin", "C_PureKernel", "D_BothShrink"]
        part2_summary["tasks"][tn] = {
            "dt_200steps": {ck: t_summary_stats([x["dt_200steps"][ck] for x in s_list]) for ck in cond_keys},
            "dt_half_400steps": {ck: t_summary_stats([x["dt_half_400steps"][ck] for x in s_list]) for ck in cond_keys},
            "margin_share_pct_dt": t_summary_stats([x["margin_share_pct_dt"] for x in s_list]),
            "kernel_share_pct_dt": t_summary_stats([x["kernel_share_pct_dt"] for x in s_list]),
            "margin_share_pct_dt_half": t_summary_stats([x["margin_share_pct_dt_half"] for x in s_list]),
            "kernel_share_pct_dt_half": t_summary_stats([x["kernel_share_pct_dt_half"] for x in s_list]),
            "max_abs_step_diff_all_steps": round(max(x["max_abs_diff_across_ABCD"] for x in s_list), 6),
            "max_rel_step_diff_all_steps": round(max(x["max_rel_diff_across_ABCD"] for x in s_list), 6),
            "max_abs_step_diff_matched_201_grid": round(max(x["max_abs_diff_matched_grid_ABCD"] for x in s_list), 6),
        }
        pt2 = part2_summary["tasks"][tn]
        print(
            f"  [Part 2 Euler {tn:12s}] A={pt2['dt_200steps']['A_Orig']['mean']:.4f} (dt/2: {pt2['dt_half_400steps']['A_Orig']['mean']:.4f}), "
            f"B={pt2['dt_200steps']['B_PureMargin']['mean']:.4f}, C={pt2['dt_200steps']['C_PureKernel']['mean']:.4f}, "
            f"D={pt2['dt_200steps']['D_BothShrink']['mean']:.4f} | max|dt - dt/2|={pt2['max_abs_step_diff_all_steps']:.6f} "
            f"(rel={pt2['max_rel_step_diff_all_steps']:.6f}, matched_grid={pt2['max_abs_step_diff_matched_201_grid']:.6f})"
        )

    # -----------------------------------------------------------------
    # PART 3: 25-Independent-Seed Re-Evaluation of Delta_FAB at eps=0.15
    # -----------------------------------------------------------------
    N_SEEDS_FAB = 25
    EPS_FAB = 0.15
    p_true_fab = make_p_true(EPS_FAB)
    b_loss_fab = bayes_ce_loss(EPS_FAB)

    print(f"\n--- Part 3: 25-Seed Feature Adaptation Benefit (Delta_FAB) Re-Evaluation at eps={EPS_FAB:.2f} ---")
    fab_raw = {
        "CP2_R_Phi": [],
        "CP4_R_Phi": [],
        "delta_R_Phi": [],
        "CP2_old_kl": [],
        "CP4_old_kl": [],
        "CP2_mean_abs_logit": [],
        "CP4_mean_abs_logit": [],
        "Disjoint-Orth": {
            "CP2_FrozenReset": [],
            "CP4_FrozenReset": [],
            "CP2_FullReset": [],
            "CP4_FullReset": [],
            "CP2_FAB": [],
            "CP4_FAB": [],
            "delta_fab": [],
        },
        "Partial-Orth": {
            "CP2_FrozenReset": [],
            "CP4_FrozenReset": [],
            "CP2_FullReset": [],
            "CP4_FullReset": [],
            "CP2_FAB": [],
            "CP4_FAB": [],
            "delta_fab": [],
        },
    }

    for sd in range(N_SEEDS_FAB):
        # First 5 seeds match original 9200+150+sd / 9300+150+sd sequence; seeds 0..24 are all independent
        m_seed = 9200 + int(EPS_FAB * 1000) + sd
        d_seed = 9300 + int(EPS_FAB * 1000) + sd
        cp2_sd, cp2_meta, cp4_sd, cp4_meta = train_old_task_checkpoints(EPS_FAB, m_seed, d_seed)

        fab_raw["CP2_R_Phi"].append(cp2_meta["R_Phi"])
        fab_raw["CP4_R_Phi"].append(cp4_meta["R_Phi"])
        fab_raw["delta_R_Phi"].append(round(cp4_meta["R_Phi"] - cp2_meta["R_Phi"], 6))
        fab_raw["CP2_old_kl"].append(cp2_meta["old_kl"])
        fab_raw["CP4_old_kl"].append(cp4_meta["old_kl"])
        fab_raw["CP2_mean_abs_logit"].append(cp2_meta["mean_abs_logit"])
        fab_raw["CP4_mean_abs_logit"].append(cp4_meta["mean_abs_logit"])

        for tn in ["Disjoint-Orth", "Partial-Orth"]:
            tr_seed = 9700 + sd * 13
            frz2 = run_transfer_detailed(cp2_sd, p_true_fab[tn], b_loss_fab, "FrozenReset", seed=tr_seed)
            ful2 = run_transfer_detailed(cp2_sd, p_true_fab[tn], b_loss_fab, "FullReset", seed=tr_seed)
            frz4 = run_transfer_detailed(cp4_sd, p_true_fab[tn], b_loss_fab, "FrozenReset", seed=tr_seed)
            ful4 = run_transfer_detailed(cp4_sd, p_true_fab[tn], b_loss_fab, "FullReset", seed=tr_seed)

            fab2 = frz2["discrete_mean_excess_loss"] - ful2["discrete_mean_excess_loss"]
            fab4 = frz4["discrete_mean_excess_loss"] - ful4["discrete_mean_excess_loss"]
            dfab = fab4 - fab2

            fab_raw[tn]["CP2_FrozenReset"].append(frz2["discrete_mean_excess_loss"])
            fab_raw[tn]["CP4_FrozenReset"].append(frz4["discrete_mean_excess_loss"])
            fab_raw[tn]["CP2_FullReset"].append(ful2["discrete_mean_excess_loss"])
            fab_raw[tn]["CP4_FullReset"].append(ful4["discrete_mean_excess_loss"])
            fab_raw[tn]["CP2_FAB"].append(round(fab2, 6))
            fab_raw[tn]["CP4_FAB"].append(round(fab4, 6))
            fab_raw[tn]["delta_fab"].append(round(dfab, 6))

            for cp_label, cp_m, iv_name, r_obj in [
                ("CP2", cp2_meta, "FrozenReset", frz2),
                ("CP2", cp2_meta, "FullReset", ful2),
                ("CP4", cp4_meta, "FrozenReset", frz4),
                ("CP4", cp4_meta, "FullReset", ful4),
            ]:
                raw_seed_records.append({
                    "part": "Part3_25seed_FAB",
                    "seed": sd,
                    "model_seed": m_seed,
                    "transfer_seed": tr_seed,
                    "eps_old": EPS_FAB,
                    "eps_new": EPS_FAB,
                    "checkpoint": cp_label,
                    "cp_step": cp_m["cp_step"],
                    "task": tn,
                    "intervention": iv_name,
                    "initial_loss": r_obj["initial_loss"],
                    "final_loss": r_obj["final_loss"],
                    "initial_kl_excess": r_obj["initial_kl_excess"],
                    "discrete_mean_excess_loss": r_obj["discrete_mean_excess_loss"],
                    "old_kl": cp_m["old_kl"],
                    "mean_abs_logit": cp_m["mean_abs_logit"],
                    "R_Phi": cp_m["R_Phi"],
                    "delta_fab": round(dfab, 6),
                })

    part3_summary = {
        "n_seeds": N_SEEDS_FAB,
        "eps": EPS_FAB,
        "CP2_R_Phi": t_summary_stats(fab_raw["CP2_R_Phi"]),
        "CP4_R_Phi": t_summary_stats(fab_raw["CP4_R_Phi"]),
        "delta_R_Phi_CP4_minus_CP2": t_summary_stats(fab_raw["delta_R_Phi"]),
        "Disjoint-Orth": {k: t_summary_stats(v) for k, v in fab_raw["Disjoint-Orth"].items()},
        "Partial-Orth": {k: t_summary_stats(v) for k, v in fab_raw["Partial-Orth"].items()},
        "raw_25seed_arrays": fab_raw,
    }

    rphi2_s = part3_summary["CP2_R_Phi"]
    rphi4_s = part3_summary["CP4_R_Phi"]
    print(
        f"  R_Phi (25 seeds): CP2={rphi2_s['mean']:.2f}±{rphi2_s['ci95_halfwidth']:.2f} -> "
        f"CP4={rphi4_s['mean']:.2f}±{rphi4_s['ci95_halfwidth']:.2f} "
        f"(dR_Phi={part3_summary['delta_R_Phi_CP4_minus_CP2']['mean']:+.2f}, "
        f"p={part3_summary['delta_R_Phi_CP4_minus_CP2']['p_value_two_sided']:.3e})"
    )
    for tn in ["Partial-Orth", "Disjoint-Orth"]:
        ds = part3_summary[tn]["delta_fab"]
        frz2_m = part3_summary[tn]["CP2_FrozenReset"]["mean"]
        frz4_m = part3_summary[tn]["CP4_FrozenReset"]["mean"]
        ful2_m = part3_summary[tn]["CP2_FullReset"]["mean"]
        ful4_m = part3_summary[tn]["CP4_FullReset"]["mean"]
        print(
            f"  {tn:13s} (n={ds['n']}, df={ds['df']}, t_crit={ds['t_crit_95']:.4f}) | "
            f"Frozen: {frz2_m:.4f}->{frz4_m:.4f} | FullReset: {ful2_m:.4f}->{ful4_m:.4f} | "
            f"Delta_FAB = {ds['mean']:+.5f} ± {ds['ci95_halfwidth']:.5f} "
            f"(SE={ds['se']:.5f}, t={ds['t_stat_vs_zero']:+.3f}, p={ds['p_value_two_sided']:.4e})"
        )

    elapsed = round(time.time() - t0, 2)
    payload = {
        "experiment": "paperD_audit_revised_statistical_and_causal_suite",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "elapsed_sec": elapsed,
        "ci_methodology": "Exact two-sided 95% Student-t CI: scipy.stats.t.ppf(0.975, df=n-1) * se",
        "task_clean_correlations_gamma": TASK_GAMMA,
        "part1a_decoupled_noise_sweep": part1a_decoupled,
        "part1b_matched_noise_sweep": part1b_matched,
        "part2_fixed_ntk_explicit_euler_audit": part2_summary,
        "part3_25seed_delta_fab_audit": part3_summary,
        "per_seed_raw_records_count": len(raw_seed_records),
        "per_seed_raw_records": raw_seed_records,
    }

    out_filename = "paperD_audit_revised_log.json"
    out_path = Path(out_filename).resolve()
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Saved] {out_path} ({out_path.stat().st_size:,} bytes, records={len(raw_seed_records)}, elapsed={elapsed}s)")

    colab_drive_dir = Path("/content/drive/MyDrive/crypto/toy_hash_20261208")
    if colab_drive_dir.is_dir():
        drive_copy = colab_drive_dir / out_filename
        drive_copy.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[Saved Drive Copy] {drive_copy}")

    try:
        from google.colab import files  # type: ignore
        files.download(str(out_path))
    except ImportError:
        pass


if __name__ == "__main__":
    main()
