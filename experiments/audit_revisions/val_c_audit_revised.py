"""
Paper C Neural Learnability & NTK Alignment Audit Revision Script (Single-Cell Colab GPU Ready)

Strictly reuses the exact analytical 2-layer ReLU NTK spectrum on {-1, +1}^8
(bias_var=0.25), cipher generators (`Pure-Carry`, `Toy-ARX`, `SPECK32`),
8-bit differential observation windows, invertible GL(8, F_2) coordinate-basis
constructor, and 2-layer width-256 ReLU MLP architecture (Adam lr=3e-3,
batch_size=2048, 180 steps) from:
  - experiments/original_extracted/val_c_ntk.py

Implements the 5 Research Integrity Audit revisions:
  1. Pre- vs. Post-Walsh Clipping Sensitivity & Numerical Stability Check:
     Across all 10 cipher tasks, computes `A_NTK(0)`, effective Walsh degree,
     and Pearson correlations using BOTH unclipped unbiased cross-products
     `w_raw = wA * wB` and clipped `w_clip = np.maximum(0.0, wA * wB)`,
     recording negative-mode counts, relative differences, and numerator/denominator
     cancellation & positivity diagnostics.
  2. Elimination of Test-Set Max Selection (Strict Train / Validation / Test Split):
     Uses three mutually independent datasets: Train (`N_tr = 60,000`),
     Validation (`N_val = 20,000`), and strictly isolated Test (`N_te = 40,000`).
     Primary metric is fixed `step=40` (`te_acc_step40`, `eta_step40`);
     secondary metric is fixed `step=180` (`te_acc_step180`, `eta_step180`);
     best-checkpoint evaluation (`val_selected_te_acc`, `eta_val_selected`) selects
     the checkpoint strictly on Validation accuracy and evaluates the chosen
     weights once on the isolated Test set.
  3. 5 Independent Seeds with Exact Student-t 95% Confidence Intervals:
     Runs all 10 real cipher tasks and all 4 bijective GL(8, F_2) transform tasks
     across 5 independent seeds, persisting all per-seed raw metrics and
     `scipy.stats.t.ppf(0.975, df=n-1) * se` 95% CIs.
  4. Terminological Precision for Split-Sample LLR Baseline:
     Explicitly names the split-sample plug-in likelihood-ratio holdout accuracy
     `empirical_split_sample_llr_acc` to distinguish it from unknown exact
     population Bayes-optimal accuracy.
  5. Complete Persistence of GL(8, F_2) Matrices & 256-Entry Bijective LUTs:
     Records the 8x8 binary matrix `L` (`L_matrix_binary`), F_2 rank (`f2_rank == 8`),
     bijection verification (`len_unique_lut == 256`, `is_bijective == True`),
     and the full 256-entry `lut` in `paperC_audit_revised_log.json`, with
     automatic `google.colab.files.download(...)` guarded by `try/except ImportError`.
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# =====================================================================
# 1. Exact Analytical 2-Layer ReLU NTK Spectrum on {-1, +1}^8 (Unmodified)
# =====================================================================
def fwht_np(a: np.ndarray) -> np.ndarray:
    h = 1
    out = a.astype(np.float64, copy=True)
    n = len(out)
    while h < n:
        out = out.reshape(-1, 2, h)
        x, y = out[:, 0, :].copy(), out[:, 1, :].copy()
        out[:, 0, :], out[:, 1, :] = x + y, x - y
        out = out.reshape(n)
        h <<= 1
    return out


def exact_relu_ntk_eigs_with_bias(w: int = 8, bias_var: float = 0.25):
    """Exact Walsh eigenvalues of 2-layer ReLU NTK on {-1, +1}^w with bias variance `bias_var`."""
    N = 1 << w
    k_vec = np.zeros(N, dtype=np.float64)
    denom = w + bias_var
    for x in range(N):
        hw = bin(x).count("1")
        dot = (w - 2.0 * hw) + bias_var
        c = max(-1.0, min(1.0, dot / denom))
        th = math.acos(c)
        k0 = (math.pi - th) / math.pi
        k1 = (c * (math.pi - th) + math.sqrt(max(0.0, 1.0 - c * c))) / math.pi
        k_vec[x] = (c * k0 + k1) * denom
    eigs = fwht_np(k_vec) / N
    by_hw = {}
    for m in range(N):
        hw = bin(m).count("1")
        by_hw.setdefault(hw, []).append(eigs[m])
    return eigs, {hw: float(np.mean(vs)) for hw, vs in by_hw.items()}


NTK_EIGS8, NTK_BY_HW8 = exact_relu_ntk_eigs_with_bias(8, bias_var=0.25)
HWS8 = np.array([bin(m).count("1") for m in range(256)], dtype=np.float64)
MEAN_MU8 = float(np.mean(NTK_EIGS8[1:]))


# =====================================================================
# 2. Student-t 95% Confidence Interval Helper
# =====================================================================
def t_summary_stats(arr, null_value: float = 0.0):
    a = np.asarray(arr, dtype=np.float64)
    n = int(a.size)
    if n == 0:
        raise ValueError("Empty array in t_summary_stats")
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
            "t_stat_vs_null": None,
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
        "t_stat_vs_null": round(t_stat, 6) if math.isfinite(t_stat) else None,
        "p_value_two_sided": p_val,
    }


# =====================================================================
# 3. Exact Cipher Generators & Bijective GL(8, F_2) Constructor (from val_c_ntk.py)
# =====================================================================
def arx8_eval_t(msg, key, rounds=2, pure_carry=False):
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


def ror16_t(x, r):
    return ((x >> r) | ((x << (16 - r)) & 0xFFFF)) & 0xFFFF


def rol16_t(x, r):
    return (((x << r) & 0xFFFF) | (x >> (16 - r))) & 0xFFFF


def speck32_eval_t(x0, y0, keys, rounds=3):
    k0 = keys[0].clone()
    l = [keys[1].clone(), keys[2].clone(), keys[3].clone()]
    rk = [k0.clone()]
    for i in range(rounds - 1):
        nl = ((ror16_t(l[i], 7) + k0) & 0xFFFF) ^ i
        k0 = rol16_t(k0, 2) ^ nl
        l.append(nl)
        rk.append(k0.clone())
    x, y = x0.clone(), y0.clone()
    for r in range(rounds):
        x = ((ror16_t(x, 7) + y) & 0xFFFF) ^ rk[r]
        y = rol16_t(y, 2) ^ x
    return x, y


@torch.no_grad()
def sample_cipher_diffs_8bit(spec, N: int, seed: int):
    g = torch.Generator(device=device).manual_seed(seed)
    ctype, R, dm = spec
    if ctype == "SPECK32":
        x0 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=g)
        y0 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=g)
        ks = torch.randint(0, 65536, (4, N), dtype=torch.int32, device=device, generator=g)
        cx0, cy0 = speck32_eval_t(x0, y0, ks, R)
        cx1, cy1 = speck32_eval_t(x0 ^ (dm >> 16), y0 ^ (dm & 0xFFFF), ks, R)
        d16 = ror16_t((cx0 ^ cx1) ^ (cy0 ^ cy1), 2)
        return (d16 & 0xFF).long()
    else:
        m = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=g)
        k = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=g)
        pc = ctype == "Pure-Carry"
        c0 = arx8_eval_t(m, k, R, pure_carry=pc)
        c1 = arx8_eval_t(m ^ dm, k, R, pure_carry=pc)
        return ((c0 ^ c1) & 0xFF).long()


def bytes_to_bipolar(arr_int: torch.Tensor, w: int = 8) -> torch.Tensor:
    shifts = torch.arange(w, device=arr_int.device)
    bits = ((arr_int[:, None] >> shifts[None, :]) & 1).float()
    return 2.0 * bits - 1.0


def f2_matrix_rank(mat: np.ndarray) -> int:
    A = (np.array(mat, dtype=int) % 2).copy()
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c] == 1:
                piv = i
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c] == 1:
                A[i] ^= A[r]
        r += 1
    return r


def build_invertible_gl_lut_audited(top_masks, w: int = 8):
    """
    Exact replica of `build_invertible_gl_lut` in `val_c_ntk.py`, additionally returning
    the 8x8 binary matrix L, F_2 rank verification, and runtime-safe bijection verification
    (without Python `assert`, so `-O` execution cannot skip verification).
    """
    rows = []

    def is_indep(cand_rows):
        return f2_matrix_rank(np.array(cand_rows, dtype=int)) == len(cand_rows)

    selected_from_top_masks = []
    completed_unit_basis_bits = []

    for m in top_masks:
        if m == 0:
            continue
        vec = [(m >> b) & 1 for b in range(w)]
        if is_indep(rows + [vec]):
            rows.append(vec)
            selected_from_top_masks.append(f"0x{int(m):02x}")
            if len(rows) == w:
                break

    for b in range(w):
        if len(rows) == w:
            break
        vec = [1 if i == b else 0 for i in range(w)]
        if is_indep(rows + [vec]):
            rows.append(vec)
            completed_unit_basis_bits.append(int(b))

    L_mat = np.array(rows, dtype=int) % 2
    rank_f2 = f2_matrix_rank(L_mat)
    if rank_f2 != w:
        raise RuntimeError(f"Constructed L_mat is not full rank over F_2: rank={rank_f2} != {w}")

    lut = np.zeros(1 << w, dtype=np.int64)
    for x in range(1 << w):
        xv = np.array([(x >> b) & 1 for b in range(w)], dtype=int)
        yv = (L_mat @ xv) % 2
        val = 0
        for b in range(w):
            if yv[b]:
                val |= 1 << b
        lut[x] = val

    unique_count = len(set(lut.tolist()))
    is_bijective = unique_count == (1 << w)
    if not is_bijective:
        raise RuntimeError(f"LUT bijection check failed: unique_count={unique_count} != {1 << w}")

    lut_info = {
        "L_matrix_binary": L_mat.tolist(),
        "f2_rank": int(rank_f2),
        "selected_independent_top_masks_hex": selected_from_top_masks,
        "completed_standard_basis_bits": completed_unit_basis_bits,
        "len_unique_lut": int(unique_count),
        "is_bijective": bool(is_bijective),
        "lut": lut.tolist(),
    }
    return torch.tensor(lut, dtype=torch.long, device=device), lut, lut_info


# =====================================================================
# 4. Audit Item 1: Walsh Clipping Sensitivity & Numerical Stability Diagnostics
# =====================================================================
def compute_walsh_alignment_raw_vs_clipped(pA: np.ndarray, pB: np.ndarray):
    """
    Computes pre-training NTK alignment A_NTK(0) and effective Walsh degree on BOTH:
      - Unclipped unbiased cross-spectrum: `w_raw = wA * wB` (with DC mode 0 zeroed)
      - Clipped cross-spectrum:            `w_clip = np.maximum(0.0, w_raw)`
    Records negative mode count, Frobenius/L1 relative differences, numerator/denominator
    values, sign/cancellation diagnostics, and relative alignment/degree differences.
    """
    wA = fwht_np(pA)
    wB = fwht_np(pB)

    w_raw = (wA * wB).copy()
    w_raw[0] = 0.0
    w_clip = np.maximum(0.0, w_raw)
    w_clip[0] = 0.0

    non_dc_raw = w_raw[1:]
    num_neg_modes = int(np.sum(non_dc_raw < 0.0))
    min_raw_mode = float(np.min(non_dc_raw))
    max_raw_mode = float(np.max(non_dc_raw))

    sum_raw = float(np.sum(w_raw))
    sum_abs_raw = float(np.sum(np.abs(w_raw)))
    sum_clip = float(np.sum(w_clip))

    num_ntk_raw = float(np.sum(NTK_EIGS8 * w_raw))
    num_ntk_clip = float(np.sum(NTK_EIGS8 * w_clip))
    num_deg_raw = float(np.sum(HWS8 * w_raw))
    num_deg_clip = float(np.sum(HWS8 * w_clip))

    # Clipped estimator (exact original val_c_ntk.py formula)
    denom_clip = sum_clip + 1e-15
    a_ntk_clip = float(num_ntk_clip / (denom_clip * MEAN_MU8))
    eff_deg_clip = float(num_deg_clip / denom_clip)

    # Unclipped unbiased estimator with explicit denominator stability guard
    denom_raw_is_positive = bool(sum_raw > 1e-12)
    safe_denom_raw = sum_raw if abs(sum_raw) > 1e-12 else (1e-12 if sum_raw >= 0.0 else -1e-12)
    a_ntk_raw = float(num_ntk_raw / (safe_denom_raw * MEAN_MU8))
    eff_deg_raw = float(num_deg_raw / safe_denom_raw)

    rel_l2_diff_spec = float(
        np.linalg.norm(w_clip - w_raw, 2) / (np.linalg.norm(w_raw, 2) + 1e-15)
    )
    rel_l1_diff_spec = float(
        np.sum(np.abs(w_clip - w_raw)) / (sum_abs_raw + 1e-15)
    )
    cancellation_ratio = float(sum_raw / (sum_abs_raw + 1e-15))

    rel_diff_a_ntk = abs(a_ntk_clip - a_ntk_raw) / (abs(a_ntk_clip) + 1e-12)
    rel_diff_eff_deg = abs(eff_deg_clip - eff_deg_raw) / (abs(eff_deg_clip) + 1e-12)

    top_mask_clip = int(np.argmax(w_clip))
    top_mask_raw = int(np.argmax(w_raw))

    return {
        "w_raw_array": w_raw,
        "w_clip_array": w_clip,
        "A_NTK0_clip": a_ntk_clip,
        "A_NTK0_raw": a_ntk_raw,
        "A_NTK0_abs_diff": abs(a_ntk_clip - a_ntk_raw),
        "A_NTK0_rel_diff": rel_diff_a_ntk,
        "eff_deg_clip": eff_deg_clip,
        "eff_deg_raw": eff_deg_raw,
        "eff_deg_abs_diff": abs(eff_deg_clip - eff_deg_raw),
        "eff_deg_rel_diff": rel_diff_eff_deg,
        "num_negative_modes_out_of_255": num_neg_modes,
        "min_mode_w_raw": min_raw_mode,
        "max_mode_w_raw": max_raw_mode,
        "rel_l2_diff_spectrum": rel_l2_diff_spec,
        "rel_l1_diff_spectrum": rel_l1_diff_spec,
        "top_mask_hex_clip": f"0x{top_mask_clip:02x}",
        "top_mask_hw_clip": int(HWS8[top_mask_clip]),
        "top_mask_hex_raw": f"0x{top_mask_raw:02x}",
        "top_mask_hw_raw": int(HWS8[top_mask_raw]),
        "numerical_stability": {
            "denom_sum_w_raw": sum_raw,
            "denom_sum_abs_w_raw": sum_abs_raw,
            "denom_sum_w_clip": sum_clip,
            "denom_raw_is_positive": denom_raw_is_positive,
            "cancellation_ratio_sum_over_l1": round(cancellation_ratio, 6),
            "numerator_ntk_raw": num_ntk_raw,
            "numerator_ntk_clip": num_ntk_clip,
            "numerator_deg_raw": num_deg_raw,
            "numerator_deg_clip": num_deg_clip,
        },
    }


# =====================================================================
# 5. Audit Item 2: Strict 3-Way Train / Validation / Test MLP Evaluation
# =====================================================================
def train_eval_mlp_strict_3split(
    d_tr_real: torch.Tensor,
    d_val_real: torch.Tensor,
    d_te_real: torch.Tensor,
    lut_transform=None,
    steps: int = 180,
    batch_size: int = 2048,
    seed: int = 3010,
):
    """
    Trains identical 2-layer width-256 ReLU MLP (Adam lr=3e-3, 180 steps) with
    strict separation between Train, Validation, and Test sets:
      - Primary evaluation: fixed `step = 40` on isolated Test set (`te_acc_step40`)
      - Secondary evaluation: fixed `step = 180` on isolated Test set (`te_acc_step180`)
      - Model selection (`val_selected_te_acc`): checkpoint among {40, 80, 120, 180}
        is chosen SOLELY by maximum Validation accuracy `val_acc`, and its saved
        parameters are evaluated ONCE on the isolated Test set after training finishes.
    """
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed + 100)
    N_tr, N_val, N_te = len(d_tr_real), len(d_val_real), len(d_te_real)

    # Preserve draw order of d_tr_rand, d_te_rand from original val_c_ntk.py, then draw d_val_rand
    d_tr_rand = torch.randint(0, 256, (N_tr,), dtype=torch.long, device=device, generator=g)
    d_te_rand = torch.randint(0, 256, (N_te,), dtype=torch.long, device=device, generator=g)
    d_val_rand = torch.randint(0, 256, (N_val,), dtype=torch.long, device=device, generator=g)

    if lut_transform is not None:
        d_tr_real = lut_transform[d_tr_real]
        d_tr_rand = lut_transform[d_tr_rand]
        d_val_real = lut_transform[d_val_real]
        d_val_rand = lut_transform[d_val_rand]
        d_te_real = lut_transform[d_te_real]
        d_te_rand = lut_transform[d_te_rand]

    X_tr = bytes_to_bipolar(torch.cat([d_tr_real, d_tr_rand], dim=0))
    Y_tr = torch.cat([torch.ones(N_tr, device=device), torch.zeros(N_tr, device=device)], dim=0)

    X_val = bytes_to_bipolar(torch.cat([d_val_real, d_val_rand], dim=0))
    Y_val = torch.cat([torch.ones(N_val, device=device), torch.zeros(N_val, device=device)], dim=0)

    X_te = bytes_to_bipolar(torch.cat([d_te_real, d_te_rand], dim=0))
    Y_te = torch.cat([torch.ones(N_te, device=device), torch.zeros(N_te, device=device)], dim=0)

    model = nn.Sequential(
        nn.Linear(8, 256),
        nn.ReLU(),
        nn.Linear(256, 1),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    n_all = len(X_tr)
    best_val_acc = -1.0
    best_val_step = 40
    best_val_state = None
    val_curve = {}

    te_acc_step40 = 0.5
    te_acc_step180 = 0.5

    for st in range(1, steps + 1):
        idx = torch.randint(0, n_all, (batch_size,), device=device, generator=g)
        opt.zero_grad()
        loss = loss_fn(model(X_tr[idx]).squeeze(-1), Y_tr[idx])
        loss.backward()
        opt.step()

        if st in (40, 80, 120, 180):
            with torch.no_grad():
                val_pred = (model(X_val).squeeze(-1) > 0).float()
                val_acc = float((val_pred == Y_val).float().mean().item())
                val_curve[str(st)] = round(val_acc, 6)

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_val_step = st
                    best_val_state = copy.deepcopy(model.state_dict())

                if st == 40:
                    te_pred40 = (model(X_te).squeeze(-1) > 0).float()
                    te_acc_step40 = float((te_pred40 == Y_te).float().mean().item())
                elif st == 180:
                    te_pred180 = (model(X_te).squeeze(-1) > 0).float()
                    te_acc_step180 = float((te_pred180 == Y_te).float().mean().item())

    # Single isolated Test-set evaluation of the Validation-selected checkpoint
    eval_model = nn.Sequential(nn.Linear(8, 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
    eval_model.load_state_dict(best_val_state)
    with torch.no_grad():
        sel_pred = (eval_model(X_te).squeeze(-1) > 0).float()
        val_selected_te_acc = float((sel_pred == Y_te).float().mean().item())

    return {
        "te_acc_step40": te_acc_step40,
        "te_acc_step180": te_acc_step180,
        "val_selected_te_acc": val_selected_te_acc,
        "best_val_acc": best_val_acc,
        "best_val_step": int(best_val_step),
        "val_acc_checkpoints": val_curve,
    }


# =====================================================================
# 6. Main Execution: 10 Real Cipher Tasks + 4 GL(8, F_2) Tasks x 5 Seeds
# =====================================================================
def main():
    t0 = time.time()
    cipher_specs = [
        ("Pure-Carry R=4", ("Pure-Carry", 4, 0x0001)),
        ("Pure-Carry R=6", ("Pure-Carry", 6, 0x0001)),
        ("Toy-ARX(80) R=2", ("Toy-ARX", 2, 0x0080)),
        ("Toy-ARX(80) R=3", ("Toy-ARX", 3, 0x0080)),
        ("Toy-ARX(80) R=4", ("Toy-ARX", 4, 0x0080)),
        ("Toy-ARX(01) R=2", ("Toy-ARX", 2, 0x0001)),
        ("Toy-ARX(01) R=3", ("Toy-ARX", 3, 0x0001)),
        ("Toy-ARX(01) R=4", ("Toy-ARX", 4, 0x0001)),
        ("SPECK32 R=4", ("SPECK32", 4, 0x00400000)),
        ("SPECK32 R=5", ("SPECK32", 5, 0x00400000)),
    ]
    gl_target_labels = {
        "Toy-ARX(80) R=4",
        "Toy-ARX(01) R=4",
        "Toy-ARX(80) R=3",
        "SPECK32 R=5",
    }

    N_SEEDS = 5
    N_STAT = 200_000
    N_TR, N_VAL, N_TE = 60_000, 20_000, 40_000

    print("Exact 2-layer ReLU NTK eigenvalues (with bias_var=0.25) by Hamming weight:")
    print("  " + ", ".join([f"d={k}:{v:.4f}" for k, v in NTK_BY_HW8.items() if k >= 1]))
    print(
        f"\n=== Paper C Audit Suite: 10 Cipher Tasks + 4 GL(8, F_2) Tasks x {N_SEEDS} Independent Seeds ==="
    )
    print(f"    Dataset split: N_stat={N_STAT:,} (x2 split-sample), N_tr={N_TR:,}, N_val={N_VAL:,}, N_te={N_TE:,}")

    c1_per_task_seeds = {label: [] for label, _ in cipher_specs}
    c2_gl_per_task_seeds = {label: [] for label, _ in cipher_specs if label in gl_target_labels}
    per_seed_correlations = []

    for sd in range(N_SEEDS):
        print(f"\n--- Seed {sd + 1}/{N_SEEDS} ---")
        seed_a_clip, seed_a_raw = [], []
        seed_deg_clip, seed_deg_raw = [], []
        seed_eta40, seed_eta180, seed_etaval = [], [], []

        for idx_c, (label, spec) in enumerate(cipher_specs):
            # 1) Independent split-sample empirical histogram & Walsh cross-spectrum
            #    (sd=0 uses exact original seeds 41000+idx_c and 42000+idx_c for audit traceability)
            s_dA = 41000 + sd * 100 + idx_c
            s_dB = 42000 + sd * 100 + idx_c
            dA = sample_cipher_diffs_8bit(spec, N_STAT, s_dA)
            dB = sample_cipher_diffs_8bit(spec, N_STAT, s_dB)
            pA = torch.bincount(dA, minlength=256).double().cpu().numpy() / N_STAT
            pB = torch.bincount(dB, minlength=256).double().cpu().numpy() / N_STAT

            # Audit Item 4: Strictly named empirical_split_sample_llr_acc
            opt_pred = (pA > (1.0 / 256.0)).astype(np.float64)
            empirical_split_sample_llr_acc = 0.5 * float(np.sum(pB[opt_pred == 1])) + 0.5 * float(
                np.mean(opt_pred == 0)
            )

            # Audit Item 1: Both unclipped (w_raw) and clipped (w_clip) alignment & stability
            w_diag = compute_walsh_alignment_raw_vs_clipped(pA, pB)
            w_clip_arr = w_diag.pop("w_clip_array")
            _ = w_diag.pop("w_raw_array")

            # 2) Strict 3-way split datasets: Train / Validation / Test
            s_tr = 43000 + sd * 100 + idx_c
            s_te = 44000 + sd * 100 + idx_c
            s_val = 45000 + sd * 100 + idx_c
            s_mlp = 3100 + sd * 100 + idx_c

            d_tr = sample_cipher_diffs_8bit(spec, N_TR, s_tr)
            d_val = sample_cipher_diffs_8bit(spec, N_VAL, s_val)
            d_te = sample_cipher_diffs_8bit(spec, N_TE, s_te)

            mlp_out = train_eval_mlp_strict_3split(
                d_tr, d_val, d_te, lut_transform=None, steps=180, batch_size=2048, seed=s_mlp
            )

            margin_llr = max(1e-4, empirical_split_sample_llr_acc - 0.5)
            eta_step40 = max(0.0, (mlp_out["te_acc_step40"] - 0.5) / margin_llr)
            eta_step180 = max(0.0, (mlp_out["te_acc_step180"] - 0.5) / margin_llr)
            eta_val_selected = max(0.0, (mlp_out["val_selected_te_acc"] - 0.5) / margin_llr)

            c1_record = {
                "seed_index": sd,
                "seeds_used": {
                    "dA": s_dA,
                    "dB": s_dB,
                    "train": s_tr,
                    "val": s_val,
                    "test": s_te,
                    "mlp": s_mlp,
                },
                "label": label,
                "empirical_split_sample_llr_acc": round(empirical_split_sample_llr_acc * 100.0, 4),
                "te_acc_step40": round(mlp_out["te_acc_step40"] * 100.0, 4),
                "te_acc_step180": round(mlp_out["te_acc_step180"] * 100.0, 4),
                "val_selected_te_acc": round(mlp_out["val_selected_te_acc"] * 100.0, 4),
                "best_val_acc": round(mlp_out["best_val_acc"] * 100.0, 4),
                "best_val_step": mlp_out["best_val_step"],
                "val_acc_checkpoints": mlp_out["val_acc_checkpoints"],
                "eta_step40": round(eta_step40, 6),
                "eta_step180": round(eta_step180, 6),
                "eta_val_selected": round(eta_val_selected, 6),
                "walsh_alignment_and_clipping_audit": {
                    k: (round(v, 6) if isinstance(v, float) else v) for k, v in w_diag.items()
                },
            }
            c1_per_task_seeds[label].append(c1_record)

            seed_a_clip.append(w_diag["A_NTK0_clip"])
            seed_a_raw.append(w_diag["A_NTK0_raw"])
            seed_deg_clip.append(w_diag["eff_deg_clip"])
            seed_deg_raw.append(w_diag["eff_deg_raw"])
            seed_eta40.append(eta_step40)
            seed_eta180.append(eta_step180)
            seed_etaval.append(eta_val_selected)

            print(
                f"  {label:16s} | EmpLLR={empirical_split_sample_llr_acc*100:5.2f}% | "
                f"Te@40={mlp_out['te_acc_step40']*100:5.2f}% (eta@40={eta_step40:.3f}), "
                f"Te@180={mlp_out['te_acc_step180']*100:5.2f}%, ValSel={mlp_out['val_selected_te_acc']*100:5.2f}%@{mlp_out['best_val_step']} | "
                f"A_NTK clip/raw={w_diag['A_NTK0_clip']:.2f}/{w_diag['A_NTK0_raw']:.2f} "
                f"(neg={w_diag['num_negative_modes_out_of_255']})"
            )

            # 3) Validation C-2: Bijective GL(8, F_2) Transform with full L matrix & 256-entry LUT saved
            if label in gl_target_labels:
                # Note: top masks are extracted strictly from `w_clip_arr` computed on (dA, dB),
                # completely disjoint from Train/Val/Test sets (d_tr, d_val, d_te).
                top_masks_sorted = np.argsort(w_clip_arr)[::-1][:16].tolist()
                lut_t, lut_np, lut_info = build_invertible_gl_lut_audited(top_masks_sorted, w=8)

                pA_gl = np.zeros(256, dtype=np.float64)
                pB_gl = np.zeros(256, dtype=np.float64)
                for x in range(256):
                    pA_gl[lut_np[x]] = pA[x]
                    pB_gl[lut_np[x]] = pB[x]
                w_diag_gl = compute_walsh_alignment_raw_vs_clipped(pA_gl, pB_gl)
                _ = w_diag_gl.pop("w_clip_array")
                _ = w_diag_gl.pop("w_raw_array")

                mlp_gl_out = train_eval_mlp_strict_3split(
                    d_tr, d_val, d_te, lut_transform=lut_t, steps=180, batch_size=2048, seed=s_mlp
                )
                eta_gl_40 = max(0.0, (mlp_gl_out["te_acc_step40"] - 0.5) / margin_llr)
                eta_gl_180 = max(0.0, (mlp_gl_out["te_acc_step180"] - 0.5) / margin_llr)
                eta_gl_val = max(0.0, (mlp_gl_out["val_selected_te_acc"] - 0.5) / margin_llr)

                c2_record = {
                    "seed_index": sd,
                    "label": label,
                    "empirical_split_sample_llr_acc": round(empirical_split_sample_llr_acc * 100.0, 4),
                    "A_NTK0_clip_raw_input": round(w_diag["A_NTK0_clip"], 6),
                    "A_NTK0_clip_GL": round(w_diag_gl["A_NTK0_clip"], 6),
                    "A_NTK0_unclipped_raw_input": round(w_diag["A_NTK0_raw"], 6),
                    "A_NTK0_unclipped_GL": round(w_diag_gl["A_NTK0_raw"], 6),
                    "eff_deg_clip_raw_input": round(w_diag["eff_deg_clip"], 6),
                    "eff_deg_clip_GL": round(w_diag_gl["eff_deg_clip"], 6),
                    "eff_deg_unclipped_raw_input": round(w_diag["eff_deg_raw"], 6),
                    "eff_deg_unclipped_GL": round(w_diag_gl["eff_deg_raw"], 6),
                    "raw_te_acc_step40": round(mlp_out["te_acc_step40"] * 100.0, 4),
                    "gl_te_acc_step40": round(mlp_gl_out["te_acc_step40"] * 100.0, 4),
                    "raw_te_acc_step180": round(mlp_out["te_acc_step180"] * 100.0, 4),
                    "gl_te_acc_step180": round(mlp_gl_out["te_acc_step180"] * 100.0, 4),
                    "raw_val_selected_te_acc": round(mlp_out["val_selected_te_acc"] * 100.0, 4),
                    "gl_val_selected_te_acc": round(mlp_gl_out["val_selected_te_acc"] * 100.0, 4),
                    "gl_best_val_step": mlp_gl_out["best_val_step"],
                    "eta_step40_raw_input": round(eta_step40, 6),
                    "eta_step40_GL": round(eta_gl_40, 6),
                    "eta_step40_gain_GL_minus_raw": round(eta_gl_40 - eta_step40, 6),
                    "eta_step180_raw_input": round(eta_step180, 6),
                    "eta_step180_GL": round(eta_gl_180, 6),
                    "eta_val_selected_raw_input": round(eta_val_selected, 6),
                    "eta_val_selected_GL": round(eta_gl_val, 6),
                    "gl_transform_artifact": lut_info,
                }
                c2_gl_per_task_seeds[label].append(c2_record)

        # Per-seed Pearson correlations (comparing clipped vs unclipped A_NTK(0) and EffDeg)
        per_seed_correlations.append({
            "seed_index": sd,
            "r_ANTK_clip_vs_eta_step40": float(np.corrcoef(seed_a_clip, seed_eta40)[0, 1]),
            "r_ANTK_raw_vs_eta_step40": float(np.corrcoef(seed_a_raw, seed_eta40)[0, 1]),
            "r_ANTK_clip_vs_eta_step180": float(np.corrcoef(seed_a_clip, seed_eta180)[0, 1]),
            "r_ANTK_raw_vs_eta_step180": float(np.corrcoef(seed_a_raw, seed_eta180)[0, 1]),
            "r_ANTK_clip_vs_eta_val_selected": float(np.corrcoef(seed_a_clip, seed_etaval)[0, 1]),
            "r_ANTK_raw_vs_eta_val_selected": float(np.corrcoef(seed_a_raw, seed_etaval)[0, 1]),
            "r_EffDeg_clip_vs_eta_step40": float(np.corrcoef(seed_deg_clip, seed_eta40)[0, 1]),
            "r_EffDeg_raw_vs_eta_step40": float(np.corrcoef(seed_deg_raw, seed_eta40)[0, 1]),
        })

    # -----------------------------------------------------------------
    # 7. Aggregate Multi-Seed Student-t 95% CI Summaries & Correlations
    # -----------------------------------------------------------------
    c1_summary_table = []
    mean_a_clip, mean_a_raw = [], []
    mean_deg_clip, mean_deg_raw = [], []
    mean_eta40, mean_eta180, mean_etaval = [], [], []

    print("\n=== Validation C-1 Summary (5-Seed Mean ± Student-t 95% CI) ===")
    for label, _ in cipher_specs:
        recs = c1_per_task_seeds[label]
        s_llr = t_summary_stats([r["empirical_split_sample_llr_acc"] for r in recs])
        s_te40 = t_summary_stats([r["te_acc_step40"] for r in recs])
        s_te180 = t_summary_stats([r["te_acc_step180"] for r in recs])
        s_valsel = t_summary_stats([r["val_selected_te_acc"] for r in recs])
        s_eta40 = t_summary_stats([r["eta_step40"] for r in recs])
        s_eta180 = t_summary_stats([r["eta_step180"] for r in recs])
        s_etaval = t_summary_stats([r["eta_val_selected"] for r in recs])

        s_aclip = t_summary_stats([r["walsh_alignment_and_clipping_audit"]["A_NTK0_clip"] for r in recs])
        s_araw = t_summary_stats([r["walsh_alignment_and_clipping_audit"]["A_NTK0_raw"] for r in recs])
        s_arel = t_summary_stats([r["walsh_alignment_and_clipping_audit"]["A_NTK0_rel_diff"] for r in recs])
        s_dclip = t_summary_stats([r["walsh_alignment_and_clipping_audit"]["eff_deg_clip"] for r in recs])
        s_draw = t_summary_stats([r["walsh_alignment_and_clipping_audit"]["eff_deg_raw"] for r in recs])
        s_neg = t_summary_stats([r["walsh_alignment_and_clipping_audit"]["num_negative_modes_out_of_255"] for r in recs])

        mean_a_clip.append(s_aclip["mean"])
        mean_a_raw.append(s_araw["mean"])
        mean_deg_clip.append(s_dclip["mean"])
        mean_deg_raw.append(s_draw["mean"])
        mean_eta40.append(s_eta40["mean"])
        mean_eta180.append(s_eta180["mean"])
        mean_etaval.append(s_etaval["mean"])

        c1_summary_table.append({
            "label": label,
            "empirical_split_sample_llr_acc": s_llr,
            "te_acc_step40_primary": s_te40,
            "te_acc_step180_secondary": s_te180,
            "val_selected_te_acc": s_valsel,
            "eta_step40_primary": s_eta40,
            "eta_step180_secondary": s_eta180,
            "eta_val_selected": s_etaval,
            "A_NTK0_clip": s_aclip,
            "A_NTK0_raw": s_araw,
            "A_NTK0_clip_vs_raw_rel_diff": s_arel,
            "eff_deg_clip": s_dclip,
            "eff_deg_raw": s_draw,
            "num_negative_walsh_modes": s_neg,
        })
        print(
            f"  {label:16s} | EmpLLR={s_llr['mean']:5.2f}%±{s_llr['ci95_halfwidth']:.2f}% | "
            f"eta@40={s_eta40['mean']:.3f}±{s_eta40['ci95_halfwidth']:.3f} | "
            f"eta@180={s_eta180['mean']:.3f}±{s_eta180['ci95_halfwidth']:.3f} | "
            f"A_NTK clip={s_aclip['mean']:5.2f} vs raw={s_araw['mean']:5.2f} (relDiff={s_arel['mean']:.4f})"
        )

    # Pearson correlations on 5-seed task means + distribution across individual seeds
    corr_on_5seed_means = {
        "r_ANTK_clip_vs_eta_step40": round(float(np.corrcoef(mean_a_clip, mean_eta40)[0, 1]), 6),
        "r_ANTK_raw_vs_eta_step40": round(float(np.corrcoef(mean_a_raw, mean_eta40)[0, 1]), 6),
        "abs_diff_r_clip_vs_raw_eta40": round(
            abs(float(np.corrcoef(mean_a_clip, mean_eta40)[0, 1]) - float(np.corrcoef(mean_a_raw, mean_eta40)[0, 1])),
            6,
        ),
        "r_ANTK_clip_vs_eta_step180": round(float(np.corrcoef(mean_a_clip, mean_eta180)[0, 1]), 6),
        "r_ANTK_raw_vs_eta_step180": round(float(np.corrcoef(mean_a_raw, mean_eta180)[0, 1]), 6),
        "r_ANTK_clip_vs_eta_val_selected": round(float(np.corrcoef(mean_a_clip, mean_etaval)[0, 1]), 6),
        "r_ANTK_raw_vs_eta_val_selected": round(float(np.corrcoef(mean_a_raw, mean_etaval)[0, 1]), 6),
        "r_EffDeg_clip_vs_eta_step40": round(float(np.corrcoef(mean_deg_clip, mean_eta40)[0, 1]), 6),
        "r_EffDeg_raw_vs_eta_step40": round(float(np.corrcoef(mean_deg_raw, mean_eta40)[0, 1]), 6),
    }

    corr_across_seeds_ci = {
        k: t_summary_stats([row[k] for row in per_seed_correlations])
        for k in per_seed_correlations[0].keys()
        if k != "seed_index"
    }

    print("\n=== Pearson Correlations Across 10 Tasks (Clipped vs. Unclipped Walsh Spectrum) ===")
    print(
        f"  On 5-seed means: r(A_NTK_clip, eta@40) = {corr_on_5seed_means['r_ANTK_clip_vs_eta_step40']:+.4f} "
        f"vs r(A_NTK_raw, eta@40) = {corr_on_5seed_means['r_ANTK_raw_vs_eta_step40']:+.4f} "
        f"(|diff| = {corr_on_5seed_means['abs_diff_r_clip_vs_raw_eta40']:.6f})"
    )
    print(
        f"  On 5-seed means: r(A_NTK_clip, eta@180) = {corr_on_5seed_means['r_ANTK_clip_vs_eta_step180']:+.4f}, "
        f"r(A_NTK_clip, eta_val_sel) = {corr_on_5seed_means['r_ANTK_clip_vs_eta_val_selected']:+.4f}"
    )

    c2_gl_summary_table = []
    print("\n=== Validation C-2: Bijective GL(8, F_2) Transform Summary (5-Seed Mean ± Student-t 95% CI) ===")
    for label in ["Toy-ARX(80) R=4", "Toy-ARX(01) R=4", "Toy-ARX(80) R=3", "SPECK32 R=5"]:
        recs = c2_gl_per_task_seeds[label]
        s_a_raw = t_summary_stats([r["A_NTK0_clip_raw_input"] for r in recs])
        s_a_gl = t_summary_stats([r["A_NTK0_clip_GL"] for r in recs])
        s_e40_raw = t_summary_stats([r["eta_step40_raw_input"] for r in recs])
        s_e40_gl = t_summary_stats([r["eta_step40_GL"] for r in recs])
        s_e40_gain = t_summary_stats([r["eta_step40_gain_GL_minus_raw"] for r in recs])
        s_te40_raw = t_summary_stats([r["raw_te_acc_step40"] for r in recs])
        s_te40_gl = t_summary_stats([r["gl_te_acc_step40"] for r in recs])
        s_val_raw = t_summary_stats([r["raw_val_selected_te_acc"] for r in recs])
        s_val_gl = t_summary_stats([r["gl_val_selected_te_acc"] for r in recs])
        all_bij = all(r["gl_transform_artifact"]["is_bijective"] for r in recs)

        c2_gl_summary_table.append({
            "label": label,
            "all_seeds_strictly_bijective_256": bool(all_bij),
            "A_NTK0_clip_raw_input": s_a_raw,
            "A_NTK0_clip_GL": s_a_gl,
            "te_acc_step40_raw_input": s_te40_raw,
            "te_acc_step40_GL": s_te40_gl,
            "val_selected_te_acc_raw_input": s_val_raw,
            "val_selected_te_acc_GL": s_val_gl,
            "eta_step40_raw_input": s_e40_raw,
            "eta_step40_GL": s_e40_gl,
            "eta_step40_paired_gain_GL_minus_raw": s_e40_gain,
        })
        print(
            f"  {label:16s} (bijective={all_bij}) | A_NTK: {s_a_raw['mean']:.2f}->{s_a_gl['mean']:.2f} | "
            f"eta@40: {s_e40_raw['mean']:.3f}->{s_e40_gl['mean']:.3f} "
            f"(gain={s_e40_gain['mean']:+.3f}±{s_e40_gain['ci95_halfwidth']:.3f}, p={s_e40_gain['p_value_two_sided']:.3e})"
        )

    elapsed = round(time.time() - t0, 2)
    payload = {
        "experiment": "paperC_audit_revised_ntk_and_bijective_gl_suite",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "elapsed_sec": elapsed,
        "n_seeds": N_SEEDS,
        "dataset_sizes": {
            "N_stat_split_A": N_STAT,
            "N_stat_split_B": N_STAT,
            "N_train_per_class": N_TR,
            "N_val_per_class": N_VAL,
            "N_test_per_class": N_TE,
        },
        "evaluation_protocol": {
            "primary_metric": "Fixed step=40 accuracy & eta on isolated Test set (no checkpoint selection)",
            "secondary_metric": "Fixed step=180 accuracy & eta on isolated Test set (no checkpoint selection)",
            "model_selection_metric": "Checkpoint in {40, 80, 120, 180} selected strictly on Validation set, evaluated once on isolated Test set",
            "baseline_terminology": (
                "`empirical_split_sample_llr_acc` is the unbiased holdout accuracy of the plug-in "
                "threshold rule (pA > 1/256) evaluated on independent split pB (N_stat=200,000 each), "
                "explicitly distinguished from unknown exact population Bayes-optimal accuracy."
            ),
            "ci_methodology": "Exact two-sided 95% Student-t CI: scipy.stats.t.ppf(0.975, df=n-1) * se",
        },
        "ntk_eigs_by_hw": NTK_BY_HW8,
        "c1_summary_5seed_t_ci": c1_summary_table,
        "c2_bijective_gl_summary_5seed_t_ci": c2_gl_summary_table,
        "correlations_on_5seed_means": corr_on_5seed_means,
        "correlations_across_seeds_t_ci": corr_across_seeds_ci,
        "per_seed_correlations": per_seed_correlations,
        "c1_per_seed_raw_records": c1_per_task_seeds,
        "c2_bijective_gl_per_seed_raw_records_with_L_and_LUT": c2_gl_per_task_seeds,
    }

    out_filename = "paperC_audit_revised_log.json"
    out_path = Path(out_filename).resolve()
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Saved] {out_path} ({out_path.stat().st_size:,} bytes, elapsed={elapsed}s)")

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
