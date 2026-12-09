"""
Paper B Audit Sensitivity & Numerical Validity Script (Single-Cell Colab Ready)

Strictly reuses the exact cipher functions, initial single-bit differences,
key schedules, observation windows, sample count (N = 200,000), rounds, and
random generator seeds (29000 + R, 39000 + R) from:
  experiments/original_extracted/val_b_dyadic.py

Implements the 5 Research Integrity Audit checks:
  1. Pre- vs. Post-Nonnegative Clipping Comparison (`K_tot_raw` vs `max(0.0, K_tot_raw)`)
  2. Pure Uniform Random Noise Control Matrices (8-bit 2-word & 16-bit 2-word, N=200,000, 5 trials each)
  3. Stationary Distribution & Column-Stochastic Matrix Numerical Validity Checks (TOT & DENS)
  4. Metric Clipping Threshold (`pi_s = np.maximum(pi, eps)`) Sensitivity across eps in {1e-15, 1e-12, 1e-9, 1e-6}
  5. Complete Output & Exact Baseline Cross-Check across all ciphers/rounds -> `paperB_audit_sensitivity_log.json`
"""

import os
import json
import math
import time
import datetime
from pathlib import Path
import numpy as np
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# =====================================================================
# 1. Exact Cipher & FWHT Definitions from val_b_dyadic.py (Unmodified)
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


# 4-bit PRESENT S-box (Toy-SPN 対照群用)
SBOX4 = torch.tensor(
    [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
     0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2],
    dtype=torch.int32,
    device=device,
)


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


def ror16_t(x, r):
    return ((x >> r) | ((x << (16 - r)) & 0xFFFF)) & 0xFFFF


def rol16_t(x, r):
    return (((x << r) & 0xFFFF) | (x >> (16 - r))) & 0xFFFF


def speck32_eval(x0, y0, keys, rounds=3):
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


# =====================================================================
# 2. Original & Extended Audit Matrix Diagnostics
# =====================================================================
EPS_GRID = [1e-15, 1e-12, 1e-9, 1e-6]


def non_norm(A: np.ndarray) -> float:
    return float(
        np.linalg.norm(A @ A.T - A.T @ A, "fro")
        / (np.linalg.norm(A, "fro") ** 2 + 1e-15)
    )


def directional_fractions(M: np.ndarray):
    """
    Computes (down, diag, up) fractions of matrix M:
      down: j < i (upper-right triangle in 0-indexed row j, col i)
      diag: j == i
      up  : j > i (lower-left triangle)
    """
    L = M.shape[0]
    tot = float(M.sum())
    denom = tot if abs(tot) > 1e-15 else 1e-15
    dn = float(sum(M[j, i] for j in range(L) for i in range(j + 1, L)) / denom)
    dg = float(sum(M[j, j] for j in range(L)) / denom)
    up = float(sum(M[j, i] for j in range(L) for i in range(j)) / denom)
    return {
        "matrix_sum": tot,
        "down": round(dn, 6),
        "diag": round(dg, 6),
        "up": round(up, 6),
        "down_3dp": round(dn, 3),
        "diag_3dp": round(dg, 3),
        "up_3dp": round(up, 3),
    }


def diagnose_kernel_original(K_in: np.ndarray):
    """
    Exact replica of `diagnose_kernel` in `val_b_dyadic.py` (eps = 1e-12)
    for bit-for-bit baseline reproduction check.
    """
    L = K_in.shape[0]
    raw_nn = non_norm(K_in)
    M = K_in / (K_in.sum(axis=0, keepdims=True) + 1e-15)
    col_nn = non_norm(M)

    eigs, vecs = np.linalg.eig(M)
    idx1 = int(np.argmax(np.real(eigs)))
    pi = np.abs(vecs[:, idx1])
    pi /= (pi.sum() + 1e-15)
    pi_s = np.maximum(pi, 1e-12)
    S = np.diag(1.0 / np.sqrt(pi_s)) @ M @ np.diag(np.sqrt(pi_s))
    w_nn = non_norm(S)

    F_mat = M @ np.diag(pi)
    J_mat = F_mat - F_mat.T
    db = float(np.linalg.norm(J_mat, "fro") / (np.linalg.norm(F_mat, "fro") + 1e-15))
    j_norm = float(np.linalg.norm(J_mat, "fro"))

    tot = M.sum() + 1e-15
    dn = sum(M[j, i] for j in range(L) for i in range(j + 1, L)) / tot
    dg = sum(M[j, j] for j in range(L)) / tot
    up = sum(M[j, i] for j in range(L) for i in range(j)) / tot

    w = np.abs(vecs) ** 2
    w /= (w.sum(axis=0, keepdims=True) + 1e-15)
    ipr = float(np.mean(np.sum(w ** 2, axis=0)))
    mu = float(np.mean(np.sum(np.arange(L)[:, None] * w, axis=0)))
    return {
        "raw_NN": round(raw_nn, 4),
        "col_NN": round(col_nn, 4),
        "W_NN": round(w_nn, 4),
        "DB": round(db, 4),
        "J_norm": round(j_norm, 4),
        "down": round(float(dn), 3),
        "diag": round(float(dg), 3),
        "up": round(float(up), 3),
        "IPR": round(ipr, 4),
        "mu": round(mu, 2),
        "M": M,
    }


def audit_stochastic_and_eps_sensitivity(K_clip: np.ndarray, eps_list=EPS_GRID):
    """
    Audit Items 3 & 4 on a nonnegative kernel K_clip (either K_tot_clip or K_dens_clip):
      - Column sums of K_clip and column-normalized M, zero-column detection
      - Leading eigenvalue (real, imag), |lambda_2|, spectral gap 1 - |lambda_2|
      - Stationary distribution residual ||M pi - pi||_2, min(pi), max(pi),
        max imaginary part of the selected leading eigenvector (before abs)
      - Sensitivity of W_NN and DB across eps in {1e-15, 1e-12, 1e-9, 1e-6}
        (checking both unclipped F_mat = M diag(pi) as in val_b_dyadic.py AND
         clipped F_mat_s = M diag(pi_s) so any convention sensitivity is exposed)
    """
    L = K_clip.shape[0]
    raw_col_sums = K_clip.sum(axis=0)
    zero_col_mask = raw_col_sums <= 1e-15
    zero_col_indices = [int(idx) for idx in np.where(zero_col_mask)[0]]

    M = K_clip / (raw_col_sums[None, :] + 1e-15)
    m_col_sums = M.sum(axis=0)

    eigs, vecs = np.linalg.eig(M)
    idx1 = int(np.argmax(np.real(eigs)))
    lam1 = complex(eigs[idx1])

    # Sort all eigenvalues by magnitude descending to extract |lambda_2|
    abs_eigs_sorted = np.sort(np.abs(eigs))[::-1]
    abs_lam2 = float(abs_eigs_sorted[1]) if L >= 2 else 0.0
    spectral_gap = float(1.0 - abs_lam2)

    lead_vec = vecs[:, idx1]
    # Phase-align leading eigenvector so its largest-magnitude entry is positive real,
    # ensuring max|Im(v)| measures genuine non-realness rather than arbitrary global phase.
    pivot_idx = int(np.argmax(np.abs(lead_vec)))
    if abs(lead_vec[pivot_idx]) > 0.0:
        phase_aligned_vec = lead_vec * (np.conj(lead_vec[pivot_idx]) / abs(lead_vec[pivot_idx]))
    else:
        phase_aligned_vec = lead_vec
    phase_aligned_norm1 = phase_aligned_vec / (np.sum(np.abs(phase_aligned_vec)) + 1e-15)

    max_imag_raw_vec = float(np.max(np.abs(np.imag(lead_vec))))
    max_imag_phase_aligned = float(np.max(np.abs(np.imag(phase_aligned_norm1))))
    has_negative_real_entries = bool(
        np.any(np.real(phase_aligned_norm1) < -1e-12)
    )

    # Original val_b_dyadic.py stationary vector construction: pi = |v| / sum(|v|)
    pi = np.abs(lead_vec)
    pi /= (pi.sum() + 1e-15)
    stationary_res_l2 = float(np.linalg.norm(M @ pi - pi, 2))
    stationary_res_l1 = float(np.linalg.norm(M @ pi - pi, 1))

    # Audit Item 4: eps sensitivity sweep
    eps_sweep = {}
    wnn_vals = []
    db_orig_vals = []
    db_pis_vals = []

    F_orig = M @ np.diag(pi)
    J_orig = F_orig - F_orig.T
    db_orig = float(np.linalg.norm(J_orig, "fro") / (np.linalg.norm(F_orig, "fro") + 1e-15))

    for eps in eps_list:
        pi_s = np.maximum(pi, eps)
        pi_s_renorm = pi_s / (pi_s.sum() + 1e-15)
        S = np.diag(1.0 / np.sqrt(pi_s)) @ M @ np.diag(np.sqrt(pi_s))
        w_nn = non_norm(S)

        # Also check DB if computed with pi_s_renorm instead of raw pi
        F_s = M @ np.diag(pi_s_renorm)
        J_s = F_s - F_s.T
        db_s = float(np.linalg.norm(J_s, "fro") / (np.linalg.norm(F_s, "fro") + 1e-15))

        key = f"{eps:.0e}"
        eps_sweep[key] = {
            "eps": eps,
            "num_clipped_pi_entries": int(np.sum(pi < eps)),
            "W_NN": round(w_nn, 6),
            "DB_unclipped_pi": round(db_orig, 6),
            "DB_clipped_pi_s": round(db_s, 6),
        }
        wnn_vals.append(w_nn)
        db_orig_vals.append(db_orig)
        db_pis_vals.append(db_s)

    return {
        "stochastic_validity": {
            "has_zero_columns": len(zero_col_indices) > 0,
            "num_zero_columns": len(zero_col_indices),
            "zero_column_indices": zero_col_indices,
            "raw_col_sum_min": float(np.min(raw_col_sums)),
            "raw_col_sum_max": float(np.max(raw_col_sums)),
            "M_col_sum_min": float(np.min(m_col_sums)),
            "M_col_sum_max": float(np.max(m_col_sums)),
            "lambda1_real": float(lam1.real),
            "lambda1_imag": float(lam1.imag),
            "abs_lambda1": float(abs(lam1)),
            "abs_lambda2": abs_lam2,
            "spectral_gap_1_minus_abs_lambda2": spectral_gap,
            "stationary_residual_l2": stationary_res_l2,
            "stationary_residual_l1": stationary_res_l1,
            "pi_min": float(np.min(pi)),
            "pi_max": float(np.max(pi)),
            "pi_vector": [round(float(v), 8) for v in pi],
            "eigvec_max_abs_imag_raw": max_imag_raw_vec,
            "eigvec_max_abs_imag_phase_aligned": max_imag_phase_aligned,
            "eigvec_has_negative_real_after_alignment": has_negative_real_entries,
        },
        "eps_sensitivity": {
            "by_eps": eps_sweep,
            "W_NN_min": round(float(min(wnn_vals)), 6),
            "W_NN_max": round(float(max(wnn_vals)), 6),
            "W_NN_max_spread": round(float(max(wnn_vals) - min(wnn_vals)), 6),
            "DB_unclipped_pi_spread": round(float(max(db_orig_vals) - min(db_orig_vals)), 6),
            "DB_clipped_pi_s_min": round(float(min(db_pis_vals)), 6),
            "DB_clipped_pi_s_max": round(float(max(db_pis_vals)), 6),
            "DB_clipped_pi_s_max_spread": round(float(max(db_pis_vals) - min(db_pis_vals)), 6),
        },
    }


def analyze_clipping_impact(K_tot_raw: np.ndarray, dofs: np.ndarray):
    """
    Audit Item 1: Pre- vs. Post-Nonnegative Clipping Comparison.
    Compares K_tot_raw (unbiased cross-sample inner product, allowing negative entries)
    with K_tot_clip = np.maximum(0.0, K_tot_raw).
    """
    L = K_tot_raw.shape[0]
    K_tot_clip = np.maximum(0.0, K_tot_raw)
    K_dens_raw = K_tot_raw / dofs[:, None]
    K_dens_clip = K_tot_clip / dofs[:, None]

    neg_mask = K_tot_raw < 0.0
    num_neg = int(np.sum(neg_mask))
    min_val_tot = float(np.min(K_tot_raw))
    min_val_dens = float(np.min(K_dens_raw))

    fro_raw_tot = float(np.linalg.norm(K_tot_raw, "fro"))
    fro_diff_tot = float(np.linalg.norm(K_tot_clip - K_tot_raw, "fro"))
    rel_fro_tot = fro_diff_tot / (fro_raw_tot + 1e-15)

    fro_raw_dens = float(np.linalg.norm(K_dens_raw, "fro"))
    fro_diff_dens = float(np.linalg.norm(K_dens_clip - K_dens_raw, "fro"))
    rel_fro_dens = fro_diff_dens / (fro_raw_dens + 1e-15)

    # Pre-clip vs Post-clip DENS directional fractions:
    # (a) Directly on unnormalized K_dens_raw vs K_dens_clip
    dir_k_dens_raw = directional_fractions(K_dens_raw)
    dir_k_dens_clip = directional_fractions(K_dens_clip)

    # (b) On column-normalized M_dens_raw vs M_dens_clip
    # Note: for signed K_dens_raw, we record both normalization by column sum
    # (when |col_sum| > 1e-15) and normalization by column L1 norm ||col||_1,
    # because signed noisy columns can have near-zero algebraic column sums.
    col_sums_raw = K_dens_raw.sum(axis=0, keepdims=True)
    safe_denom_alg = np.where(np.abs(col_sums_raw) > 1e-15, col_sums_raw, 1e-15)
    M_dens_raw_alg = K_dens_raw / safe_denom_alg
    M_dens_raw_l1 = K_dens_raw / (np.sum(np.abs(K_dens_raw), axis=0, keepdims=True) + 1e-15)
    M_dens_clip = K_dens_clip / (K_dens_clip.sum(axis=0, keepdims=True) + 1e-15)

    dir_m_dens_raw_alg = directional_fractions(M_dens_raw_alg)
    dir_m_dens_raw_l1 = directional_fractions(M_dens_raw_l1)
    dir_m_dens_clip = directional_fractions(M_dens_clip)

    return {
        "matrix_dim": L,
        "total_entries": L * L,
        "num_negative_entries": num_neg,
        "negative_fraction": round(num_neg / float(L * L), 6),
        "min_entry_K_tot_raw": min_val_tot,
        "min_entry_K_dens_raw": min_val_dens,
        "rel_frobenius_diff_K_tot": round(rel_fro_tot, 6),
        "rel_frobenius_diff_K_dens": round(rel_fro_dens, 6),
        "dens_direction_col_norm_post_clip": dir_m_dens_clip,
        "dens_direction_col_norm_pre_clip_algebraic": dir_m_dens_raw_alg,
        "dens_direction_col_norm_pre_clip_L1_denom": dir_m_dens_raw_l1,
        "dens_direction_unnormalized_K_pre_clip": dir_k_dens_raw,
        "dens_direction_unnormalized_K_post_clip": dir_k_dens_clip,
    }


# =====================================================================
# 3. Exact Cipher Response Measurement (Returning Unclipped K_tot_raw)
# =====================================================================
@torch.no_grad()
def measure_cipher_response_raw_and_clipped(cipher_name: str, R: int, N: int = 200_000):
    """
    Uses the exact same seeds (29000 + R, 39000 + R), tensor draw order,
    perturbation bit i, and observation window as `measure_cipher_response`
    in `val_b_dyadic.py`, while preserving unclipped `K_tot_raw` before `max(0.0, ...)`.
    """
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
        K_tot_raw = np.zeros((L, L), dtype=np.float64)
        for i in range(L):
            cxA1, cyA1 = speck32_eval(xA, yA ^ (1 << i), ksA, R)
            cxB1, cyB1 = speck32_eval(xB, yB ^ (1 << i), ksB, R)
            dA = ror16_t((cxA0 ^ cxA1) ^ (cyA0 ^ cyA1), 2)
            dB = ror16_t((cxB0 ^ cxB1) ^ (cyB0 ^ cyB1), 2)
            wA = fwht_np(torch.bincount(dA, minlength=65536).double().cpu().numpy() / N)
            wB = fwht_np(torch.bincount(dB, minlength=65536).double().cpu().numpy() / N)
            K_tot_raw[:, i] = np.array(
                [float((wA * wB)[1 << j : 1 << (j + 1)].sum()) for j in range(L)]
            )
    else:
        L = 8
        dofs = np.array([1 << j for j in range(L)], dtype=np.float64)
        mA = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
        kA = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
        mB = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
        kB = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
        eval_fn = (
            (lambda m, k: spn8_eval(m, k, R))
            if cipher_name == "Toy-SPN"
            else (lambda m, k: arx8_eval(m, k, R, pure_carry=(cipher_name == "Pure-Carry")))
        )
        cA0 = eval_fn(mA, kA)
        cB0 = eval_fn(mB, kB)
        K_tot_raw = np.zeros((L, L), dtype=np.float64)
        for i in range(L):
            dm = 1 << i
            dA = (cA0 ^ eval_fn(mA ^ dm, kA)) & 0xFF
            dB = (cB0 ^ eval_fn(mB ^ dm, kB)) & 0xFF
            wA = fwht_np(torch.bincount(dA, minlength=256).double().cpu().numpy() / N)
            wB = fwht_np(torch.bincount(dB, minlength=256).double().cpu().numpy() / N)
            K_tot_raw[:, i] = np.array(
                [float((wA * wB)[1 << j : 1 << (j + 1)].sum()) for j in range(L)]
            )

    K_tot_clip = np.maximum(0.0, K_tot_raw)
    K_dens_raw = K_tot_raw / dofs[:, None]
    K_dens_clip = K_tot_clip / dofs[:, None]
    return K_tot_raw, K_tot_clip, K_dens_raw, K_dens_clip, dofs


# =====================================================================
# 4. Audit Item 2: Pure Uniform Random Noise Control Matrices
# =====================================================================
@torch.no_grad()
def run_pure_noise_controls(N: int = 200_000, n_trials: int = 5):
    """
    Generates zero-signal uniform random outputs matching the two state geometries
    in `val_b_dyadic.py` (8-bit 2-word -> 8-bit observation window L=8, and
    16-bit 2-word -> 16-bit observation window L=16, with exact same N=200,000)
    and passes them through the exact same split-sample Walsh product +
    max(0.0, ...) + DoF division + column normalization + W-NN / DB pipeline.
    """
    controls = {}
    configs = [
        ("noise_8bit_2word", 8, 256, 70000),
        ("noise_16bit_2word", 16, 65536, 80000),
    ]

    for label, L, domain_size, base_seed in configs:
        dofs = np.array([1 << j for j in range(L)], dtype=np.float64)
        trial_records = []

        for t in range(n_trials):
            gA = torch.Generator(device=device).manual_seed(base_seed + 2 * t)
            gB = torch.Generator(device=device).manual_seed(base_seed + 2 * t + 1)

            K_tot_raw = np.zeros((L, L), dtype=np.float64)
            if L == 16:
                # 16-bit 2-word random outputs (cx0, cy0) and independent random perturbed (cx1, cy1)
                cxA0 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
                cyA0 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
                cxB0 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
                cyB0 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
                for i in range(L):
                    cxA1 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
                    cyA1 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
                    cxB1 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
                    cyB1 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
                    dA = ror16_t((cxA0 ^ cxA1) ^ (cyA0 ^ cyA1), 2)
                    dB = ror16_t((cxB0 ^ cxB1) ^ (cyB0 ^ cyB1), 2)
                    wA = fwht_np(torch.bincount(dA, minlength=domain_size).double().cpu().numpy() / N)
                    wB = fwht_np(torch.bincount(dB, minlength=domain_size).double().cpu().numpy() / N)
                    K_tot_raw[:, i] = np.array(
                        [float((wA * wB)[1 << j : 1 << (j + 1)].sum()) for j in range(L)]
                    )
            else:
                # 8-bit 2-word (16-bit state) random outputs c0 and independent random perturbed c1
                cA0 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
                cB0 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
                for i in range(L):
                    cA1 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gA)
                    cB1 = torch.randint(0, 65536, (N,), dtype=torch.int32, device=device, generator=gB)
                    dA = (cA0 ^ cA1) & 0xFF
                    dB = (cB0 ^ cB1) & 0xFF
                    wA = fwht_np(torch.bincount(dA, minlength=domain_size).double().cpu().numpy() / N)
                    wB = fwht_np(torch.bincount(dB, minlength=domain_size).double().cpu().numpy() / N)
                    K_tot_raw[:, i] = np.array(
                        [float((wA * wB)[1 << j : 1 << (j + 1)].sum()) for j in range(L)]
                    )

            K_tot_clip = np.maximum(0.0, K_tot_raw)
            K_dens_clip = K_tot_clip / dofs[:, None]

            d_tot = diagnose_kernel_original(K_tot_clip)
            d_dens = diagnose_kernel_original(K_dens_clip)
            d_tot.pop("M")
            M_dens = d_dens.pop("M")
            dir_exact = directional_fractions(M_dens)
            stoch_audit = audit_stochastic_and_eps_sensitivity(K_dens_clip)
            clip_audit = analyze_clipping_impact(K_tot_raw, dofs)

            trial_records.append({
                "trial": t,
                "seed_A": base_seed + 2 * t,
                "seed_B": base_seed + 2 * t + 1,
                "dens_down": dir_exact["down"],
                "dens_diag": dir_exact["diag"],
                "dens_up": dir_exact["up"],
                "dens_W_NN": d_dens["W_NN"],
                "dens_DB": d_dens["DB"],
                "dens_col_NN": d_dens["col_NN"],
                "dens_raw_NN": d_dens["raw_NN"],
                "tot_W_NN": d_tot["W_NN"],
                "tot_DB": d_tot["DB"],
                "num_zero_cols_dens": stoch_audit["stochastic_validity"]["num_zero_columns"],
                "num_negative_entries_raw": clip_audit["num_negative_entries"],
                "rel_frobenius_diff_K_dens": clip_audit["rel_frobenius_diff_K_dens"],
                "W_NN_eps_spread": stoch_audit["eps_sensitivity"]["W_NN_max_spread"],
            })

        def mean_std(key):
            arr = np.array([r[key] for r in trial_records], dtype=np.float64)
            return {
                "mean": round(float(np.mean(arr)), 6),
                "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
                "min": round(float(np.min(arr)), 6),
                "max": round(float(np.max(arr)), 6),
            }

        controls[label] = {
            "L": L,
            "N": N,
            "n_trials": n_trials,
            "summary_DENS": {
                "down": mean_std("dens_down"),
                "diag": mean_std("dens_diag"),
                "up": mean_std("dens_up"),
                "W_NN": mean_std("dens_W_NN"),
                "DB": mean_std("dens_DB"),
                "col_NN": mean_std("dens_col_NN"),
                "raw_NN": mean_std("dens_raw_NN"),
            },
            "summary_TOT": {
                "W_NN": mean_std("tot_W_NN"),
                "DB": mean_std("tot_DB"),
            },
            "trials": trial_records,
        }

    return controls


# =====================================================================
# 5. Main Execution: All Ciphers x Rounds + Optional Baseline Cross-Check
# =====================================================================
def main():
    t0 = time.time()
    N_SAMPLES = 200_000
    ciphers = ["Toy-ARX", "Pure-Carry", "Toy-SPN", "SPECK32"]
    rounds_map = {
        "Toy-ARX": [1, 2, 3, 4],
        "Pure-Carry": [1, 2, 3, 4],
        "Toy-SPN": [1, 2, 3],
        "SPECK32": [1, 2, 3, 4],
    }

    # Locate optional original paperB_validationB_log.json for exact cross-check
    candidate_ref_paths = [
        Path("/content/drive/MyDrive/crypto/toy_hash_20261208/paperB_validationB_log.json"),
        Path("/content/drive/MyDrive/crypto/information-dynamics/results/raw/paperB_validationB_log.json"),
    ]
    if "__file__" in globals():
        repo_guess = Path(__file__).resolve().parent.parent / "results/raw/paperB_validationB_log.json"
        candidate_ref_paths.insert(0, repo_guess)

    ref_log = None
    ref_path_used = None
    for cp in candidate_ref_paths:
        if cp.is_file():
            ref_log = json.loads(cp.read_text(encoding="utf-8"))
            ref_path_used = str(cp)
            break

    print(f"=== Paper B Audit Sensitivity Suite (N={N_SAMPLES:,}, device={device}) ===")
    if ref_path_used:
        print(f"Reference baseline found for cross-check: {ref_path_used}")
    else:
        print("Reference baseline JSON not mounted locally; recording standalone baseline metrics.")

    cipher_audit = {}
    M_store = {}
    baseline_crosscheck = {
        "reference_path": ref_path_used,
        "compared_conditions": 0,
        "max_abs_diff_across_all_metrics": 0.0,
        "all_within_1e_3": None,
        "per_condition_max_diff": {},
    }

    for cname in ciphers:
        cipher_audit[cname] = {}
        M_store[cname] = {}
        print(f"\n--- {cname} ---")
        for R in rounds_map[cname]:
            K_tot_raw, K_tot_clip, K_dens_raw, K_dens_clip, dofs = (
                measure_cipher_response_raw_and_clipped(cname, R, N=N_SAMPLES)
            )

            # Baseline metrics (exact val_b_dyadic.py formula)
            base_tot = diagnose_kernel_original(K_tot_clip)
            base_dens = diagnose_kernel_original(K_dens_clip)
            M_tot = base_tot.pop("M")
            M_dens = base_dens.pop("M")
            M_store[cname][R] = {"M_tot": M_tot, "M_dens": M_dens}

            # Item 1: Nonnegative clipping comparison
            clip_info = analyze_clipping_impact(K_tot_raw, dofs)

            # Items 3 & 4: Stochastic validity & eps sensitivity for both TOT and DENS
            audit_tot = audit_stochastic_and_eps_sensitivity(K_tot_clip, EPS_GRID)
            audit_dens = audit_stochastic_and_eps_sensitivity(K_dens_clip, EPS_GRID)

            # Cross-check against original paperB_validationB_log.json if available
            cond_diff_info = None
            if ref_log is not None:
                ref_entry = ref_log["diagnostics"][cname][str(R)]
                max_d = 0.0
                diffs_detail = {}
                for mode_k, cur_dict in [("tot", base_tot), ("dens", base_dens)]:
                    for mk, mv in cur_dict.items():
                        rv = float(ref_entry[mode_k][mk])
                        df = abs(float(mv) - rv)
                        if df > max_d:
                            max_d = df
                        if df > 0.0:
                            diffs_detail[f"{mode_k}.{mk}"] = round(df, 6)
                baseline_crosscheck["compared_conditions"] += 1
                baseline_crosscheck["max_abs_diff_across_all_metrics"] = max(
                    baseline_crosscheck["max_abs_diff_across_all_metrics"], max_d
                )
                baseline_crosscheck["per_condition_max_diff"][f"{cname}_R{R}"] = round(max_d, 6)
                cond_diff_info = {"max_abs_diff_vs_original_json": round(max_d, 6), "nonzero_diffs": diffs_detail}

            cipher_audit[cname][str(R)] = {
                "baseline_metrics": {
                    "tot": base_tot,
                    "dens": base_dens,
                },
                "item1_clipping_comparison": clip_info,
                "item3_stochastic_validity": {
                    "tot": audit_tot["stochastic_validity"],
                    "dens": audit_dens["stochastic_validity"],
                },
                "item4_eps_sensitivity": {
                    "tot": audit_tot["eps_sensitivity"],
                    "dens": audit_dens["eps_sensitivity"],
                },
                "item5_original_json_crosscheck": cond_diff_info,
                "matrices": {
                    "K_tot_raw": np.round(K_tot_raw, 10).tolist(),
                    "K_tot_clip": np.round(K_tot_clip, 10).tolist(),
                    "M_tot": np.round(M_tot, 8).tolist(),
                    "M_dens": np.round(M_dens, 8).tolist(),
                },
            }

            sv_d = audit_dens["stochastic_validity"]
            ep_d = audit_dens["eps_sensitivity"]
            dc_pre = clip_info["dens_direction_col_norm_pre_clip_L1_denom"]
            dc_post = clip_info["dens_direction_col_norm_post_clip"]
            print(
                f"  R={R} | DENS W-NN={base_dens['W_NN']:.4f} (eps_spread={ep_d['W_NN_max_spread']:.6f}), "
                f"DB={base_dens['DB']:.4f} | neg={clip_info['num_negative_entries']}/{clip_info['total_entries']} "
                f"(relFro={clip_info['rel_frobenius_diff_K_tot']:.4f}) | "
                f"dn pre(L1)/post={dc_pre['down']:.3f}/{dc_post['down']:.3f} | "
                f"zero_cols={sv_d['num_zero_columns']}, |lam2|={sv_d['abs_lambda2']:.4f}, "
                f"||M*pi-pi||2={sv_d['stationary_residual_l2']:.2e}, min(pi)={sv_d['pi_min']:.2e}"
            )

    if baseline_crosscheck["compared_conditions"] > 0:
        baseline_crosscheck["all_within_1e_3"] = bool(
            baseline_crosscheck["max_abs_diff_across_all_metrics"] < 1e-3
        )
        print(
            f"\n[Item 5 Baseline Cross-Check] Compared {baseline_crosscheck['compared_conditions']} conditions: "
            f"max |diff| = {baseline_crosscheck['max_abs_diff_across_all_metrics']:.6f} "
            f"(all < 1e-3: {baseline_crosscheck['all_within_1e_3']})"
        )

    # Semigroup closure reproduction (Validation B-3)
    semigroup_closure = {}
    for cname in ciphers:
        M1_d = M_store[cname][1]["M_dens"]
        M1_t = M_store[cname][1]["M_tot"]
        errs_d, errs_t, cos_d = {}, {}, {}
        for R in rounds_map[cname]:
            if R == 1:
                continue
            MR_d = M_store[cname][R]["M_dens"]
            MR_t = M_store[cname][R]["M_tot"]
            M1R_d = np.linalg.matrix_power(M1_d, R)
            M1R_t = np.linalg.matrix_power(M1_t, R)
            e_d = float(np.linalg.norm(MR_d - M1R_d, "fro") / (np.linalg.norm(MR_d, "fro") + 1e-15))
            e_t = float(np.linalg.norm(MR_t - M1R_t, "fro") / (np.linalg.norm(MR_t, "fro") + 1e-15))
            cs_d = float(
                np.sum(MR_d * M1R_d)
                / (np.linalg.norm(MR_d, "fro") * np.linalg.norm(M1R_d, "fro") + 1e-15)
            )
            errs_d[str(R)] = round(e_d, 4)
            errs_t[str(R)] = round(e_t, 4)
            cos_d[str(R)] = round(cs_d, 4)
        semigroup_closure[cname] = {
            "rel_err_dens": errs_d,
            "rel_err_tot": errs_t,
            "cos_sim_dens": cos_d,
        }

    # Item 2: Pure Uniform Random Noise Controls
    print("\n=== Item 2: Pure Uniform Random Noise Control Matrices (5 trials each, N=200,000) ===")
    noise_controls = run_pure_noise_controls(N=N_SAMPLES, n_trials=5)
    for nlabel, ninfo in noise_controls.items():
        sd = ninfo["summary_DENS"]
        print(
            f"  {nlabel:18s} (L={ninfo['L']:2d}) | "
            f"DENS down={sd['down']['mean']:.3f}±{sd['down']['std']:.3f}, "
            f"diag={sd['diag']['mean']:.3f}±{sd['diag']['std']:.3f}, "
            f"up={sd['up']['mean']:.3f}±{sd['up']['std']:.3f} | "
            f"W-NN={sd['W_NN']['mean']:.4f}±{sd['W_NN']['std']:.4f} | "
            f"DB={sd['DB']['mean']:.4f}±{sd['DB']['std']:.4f}"
        )

    elapsed = round(time.time() - t0, 2)
    output_payload = {
        "experiment": "paperB_audit_sensitivity_and_validity",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "n_samples": N_SAMPLES,
        "eps_grid": EPS_GRID,
        "elapsed_sec": elapsed,
        "item5_baseline_crosscheck_summary": baseline_crosscheck,
        "item2_pure_noise_controls": noise_controls,
        "ciphers": cipher_audit,
        "semigroup_closure": semigroup_closure,
    }

    out_filename = "paperB_audit_sensitivity_log.json"
    out_path = Path(out_filename).resolve()
    out_path.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
    print(f"\n[Saved] {out_path} ({out_path.stat().st_size:,} bytes, elapsed={elapsed}s)")

    # Optional copy to mounted Google Drive if running on Colab with Drive mounted
    colab_drive_dir = Path("/content/drive/MyDrive/crypto/toy_hash_20261208")
    if colab_drive_dir.is_dir():
        drive_copy = colab_drive_dir / out_filename
        drive_copy.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
        print(f"[Saved Drive Copy] {drive_copy}")

    # Trigger browser download automatically when running in Google Colab
    try:
        from google.colab import files  # type: ignore
        files.download(str(out_path))
    except ImportError:
        pass


if __name__ == "__main__":
    main()
