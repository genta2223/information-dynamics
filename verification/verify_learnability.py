import json
import math
from pathlib import Path
import numpy as np


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[FAIL] {msg}")


def fwht(a: np.ndarray) -> np.ndarray:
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


def main() -> None:
    w, bvar = 8, 0.25
    N = 1 << w
    denom = w + bvar
    k_vec = np.zeros(N, dtype=np.float64)
    for x in range(N):
        hw = bin(x).count("1")
        c = max(-1.0, min(1.0, ((w - 2.0 * hw) + bvar) / denom))
        th = math.acos(c)
        k_vec[x] = (
            c * (math.pi - th) / math.pi
            + (c * (math.pi - th) + math.sqrt(max(0.0, 1.0 - c * c))) / math.pi
        ) * denom
    eigs = fwht(k_vec) / N
    mu1 = float(np.mean([eigs[m] for m in range(N) if bin(m).count("1") == 1]))
    mu3 = float(np.mean([eigs[m] for m in range(N) if bin(m).count("1") == 3]))
    require(mu1 / mu3 > 250.0, f"Expected mu1/mu3 > 250.0, got {mu1 / mu3:.3f}")

    p = Path(__file__).resolve().parent.parent / "results/raw/paperC_validationC_log.json"
    if not p.is_file():
        raise FileNotFoundError(f"Required result file not found: {p}")

    d = json.loads(p.read_text(encoding="utf-8"))
    rows = d["c1_real_ciphers"]
    require(len(rows) == 10, f"Expected 10 conditions in c1_real_ciphers, got {len(rows)}")

    a_ntk = np.array([float(r["A_NTK0"]) for r in rows], dtype=np.float64)
    eta40 = np.array([float(r["eta_step40"]) for r in rows], dtype=np.float64)
    etafin = np.array([float(r["eta_capture"]) for r in rows], dtype=np.float64)
    effdeg = np.array([float(r["eff_deg"]) for r in rows], dtype=np.float64)

    r40_recomp = float(np.corrcoef(a_ntk, eta40)[0, 1])
    rfin_recomp = float(np.corrcoef(a_ntk, etafin)[0, 1])
    rdeg_recomp = float(np.corrcoef(effdeg, eta40)[0, 1])

    r40_stored = float(d["correlations"]["r_ANTK_eta40"])
    rfin_stored = float(d["correlations"]["r_ANTK_etafin"])
    rdeg_stored = float(d["correlations"]["r_EffDeg_eta40"])

    diff_r40 = abs(r40_recomp - r40_stored)
    diff_rfin = abs(rfin_recomp - rfin_stored)
    diff_rdeg = abs(rdeg_recomp - rdeg_stored)

    require(diff_r40 < 1e-3, f"r_ANTK_eta40 mismatch: recomputed={r40_recomp:.6f}, stored={r40_stored:.6f}")
    require(diff_rfin < 1e-3, f"r_ANTK_etafin mismatch: recomputed={rfin_recomp:.6f}, stored={rfin_stored:.6f}")
    require(diff_rdeg < 1e-3, f"r_EffDeg_eta40 mismatch: recomputed={rdeg_recomp:.6f}, stored={rdeg_stored:.6f}")
    require(r40_recomp > 0.6, f"Expected recomputed r(A_NTK, eta@40) > 0.6, got {r40_recomp:.6f}")

    print(
        f"[PASS] verify_learnability.py: Exact ReLU NTK mu1/mu3={mu1 / mu3:.1f}x, "
        f"recomputed Pearson r(A_NTK, eta@40)={r40_recomp:+.4f} "
        f"(stored={r40_stored:+.4f}, |diff|={diff_r40:.2e} < 1e-3; n={len(rows)} conditions)."
    )


if __name__ == "__main__":
    main()
