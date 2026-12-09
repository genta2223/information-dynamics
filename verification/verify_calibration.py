import json
import math
from pathlib import Path


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[FAIL] {msg}")


def main() -> None:
    p = Path(__file__).resolve().parent.parent / "results/raw/paperD_validationD2_plus_log.json"
    if not p.is_file():
        raise FileNotFoundError(f"Required result file not found: {p}")

    d = json.loads(p.read_text(encoding="utf-8"))
    for eps in [0.05, 0.15, 0.30]:
        row = d["part1_eps_sweep"][f"eps={eps}"]
        z_star = math.log((1.0 - eps) / eps)
        kl_conf = (1.0 - 2.0 * eps) * z_star
        kl_orth = 0.5 * kl_conf
        require(abs(row["cp4_z"] - z_star) / z_star < 0.02, f"cp4_z mismatch at eps={eps}")
        require(abs(row["cp4_kl0_conf"] - kl_conf) / kl_conf < 0.02, f"cp4_kl0_conf mismatch at eps={eps}")
        require(abs(row["cp4_kl0_orth"] - kl_orth) / kl_orth < 0.02, f"cp4_kl0_orth mismatch at eps={eps}")
    print("[PASS] verify_calibration.py: Exact Bayes logit & KL_init(eps, gamma) verified within <2% across all eps.")


if __name__ == "__main__":
    main()
