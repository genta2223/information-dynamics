import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[FAIL] {msg}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent / "results/raw"
    p_d2 = root / "paperD_validationD2_log.json"
    p_dp = root / "paperD_validationD2_plus_log.json"

    if not p_d2.is_file():
        raise FileNotFoundError(f"Required result file not found: {p_d2}")
    if not p_dp.is_file():
        raise FileNotFoundError(f"Required result file not found: {p_dp}")

    d2 = json.loads(p_d2.read_text(encoding="utf-8"))
    for t in ["Partial-Orth", "Conflicting", "Disjoint-Orth"]:
        inter = d2["summary_table"][t]["interaction"]
        rec = inter["inter_shrink_mean"] / inter["inter_reset_mean"] * 100.0
        require(85.0 <= rec <= 105.0, f"Unexpected recovery ratio on {t}: {rec}")

    dp = json.loads(p_dp.read_text(encoding="utf-8"))
    for t in ["Conflicting", "Partial-Orth"]:
        o = dp["part2_ode_2x2"][t]
        M, K, I_int = o["A"] - o["B"], o["A"] - o["C"], o["B"] + o["C"] - o["A"] - o["D"]
        require(abs((o["A"] - o["D"]) - (M + K + I_int)) < 1e-6, f"2x2 ODE factorial identity failed on {t}")
        require(o["margin_share_pct"] > 100.0 and o["kernel_share_pct"] < 0.0, f"Unexpected share signs on {t}")

    require(dp["part3_fab"]["Partial-Orth"]["dFAB"] > 0, "Expected Partial-Orth dFAB > 0")
    require(dp["part3_fab"]["Disjoint-Orth"]["dFAB"] < 0, "Expected Disjoint-Orth dFAB < 0")

    print(
        "[PASS] verify_statistics.py: Paper D summary interactions, 2x2 ODE factorial identity & Delta-FAB verified "
        "(注: 保存済み要約統計量の算術的整合性チェックであり、個別シードからの t 分布 CI 再計算は未実施 / "
        "Scope: arithmetic consistency check on saved summary statistics; per-seed t-distribution CI recomputation is not performed)."
    )


if __name__ == "__main__":
    main()
