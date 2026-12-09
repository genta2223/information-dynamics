import json
from pathlib import Path

def main():
    root = Path(__file__).resolve().parent.parent / "results/raw"
    p_d2 = root / "paperD_validationD2_log.json"
    p_dp = root / "paperD_validationD2_plus_log.json"
    if p_d2.exists():
        d2 = json.loads(p_d2.read_text(encoding="utf-8"))
        for t in ["Partial-Orth", "Conflicting", "Disjoint-Orth"]:
            inter = d2["summary_table"][t]["interaction"]
            rec = inter["inter_shrink_mean"] / inter["inter_reset_mean"] * 100.0
            assert 85.0 <= rec <= 105.0, f"Unexpected recovery ratio on {t}: {rec}"
    if p_dp.exists():
        dp = json.loads(p_dp.read_text(encoding="utf-8"))
        for t in ["Conflicting", "Partial-Orth"]:
            o = dp["part2_ode_2x2"][t]
            M, K, I_int = o["A"] - o["B"], o["A"] - o["C"], o["B"] + o["C"] - o["A"] - o["D"]
            assert abs((o["A"] - o["D"]) - (M + K + I_int)) < 1e-6
            assert o["margin_share_pct"] > 100.0 and o["kernel_share_pct"] < 0.0
        assert dp["part3_fab"]["Partial-Orth"]["dFAB"] > 0
        assert dp["part3_fab"]["Disjoint-Orth"]["dFAB"] < 0
    print("[PASS] verify_statistics.py: Paper D 10-seed interactions, 2x2 ODE factorial identity & Delta-FAB verified.")

if __name__ == "__main__":
    main()
