import json
from pathlib import Path

def main():
    p = Path(__file__).resolve().parent.parent / "results/raw/paperB_validationB_log.json"
    if not p.exists():
        print("[SKIP] paperB_validationB_log.json not found.")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    pc_db = [d["diagnostics"]["Pure-Carry"][str(r)]["dens"]["DB"] for r in [1, 2, 3, 4]]
    arx_wnn = [d["diagnostics"]["Toy-ARX"][str(r)]["dens"]["W_NN"] for r in [1, 2, 3, 4]]
    assert pc_db[0] > pc_db[-1] and pc_db[-1] < 0.1, f"Unexpected Pure-Carry DB: {pc_db}"
    assert arx_wnn[-1] > arx_wnn[0] and arx_wnn[-1] > 0.3, f"Unexpected Toy-ARX W-NN: {arx_wnn}"
    print(f"[PASS] verify_transport.py: Pure-Carry DB={pc_db}, Toy-ARX W-NN={arx_wnn}.")

if __name__ == "__main__":
    main()
