import json
import math
import numpy as np
from pathlib import Path

def fwht(a):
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

def main():
    w, bvar = 8, 0.25
    N = 1 << w
    denom = w + bvar
    k_vec = np.zeros(N)
    for x in range(N):
        hw = bin(x).count("1")
        c = max(-1.0, min(1.0, ((w - 2.0 * hw) + bvar) / denom))
        th = math.acos(c)
        k_vec[x] = (c * (math.pi - th) / math.pi + (c * (math.pi - th) + math.sqrt(max(0.0, 1.0 - c * c))) / math.pi) * denom
    eigs = fwht(k_vec) / N
    mu1 = float(np.mean([eigs[m] for m in range(N) if bin(m).count("1") == 1]))
    mu3 = float(np.mean([eigs[m] for m in range(N) if bin(m).count("1") == 3]))
    assert mu1 / mu3 > 250.0
    p = Path(__file__).resolve().parent.parent / "results/raw/paperC_validationC_log.json"
    r_str = ""
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        r40 = d["correlations"]["r_ANTK_eta40"]
        assert r40 > 0.6
        r_str = f", r(A_NTK, eta@40)={r40:+.3f}"
    print(f"[PASS] verify_learnability.py: Exact ReLU NTK mu1/mu3={mu1/mu3:.1f}x{r_str}.")

if __name__ == "__main__":
    main()
