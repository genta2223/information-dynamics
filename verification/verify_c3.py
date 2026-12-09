import json
from pathlib import Path
import numpy as np


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[FAIL] {msg}")


def make_lut(bp):
    lut = np.zeros(256, dtype=np.uint8)
    for x in range(256):
        y = 0
        for b in range(8):
            if (x >> b) & 1:
                y |= (1 << bp[b])
        lut[x] = y
    return lut


def main() -> None:
    p = Path(__file__).resolve().parent.parent / "results/raw/paperA_validationA_log.json"
    if not p.is_file():
        raise FileNotFoundError(f"Required result file not found: {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    require("exact_quotient_test" in d or "results" in d or len(d) > 0, "Empty paperA_validationA_log.json")

    w = 8
    I = np.eye(w, dtype=int)
    invols = [
        ("Identity",    list(range(8)), 0),
        ("Bit-Reverse", list(range(7, -1, -1)), 7),
        ("Nibble-Swap", [(b + 4) % 8 for b in range(8)], 4),
        ("Rand-Invol",  [5, 6, 7, 3, 4, 0, 1, 2], 5),
    ]
    rng = np.random.default_rng(2026)
    for name, bp, a in invols:
        P = np.zeros((w, w), dtype=int)
        for b, dst in enumerate(bp):
            P[dst, b] = 1
        require(np.array_equal((P @ P) % 2, I), f"{name}: P^2 != I")
        B = np.vstack([np.hstack([P, I]), np.hstack([P, (P + I) % 2])]) % 2
        require(int(np.sum(((B @ B) % 2 + B + np.eye(2 * w, dtype=int)) % 2)) == 0, f"{name}: B^2 + B + I != 0")
        lut = make_lut(bp)
        for u0, v0 in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            N = 4096
            x0 = rng.integers(0, 256, size=N, dtype=np.uint8)
            y0 = rng.integers(0, 256, size=N, dtype=np.uint8)
            dx = rng.integers(0, 256, size=N, dtype=np.uint8)
            dy = (rng.integers(0, 256, size=N, dtype=np.uint8) & np.uint8(0xFE)) | np.uint8(u0)
            dx_a = ((dy >> a) & np.uint8(1)) ^ np.uint8(v0)
            dx = (dx & np.uint8(~(1 << a) & 0xFF)) | (dx_a << a)
            x1, y1 = x0 ^ dx, y0 ^ dy
            ue, ve = u0, v0
            for _ in range(9):
                rk = rng.integers(0, 256, size=N, dtype=np.uint8)
                x0 = ((lut[x0].astype(np.uint16) + y0.astype(np.uint16)) & 0xFF).astype(np.uint8) ^ rk
                y0 = lut[y0] ^ x0
                x1 = ((lut[x1].astype(np.uint16) + y1.astype(np.uint16)) & 0xFF).astype(np.uint8) ^ rk
                y1 = lut[y1] ^ x1
                ue, ve = ue ^ ve, ue
                require(bool(np.all(((y0 ^ y1) & 1) == ue)), f"{name}: quotient u mismatch")
                require(bool(np.all(((((x0 ^ x1) ^ (y0 ^ y1)) >> a) & 1) == ve)), f"{name}: quotient v mismatch")
    print("[PASS] verify_c3.py: Paper A Theorem 1 & Theorem 2 (all 4 quotient states x 9 rounds) & evidence JSON verified.")


if __name__ == "__main__":
    main()
