import numpy as np

def make_lut(bp):
    lut = np.zeros(256, dtype=np.uint8)
    for x in range(256):
        y = 0
        for b in range(8):
            if (x >> b) & 1:
                y |= (1 << bp[b])
        lut[x] = y
    return lut

def main():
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
        assert np.array_equal((P @ P) % 2, I)
        B = np.vstack([np.hstack([P, I]), np.hstack([P, (P + I) % 2])]) % 2
        assert np.sum(((B @ B) % 2 + B + np.eye(2 * w, dtype=int)) % 2) == 0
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
                assert np.all(((y0 ^ y1) & 1) == ue)
                assert np.all(((((x0 ^ x1) ^ (y0 ^ y1)) >> a) & 1) == ve)
    print("[PASS] verify_c3.py: Paper A Theorem 1 & Theorem 2 (all 4 quotient states x 9 rounds) verified.")

if __name__ == "__main__":
    main()
