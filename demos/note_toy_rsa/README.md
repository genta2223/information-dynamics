# Explanatory Toy-RSA Demo (Companion to Note Article)

> **Scope Notice:** This directory contains an **explanatory pedagogical demonstration** created for an accompanying Note article. It is **independent of the formal evidence base of Papers A–D** and makes no cryptanalytic claims against production RSA.

## Purpose

This visual demo illustrates two core methodological concepts from **Paper C** (coordinate-basis learnability barriers) and **Paper B** (normalization bias in coarse-grained spectral operators) using small 8-bit and 16-bit textbook Toy-RSA maps ($c = m^e \bmod N$):

1. **Basis-Dependent Neural Learnability (Paper C Concept on 16-Bit Toy-RSA):**
   - Parameters: $p = 251$, $q = 257$, $N = p q = 64{,}507 < 2^{16}$, $e = 17$, $d = 26{,}353$ ($N_{\text{train}} = 45{,}000$, $N_{\text{test}} = 19{,}507$, $300$ gradient steps; accompanying 8-bit Walsh–NTK check at $N = 247 = 13 \times 19, e = 5$ gives $A_{\text{NTK}}(0) = 1.983$, $\mathrm{EffDeg} = 3.737$).
   - Predicting a plaintext predicate from the **raw 16-bit binary ciphertext** stalls at random guessing (**`49.70%`** at step 300), and an $\mathbb{F}_2$-linear basis change in $\mathrm{GL}(16, \mathbb{F}_2)$ remains near chance (**`50.19%`**) because modular exponentiation over $\mathbb{Z}/N\mathbb{Z}$ is algebraically incompatible with $\mathbb{F}_2$-linear parity coordinates.
   - Supplying the **secret Chinese Remainder Theorem (CRT) residue representation** $(m \bmod p,\, m \bmod q)$ lifts accuracy to **`84.19%`**, and supplying the **decrypted coordinate representation** $(c^d \bmod N)$ reaches **`100.00%`** within 20 steps—illustrating that identical underlying information can be practically unlearnable or immediately learnable depending on coordinate alignment.

2. **Observer Normalization Bias vs. High-Amplitude ARX Structure (Paper B Concept):**
   - Evaluated at $N_{\text{samples}} = 200{,}000$ ($16$-bit analytical pure-noise Frobenius RMS $= 2.828 \times 10^{-5}$):
   - **16-bit Pure Uniform Noise ($5$-trial mean $\pm$ SD):** `W-NN = 0.300 ± 0.054`, `DB = 0.849 ± 0.139`, `down = 0.755 ± 0.018` (`||K_dens,raw||_F = 3.05e-5`, `relFro_clip = 0.654`) — demonstrating how $\max(0, \cdot)$ clipping, $2^{-j}$ shell scaling, and column normalization manufacture large apparent `W-NN` and `DB` from zero signal.
   - **16-bit Toy-RSA:** `W-NN = 0.201`, `DB = 0.728`, `down = 0.506` (`||K_dens,raw||_F = 9.99e-4`, `relFro_clip = 0.00135`).
   - **Reference `SPECK32 R=4` (from Paper B Table 2):** `W-NN = 0.177` (`0.1767`), `DB = 0.064` (`0.0638`), `down = 0.779` (`||K_dens,raw||_F = 2.53`, `relFro_dens = 3e-6`) — high unnormalized signal amplitude with *low* detailed-balance residual.

## Files in This Directory

| File | Description | Size | SHA-256 |
| :--- | :--- | ---: | :--- |
| `note_toy_rsa_demo_log.json` | Recorded numerical outputs for Parts 1–3 (`elapsed_sec = 12.81s`, Colab GPU execution) | `4,438` B | `29691c9fe9f2d8d336ca8acdff009bbd5952f274d9edba021a926832ef9edde2` |
| `note_toy_rsa_demo.png` | Summary visualization figure for the Note article | `142,321` B | `4daf473c830d38ad526fbf719176c350c0d9411c9ab3a4d54dbc1c08af2b43e8` |

![Toy-RSA Explanatory Demo](note_toy_rsa_demo.png)
