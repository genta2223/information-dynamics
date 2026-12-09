# Audit Snapshot Provenance (2026-12-09)

This directory preserves the pre-audit original research assets without any modification (read-only).

## Provenance Note on Colab ZIP Archives
Colab 生成時の ZIP 2 本（`toy_hash_20261208_audit.zip` および `information_dynamics_audit.zip`）は別環境でダウンロードされたためこの端末には未配置である。当時の ZIP を新規再圧縮によって偽造せず、Google Drive 上の実在する圧縮元フォルダ原本を直接保全した。

1. `crypto_step25_multiround_differential.ipynb`
   - 元パス: `C:\Users\user\Downloads\crypto_step25_multiround_differential.ipynb`
   - SHA-256: `e2bc698be86c2de7b75d63e166b26b262e92a076859db242140e2fad14ca0a0e`（監査対象 `crypto_step25_multiround_differential(1).ipynb` と完全一致）
2. `paper_a_d_v1_v3.md`
   - 元パス: `G:\マイドライブ\crypto\paper_a_d_v1_v3.md`（68,925 bytes、監査対象 `information_dynamics_manuscripts_archive.md` と完全一致）
3. `toy_hash_20261208/`
   - 元パス: `G:\マイドライブ\crypto\toy_hash_20261208\`（`toy_hash_20261208_audit.zip` の圧縮元フォルダ原本）
4. `information-dynamics_raw/`
   - 元パス: `G:\マイドライブ\crypto\information-dynamics\`（`information_dynamics_audit.zip` の圧縮元フォルダ原本）

保全した全ファイルの SHA-256 ハッシュは `SHA256SUMS.txt` に記録されている。
