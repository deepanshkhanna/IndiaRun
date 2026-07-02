# GPU Acceleration Audit

## Summary

- **GPU available:** Yes (CUDA build installed).
- **Competition constraint:** Ranking must run **CPU-only**, **no network**, **≤5 minutes**, using cached artifacts.
- **Decision:** Keep GPU out of `rank.py` (enforced via `CUDA_VISIBLE_DEVICES=""`). Use GPU only optionally for offline work.

## What we observed

- `torch` build is CUDA-enabled (`2.11.0+cu128`).
- The embedding cache is already present: `embeddings/cand_emb.npy` (100,000 × 768), `embeddings/cand_ids.npy`, `embeddings/jd_emb.npy`.
- End-to-end ranking on CPU is fast (`rank.py` ~7 seconds for 100k candidates).

## Which stages benefit from GPU

1. **Offline embedding generation**
   - Potentially faster if GPU kernels are compatible.
   - Not required for the graded run because embeddings are cached.

2. **Nothing else**
   - Feature generation and scoring are already vectorized and fast on CPU.

## Final decision

- **Do not depend on GPU for the graded run.**
- **Keep cached embeddings** as the primary path.
- **Optional:** GPU can be used to regenerate embeddings offline, but only if it produces identical shape and normalization and does not alter the ranking logic.

