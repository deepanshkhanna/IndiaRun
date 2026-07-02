# Training Report

## Summary

Per `plan.md`, this solution uses a **deterministic Coherence-Gated Hybrid Scorer** with **no supervised model training** on platform weak labels.

## What was executed

- **Offline precomputation:** BGE-base-en-v1.5 embeddings for 100,000 candidate profiles and the canonical JD text.
- **Feature engineering:** Full structured feature table cached to `features/features.parquet`.
- **Calibration:** Score spreading to [0.50, 0.99] for submission output; no learned weight tuning.

## Training stages

| Stage | Status | Notes |
|-------|--------|-------|
| Supervised LTR | Not applicable | No ground-truth labels provided |
| Weak-supervision LambdaRank | Skipped | Plan specifies deterministic weights to avoid leakage |
| Embedding precompute | Completed | `precompute_embeddings.py` |
| Weight validation | Completed | `validate_quality.py` |

## Checkpoints / artifacts

- `embeddings/cand_emb.npy`
- `embeddings/cand_ids.npy`
- `embeddings/jd_emb.npy`
- `features/features.parquet`
- `models/bge-base-en-v1.5/` (bundled model weights)

## Metrics

See `validation_report.md` for pass/fail criteria on honeypot leakage, genuine recall, stability, and format validation.
