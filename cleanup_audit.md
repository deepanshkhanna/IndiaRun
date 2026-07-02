# cleanup_audit.md

This audit classifies repository contents into **KEEP**, **REMOVE**, or **ARCHIVE**.

Rules used:
- **KEEP**: anything required to reproduce ranking/submission, required reports, the `submission/` package, cached embeddings/features, and frozen backups.
- **REMOVE**: caches (`__pycache__`, `.pytest_cache`), temp logs, debug outputs.
- **ARCHIVE**: redundant intermediate artifacts that are not needed for judging but could be useful for internal traceability.

## KEEP

### Core source (frozen logic)
- `rank.py`
- `precompute_embeddings.py`
- `validate_quality.py`
- `src/**`
- `requirements.txt`
- `submission_metadata.yaml`

### Core artifacts / caches (required for reproducibility)
- `features/features.parquet`
- `embeddings/cand_emb.npy`
- `embeddings/cand_ids.npy`
- `embeddings/jd_emb.npy`
- `models/bge-base-en-v1.5/**`
- `data/candidates.jsonl` (link or copy)

### Final reports (judge-facing)
- `FINAL_REPORT.md`
- `feature_report.md`
- `embedding_report.md`
- `validation_report.md`
- `README.md`
- `ARCHITECTURE.md` (to be created)
- `REPRODUCIBILITY.md` (to be created)
- `dependency_audit.md` (to be created)
- `cleanup_report.md` (to be created)
- `judge_review.md` (to be created)
- `FINAL_CHECKLIST.md` (to be created)

### Analysis docs (internal but useful)
- `plan.md`
- `dataset_report.md`
- `optimization_diagnosis.md`
- `score_decomposition.md`
- `gpu_audit.md`
- `training_report.md`

### Submission package
- `submission/**` (must remain intact)

### Frozen backups
- `backups/**`
- `outputs/submission_final_frozen.csv`

## ARCHIVE

These are not needed for final judging, but can be kept as traceability:
- `scripts/diag_correlations.py`
- `scripts/diag_stability.py`
- `scripts/diag_decomposition.py`
- `scripts/generate_dataset_report.py`
- `scripts/generate_feature_report.py`
- `scripts/generate_embedding_report.py`
- `tests/test_basic.py` (small sanity test; optional)

## REMOVE (safe cleanup targets)

These are safe to remove because they are caches or non-essential logs:
- `__pycache__/` (repo root)
- `src/__pycache__/`
- `.pytest_cache/` (if present)
- `debug.log`

### Redundant outputs (archivable or removable)
- `outputs/submission_run1.csv`
- `outputs/submission_run2.csv`
- `outputs/submission_run3.csv`

Recommendation:
- **ARCHIVE** these to `outputs/archive/` instead of deleting, but deleting is safe since hashes were recorded and `submission_final_frozen.csv` exists.

