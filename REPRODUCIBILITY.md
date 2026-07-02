# REPRODUCIBILITY.md

## Environment

- **OS:** Windows
- **Python:** 3.12+
- **Offline requirement:** ranking must run with **no network access**
- **CPU-only requirement:** enforced by `rank.py` (`CUDA_VISIBLE_DEVICES=""`)

## Dependencies

Install:

```bash
pip install -r requirements.txt
```

See `dependency_audit.md` for why each dependency is present.

## Required artifacts (already included)

To reproduce the final ranked output quickly and deterministically, the repository includes:

- `features/features.parquet`
- `embeddings/cand_emb.npy`
- `embeddings/cand_ids.npy`
- `embeddings/jd_emb.npy`

## Reproduce the final submission (exact command)

```bash
python rank.py --candidates ./data/candidates.jsonl --out ./outputs/submission.csv
```

Expected:
- prints runtime summary
- prints `Submission is valid.`
- writes `outputs/submission.csv`

## Reproducibility check (3×)

Run three times:

```bash
python rank.py --candidates ./data/candidates.jsonl --out ./outputs/submission.csv
python validate_quality.py
```

Verification:
- identical top-100 and scores across runs
- identical SHA256 hash of the output CSV

## Validation

```bash
python validate_quality.py
```

Produces:
- `validation_report.md`

## Submission package

The final handoff bundle is assembled under `submission/`:

```
submission/
  outputs/submission.csv
  FINAL_REPORT.md
  feature_report.md
  validation_report.md
  embedding_report.md
  README.md
  source_code/
```

