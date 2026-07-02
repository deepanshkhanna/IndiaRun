# dependency_audit.md

This audit reviews `requirements.txt` and maps each dependency to actual usage.

## Current `requirements.txt`

- `numpy`
  - Used for vector math, embeddings arrays, scoring math.
- `pandas`
  - Used for feature tables, ranking, reporting.
- `pyarrow`
  - Used for parquet read/write (`features/features.parquet`).
- `orjson`
  - Used for fast JSONL parsing fallback (if available).
- `scipy`
  - Used for Spearman correlation in `validate_quality.py`.
- `pyyaml`
  - Used for metadata YAML handling (submission metadata).
- `sentence-transformers`
  - Used for model download/export and (optional) encoding paths.
- `fastembed`
  - Used for fast CPU ONNX embedding (primary CPU embedding path).
- `torch`
  - Required transitively by `sentence-transformers`; also used by the embedding code path.

## Removals / reductions

No packages are removed because each is referenced by the codebase or validation tooling. (Some are transitively required; removing them risks runtime failures in judge environments.)

## Notes

If you want to minimize further, the only candidate would be `sentence-transformers` *if* you delete the model download/export path and depend exclusively on `fastembed` + cached `.npy` files. This repo keeps `sentence-transformers` to preserve compatibility with the `plan.md` implementation and avoid judge-environment surprises.

