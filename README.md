# Redrob Candidate Ranker (India Runs Data & AI Challenge)

## Overview

This repository contains a **finalist-level, submission-ready** candidate ranking system that produces a valid `submission.csv` from `candidates.jsonl` under the challenge constraints (**CPU-only**, **no network**, **≤5 minutes**).

## Competition Problem

Recruiters miss strong candidates when ranking relies on keyword overlap. The goal is to rank candidate profiles the way an excellent recruiter would, while resisting keyword stuffing and profile gaming.

## Key Insight

The dataset includes **honeypot impostors** (non-technical titles with stuffed AI buzzwords). The winning strategy is to prioritize **verified expertise** (fundamentals, proficiency, duration, endorsements, assessments) and apply a dedicated **anti-honeypot coherence gate**, while using semantic embeddings to recover “hidden gem” phrasing that keyword matching misses.

## Architecture

High-level pipeline (`rank.py`):

```
candidates.jsonl
  -> feature extraction + cache (features/features.parquet)
  -> semantic fit from cached embeddings (embeddings/*.npy)
  -> scoring: Base · G · B · A
  -> top-100 + score spread + reasoning
  -> outputs/submission.csv
  -> official validator (validate_submission.py)
```

See `ARCHITECTURE.md` for full flow diagrams.

## Repository Structure

```
src/                 core implementation
features/            cached feature table (features.parquet)
embeddings/          cached candidate + JD embeddings (*.npy)
models/              bundled embedding model weights
outputs/             generated submissions
backups/             frozen copies of key artifacts
submission/          final packaging for upload/handoff
```

## Setup

```bash
pip install -r requirements.txt
```

**Large artifacts (not in Git):** Place `candidates.jsonl` at `data/candidates.jsonl` (from the competition dataset). Precomputed `embeddings/cand_emb.npy` and `models/bge-base-en-v1.5/model.safetensors` are omitted from the repo due to GitHub size limits; run `precompute_embeddings.py` after placing the dataset, or use the bundled `features/features.parquet` + `embeddings/jd_emb.npy` + `embeddings/cand_ids.npy` with a locally generated `cand_emb.npy`.

## Reproduction (exact competition command)

```bash
python rank.py --candidates ./data/candidates.jsonl --out ./outputs/submission.csv
```

Notes:
- Runs **CPU-only** and **offline** (no network).
- Uses cached embeddings in `embeddings/` (already generated in this repo).

## Validation

Run the full validation suite (includes official format validation):

```bash
python validate_quality.py
```

Outputs: `validation_report.md`

## Submission Generation

```bash
python rank.py --candidates ./data/candidates.jsonl --out ./outputs/submission.csv
```

The output CSV is format-checked using the provided `validate_submission.py`.

## Results

See:
- `FINAL_REPORT.md`
- `validation_report.md`
- `feature_report.md`
- `embedding_report.md`

## Team

Set team details in `submission_metadata.yaml`.
