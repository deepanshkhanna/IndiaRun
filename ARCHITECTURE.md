# ARCHITECTURE.md

## System Diagram (ASCII)

```
                          candidates.jsonl (100k)
                                   |
                          [1] Ingest + Clean
                                   |
                          [2] Feature Extraction
                     -> features/features.parquet (cache)
                                   |
            +----------------------+----------------------+
            |                                             |
   [3] Semantic Fit (cached embeddings)          [4] Structured Scoring
   - embeddings/cand_emb.npy, cand_ids.npy       - verified skill mass (S)
   - embeddings/jd_emb.npy                       - role identity (R)
   - cosine -> M                                 - experience (E), education (Ed), Qmix
            |                                             |
            +----------------------+----------------------+
                                   |
                            [5] Honeypot Gate
                         - honeypot score H
                         - coherence gate G
                                   |
                         [6] Multipliers + Fusion
                         FinalScore = Base · G · B · A
                                   |
                         [7] Rank + Top-100 selection
                         - stable tie-breaks
                         - score spreading [0.50..0.99]
                                   |
                         [8] Reasoning generation
                                   |
                         outputs/submission.csv
                                   |
                         [9] Official format validator
                      (validate_submission.py must pass)
```

## Feature Flow

- Raw candidate JSONL → cleaned fields (`src/clean.py`)
- Skills → tier-weighted verified mass + verification indicators (`src/skills.py`)
- Career history → trajectory + progression (`src/features.py`)
- Education → field/degree/tier quality (`src/features.py`)
- Platform signals → bounded activity + reliability indices (`src/features.py`, `src/scoring.py`)
- Anti-honeypot → H and G (`src/honeypot.py`)

## Ranking Flow

1. Load cached features (or rebuild deterministically).
2. Load cached embeddings and compute semantic fit `M`.
3. Compute Base from components (weights in `src/config.py`) and apply reduced bonuses.
4. Apply coherence gate `G`, multipliers `A` and `B`.
5. Sort by FinalScore desc; tie-break by candidate_id asc.
6. Select top-100; spread scores to [0.50, 0.99]; generate reasoning strings.
7. Write CSV and validate format.

## Validation Flow

`validate_quality.py` runs:
- weak-supervision Spearman alignment
- genuine-positive recall check
- honeypot leakage check
- synthetic + adversarial checks
- hidden-gem check
- stability under fusion-weight perturbations
- official format validation

