# Redrob Candidate Ranker

Rank 100,000 candidates for an implicit Senior AI/ML Search/IR/RAG role and output top-100 `submission.csv`.

## Quick start

```bash
pip install -r requirements.txt
python precompute_embeddings.py --download-model --device cuda
python rank.py --candidates ./data/candidates.jsonl --out ./outputs/submission.csv
python validate_quality.py
```

## Reproduce command (competition)

```bash
python rank.py --candidates ./data/candidates.jsonl --out ./outputs/submission.csv
```

Runs on CPU only, no network, uses precomputed embeddings in `embeddings/`.

## Methodology (≤200 words)

Coherence-Gated Hybrid Scorer: verified role-core skill mass (fundamentals + IR/search stack,
weighted by proficiency, duration, endorsements, assessments) plus role identity, semantic BGE-base
fit, experience, and education form the base score. A multiplicative anti-honeypot coherence gate
penalizes non-tech profiles with stuffed AI buzzwords and zero fundamentals. Behavioral and activity
signals apply only as bounded ±10% modifiers. Top-100 scores are spread to [0.50, 0.99] with
recruiter-grade reasoning. Embeddings are precomputed offline; graded ranking is CPU-only under
five minutes with no network access.
