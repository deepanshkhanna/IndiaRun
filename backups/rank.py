#!/usr/bin/env python3
"""Entry point: rank candidates and write submission.csv (CPU, no network)."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# Enforce competition runtime constraints
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from src.config import DATA_DIR, OUTPUTS_DIR
from src.embeddings import compute_semantic_fit
from src.features import load_or_build_features
from src.scoring import build_top100, score_dataframe
from src.submission import write_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Rank candidates for Redrob challenge")
    parser.add_argument(
        "--candidates",
        default=str(DATA_DIR / "candidates.jsonl"),
        help="Path to candidates.jsonl",
    )
    parser.add_argument(
        "--out",
        default=str(OUTPUTS_DIR / "submission.csv"),
        help="Output submission CSV path",
    )
    parser.add_argument("--no-cache", action="store_true", help="Ignore embedding cache")
    parser.add_argument("--rebuild-features", action="store_true", help="Rebuild feature parquet")
    args = parser.parse_args()

    t0 = time.perf_counter()
    df = load_or_build_features(args.candidates, force=args.rebuild_features)
    M = compute_semantic_fit(
        df["candidate_id"].tolist(),
        df["profile_text"].tolist(),
        device="cpu",
        use_cache=not args.no_cache,
    )
    scored = score_dataframe(df, M)
    top100 = build_top100(scored)
    ok, msg = write_submission(top100, Path(args.out))
    elapsed = time.perf_counter() - t0
    print(f"Ranked {len(df)} candidates in {elapsed:.2f}s")
    print(f"Wrote {args.out}")
    print(msg)


if __name__ == "__main__":
    main()
