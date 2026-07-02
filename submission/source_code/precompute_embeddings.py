#!/usr/bin/env python3
"""Offline GPU embedding precomputation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from src.config import DATA_DIR, JD_TEXT
from src.embeddings import download_model_to_local, encode_texts, save_embedding_cache
from src.features import load_or_build_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidates",
        default=str(DATA_DIR / "candidates.jsonl"),
    )
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--download-model", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.download_model:
        print("Downloading model to local cache...")
        download_model_to_local(device=args.device if args.device == "cuda" else "cpu")

    df = load_or_build_features(args.candidates, force=False)
    texts = df["profile_text"].tolist()
    ids = df["candidate_id"].tolist()

    print(f"Encoding {len(texts)} candidate profiles on {args.device}...", flush=True)
    chunk = 5000
    parts = []
    for start in range(0, len(texts), chunk):
        end = min(start + chunk, len(texts))
        print(f"  profiles {start}-{end}...", flush=True)
        parts.append(encode_texts(texts[start:end], device=args.device, is_query=False))
    cand_emb = np.vstack(parts)
    print("Encoding JD...", flush=True)
    jd_emb = encode_texts([JD_TEXT], device=args.device, is_query=True)[0]
    save_embedding_cache(ids, cand_emb, jd_emb)
    elapsed = time.perf_counter() - t0
    print(f"Saved embeddings: shape={cand_emb.shape}, elapsed={elapsed:.2f}s")


if __name__ == "__main__":
    main()
