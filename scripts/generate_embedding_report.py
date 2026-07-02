#!/usr/bin/env python3
"""Generate embedding report."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

from src.config import CAND_EMB_PATH, CAND_IDS_PATH, EMBED_DIM, JD_EMB_PATH, MODEL_NAME


def main() -> None:
    lines = ["# Embedding Report\n", f"- **Model:** {MODEL_NAME}\n", f"- **Dimensions:** {EMBED_DIM}\n"]
    if CAND_EMB_PATH.exists():
        emb = np.load(CAND_EMB_PATH)
        ids = np.load(CAND_IDS_PATH, allow_pickle=True)
        jd = np.load(JD_EMB_PATH)
        norms = np.linalg.norm(emb, axis=1)
        cos = emb @ jd.reshape(-1)
        lines += [
            f"- **Candidates encoded:** {emb.shape[0]:,}\n",
            f"- **Embedding shape:** {emb.shape}\n",
            f"- **Cache size (MB):** {CAND_EMB_PATH.stat().st_size / 1e6:.1f}\n",
            f"- **Mean L2 norm:** {norms.mean():.4f} (expect ~1.0 if normalized)\n",
            f"- **Cosine min/median/max:** {cos.min():.4f} / {np.median(cos):.4f} / {cos.max():.4f}\n",
        ]
    else:
        lines.append("- **Status:** cache not yet built\n")

    Path("embedding_report.md").write_text("".join(lines), encoding="utf-8")
    print("Wrote embedding_report.md")


if __name__ == "__main__":
    main()
