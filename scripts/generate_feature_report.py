#!/usr/bin/env python3
"""Generate feature engineering report."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import FEATURES_PATH
from src.features import build_feature_table, save_features
from src.config import DATA_DIR


def main() -> None:
    if not FEATURES_PATH.exists():
        df = build_feature_table(str(DATA_DIR / "candidates.jsonl"))
        save_features(df)
    else:
        df = pd.read_parquet(FEATURES_PATH)

    key_cols = [
        "S", "R", "M", "E", "Ed", "fundamentals_count", "core_skill_count",
        "expert_core_flag", "hidden_gem_count", "H", "G", "FinalScore",
    ]
    lines = ["# Feature Report\n", f"- **Candidates:** {len(df):,}\n", f"- **Features:** {len(df.columns)}\n\n"]
    lines.append("## Key Feature Distributions\n\n")
    for col in df.columns:
        if col in {"profile_text", "summary", "headline", "top3_skills_str", "best_degree", "best_field", "best_assessment_skill", "prev_domain", "current_title", "current_industry", "candidate_id"}:
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            lines.append(
                f"- **{col}**: min={s.min():.3f}, p50={s.median():.3f}, p95={s.quantile(0.95):.3f}, max={s.max():.3f}, missing={s.isna().mean():.1%}\n"
            )

    lines.append("\n## Importance (correlation with weak-label proxy)\n")
    proxy = (
        df["saved_by_recruiters_30d"].rank(pct=True)
        + df["search_appearance_30d"].rank(pct=True)
        + df["assess_present"]
        + df["fundamentals_count"] / max(1, df["fundamentals_count"].max())
    )
    corrs = []
    for col in df.select_dtypes(include="number").columns:
        if col == "FinalScore":
            continue
        c = df[col].corr(proxy)
        if pd.notna(c):
            corrs.append((abs(c), col, c))
    corrs.sort(reverse=True)
    for _, col, c in corrs[:20]:
        lines.append(f"- {col}: {c:.4f}\n")

    out = Path("feature_report.md")
    out.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
