#!/usr/bin/env python3
"""Generate dataset profiling report."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import DATA_DIR
from src.io_utils import read_jsonl


def main() -> None:
    path = DATA_DIR / "candidates.jsonl"
    n = 0
    titles = Counter()
    industries = Counter()
    missing_github = 0
    missing_offer = 0
    missing_assess = 0

    for c in read_jsonl(path):
        n += 1
        p = c.get("profile", {})
        titles[p.get("current_title", "")] += 1
        industries[p.get("current_industry", "")] += 1
        s = c.get("redrob_signals", {})
        if s.get("github_activity_score") == -1:
            missing_github += 1
        if s.get("offer_acceptance_rate") == -1:
            missing_offer += 1
        if not s.get("skill_assessment_scores"):
            missing_assess += 1

    size_mb = path.stat().st_size / (1024 * 1024)
    lines = [
        "# Dataset Report\n",
        f"- **File:** `{path}`\n",
        f"- **Rows:** {n:,}\n",
        f"- **Size:** {size_mb:.1f} MB\n",
        f"- **Distinct titles:** {len(titles)}\n",
        f"- **github_activity_score = -1:** {100*missing_github/n:.1f}%\n",
        f"- **offer_acceptance_rate = -1:** {100*missing_offer/n:.1f}%\n",
        f"- **empty skill_assessment_scores:** {100*missing_assess/n:.1f}%\n",
        "\n## Top 20 Titles\n",
    ]
    for t, c in titles.most_common(20):
        lines.append(f"- {t}: {c:,}\n")
    lines.append("\n## Top 15 Industries\n")
    for t, c in industries.most_common(15):
        lines.append(f"- {t}: {c:,}\n")

    out = Path("dataset_report.md")
    out.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
