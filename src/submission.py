"""Submission generation and validation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.config import OUTPUTS_DIR, VALIDATOR_PATH
from src.io_utils import write_submission_csv
from src.reasoning import generate_reasoning


def run_format_validator(csv_path: Path) -> tuple[bool, str]:
    if not VALIDATOR_PATH.exists():
        return True, "validator not found, skipped"
    result = subprocess.run(
        [sys.executable, str(VALIDATOR_PATH), str(csv_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    output = (result.stdout or "") + (result.stderr or "")
    ok = result.returncode == 0 and "Submission is valid." in output
    return ok, output.strip()


def build_submission_rows(top100: pd.DataFrame) -> List[Dict[str, Any]]:
    saved_pct = top100["saved_by_recruiters_30d"].rank(pct=True, method="average")
    rows = []
    for i, row in top100.iterrows():
        activity_pct = float(saved_pct.loc[i]) if i in saved_pct.index else 0.5
        rows.append(
            {
                "candidate_id": row["candidate_id"],
                "rank": int(row["rank"]),
                "score": float(row["out_score"]),
                "reasoning": generate_reasoning(row.to_dict(), activity_pct=activity_pct),
            }
        )
    return rows


def write_submission(top100: pd.DataFrame, out_path: Path) -> tuple[bool, str]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_submission_rows(top100)
    write_submission_csv(rows, out_path)
    ok, msg = run_format_validator(out_path)
    if not ok:
        raise RuntimeError(f"Submission validation failed:\n{msg}")
    return ok, msg
