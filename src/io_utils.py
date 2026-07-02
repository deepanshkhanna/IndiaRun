"""Streaming IO utilities."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List

try:
    import orjson
except ImportError:  # pragma: no cover
    orjson = None


def read_jsonl(path: str | Path) -> Generator[Dict[str, Any], None, None]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                if orjson is not None:
                    yield orjson.loads(line)
                else:
                    yield json.loads(line)
            except Exception as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {path}: {exc}") from exc


def write_submission_csv(
    rows: Iterable[Dict[str, Any]],
    path: str | Path,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for row in rows:
            writer.writerow(
                [
                    row["candidate_id"],
                    int(row["rank"]),
                    f"{float(row['score']):.4f}",
                    str(row["reasoning"]).replace("\n", " ").replace("\r", " "),
                ]
            )


def load_candidates_list(path: str | Path) -> List[Dict[str, Any]]:
    return list(read_jsonl(path))
