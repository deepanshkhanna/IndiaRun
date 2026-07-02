"""Honeypot detection and coherence gate."""

from __future__ import annotations

import math
from typing import Any, Dict

from src.config import (
    AI_SKILL_SET,
    CORE_IR,
    CORE_LLM,
    DABBLER_PATTERNS,
    DATA_TITLES,
    FUND,
    GATE_FLOOR,
    GATE_SLOPE,
    ML_ADJACENT,
    ML_TITLES,
    NONTECH_TITLES,
    SUMMARY_NONTECH_PATTERNS,
    SW_TITLES,
    TECH_TITLES,
)


def _summary_has_nontech_narrative(summary: str) -> bool:
    return any(p.search(summary or "") for p in SUMMARY_NONTECH_PATTERNS)


def title_summary_coherence(current_title: str, summary: str) -> float:
    title = current_title or ""
    if title in ML_TITLES or title in SW_TITLES:
        if _summary_has_nontech_narrative(summary):
            return 0.0
    return 1.0


def skill_title_coherence(current_title: str, fundamentals_count: int, core_skill_count: int) -> float:
    if current_title in ML_TITLES:
        if fundamentals_count >= 1 or core_skill_count >= 2:
            return 1.0
        return 0.4
    return 1.0


def compute_honeypot(
    row: Dict[str, Any],
) -> Dict[str, float]:
    title = row.get("current_title", "")
    summary = row.get("summary", "")
    trajectory_score = float(row.get("trajectory_score", 0))
    fundamentals_count = int(row.get("fundamentals_count", 0))
    core_skill_count = int(row.get("core_skill_count", 0))
    unverified_buzz_ratio = float(row.get("unverified_buzz_ratio", 0))
    expert_core_flag = int(row.get("expert_core_flag", 0))
    assessment_alignment = float(row.get("assessment_alignment", 0))
    has_ai_skill = int(row.get("has_ai_skill", 0))
    ai_skill_endorsements = int(row.get("ai_skill_endorsements", 0))
    github_missing = int(row.get("github_missing", 1))
    is_transition = int(row.get("is_transition_candidate", 0))

    tsc = title_summary_coherence(title, summary)
    row["title_summary_coherence"] = tsc
    row["skill_title_coherence"] = skill_title_coherence(
        title, fundamentals_count, core_skill_count
    )

    H = 0.0

    # Hard rules
    if title in NONTECH_TITLES and has_ai_skill and fundamentals_count == 0:
        H += 0.45
    if tsc == 0.0:
        H += 0.25
    if trajectory_score < 0.15 and has_ai_skill:
        H += 0.20

    # Soft rules
    if fundamentals_count == 0 and any(p.search(summary or "") for p in DABBLER_PATTERNS):
        H += 0.12
    if unverified_buzz_ratio > 0.4:
        H += 0.12
    buzz_without_core = has_ai_skill and core_skill_count == 0 and fundamentals_count == 0
    if buzz_without_core:
        H += 0.10
    no_assess = assessment_alignment == 0.0
    if no_assess and ai_skill_endorsements == 0 and github_missing and has_ai_skill:
        H += 0.08

    # Confidence overrides
    if is_transition:
        H -= 0.30
    if expert_core_flag:
        H -= 0.40
    if assessment_alignment >= 0.6:
        H -= 0.20

    H = max(0.0, min(1.0, H))
    G = max(GATE_FLOOR, min(1.0, 1.0 - GATE_SLOPE * H))
    return {"H": H, "G": G}


def is_honeypot_candidate(row: Dict[str, Any]) -> bool:
    title = row.get("current_title", "")
    fundamentals_count = int(row.get("fundamentals_count", 0))
    has_ai_skill = int(row.get("has_ai_skill", 0))
    ai_buzz_count = int(row.get("ai_buzz_count", 0))
    return (
        title in NONTECH_TITLES
        and ai_buzz_count >= 5
        and fundamentals_count == 0
        and has_ai_skill
    )


def count_ai_buzz_skills(skills: list) -> int:
    n = 0
    for sk in skills:
        name = sk.get("name", "")
        if name in CORE_LLM | ML_ADJACENT | CORE_IR:
            n += 1
    return n
