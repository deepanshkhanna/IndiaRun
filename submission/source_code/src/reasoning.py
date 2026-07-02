"""Reasoning generation per plan.md section 14."""

from __future__ import annotations

from typing import Any, Dict


def _seniority_prefix(title: str) -> str:
    tl = (title or "").lower()
    for s in ("staff", "principal", "lead", "senior"):
        if s in tl:
            return s.capitalize()
    return ""


def _truncate(text: str, max_len: int = 220) -> str:
    text = " ".join((text or "").split())
    if len(text) <= max_len:
        return text
    cut = text[: max_len - 3].rsplit(" ", 1)[0]
    return cut + "..."


def generate_reasoning(row: Dict[str, Any], activity_pct: float = 0.0) -> str:
    title = row.get("current_title", "Candidate")
    yoe = row.get("years_of_experience", 0)
    seniority = _seniority_prefix(title)
    role_label = title
    if seniority and not title.lower().startswith(seniority.lower()):
        role_label = f"{seniority} {title}"

    transition = ""
    if int(row.get("is_transition_candidate", 0)):
        prev = row.get("prev_domain", "technical")
        transition = f" (transitioning from {prev} to ML)"

    n_core = int(row.get("core_skill_count", 0))
    top3 = row.get("top3_skills_str", "")
    parts = [
        f"{role_label}, {yoe:.1f} yrs{transition};",
        f"{n_core} verified core skills ({top3});",
    ]

    if int(row.get("core_ir_count", 0)) >= 2:
        parts.append("search/IR & RAG specialist;")

    skill = row.get("best_assessment_skill", "")
    score = row.get("best_assessment_score", 0)
    if skill and score:
        parts.append(f"assessed {score:.0f}/100 on {skill};")

    if float(row.get("field_relevance", 0)) >= 1.0:
        degree = row.get("best_degree", "")
        field = row.get("best_field", "")
        if degree and field:
            tier = ""
            if float(row.get("inst_tier", 0)) >= 1.0:
                tier = ", tier_1"
            parts.append(f"{degree} in {field}{tier};")

    saved = int(row.get("saved_by_recruiters_30d", 0))
    if activity_pct >= 0.90:
        parts.append(f"saved by {saved} recruiters (top {int((1-activity_pct)*100)}%);")
    else:
        resp = int(float(row.get("recruiter_response_rate", 0)) * 100)
        otw = "open to work, " if int(row.get("open_to_work_flag", 0)) else ""
        parts.append(f"{otw}{resp}% recruiter response.")

    return _truncate(" ".join(parts))
