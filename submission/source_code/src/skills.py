"""Skill tiering and verification features."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from src.config import (
    AI_SKILL_SET,
    CORE_IR,
    CORE_LLM,
    DUR_CAP,
    ENDORSE_CAP,
    FUND,
    HIDDEN_GEM_SKILLS,
    INFRA_POS,
    ML_ADJACENT,
    ML_SUPPORT,
    PROF_W,
    TANH_DIVISOR,
)


def _skill_tier_weight(name: str) -> float:
    if name in FUND or name in CORE_IR:
        return 1.00
    if name in CORE_LLM:
        return 0.70
    if name in ML_SUPPORT:
        return 0.55
    if name in ML_ADJACENT:
        return 0.35
    if name in INFRA_POS:
        return 0.12
    return 0.00


def prof_w(proficiency: str) -> float:
    return PROF_W.get((proficiency or "").lower(), 0.20)


def dur_f(months: int) -> float:
    return min(1.0, max(0, int(months or 0)) / DUR_CAP)


def end_f(endorsements: int) -> float:
    e = max(0, int(endorsements or 0))
    return 0.5 + 0.5 * min(1.0, math.log1p(e) / math.log1p(ENDORSE_CAP))


def assess_boost(skill_name: str, assessments: Dict[str, float]) -> float:
    if not assessments:
        return 1.0
    for k, v in assessments.items():
        if k.lower() == skill_name.lower():
            return 1.0 + 0.5 * (float(v) / 100.0)
    return 1.0


def is_core_skill(name: str) -> bool:
    return name in FUND or name in CORE_IR


def is_ai_skill(name: str) -> bool:
    return name in AI_SKILL_SET


def compute_skill_features(
    skills: List[Dict[str, Any]],
    assessments: Dict[str, float],
) -> Dict[str, Any]:
    if not skills:
        return {
            "skill_mass_raw": 0.0,
            "S": 0.0,
            "fundamentals_count": 0,
            "core_skill_count": 0,
            "core_ir_count": 0,
            "expert_core_flag": 0,
            "unverified_buzz_ratio": 0.0,
            "hidden_gem_count": 0,
            "assessment_alignment": 0.0,
            "has_ai_skill": 0,
            "ai_skill_endorsements": 0,
            "top_skills": [],
            "skill_details": [],
        }

    skill_mass_raw = 0.0
    fundamentals_count = 0
    core_skill_count = 0
    core_ir_count = 0
    expert_core_flag = 0
    hidden_gem_count = 0
    unverified_buzz = 0
    buzz_total = 0
    assess_scores: List[float] = []
    has_ai_skill = 0
    ai_skill_endorsements = 0
    skill_details: List[Tuple[str, str, float, int, int, float]] = []

    for sk in skills:
        name = sk.get("name", "")
        prof = (sk.get("proficiency") or "beginner").lower()
        endorse = int(sk.get("endorsements") or 0)
        dur = int(sk.get("duration_months") or 0)
        tier_w = _skill_tier_weight(name)
        pw = prof_w(prof)
        contrib = tier_w * pw * dur_f(dur) * end_f(endorse) * assess_boost(name, assessments)
        skill_mass_raw += contrib
        skill_details.append((name, prof, tier_w, endorse, dur, contrib))

        if name in FUND and prof in {"beginner", "intermediate", "advanced", "expert"}:
            fundamentals_count += 1
        if is_core_skill(name) and prof in {"intermediate", "advanced", "expert"}:
            core_skill_count += 1
        if name in CORE_IR and prof in {"intermediate", "advanced", "expert"}:
            core_ir_count += 1
        if name in (FUND | CORE_IR) and prof == "expert":
            expert_core_flag = 1
        if name in HIDDEN_GEM_SKILLS and prof in {"intermediate", "advanced", "expert"}:
            hidden_gem_count += 1
        if name in (CORE_LLM | ML_ADJACENT):
            buzz_total += 1
            if endorse == 0 and dur == 0:
                unverified_buzz += 1
        if is_ai_skill(name):
            has_ai_skill = 1
            ai_skill_endorsements += endorse
            score = assess_boost(name, assessments)
            if score > 1.0:
                for k, v in (assessments or {}).items():
                    if k.lower() == name.lower():
                        assess_scores.append(float(v))

    total_skills = len(skills)
    unverified_buzz_ratio = unverified_buzz / max(1, total_skills)
    assessment_alignment = (
        sum(assess_scores) / (100.0 * len(assess_scores)) if assess_scores else 0.0
    )
    S = math.tanh(skill_mass_raw / TANH_DIVISOR)

    skill_details.sort(key=lambda x: x[5], reverse=True)
    top_skills = [(n, p) for n, p, *_ in skill_details[:15]]

    return {
        "skill_mass_raw": skill_mass_raw,
        "S": S,
        "fundamentals_count": fundamentals_count,
        "core_skill_count": core_skill_count,
        "core_ir_count": core_ir_count,
        "expert_core_flag": expert_core_flag,
        "unverified_buzz_ratio": unverified_buzz_ratio,
        "hidden_gem_count": hidden_gem_count,
        "assessment_alignment": assessment_alignment,
        "has_ai_skill": has_ai_skill,
        "ai_skill_endorsements": ai_skill_endorsements,
        "top_skills": top_skills,
        "skill_details": skill_details,
    }


def build_profile_text(candidate: Dict[str, Any], top_skills: List[Tuple[str, str]]) -> str:
    profile = candidate.get("profile", {})
    headline = profile.get("headline", "")
    summary = profile.get("summary", "")
    title = profile.get("current_title", "")
    skills_str = ", ".join(f"{n} ({p})" for n, p in top_skills[:15])
    career = candidate.get("career_history", [])
    desc_parts = []
    for role in career[:2]:
        d = (role.get("description") or "")[:400]
        if d:
            desc_parts.append(d)
    career_text = " ".join(desc_parts)
    return (
        f"{headline}. {summary}. Current role: {title}. "
        f"Skills: {skills_str}. {career_text}"
    ).strip()
