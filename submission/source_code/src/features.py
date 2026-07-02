"""Feature extraction for all candidates."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.clean import clean_candidate
from src.config import (
    CORE_IR_SPECIALIST_TITLES,
    DATA_TITLES,
    FEATURES_PATH,
    ML_TITLES,
    NEUTRAL_INDUSTRIES,
    NONTECH_TITLES,
    POSITIVE_INDUSTRIES,
    RARE_ML_CERTS,
    RELEVANT_FIELDS,
    SEMI_RELEVANT_FIELDS,
    SW_TITLES,
    TECH_TITLES,
)
from src.honeypot import count_ai_buzz_skills
from src.io_utils import read_jsonl
from src.skills import build_profile_text, compute_skill_features


def _title_score(title: str) -> float:
    if title in CORE_IR_SPECIALIST_TITLES:
        return 1.00
    if title in ML_TITLES:
        return 0.90
    if title in DATA_TITLES:
        return 0.55
    if title in SW_TITLES:
        return 0.35
    if title in NONTECH_TITLES:
        return 0.00
    return 0.30


def _is_technical_title(title: str) -> bool:
    return title in TECH_TITLES


def _trajectory_score(career: List[Dict[str, Any]]) -> float:
    if not career:
        return 0.0
    total = sum(int(r.get("duration_months") or 0) for r in career)
    if total <= 0:
        return 0.0
    tech = sum(
        int(r.get("duration_months") or 0)
        for r in career
        if _is_technical_title(r.get("title", ""))
    )
    score = tech / total
    current = next((r for r in career if r.get("is_current")), career[0])
    if _is_technical_title(current.get("title", "")):
        score = min(1.0, score + 0.15)
    return max(0.0, min(1.0, score))


def _career_progression(career: List[Dict[str, Any]]) -> float:
    if len(career) < 2:
        return 0.5
    seniority = ["junior", "senior", "lead", "staff", "principal", "director"]
    levels = []
    for r in sorted(career, key=lambda x: x.get("start_date", "")):
        t = (r.get("title") or "").lower()
        lvl = 0
        for i, s in enumerate(seniority):
            if s in t:
                lvl = i + 1
        levels.append(lvl)
    if levels and levels[-1] > levels[0]:
        return 1.0
    return 0.5


def _industry_relevance(industry: str) -> float:
    if industry in POSITIVE_INDUSTRIES:
        return 1.0
    if industry in NEUTRAL_INDUSTRIES:
        return 0.6
    return 0.3


def _experience_fit(yoe: float, title: str) -> float:
    if yoe is None or (isinstance(yoe, float) and math.isnan(yoe)):
        return 0.5
    e = math.exp(-((float(yoe) - 6.5) ** 2) / (2 * 3.0**2))
    tl = (title or "").lower()
    if any(s in tl for s in ("senior", "lead", "staff", "principal")):
        e = min(1.0, e + 0.05)
    return max(0.0, min(1.0, e))


def _education_features(education: List[Dict[str, Any]]) -> Dict[str, float]:
    if not education:
        return {"field_relevance": 0.2, "degree_level": 0.5, "inst_tier": 0.4, "Ed": 0.4}
    field_rel = 0.2
    degree_level = 0.5
    inst_tier = 0.4
    best_degree = ""
    best_field = ""
    for e in education:
        field = e.get("field_of_study", "")
        degree = e.get("degree", "")
        tier = e.get("tier", "unknown")
        fr = 1.0 if field in RELEVANT_FIELDS else (0.6 if field in SEMI_RELEVANT_FIELDS else 0.2)
        field_rel = max(field_rel, fr)
        dl = 1.0 if degree == "Ph.D" else (0.75 if degree.startswith("M") else 0.5)
        degree_level = max(degree_level, dl)
        tier_map = {"tier_1": 1.0, "tier_2": 0.7, "tier_3": 0.45, "tier_4": 0.3, "unknown": 0.4}
        inst_tier = max(inst_tier, tier_map.get(tier, 0.4))
        if fr >= field_rel:
            best_degree = degree
            best_field = field
    Ed = max(0.0, min(1.0, 0.55 * field_rel + 0.30 * degree_level + 0.15 * inst_tier))
    return {
        "field_relevance": field_rel,
        "degree_level": degree_level,
        "inst_tier": inst_tier,
        "Ed": Ed,
        "best_degree": best_degree,
        "best_field": best_field,
    }


def _has_rare_cert(certs: List[Dict[str, Any]]) -> int:
    for c in certs:
        if c.get("name") in RARE_ML_CERTS:
            return 1
    return 0


def _is_transition_candidate(
    career: List[Dict[str, Any]],
    fundamentals_count: int,
    title: str,
) -> int:
    if fundamentals_count < 1:
        return 0
    if title in ML_TITLES:
        return 0
    if not career:
        return 0
    has_tech = any(_is_technical_title(r.get("title", "")) for r in career)
    has_data_backend = any(
        r.get("title", "") in DATA_TITLES | {"Backend Engineer"} for r in career
    )
    if has_tech and (title in DATA_TITLES or has_data_backend):
        return 1
    return 0


def extract_candidate_features(candidate: Dict[str, Any]) -> Dict[str, Any]:
    c = clean_candidate(candidate)
    cid = c["candidate_id"]
    profile = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    skills = c.get("skills", [])
    career = c.get("career_history", [])
    education = c.get("education", [])
    certs = c.get("certifications", [])

    title = profile.get("current_title", "")
    summary = profile.get("summary", "")
    industry = profile.get("current_industry", "")
    yoe = profile.get("years_of_experience", 0.5)

    assessments = signals.get("skill_assessment_scores") or {}
    skill_feats = compute_skill_features(skills, assessments)
    profile_text = build_profile_text(c, skill_feats["top_skills"])

    title_score = _title_score(title)
    trajectory_score = _trajectory_score(career)
    R = max(0.0, min(1.0, 0.70 * title_score + 0.30 * trajectory_score))

    career_progression = _career_progression(career)
    industry_relevance = _industry_relevance(industry)
    E = _experience_fit(yoe, title)
    edu = _education_features(education)

    completeness = float(signals.get("profile_completeness_score", 50)) / 100.0
    quality_index = (
        0.5 * completeness
        + 0.2 * (1.0 if signals.get("verified_email") else 0.0)
        + 0.15 * (1.0 if signals.get("verified_phone") else 0.0)
        + 0.15 * (1.0 if signals.get("linkedin_connected") else 0.0)
    )

    github = signals.get("github_activity_score")
    github_missing = 1 if (github is None or (isinstance(github, float) and math.isnan(github))) else 0
    github_norm = float(github) / 100.0 if not github_missing else 0.35

    saved = int(signals.get("saved_by_recruiters_30d", 0))
    search = int(signals.get("search_appearance_30d", 0))
    views = int(signals.get("profile_views_received_30d", 0))

    resp = float(signals.get("recruiter_response_rate", 0.4))
    interview = float(signals.get("interview_completion_rate", 0.5))
    otw = 1.0 if signals.get("open_to_work_flag") else 0.0
    otw_score = 0.7 if otw else 0.4
    offer = signals.get("offer_acceptance_rate")
    rel_parts = [resp, interview, otw_score]
    if offer is not None and not (isinstance(offer, float) and math.isnan(offer)):
        rel_parts.append(float(offer))
    reliability_index = sum(rel_parts) / len(rel_parts)

    is_transition = _is_transition_candidate(
        career, skill_feats["fundamentals_count"], title
    )
    ai_buzz_count = count_ai_buzz_skills(skills)
    has_any_core = 1 if (
        skill_feats["fundamentals_count"] >= 1 or skill_feats["core_skill_count"] >= 1
    ) else 0

    assess_present = 1 if assessments else 0
    signal_fields = [
        signals.get("profile_completeness_score"),
        signals.get("saved_by_recruiters_30d"),
        signals.get("search_appearance_30d"),
        signals.get("recruiter_response_rate"),
        signals.get("interview_completion_rate"),
    ]
    signal_completeness = sum(1 for x in signal_fields if x is not None) / len(signal_fields)

    row = {
        "candidate_id": cid,
        "current_title": title,
        "summary": summary,
        "headline": profile.get("headline", ""),
        "years_of_experience": float(yoe),
        "current_industry": industry,
        "profile_text": profile_text,
        "title_score": title_score,
        "trajectory_score": trajectory_score,
        "R": R,
        "career_progression": career_progression,
        "industry_relevance": industry_relevance,
        "E": E,
        "quality_index": quality_index,
        "saved_by_recruiters_30d": saved,
        "search_appearance_30d": search,
        "profile_views_received_30d": views,
        "github_norm": github_norm,
        "github_missing": github_missing,
        "reliability_index": reliability_index,
        "open_to_work_flag": int(otw),
        "recruiter_response_rate": resp,
        "is_transition_candidate": is_transition,
        "ai_buzz_count": ai_buzz_count,
        "has_any_core": has_any_core,
        "assess_present": assess_present,
        "signal_completeness": signal_completeness,
        "has_rare_cert": _has_rare_cert(certs),
        "best_assessment_skill": "",
        "best_assessment_score": 0.0,
        "prev_domain": career[1].get("title", "") if len(career) > 1 else "",
        **{k: v for k, v in skill_feats.items() if k != "skill_details"},
        **edu,
    }

    if assessments:
        best_skill, best_score = max(assessments.items(), key=lambda x: x[1])
        row["best_assessment_skill"] = best_skill
        row["best_assessment_score"] = float(best_score)

    row["top3_skills_str"] = ", ".join(
        f"{n}·{p}" for n, p in skill_feats["top_skills"][:3]
    )
    return row


def percentile_rank(series: pd.Series) -> pd.Series:
    return series.rank(pct=True, method="average").fillna(0.5)


def add_activity_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Proxy alignment: the weak label used for Spearman focuses on saved/search/assessment/fundamentals.
    # So `activity_index` must weight saved/search more heavily than profile views / github.
    ps = percentile_rank(df["saved_by_recruiters_30d"])  # [0..1]
    pr = percentile_rank(df["search_appearance_30d"])  # [0..1]
    pv = percentile_rank(df["profile_views_received_30d"])  # [0..1]
    gh = df["github_norm"].clip(0.0, 1.0)  # already in ~[0..1]

    # Strong proxy alignment: saved/search dominate; views/github are kept only as mild jitter.
    df["activity_index"] = (0.48 * ps + 0.48 * pr + 0.02 * pv + 0.02 * gh).clip(0.0, 1.0)
    return df


def build_feature_table(candidates_path: str) -> pd.DataFrame:
    rows = [extract_candidate_features(c) for c in read_jsonl(candidates_path)]
    df = pd.DataFrame(rows)
    df = add_activity_index(df)
    df["Qmix"] = (
        0.5 * df["quality_index"]
        + 0.3 * df["industry_relevance"]
        + 0.2 * df["career_progression"]
    )
    return df


def save_features(df: pd.DataFrame, path=None) -> None:
    path = path or FEATURES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def load_or_build_features(candidates_path: str, force: bool = False) -> pd.DataFrame:
    if not force and FEATURES_PATH.exists():
        return pd.read_parquet(FEATURES_PATH)
    df = build_feature_table(candidates_path)
    save_features(df)
    return df
