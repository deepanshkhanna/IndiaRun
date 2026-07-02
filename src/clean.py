"""Cleaning and normalization."""

from __future__ import annotations

import math
import unicodedata
from typing import Any, Dict, Optional


def normalize_text(text: Optional[str]) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    return text.replace("\u2014", "-").replace("\u2013", "-").strip()


def clean_signals(signals: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(signals)
    if out.get("github_activity_score") == -1:
        out["github_activity_score"] = math.nan
    if out.get("offer_acceptance_rate") == -1:
        out["offer_acceptance_rate"] = math.nan
    return out


def clean_candidate(candidate: Dict[str, Any]) -> Dict[str, Any]:
    c = dict(candidate)
    profile = dict(c.get("profile", {}))
    profile["headline"] = normalize_text(profile.get("headline"))
    profile["summary"] = normalize_text(profile.get("summary"))
    profile["current_title"] = normalize_text(profile.get("current_title"))
    profile["current_industry"] = normalize_text(profile.get("current_industry"))
    c["profile"] = profile

    career = []
    for role in c.get("career_history", []):
        r = dict(role)
        r["title"] = normalize_text(r.get("title"))
        r["description"] = normalize_text(r.get("description"))
        career.append(r)
    c["career_history"] = career

    if "redrob_signals" in c:
        c["redrob_signals"] = clean_signals(c["redrob_signals"])
    return c
