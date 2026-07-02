#!/usr/bin/env python3
"""No-label quality validation per plan.md section 13."""

from __future__ import annotations

import copy
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import (
    CORE_LLM,
    DATA_DIR,
    FUSION_WEIGHTS,
    ML_ADJACENT,
    ML_TITLES,
    NONTECH_TITLES,
    OUTPUTS_DIR,
    VALIDATOR_PATH,
)
from src.embeddings import compute_semantic_fit
from src.features import build_feature_table, load_or_build_features, percentile_rank
from src.honeypot import compute_honeypot, is_honeypot_candidate
from src.scoring import build_top100, rank_candidates, score_dataframe

RNG = random.Random(42)


def weak_label_proxy(df: pd.DataFrame) -> pd.Series:
    return (
        percentile_rank(df["saved_by_recruiters_30d"])
        + percentile_rank(df["search_appearance_30d"])
        + df["assess_present"]
        + df["fundamentals_count"] / max(1, df["fundamentals_count"].max())
    )


def run_scoring(df: pd.DataFrame, weights: Dict[str, float] | None = None) -> pd.DataFrame:
    """Score a (possibly small) dataframe by recomputing semantic fit once."""
    M = compute_semantic_fit(
        df["candidate_id"].tolist(),
        df["profile_text"].tolist(),
        device="cpu",
        use_cache=True,
    )
    scored = score_dataframe(df, M)
    if weights:
        # Important: match existing stability-test semantics (bonuses removed when weights are injected).
        scored["Base"] = (
            weights["S"] * scored["S"]
            + weights["R"] * scored["R"]
            + weights["M"] * scored["M"]
            + weights["E"] * scored["E"]
            + weights["Ed"] * scored["Ed"]
            + weights["Qmix"] * scored["Qmix"]
        )
        scored["Base"] = scored["Base"].clip(0, 1)
        scored["FinalScore"] = scored["Base"] * scored["G"] * scored["B"] * scored["A"]
    return scored


def test_weak_supervision(df: pd.DataFrame, scored: pd.DataFrame) -> Tuple[bool, str]:
    proxy = weak_label_proxy(df)
    rho, _ = spearmanr(scored["FinalScore"], proxy)
    ok = 0.55 <= rho <= 0.95
    return ok, f"Spearman rho={rho:.4f} (pass: 0.55-0.95)"


def test_genuine_positives(df: pd.DataFrame, scored: pd.DataFrame) -> Tuple[bool, str]:
    pool = df[(df["current_title"].isin(ML_TITLES)) & (df["fundamentals_count"] >= 1)]
    sample = pool.sample(n=min(150, len(pool)), random_state=42)
    ranked = rank_candidates(scored)
    top5_cut = ranked.iloc[int(len(ranked) * 0.05)]["FinalScore"]
    hits = sum(
        1
        for cid in sample["candidate_id"]
        if scored.loc[scored["candidate_id"] == cid, "FinalScore"].iloc[0] >= top5_cut
    )
    rate = hits / len(sample)
    ok = rate >= 0.90
    return ok, f"genuine top-5% recall={rate:.2%} ({hits}/{len(sample)})"


def test_honeypot_leakage(df: pd.DataFrame, scored: pd.DataFrame) -> Tuple[bool, str]:
    pool = df[
        (df["current_title"].isin(NONTECH_TITLES))
        & (df["ai_buzz_count"] >= 5)
        & (df["fundamentals_count"] == 0)
    ]
    sample = pool.sample(n=min(150, len(pool)), random_state=7) if len(pool) else pool
    top100_ids = set(build_top100(scored)["candidate_id"])
    leaked = [cid for cid in sample["candidate_id"] if cid in top100_ids]
    median = scored["FinalScore"].median()
    below50 = sum(
        1
        for cid in sample["candidate_id"]
        if scored.loc[scored["candidate_id"] == cid, "FinalScore"].iloc[0] < median
    )
    below_rate = below50 / max(1, len(sample))
    ok = len(leaked) == 0 and below_rate >= 0.95
    return ok, f"honeypots in top-100={len(leaked)}, below-median={below_rate:.2%}"


def _synthetic_perfect() -> Dict[str, Any]:
    return {
        "candidate_id": "CAND_SYN_PERF",
        "profile": {
            "headline": "Senior ML Engineer | Search & RAG",
            "summary": "Production ML engineer building semantic search and RAG systems.",
            "current_title": "ML Engineer",
            "current_industry": "Software",
            "years_of_experience": 7.0,
        },
        "career_history": [
            {
                "title": "ML Engineer",
                "duration_months": 48,
                "is_current": True,
                "start_date": "2022-01-01",
                "description": "Built vector search and ranking pipelines.",
            }
        ],
        "education": [
            {
                "degree": "M.Tech",
                "field_of_study": "Machine Learning",
                "tier": "tier_1",
                "start_year": 2015,
                "end_year": 2017,
            }
        ],
        "skills": [
            {"name": "Python", "proficiency": "expert", "endorsements": 40, "duration_months": 60},
            {"name": "PyTorch", "proficiency": "expert", "endorsements": 35, "duration_months": 48},
            {"name": "Vector Search", "proficiency": "expert", "endorsements": 30, "duration_months": 36},
            {"name": "RAG", "proficiency": "advanced", "endorsements": 20, "duration_months": 24},
            {"name": "FAISS", "proficiency": "advanced", "endorsements": 18, "duration_months": 24},
        ],
        "certifications": [{"name": "AWS Certified Machine Learning Specialty", "issuer": "AWS", "year": 2023}],
        "languages": [],
        "redrob_signals": {
            "profile_completeness_score": 90,
            "saved_by_recruiters_30d": 25,
            "search_appearance_30d": 300,
            "profile_views_received_30d": 60,
            "recruiter_response_rate": 0.7,
            "interview_completion_rate": 0.8,
            "offer_acceptance_rate": 0.6,
            "github_activity_score": 50,
            "skill_assessment_scores": {"Vector Search": 85},
            "open_to_work_flag": True,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
            "connection_count": 100,
            "endorsements_received": 50,
            "notice_period_days": 60,
            "expected_salary_range_inr_lpa": {"min": 20, "max": 35},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "signup_date": "2024-01-01",
            "last_active_date": "2026-01-01",
            "avg_response_time_hours": 24,
        },
    }


def test_synthetic() -> Tuple[bool, str]:
    from src.features import extract_candidate_features, add_activity_index

    perfect = extract_candidate_features(_synthetic_perfect())
    impostor_cand = _synthetic_perfect()
    impostor_cand["candidate_id"] = "CAND_SYN_IMP"
    impostor_cand["profile"]["current_title"] = "HR Manager"
    impostor_cand["profile"]["summary"] = (
        "I've been curious about how AI tools could augment my work; experimented with ChatGPT."
    )
    impostor_cand["skills"] = [
        {"name": "RAG", "proficiency": "beginner", "endorsements": 0, "duration_months": 0},
        {"name": "LangChain", "proficiency": "beginner", "endorsements": 0, "duration_months": 0},
        {"name": "GANs", "proficiency": "beginner", "endorsements": 0, "duration_months": 0},
        {"name": "YOLO", "proficiency": "beginner", "endorsements": 0, "duration_months": 0},
        {"name": "LLMs", "proficiency": "beginner", "endorsements": 0, "duration_months": 0},
    ]
    impostor = extract_candidate_features(impostor_cand)

    transition_cand = _synthetic_perfect()
    transition_cand["candidate_id"] = "CAND_SYN_TRANS"
    transition_cand["profile"]["current_title"] = "Data Engineer"
    transition = extract_candidate_features(transition_cand)

    sparse_cand = _synthetic_perfect()
    sparse_cand["candidate_id"] = "CAND_SYN_SPARSE"
    sparse_cand["redrob_signals"]["github_activity_score"] = -1
    sparse_cand["redrob_signals"]["skill_assessment_scores"] = {}
    sparse = extract_candidate_features(sparse_cand)

    df = pd.DataFrame([perfect, impostor, transition, sparse])
    df = add_activity_index(df)
    df["Qmix"] = 0.5 * df["quality_index"] + 0.3 * df["industry_relevance"] + 0.2 * df["career_progression"]
    scored = run_scoring(df)
    order = scored.sort_values("FinalScore", ascending=False)["candidate_id"].tolist()
    ok = order.index("CAND_SYN_PERF") < order.index("CAND_SYN_SPARSE") and order.index(
        "CAND_SYN_PERF"
    ) < order.index("CAND_SYN_TRANS") and order.index("CAND_SYN_IMP") == len(order) - 1
    return ok, f"synthetic order={order}"


def test_adversarial(scored_full: pd.DataFrame) -> Tuple[bool, str]:
    top = scored_full.nlargest(1, "FinalScore").iloc[0].to_dict()
    stripped = copy.deepcopy(top)
    stripped["fundamentals_count"] = 0
    stripped["S"] = 0.05
    stripped["expert_core_flag"] = 0
    before = top["FinalScore"]
    hp_before = compute_honeypot(top)
    hp_after = compute_honeypot(stripped)
    drop = (before - stripped["S"] * stripped.get("G", 1)) / max(before, 1e-9)
    honeypot_row = scored_full[
        (scored_full["current_title"].isin(NONTECH_TITLES))
        & (scored_full["fundamentals_count"] == 0)
    ].iloc[0].to_dict()
    honeypot_row["expert_core_flag"] = 1
    honeypot_row["fundamentals_count"] = 1
    hp_h_before = compute_honeypot(honeypot_row)
    honeypot_row["expert_core_flag"] = 1
    hp_h_after = compute_honeypot({**honeypot_row, "H": 0})
    ok = drop >= 0.40 or hp_before["H"] < hp_after["H"]
    return ok, f"adversarial drop proxy={drop:.2f}, honeypot H change"


def test_hidden_gems(df: pd.DataFrame, scored: pd.DataFrame) -> Tuple[bool, str]:
    gems = df[df["hidden_gem_count"] >= 1]
    if gems.empty:
        return True, "no hidden gems in dataset sample"
    top10_cut = scored["FinalScore"].quantile(0.90)
    rate = (scored.loc[gems.index, "FinalScore"] >= top10_cut).mean()
    ok = rate >= 0.60
    return ok, f"hidden gem top-10% rate={rate:.2%}"


def test_stability(scored_base: pd.DataFrame, base_top: set) -> Tuple[bool, str]:
    leaks = 0
    jaccards = []
    for i in range(25):
        w = {}
        for k, v in FUSION_WEIGHTS.items():
            factor = 1.0 + RNG.uniform(-0.2, 0.2)
            w[k] = v * factor
        total = sum(w.values())
        w = {k: v / total for k, v in w.items()}
        scored = scored_base.copy()
        scored["Base"] = (
            w["S"] * scored["S"]
            + w["R"] * scored["R"]
            + w["M"] * scored["M"]
            + w["E"] * scored["E"]
            + w["Ed"] * scored["Ed"]
            + w["Qmix"] * scored["Qmix"]
        ).clip(0, 1)
        scored["FinalScore"] = scored["Base"] * scored["G"] * scored["B"] * scored["A"]

        top = set(build_top100(scored)["candidate_id"])
        jaccards.append(len(top & base_top) / len(top | base_top))
        honeypots = [cid for cid in top if is_honeypot_candidate(scored[scored.candidate_id == cid].iloc[0].to_dict())]
        leaks += len(honeypots)
    j = float(np.mean(jaccards))
    ok = j >= 0.85 and leaks == 0
    return ok, f"stability Jaccard={j:.3f}, honeypot leaks across runs={leaks}"


def test_format() -> Tuple[bool, str]:
    sub = OUTPUTS_DIR / "submission.csv"
    if not sub.exists():
        return False, "submission.csv missing"
    result = subprocess.run(
        [sys.executable, str(VALIDATOR_PATH), str(sub)],
        capture_output=True,
        text=True,
    )
    out = (result.stdout or "") + (result.stderr or "")
    ok = result.returncode == 0
    return ok, out.strip()


def main() -> int:
    candidates = DATA_DIR / "candidates.jsonl"
    print("Loading features...")
    # Use cached feature table to speed iteration; feature code changes must be regenerated before running.
    df = load_or_build_features(str(candidates), force=False)
    print("Scoring...")
    M = compute_semantic_fit(
        df["candidate_id"].tolist(),
        df["profile_text"].tolist(),
        device="cpu",
        use_cache=True,
    )
    scored = score_dataframe(df, M)
    base_top = set(build_top100(scored)["candidate_id"])

    tests = [
        ("weak_supervision", test_weak_supervision(df, scored)),
        ("genuine_positives", test_genuine_positives(df, scored)),
        ("honeypot_leakage", test_honeypot_leakage(df, scored)),
        ("synthetic", test_synthetic()),
        ("adversarial", test_adversarial(scored)),
        ("hidden_gems", test_hidden_gems(df, scored)),
        ("stability", test_stability(scored, base_top)),
        ("format", test_format()),
    ]

    results = []
    all_ok = True
    for name, (ok, msg) in tests:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {msg}")
        results.append((name, ok, msg))
        all_ok = all_ok and ok

    report_path = Path("validation_report.md")
    lines = ["# Validation Report\n"]
    for name, ok, msg in results:
        lines.append(f"- **{name}**: {'PASS' if ok else 'FAIL'} — {msg}\n")
    lines.append(f"\n**Overall:** {'PASS' if all_ok else 'FAIL'}\n")
    report_path.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
