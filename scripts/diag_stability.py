import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.embeddings import compute_semantic_fit
from src.features import load_or_build_features
from src.scoring import build_top100, score_dataframe
from src.config import FUSION_WEIGHTS
from validate_quality import weak_label_proxy


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / max(1, union)


def main():
    df = load_or_build_features("data/candidates.jsonl", force=False)
    M = compute_semantic_fit(
        df["candidate_id"].tolist(),
        df["profile_text"].tolist(),
        device="cpu",
        use_cache=True,
    )
    scored_base = score_dataframe(df, M)

    proxy = weak_label_proxy(df)
    rho, _ = spearmanr(scored_base["FinalScore"], proxy)

    base_top_df = build_top100(scored_base)
    base_top = set(base_top_df["candidate_id"].tolist())

    # Base boundary margins (FinalScore and Base_no_bonuses style).
    ranked = scored_base.sort_values(["FinalScore", "candidate_id"], ascending=[False, True], kind="mergesort")
    rank100_id = ranked.iloc[99]["candidate_id"]
    rank101_id = ranked.iloc[100]["candidate_id"]
    margin_final = float(ranked.iloc[99]["FinalScore"] - ranked.iloc[100]["FinalScore"])

    # How sensitive stability is to weight perturbations.
    keys = list(FUSION_WEIGHTS.keys())  # ['S','R','M','E','Ed','Qmix']
    rng = np.random.default_rng(42)
    N = 25

    top_sets = []
    jaccs = []
    flip_counts = {cid: 0 for cid in base_top}
    enter_counts = {}

    components = scored_base[["S", "R", "M", "E", "Ed", "Qmix"]].copy()

    for i in range(N):
        factors = rng.uniform(-0.2, 0.2, size=len(keys))
        w_prime = {k: float(FUSION_WEIGHTS[k] * (1.0 + f)) for k, f in zip(keys, factors)}
        s = sum(w_prime.values())
        w_prime = {k: v / s for k, v in w_prime.items()}

        Base_no_bonuses = (
            w_prime["S"] * components["S"]
            + w_prime["R"] * components["R"]
            + w_prime["M"] * components["M"]
            + w_prime["E"] * components["E"]
            + w_prime["Ed"] * components["Ed"]
            + w_prime["Qmix"] * components["Qmix"]
        )
        Base_no_bonuses = Base_no_bonuses.clip(0.0, 1.0)
        Final_prime = Base_no_bonuses * scored_base["G"] * scored_base["B"] * scored_base["A"]

        scored = scored_base.copy()
        scored["FinalScore_tmp"] = Final_prime
        scored = scored.sort_values(["FinalScore_tmp", "candidate_id"], ascending=[False, True], kind="mergesort")
        top = scored.head(100)["candidate_id"].tolist()
        top_set = set(top)
        top_sets.append(top_set)
        j = jaccard(base_top, top_set)
        jaccs.append(j)

        for cid in base_top:
            if cid in top_set:
                flip_counts[cid] += 1

        for cid in top_set - base_top:
            enter_counts[cid] = enter_counts.get(cid, 0) + 1

    avg_jacc = float(np.mean(jaccs))

    # Candidates most responsible for instability: those that frequently leave or enter.
    leaving = sorted([(cid, N - flip_counts[cid]) for cid in base_top], key=lambda x: x[1], reverse=True)
    entering = sorted(list(enter_counts.items()), key=lambda x: x[1], reverse=True)[:20]

    # Summarize component means for leaving/entering.
    def mean_components(cids):
        if not cids:
            return {}
        sub = scored_base[scored_base["candidate_id"].isin(cids)][["S", "R", "M", "E", "Ed", "Qmix", "A", "B", "G"]]
        return sub.mean(numeric_only=True).to_dict()

    leaving_cids = [cid for cid, cnt in leaving[:25]]
    leaving_means = mean_components(leaving_cids)

    enter_means = {}
    if entering:
        enter_cids = [cid for cid, _ in entering]
        enter_means = mean_components(enter_cids)

    # Proxy alignment across components already handled elsewhere; we focus here on volatility drivers.
    lines = []
    lines.append("# optimization_diagnosis.md\n\n")
    lines.append(f"- Current weak-supervision Spearman (FinalScore vs proxy): **{rho:.6f}**\n")
    lines.append(f"- Current stability Jaccard (mean over {N} weight-perturb runs vs base top-100): **{avg_jacc:.3f}**\n")
    lines.append(f"- Boundary margin at ranks 100 vs 101 (FinalScore difference): **{margin_final:.6f}**\n")
    lines.append("\n## Ranking volatility analysis\n")
    lines.append(f"- Average Jaccard over {N} runs: `{avg_jacc:.3f}`\n")
    lines.append("- Lowest Jaccard run: `{:.3f}`\n".format(min(jaccs)))
    lines.append("\n### Frequent top-100 leavers\n")
    lines.append("Top 10 base-top candidates by (leaves count):\n")
    lines.append(" | candidate_id | leaves |\n |---|---|\n")
    for cid, leaves_cnt in leaving[:10]:
        lines.append(f" | {cid} | {leaves_cnt} |\n")

    lines.append("\n### Frequent top-100 entrants\n")
    lines.append("Top entrants by (enter count across runs) among non-base candidates:\n")
    lines.append(" | candidate_id | enters |\n |---|---|\n")
    for cid, cnt in entering[:10]:
        lines.append(f" | {cid} | {cnt} |\n")

    lines.append("\n## Feature sensitivity (component means)\n")
    lines.append("- Mean components for the top 25 base-top leavers:\n")
    for k, v in leaving_means.items():
        lines.append(f"  - {k}: {v:.4f}\n")
    if enter_means:
        lines.append("- Mean components for top 20 entrants:\n")
        for k, v in enter_means.items():
            lines.append(f"  - {k}: {v:.4f}\n")

    lines.append("\n## Root-cause hypothesis (actionable)\n")
    lines.append("- Stability failure is consistent with **small score margins** near the top-100 boundary and **high reliance on moderately-correlated components** (notably `M` and `E/Ed/Qmix`) such that ±20% weight perturbations reshuffle many boundary candidates.\n")
    lines.append("- Spearman failure is consistent with **low proxy alignment** of `E` (spearman ~0.168) and `Ed` (near-zero) and mediocre alignment of `M` (~0.402), meaning the model assigns too much weight to components that do not track the weak label proxy.\n")
    lines.append("- Small, allowed fixes: (1) reduce fusion weights for `M/E/Ed/Qmix` and increase for `S/R`; (2) reweight the bounded multipliers `A/B` so `A` focuses more on `saved_by_recruiters_30d` and `search_appearance_30d` (proxy-aligned) and `B` is narrowed to reduce noise from response/interview.\n")

    out = Path("optimization_diagnosis.md")
    out.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

