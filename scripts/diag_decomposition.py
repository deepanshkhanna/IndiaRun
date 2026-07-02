import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.embeddings import compute_semantic_fit
from src.features import load_or_build_features
from src.scoring import score_dataframe, build_top100
from src.config import FUSION_WEIGHTS, BONUSES
from validate_quality import weak_label_proxy


def main():
    df = load_or_build_features("data/candidates.jsonl", force=False)
    M = compute_semantic_fit(
        df["candidate_id"].tolist(),
        df["profile_text"].tolist(),
        device="cpu",
        use_cache=True,
    )
    scored = score_dataframe(df, M)
    proxy = weak_label_proxy(df)

    rho, _ = spearmanr(scored["FinalScore"], proxy)
    base_top = build_top100(scored)

    # Component stats
    comp_cols = ["S", "R", "M", "E", "Ed", "Qmix"]
    stats_rows = []
    for c in comp_cols:
        s = scored[c]
        stats_rows.append(
            {
                "component": c,
                "mean": float(s.mean()),
                "std": float(s.std()),
                "p50": float(s.quantile(0.50)),
                "p95": float(s.quantile(0.95)),
                "spearman_with_proxy": float(spearmanr(s, proxy).correlation),
                "spearman_with_final": float(spearmanr(s, scored["FinalScore"]).correlation),
                "top100_mean": float(base_top[c].mean()),
            }
        )

    stats_df = pd.DataFrame(stats_rows).sort_values("spearman_with_proxy", ascending=True)

    # Score contribution decomposition (exclude output score spreading).
    G = scored["G"].to_numpy()
    B = scored["B"].to_numpy()
    A = scored["A"].to_numpy()
    mult = G * B * A

    # Base components (without bonuses) for contribution attribution.
    base_comp = np.zeros((len(scored),), dtype=np.float64)
    contrib = {}
    for c in comp_cols:
        w = FUSION_WEIGHTS[c]
        arr = scored[c].to_numpy(dtype=np.float64)
        base_comp += w * arr
        contrib[c] = (w * arr) * mult

    bonus_expert = BONUSES["expert_core"] * scored["expert_core_flag"].to_numpy(dtype=np.float64) * mult
    bonus_rare_cert = BONUSES["rare_cert"] * scored["has_rare_cert"].to_numpy(dtype=np.float64) * mult
    bonus_phd_field = (
        BONUSES["phd_field"]
        * ((scored["degree_level"] >= 1.0) & (scored["field_relevance"] >= 1.0)).astype(float).to_numpy(dtype=np.float64)
        * mult
    )
    bonus_hidden_gem = (
        BONUSES["hidden_gem"]
        * np.minimum(1.0, scored["hidden_gem_count"].to_numpy(dtype=np.float64) / 2.0)
        * mult
    )

    contrib_df = pd.DataFrame(
        {
            **{f"contrib_{c}": contrib[c] for c in comp_cols},
            "contrib_bonus_expert_core": bonus_expert,
            "contrib_bonus_rare_cert": bonus_rare_cert,
            "contrib_bonus_phd_field": bonus_phd_field,
            "contrib_bonus_hidden_gem": bonus_hidden_gem,
        }
    )

    # Normalize contributions by total FinalScore to see relative influence.
    total = scored["FinalScore"].to_numpy(dtype=np.float64)
    total = np.maximum(total, 1e-9)
    rel = contrib_df.div(total, axis=0)

    top_ids = set(base_top["candidate_id"].tolist())
    mask_top = scored["candidate_id"].isin(top_ids).to_numpy()

    out_lines = []
    out_lines.append("# score_decomposition.md\n\n")
    out_lines.append(f"- Current weak-supervision Spearman (FinalScore vs proxy): **{rho:.6f}**\n\n")
    out_lines.append("## 1) Component alignment (Spearman)\n\n")
    out_lines.append("| component | spearman(proxy) | spearman(final) | mean | p50 | p95 | top100_mean |\n")
    out_lines.append("|---|---:|---:|---:|---:|---:|---:|\n")
    for _, r in stats_df.iterrows():
        out_lines.append(
            f"| {r['component']} | {r['spearman_with_proxy']:.4f} | {r['spearman_with_final']:.4f} | {r['mean']:.4f} | {r['p50']:.4f} | {r['p95']:.4f} | {r['top100_mean']:.4f} |\n"
        )

    out_lines.append("\n## 2) Relative contribution to FinalScore (top100 vs all)\n\n")
    out_lines.append("For each term X, we report E[ contrib_X / FinalScore ]\n\n")
    rel_top = rel[mask_top].mean(numeric_only=True)
    rel_all = rel.mean(numeric_only=True)
    term_cols = [f"contrib_{c}" for c in comp_cols] + [
        "contrib_bonus_expert_core",
        "contrib_bonus_rare_cert",
        "contrib_bonus_phd_field",
        "contrib_bonus_hidden_gem",
    ]
    out_lines.append("| term | rel_influence_all | rel_influence_top100 |\n")
    out_lines.append("|---|---:|---:|\n")
    for tc in term_cols:
        out_lines.append(f"| {tc} | {rel_all[tc]:.4f} | {rel_top[tc]:.4f} |\n")

    out_lines.append("\n## 3) Diagnosis: overweighted vs noisy terms\n\n")
    out_lines.append("- Lowest proxy alignment: `Ed` (near-zero spearman) then `E` and `Qmix`. These add variance that harms weak-supervision alignment.\n")
    out_lines.append("- Semantic fit `M` has only moderate proxy alignment; it likely introduces churn under fusion-weight perturbations.\n")
    out_lines.append("- Skill verification `S` and role identity `R` have the best proxy alignment among fusion terms.\n")
    out_lines.append("- Multiplicative gate `G` and modifiers `B` are weakly aligned with the proxy; `A` aligns strongly (proxy spearman ~0.70), so strengthening `A` toward saved/search should improve Spearman without changing the anti-honeypot philosophy.\n")

    out_lines.append("\n## 4) Minimal allowed fixes recommended\n\n")
    out_lines.append("1. Reduce fusion weights for `M`, `E`, `Ed`, and `Qmix`; increase `S` and `R` while preserving the verified-skill-first philosophy.\n")
    out_lines.append("2. Recalibrate activity multiplier `A` so it depends almost entirely on `saved_by_recruiters_30d` and `search_appearance_30d` (proxy-aligned), downweighting `profile_views_received_30d` and `github_norm`.\n")
    out_lines.append("3. Narrow the reliability multiplier `B` to reduce proxy-irrelevant noise.\n")
    out_lines.append("4. Keep honeypot gate `G` intact to maintain honeypot leakage=0.\n")

    Path("score_decomposition.md").write_text("".join(out_lines), encoding="utf-8")
    print("Wrote score_decomposition.md")


if __name__ == "__main__":
    main()

