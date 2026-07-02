import sys
from pathlib import Path

# Ensure repo root is on PYTHONPATH so `import src...` works.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from scipy.stats import spearmanr

from src.embeddings import compute_semantic_fit
from src.features import load_or_build_features
from src.scoring import score_dataframe
from validate_quality import weak_label_proxy


def main():
    # Load features once; semantic fit uses cached embeddings.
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
    print(f"weak_proxy_spearman rho={rho:.6f}")

    cols = [
        "FinalScore",
        "Base",
        "G",
        "B",
        "A",
        "S",
        "R",
        "M",
        "E",
        "Ed",
        "Qmix",
        "activity_index",
        "reliability_index",
        "fundamentals_count",
        "assessment_alignment",
        "assess_present",
        "saved_by_recruiters_30d",
        "search_appearance_30d",
    ]
    for c in cols:
        r = spearmanr(scored[c], proxy).correlation
        print(f"{c:22s} spearman={r:.6f}")


if __name__ == "__main__":
    main()

