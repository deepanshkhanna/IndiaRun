"""Basic import tests."""

from src.config import FUND, ML_TITLES, FUSION_WEIGHTS
from src.skills import compute_skill_features


def test_fundamentals_tier():
    skills = [{"name": "Python", "proficiency": "expert", "endorsements": 10, "duration_months": 24}]
    feats = compute_skill_features(skills, {})
    assert feats["fundamentals_count"] == 1
    assert feats["S"] > 0


def test_fusion_weights_sum():
    assert abs(sum(FUSION_WEIGHTS.values()) - 1.0) < 1e-9
