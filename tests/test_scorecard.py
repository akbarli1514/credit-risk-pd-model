import numpy as np
import pandas as pd
import pytest

from pdmodel.features import FeatureSpec
from pdmodel.scorecard import (
    drop_correlated,
    drop_low_iv,
    fit_scorecard,
    integer_score,
    pd_from_score,
    scaling,
    scorecard_table,
    unrounded_score,
)
from pdmodel.woe import Bin, FeatureBins, apply_woe, fit_bins


def test_scaling_anchors():
    factor, offset = scaling()

    def score_at_odds(odds: float) -> float:
        return offset + factor * np.log(odds)

    assert score_at_odds(50) == pytest.approx(600)
    assert score_at_odds(100) == pytest.approx(620)
    assert factor == pytest.approx(20 / np.log(2))


def test_low_iv_and_correlation_screens():
    def _bin(label: str) -> Bin:
        return Bin(label=label, woe=0.1, n=100, n_bad=20, n_good=80, iv_component=0.01)

    high = FeatureBins("repay_status", "categorical", iv=0.40, bins=[_bin("a"), _bin("b")])
    low = FeatureBins("age", "numeric", iv=0.01, bins=[_bin("a"), _bin("b")])
    single = FeatureBins("limit_bal", "numeric", iv=0.30, bins=[_bin("only")])
    kept, dropped = drop_low_iv([low, high, single], 0.02)
    assert kept == ["repay_status"]
    assert {item["feature"] for item in dropped} == {"age", "limit_bal"}

    woe = pd.DataFrame(
        {
            "a": [0.1, 0.2, 0.3, 0.4, 0.5],
            "b": [0.1, 0.2, 0.3, 0.4, 0.5],
            "c": [0.5, 0.1, -0.4, 0.2, -0.1],
        }
    )
    kept, dropped = drop_correlated(woe, ["a", "b", "c"], {"a": 0.5, "b": 0.4, "c": 0.3})
    assert "a" in kept
    assert "b" not in kept
    assert dropped[0]["feature"] == "b"
    assert dropped[0]["with"] == "a"


def test_wrong_sign_is_dropped():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.binomial(1, 0.3, n)
    right = np.where(y == 1, rng.normal(-0.7, 0.35, n), rng.normal(0.5, 0.35, n))
    wrong = np.where(y == 1, rng.normal(0.6, 0.35, n), rng.normal(-0.3, 0.35, n))
    frame = pd.DataFrame({"right": right, "wrong": wrong})
    _result, kept, notes = fit_scorecard(frame, pd.Series(y), ["wrong", "right"])
    assert kept == ["right"]
    assert notes[0]["feature"] == "wrong"
    assert notes[0]["reason"] == "wrong_sign"


def test_score_pd_matches_the_logistic_regression():
    rng = np.random.default_rng(1)
    n = 8000
    utilization = rng.uniform(0, 1.5, n)
    status = rng.integers(-2, 4, n)
    logit = -2.4 + 2.2 * utilization + 0.55 * np.maximum(status, 0)
    probability = 1 / (1 + np.exp(-logit))
    y = pd.Series(rng.binomial(1, probability))
    frame = pd.DataFrame({"utilization": utilization, "repay_status": status})
    specs = [
        FeatureSpec("utilization", "numeric", monotone=-1, max_bins=4),
        FeatureSpec("repay_status", "categorical", monotone=0),
    ]
    fitted = fit_bins(frame, y, specs, min_count=80)
    woe, labels = apply_woe(frame, fitted)
    features = [item.feature for item in fitted]
    result, features, _notes = fit_scorecard(woe, y, features)
    scored = unrounded_score(result, woe)
    assert np.allclose(scored["pd"], pd_from_score(scored["score"]), atol=1e-10)
    assert np.corrcoef(scored["score"], scored["pd"])[0, 1] < -0.99

    table, points, base_points = scorecard_table(result, fitted)
    points_score = integer_score(labels, points, base_points, features)
    # Rounding moves the score by a point or two. The order should not change.
    assert np.corrcoef(points_score, scored["score"])[0, 1] > 0.999

    for name in features:
        part = table.loc[table["feature"] == name]
        # Coefficient on WoE is negative, so a safer bin has more points.
        assert np.corrcoef(part["woe"], part["points_unrounded"])[0, 1] > 0.999
        assert float(result.params[name]) < 0
