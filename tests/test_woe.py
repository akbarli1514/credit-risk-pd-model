import numpy as np
import pandas as pd
import pytest

from pdmodel.features import FeatureSpec
from pdmodel.woe import apply_woe, assign_interval, fit_bins, woe_iv


def test_woe_and_iv_for_a_two_bin_split():
    # 80 goods and 20 bads in the first bin, reversed in the second.
    woe_safe, iv_safe = woe_iv(80, 20, 100, 100)
    woe_risky, iv_risky = woe_iv(20, 80, 100, 100)
    assert woe_safe == pytest.approx(np.log(4))
    assert woe_risky == pytest.approx(np.log(0.25))
    assert iv_safe + iv_risky == pytest.approx(1.2 * np.log(4))

    x = np.array(["a"] * 100 + ["b"] * 100)
    y = np.array([0] * 80 + [1] * 20 + [0] * 20 + [1] * 80)
    fitted = fit_bins(
        pd.DataFrame({"group": x}),
        pd.Series(y),
        [FeatureSpec("group", "categorical")],
        min_count=10,
    )
    by_label = {item.label: item for item in fitted[0].bins}
    assert by_label["a"].woe == pytest.approx(np.log(4))
    assert by_label["b"].woe == pytest.approx(np.log(0.25))
    assert fitted[0].iv == pytest.approx(1.2 * np.log(4))


def test_interval_edges_are_right_closed():
    edges = np.array([-np.inf, 0.0, 1.0, np.inf])
    values = np.array([-0.1, 0.0, 0.5, 1.0, 2.0])
    assert assign_interval(values, edges).tolist() == [0, 0, 1, 1, 2]


def test_rare_level_merges_with_the_closest_bad_rate():
    # c is small and closer to a than to b, and a is not the adjacent level.
    a = np.array(["a"] * 500)
    b = np.array(["b"] * 500)
    c = np.array(["c"] * 20)
    y = np.array([1] * 450 + [0] * 50 + [1] * 100 + [0] * 400 + [1] * 18 + [0] * 2)
    fitted = fit_bins(
        pd.DataFrame({"group": np.concatenate([a, b, c])}),
        pd.Series(y),
        [FeatureSpec("group", "categorical")],
        min_count=100,
    )
    mapping = fitted[0].mapping
    assert mapping["a"] == mapping["c"]
    assert mapping["a"] != mapping["b"]


def test_monotone_pool_removes_a_wiggle():
    y = np.array([1] * 100 + [0] * 900 + [1] * 500 + [0] * 500 + [1] * 400 + [0] * 600)
    x = np.array([1] * 1000 + [2] * 1000 + [3] * 1000)
    fitted = fit_bins(
        pd.DataFrame({"late": x}),
        pd.Series(y),
        [FeatureSpec("late", "categorical", monotone=-1)],
        min_count=50,
    )
    mapping = fitted[0].mapping
    assert mapping[2] == mapping[3]
    assert mapping[1] != mapping[2]
    woe = {item.label: item.woe for item in fitted[0].bins}
    assert woe[mapping[1]] > woe[mapping[2]]


def test_unseen_category_is_neutral():
    frame = pd.DataFrame({"education": [1] * 200 + [2] * 200})
    y = pd.Series([0] * 150 + [1] * 50 + [0] * 80 + [1] * 120)
    fitted = fit_bins(
        frame,
        y,
        [FeatureSpec("education", "categorical", labels={1: "Graduate school", 2: "University"})],
        min_count=20,
    )
    woe, labels = apply_woe(pd.DataFrame({"education": [4]}), fitted)
    assert labels.loc[0, "education"] == "Unseen"
    assert woe.loc[0, "education"] == 0.0


def test_numeric_bins_cover_values_outside_the_training_range():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 1000)
    y = (x + rng.normal(scale=0.2, size=1000) > 0.7).astype(int)
    # Make sure both classes are present.
    y[0] = 0
    y[1] = 1
    fitted = fit_bins(
        pd.DataFrame({"utilization": x}),
        pd.Series(y),
        [FeatureSpec("utilization", "numeric", monotone=-1, max_bins=4)],
        min_count=50,
    )
    woe, labels = apply_woe(pd.DataFrame({"utilization": [-3.0, 10.0]}), fitted)
    assert woe["utilization"].notna().all()
    assert set(labels["utilization"]).isdisjoint({"Unseen"})
