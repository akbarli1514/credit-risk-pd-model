import numpy as np
import pandas as pd
import pytest

from pdmodel.grades import GRADE_UPPER, assign_grade
from pdmodel.metrics import (
    auc_gini,
    calibration_table,
    expected_loss,
    ks_statistic,
    population_stability,
    weighted_abs_gap,
)


def test_perfect_separation():
    y = np.array([0] * 50 + [1] * 50)
    pd_hat = np.array([0.1] * 50 + [0.9] * 50)
    auc, gini = auc_gini(y, pd_hat)
    assert auc == pytest.approx(1)
    assert gini == pytest.approx(1)
    assert ks_statistic(y, pd_hat) == pytest.approx(1)


def test_gini_is_twice_auc_minus_one():
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    pd_hat = np.array([0.2, 0.3, 0.4, 0.5, 0.55, 0.7, 0.8, 0.9])
    auc, gini = auc_gini(y, pd_hat)
    assert gini == pytest.approx(2 * auc - 1)


def test_calibration_deciles_run_from_safest_to_riskiest():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    pd_hat = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    table = calibration_table(y, pd_hat, n_bins=4)
    assert table["decile"].tolist() == [1, 2, 3, 4]
    assert table["mean_pd"].is_monotonic_increasing


def test_weighted_absolute_gap():
    table = pd.DataFrame({"n": [10, 30], "gap": [0.1, -0.3]})
    assert weighted_abs_gap(table) == pytest.approx(0.25)


def test_psi_is_zero_for_an_unchanged_score():
    reference = np.linspace(0, 1, 5000)
    psi, _table = population_stability(reference, reference)
    assert psi == pytest.approx(0, abs=1e-12)


def test_psi_rises_when_the_score_shifts():
    reference = np.linspace(0, 1, 5000)
    current = np.linspace(0.7, 1.0, 5000)
    psi, _table = population_stability(reference, current)
    assert psi > 1.0


def test_grades_follow_the_upper_bounds():
    assert assign_grade([0.02])[0] == 1
    assert assign_grade([0.020001])[0] == 2
    assert assign_grade([0.22])[0] == 5
    assert assign_grade([0.50])[0] == 7
    assert assign_grade([0.500001])[0] == 8
    assert assign_grade([1.0])[0] == 8
    assert list(GRADE_UPPER)[-1] == (8, 1.0)


def test_expected_loss_ignores_negative_exposure():
    result = expected_loss([0.2, 0.4], [100.0, -10.0], lgd=0.5)
    assert result["ead"] == pytest.approx(100)
    assert result["el"] == pytest.approx(10)
    assert result["el_per_ead"] == pytest.approx(0.1)
