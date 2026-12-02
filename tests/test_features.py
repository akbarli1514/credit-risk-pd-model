import math

import pandas as pd

from pdmodel.features import MODEL_FEATURES, prepare


def test_prepare_groups_codes_and_caps_ratios():
    raw = pd.DataFrame(
        {
            "LIMIT_BAL": [10000, 20000],
            "SEX": [1, 2],
            "EDUCATION": [6, 1],
            "MARRIAGE": [0, 2],
            "AGE": [25, 40],
            "PAY_0": [8, -1],
            "PAY_2": [1, 0],
            "PAY_3": [2, -1],
            "PAY_4": [0, 0],
            "PAY_5": [-1, 0],
            "PAY_6": [0, 1],
            "BILL_AMT1": [30000, 0],
            "PAY_AMT1": [1000, 500],
            "default payment next month": [1, 0],
        }
    )
    out = prepare(raw)
    assert "sex" not in out.columns
    assert set(MODEL_FEATURES).issubset(out.columns)
    assert out.loc[0, "education"] == 2
    assert out.loc[0, "marriage"] == 3
    assert out.loc[0, "repay_status"] == 3
    assert out.loc[0, "prior_late"] == 2
    assert out.loc[1, "prior_late"] == 1
    assert out.loc[0, "utilization"] == 2.0
    assert out.loc[0, "pay_ratio"] == 1000 / 30000
    assert math.isnan(out.loc[1, "pay_ratio"])
    assert out.loc[1, "repay_status"] == -1


def test_payment_ratio_is_capped():
    raw = pd.DataFrame(
        {
            "LIMIT_BAL": [10000],
            "EDUCATION": [1],
            "MARRIAGE": [1],
            "AGE": [30],
            "PAY_0": [0],
            "PAY_2": [0],
            "PAY_3": [0],
            "PAY_4": [0],
            "PAY_5": [0],
            "PAY_6": [0],
            "BILL_AMT1": [100],
            "PAY_AMT1": [5000],
            "default payment next month": [0],
        }
    )
    out = prepare(raw)
    assert out.loc[0, "pay_ratio"] == 2.0
