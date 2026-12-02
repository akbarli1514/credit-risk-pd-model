"""Characteristics used in the scorecard.

The source file is a cross-section of existing card accounts. The behavioral
inputs are the latest repayment status, the number of earlier months past due,
statement utilization, and the payment as a fraction of the statement. Limit,
age, marriage and education are on the file as well.

Sex is not used.

Education codes 0, 5 and 6 are undocumented, and code 4 ("others") is small.
Those accounts are coded as university so they do not form a bin of their own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGET = "default"
# Positive statement balance. Used only for the expected-loss illustration.
EXPOSURE = "bill_amt1"

# Caps are part of the definition of the characteristic, not statistics
# estimated from a sample. A handful of statement balances are several
# times the limit, and a few payments are orders of magnitude above the bill.
UTILIZATION_CAP = 2.0
PAY_RATIO_CAP = 2.0

REPAY_LABELS = {
    -2: "No consumption",
    -1: "Paid duly",
    0: "Revolving",
    1: "Late 1 month",
    2: "Late 2 months",
    3: "Late 3 months or more",
}
EDUCATION_LABELS = {
    1: "Graduate school",
    2: "University",
    3: "High school",
    4: "Other",
}
MARRIAGE_LABELS = {
    1: "Married",
    2: "Single",
    3: "Other",
}
PRIOR_LATE_LABELS = {
    0: "None",
    1: "1 month",
    2: "2 months",
    3: "3 months",
    4: "4 months",
    5: "5 months",
}

PRIOR_PAY_COLUMNS = ("PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6")


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str
    monotone: int = 0
    max_bins: int = 5
    labels: dict | None = None
    missing_label: str = "Missing"


# monotone = -1 means a higher value should be a riskier bin (lower WoE).
# monotone = 0 leaves the bin order unconstrained.
FEATURE_SPECS = (
    FeatureSpec("repay_status", "categorical", monotone=0, labels=REPAY_LABELS),
    FeatureSpec(
        "prior_late",
        "categorical",
        monotone=-1,
        max_bins=6,
        labels=PRIOR_LATE_LABELS,
    ),
    FeatureSpec("utilization", "numeric", monotone=-1, max_bins=5),
    FeatureSpec(
        "pay_ratio",
        "numeric",
        monotone=0,
        max_bins=5,
        missing_label="No positive balance",
    ),
    FeatureSpec("limit_bal", "numeric", monotone=0, max_bins=5),
    FeatureSpec("age", "numeric", monotone=0, max_bins=5),
    FeatureSpec("education", "categorical", monotone=0, labels=EDUCATION_LABELS),
    FeatureSpec("marriage", "categorical", monotone=0, labels=MARRIAGE_LABELS),
)

MODEL_FEATURES = tuple(spec.name for spec in FEATURE_SPECS)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Build the modelling table from the UCI columns."""
    out = pd.DataFrame(index=raw.index)
    out[TARGET] = raw["default payment next month"].astype(int)

    limit = raw["LIMIT_BAL"].astype(float)
    bill = raw["BILL_AMT1"].astype(float)
    paid = raw["PAY_AMT1"].astype(float)
    out["limit_bal"] = limit
    out[EXPOSURE] = bill
    out["age"] = raw["AGE"].astype(float)

    education = raw["EDUCATION"].astype(int)
    # 1 graduate, 2 university, 3 high school. Everything else goes to university.
    out["education"] = np.where(education.isin([1, 2, 3]), education, 2).astype(int)

    marriage = raw["MARRIAGE"].astype(int)
    out["marriage"] = np.where(marriage.isin([1, 2]), marriage, 3).astype(int)

    # PAY_0 is the most recent month. Codes above 3 are sparse, so they share a bin.
    recent = raw["PAY_0"].astype(int).clip(lower=-2, upper=3)
    out["repay_status"] = recent.astype(int)

    # Earlier months only, so this does not repeat the latest status.
    prior = raw.loc[:, list(PRIOR_PAY_COLUMNS)].astype(int)
    out["prior_late"] = prior.ge(1).sum(axis=1).astype(int)

    utilization = np.where(limit > 0, bill / limit, np.nan)
    out["utilization"] = pd.Series(utilization, index=raw.index).clip(upper=UTILIZATION_CAP)

    ratio = pd.Series(np.nan, index=raw.index, dtype=float)
    positive_bill = bill > 0
    ratio.loc[positive_bill] = (paid.loc[positive_bill] / bill.loc[positive_bill]).clip(
        upper=PAY_RATIO_CAP
    )
    out["pay_ratio"] = ratio

    if out["repay_status"].isna().any() or out["prior_late"].isna().any():
        raise ValueError("repayment fields should not be missing")
    if not out[TARGET].isin([0, 1]).all():
        raise ValueError("target must be 0 or 1")
    return out
