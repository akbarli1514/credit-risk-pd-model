"""Illustrative internal grades.

These are fixed PD bands for this exercise. They are not a rating-agency
scale and they are not a capital master scale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Upper bound of predicted PD, inclusive. Grade 1 is the safest.
GRADE_UPPER = (
    (1, 0.02),
    (2, 0.05),
    (3, 0.10),
    (4, 0.15),
    (5, 0.22),
    (6, 0.35),
    (7, 0.50),
    (8, 1.00),
)


def assign_grade(pd_values: np.ndarray | pd.Series) -> np.ndarray:
    values = np.asarray(pd_values, dtype=float)
    grades = np.full(values.shape, GRADE_UPPER[-1][0], dtype=int)
    assigned = np.zeros(values.shape, dtype=bool)
    for grade, upper in GRADE_UPPER:
        take = ~assigned & (values <= upper)
        grades[take] = grade
        assigned[take] = True
    if not assigned.all():
        raise ValueError("PD values fell outside the grade bounds")
    return grades


def grade_table(y: pd.Series, pd_hat: pd.Series) -> pd.DataFrame:
    grades = assign_grade(pd_hat)
    frame = pd.DataFrame({"grade": grades, "y": np.asarray(y), "pd": np.asarray(pd_hat)})
    rows = []
    n_total = len(frame)
    for grade, _upper in GRADE_UPPER:
        part = frame.loc[frame["grade"] == grade]
        n = int(len(part))
        rows.append(
            {
                "grade": grade,
                "pd_upper": _upper,
                "n": n,
                "share": n / n_total if n_total else np.nan,
                "mean_pd": float(part["pd"].mean()) if n else np.nan,
                "default_rate": float(part["y"].mean()) if n else np.nan,
            }
        )
    return pd.DataFrame(rows)
