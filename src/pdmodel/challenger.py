"""Gradient boosting challenger.

Same accounts and the same candidate characteristics as the scorecard.
The trees see the raw values, including a missing payment ratio where the
statement balance is not positive. This is a comparison, not the model
I would implement: it has no points scale and no reason code per bin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from pdmodel.features import MODEL_FEATURES


def design_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(MODEL_FEATURES)].astype(float)


def fit_gbm(frame: pd.DataFrame, y: pd.Series) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=200,
        min_samples_leaf=80,
        l2_regularization=0.1,
        random_state=42,
    )
    model.fit(design_matrix(frame), y.astype(int))
    if list(model.classes_) != [0, 1]:
        raise RuntimeError(f"unexpected classes {list(model.classes_)}")
    return model


def predict_pd(model: HistGradientBoostingClassifier, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(design_matrix(frame))[:, 1]
