"""Logistic scorecard on WoE characteristics.

Scaling follows the usual points-to-double-odds form. Odds here are
good:bad, so a higher score is a safer account.

    factor = PDO / ln(2)
    offset = target_score - factor * ln(target_odds)
    score  = offset - factor * logit(PD)

The logistic regression is fit on WoE, and the coefficient on a WoE
characteristic should be negative: a safer bin has a higher WoE and a
lower log-odds of default. A positive coefficient is a sign the
characteristic is fighting its own bins, usually because of overlap
with another characteristic, and I drop it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from pdmodel.woe import FeatureBins

PDO = 20.0
TARGET_SCORE = 600.0
TARGET_ODDS = 50.0  # good accounts per bad account
P_MAX = 0.05
CORR_MAX = 0.70


def scaling() -> tuple[float, float]:
    factor = PDO / np.log(2.0)
    offset = TARGET_SCORE - factor * np.log(TARGET_ODDS)
    return float(factor), float(offset)


def drop_low_iv(fitted: list[FeatureBins], minimum: float) -> tuple[list[str], list[dict]]:
    kept = []
    dropped = []
    for spec in sorted(fitted, key=lambda item: item.iv, reverse=True):
        if spec.iv >= minimum and len(spec.bins) >= 2:
            kept.append(spec.feature)
        else:
            dropped.append({"feature": spec.feature, "reason": "low_iv", "iv": spec.iv})
    return kept, dropped


def drop_correlated(
    woe: pd.DataFrame,
    features: list[str],
    iv: dict[str, float],
    threshold: float = CORR_MAX,
) -> tuple[list[str], list[dict]]:
    """Greedy screen. Higher IV is kept when two WoE columns move together."""
    ordered = sorted(features, key=lambda name: iv[name], reverse=True)
    kept: list[str] = []
    dropped = []
    for name in ordered:
        correlations = {other: float(woe[name].corr(woe[other])) for other in kept}
        if correlations:
            other = max(correlations, key=lambda key: abs(correlations[key]))
            rho = correlations[other]
            if abs(rho) >= threshold:
                dropped.append(
                    {
                        "feature": name,
                        "reason": "correlated",
                        "with": other,
                        "correlation": rho,
                        "iv": iv[name],
                    }
                )
                continue
        kept.append(name)
    return kept, dropped


def _design(woe: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    design = sm.add_constant(woe.loc[:, features].astype(float), has_constant="add")
    return design.loc[:, ["const", *features]]


def fit_logit(woe: pd.DataFrame, y: pd.Series, features: list[str]):
    if not features:
        raise ValueError("logistic regression needs at least one characteristic")
    model = sm.Logit(y.astype(float), _design(woe, features))
    result = model.fit(disp=False, maxiter=100)
    if not bool(result.mle_retvals.get("converged", False)):
        raise RuntimeError("logistic regression did not converge")
    return result


def fit_scorecard(woe: pd.DataFrame, y: pd.Series, features: list[str]):
    """Refit until every remaining coefficient is negative and significant."""
    current = list(features)
    notes: list[dict] = []
    result = None
    while current:
        result = fit_logit(woe, y, current)
        keep = []
        step = []
        for name in current:
            coefficient = float(result.params[name])
            p_value = float(result.pvalues[name])
            # A coefficient that is only noise is not a wrong-way driver.
            # Wrong sign means a significant coefficient that fights the WoE.
            if p_value > P_MAX:
                step.append(
                    {
                        "feature": name,
                        "reason": "not_significant",
                        "coefficient": coefficient,
                        "p_value": p_value,
                    }
                )
            elif coefficient >= 0:
                step.append(
                    {
                        "feature": name,
                        "reason": "wrong_sign",
                        "coefficient": coefficient,
                        "p_value": p_value,
                    }
                )
            else:
                keep.append(name)
        if not step:
            return result, current, notes
        if not keep:
            raise RuntimeError("every characteristic was dropped from the scorecard")
        notes.extend(step)
        current = keep
    raise RuntimeError("no characteristics left for the scorecard")


def _aligned_design(result, woe: pd.DataFrame) -> pd.DataFrame:
    features = [name for name in result.params.index if name != "const"]
    design = _design(woe, features)
    return design.loc[:, list(result.params.index)]


def predict_pd(result, woe: pd.DataFrame) -> pd.Series:
    prediction = result.predict(_aligned_design(result, woe))
    return pd.Series(np.asarray(prediction, dtype=float), index=woe.index, name="pd")


def unrounded_score(result, woe: pd.DataFrame) -> pd.DataFrame:
    """Model PD and the unrounded score. The two are the same ranking."""
    design = _aligned_design(result, woe)
    logit = design.to_numpy(dtype=float) @ np.asarray(result.params.loc[design.columns], dtype=float)
    factor, offset = scaling()
    score = offset - factor * logit
    pd_hat = 1.0 / (1.0 + np.exp(-logit))
    return pd.DataFrame({"pd": pd_hat, "score": score}, index=woe.index)


def pd_from_score(score: np.ndarray | pd.Series) -> np.ndarray:
    factor, offset = scaling()
    log_odds_good = (np.asarray(score, dtype=float) - offset) / factor
    return 1.0 / (1.0 + np.exp(log_odds_good))


def scorecard_table(result, fitted: list[FeatureBins]) -> tuple[pd.DataFrame, dict[tuple[str, str], int], int]:
    """One row per bin, plus a base-points row.

    Points are rounded to the nearest integer. `points_unrounded` is kept
    so the scaling can be checked against the logistic regression.
    """
    factor, offset = scaling()
    intercept = float(result.params["const"])
    base_unrounded = offset - factor * intercept
    base_points = int(np.rint(base_unrounded))
    by_feature = {spec.feature: spec for spec in fitted}
    rows = [
        {
            "feature": "base",
            "bin": "",
            "n": np.nan,
            "defaults": np.nan,
            "default_rate": np.nan,
            "woe": np.nan,
            "coefficient": intercept,
            "p_value": float(result.pvalues["const"]),
            "points_unrounded": base_unrounded,
            "points": base_points,
            "iv": np.nan,
        }
    ]
    points: dict[tuple[str, str], int] = {}
    for name in result.params.index:
        if name == "const":
            continue
        spec = by_feature[name]
        coefficient = float(result.params[name])
        p_value = float(result.pvalues[name])
        for item in spec.bins:
            unrounded = -factor * coefficient * item.woe
            rounded = int(np.rint(unrounded))
            points[(name, item.label)] = rounded
            rows.append(
                {
                    "feature": name,
                    "bin": item.label,
                    "n": item.n,
                    "defaults": item.n_bad,
                    "default_rate": item.n_bad / item.n if item.n else np.nan,
                    "woe": item.woe,
                    "coefficient": coefficient,
                    "p_value": p_value,
                    "points_unrounded": unrounded,
                    "points": rounded,
                    "iv": spec.iv,
                }
            )
    return pd.DataFrame(rows), points, base_points


def integer_score(
    bin_labels: pd.DataFrame,
    points: dict[tuple[str, str], int],
    base_points: int,
    features: list[str],
) -> pd.Series:
    total = np.full(len(bin_labels), base_points, dtype=int)
    for name in features:
        labels = bin_labels[name].tolist()
        # An unseen category has WoE 0, so it contributes no points.
        total = total + np.array([points.get((name, label), 0) for label in labels], dtype=int)
    return pd.Series(total, index=bin_labels.index, name="points")
