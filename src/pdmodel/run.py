"""Fit the scorecard on a stratified holdout and write the tables and charts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import statsmodels
from sklearn.model_selection import train_test_split

from pdmodel import __version__
from pdmodel.challenger import fit_gbm, predict_pd as gbm_pd
from pdmodel.data import CITATION, load_raw
from pdmodel.features import EXPOSURE, FEATURE_SPECS, TARGET, prepare
from pdmodel.grades import grade_table
from pdmodel.metrics import (
    calibration_table,
    discrimination,
    expected_loss,
    population_stability,
    weighted_abs_gap,
)
from pdmodel.plots import calibration_chart, roc_chart
from pdmodel.scorecard import (
    PDO,
    TARGET_ODDS,
    TARGET_SCORE,
    drop_correlated,
    drop_low_iv,
    fit_logit,
    fit_scorecard,
    integer_score,
    predict_pd,
    scorecard_table,
    unrounded_score,
)
from pdmodel.woe import apply_woe, bins_frame, fit_bins

IV_MIN = 0.02
SEED = 42
TEST_SIZE = 0.30
LGD = 0.45


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(value):
            return None
        return round(float(value), 6)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value


def _spec_order(names: list[str]) -> list[str]:
    order = {spec.name: index for index, spec in enumerate(FEATURE_SPECS)}
    return sorted(names, key=lambda name: order[name])


def _write_table(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, float_format="%.6f")


def build(data_dir: Path, out_dir: Path, seed: int = SEED, test_size: float = TEST_SIZE) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = prepare(load_raw(data_dir))
    train, holdout = train_test_split(
        frame,
        test_size=test_size,
        random_state=seed,
        stratify=frame[TARGET],
    )
    train = train.reset_index(drop=True)
    holdout = holdout.reset_index(drop=True)

    # Bins and coefficients are fit on the training sample only.
    fitted = fit_bins(train, train[TARGET], FEATURE_SPECS)
    woe_train, bins_train = apply_woe(train, fitted)
    woe_holdout, bins_holdout = apply_woe(holdout, fitted)
    iv = {spec.feature: spec.iv for spec in fitted}

    kept, dropped_iv = drop_low_iv(fitted, IV_MIN)
    kept, dropped_corr = drop_correlated(woe_train, kept, iv)
    kept = _spec_order(kept)
    result, kept, dropped_logit = fit_scorecard(woe_train, train[TARGET], kept)

    train_score = unrounded_score(result, woe_train)
    holdout_score = unrounded_score(result, woe_holdout)
    if not np.allclose(train_score["pd"], predict_pd(result, woe_train), atol=1e-8):
        raise RuntimeError("score PD does not match the logistic regression")
    train_rate = float(train[TARGET].mean())
    if abs(float(train_score["pd"].mean()) - train_rate) > 0.005:
        raise RuntimeError("training PD is not calibrated to the sample default rate")

    card, points, base_points = scorecard_table(result, fitted)
    train_points = integer_score(bins_train, points, base_points, kept)
    holdout_points = integer_score(bins_holdout, points, base_points, kept)

    scorecard_train = discrimination(train[TARGET], train_score["pd"])
    scorecard_holdout = discrimination(holdout[TARGET], holdout_score["pd"])

    gbm = fit_gbm(train, train[TARGET])
    gbm_train = discrimination(train[TARGET], gbm_pd(gbm, train))
    gbm_holdout_pd = gbm_pd(gbm, holdout)
    gbm_holdout = discrimination(holdout[TARGET], gbm_holdout_pd)

    # Single-characteristic benchmark. Same bins, same split.
    status_only = None
    if "repay_status" in iv and iv["repay_status"] >= IV_MIN:
        status_model = fit_logit(woe_train, train[TARGET], ["repay_status"])
        status_only = discrimination(holdout[TARGET], predict_pd(status_model, woe_holdout))

    psi, psi_table = population_stability(train_points, holdout_points)
    calibration = calibration_table(holdout[TARGET], holdout_score["pd"])
    grades = grade_table(holdout[TARGET], holdout_score["pd"])
    loss = expected_loss(holdout_score["pd"], holdout[EXPOSURE], lgd=LGD)

    bin_table = bins_frame(fitted)
    bin_table["selected"] = bin_table["feature"].isin(kept)
    _write_table(bin_table, out_dir / "bins.csv")
    _write_table(card, out_dir / "scorecard.csv")
    _write_table(calibration, out_dir / "calibration_holdout.csv")
    _write_table(grades, out_dir / "grades_holdout.csv")
    _write_table(psi_table, out_dir / "psi.csv")
    (out_dir / "logit_summary.txt").write_text(result.summary().as_text() + "\n")

    roc_chart(holdout[TARGET], holdout_score["pd"], gbm_holdout_pd, out_dir / "roc.png")
    calibration_chart(calibration, out_dir / "calibration.png")

    coefficients = []
    for name in kept:
        coefficients.append(
            {
                "feature": name,
                "coefficient": float(result.params[name]),
                "p_value": float(result.pvalues[name]),
                "iv": iv[name],
            }
        )

    metrics = {
        "version": __version__,
        "citation": CITATION,
        "seed": seed,
        "test_size": test_size,
        "n_train": int(len(train)),
        "n_holdout": int(len(holdout)),
        "default_rate_train": train_rate,
        "default_rate_holdout": float(holdout[TARGET].mean()),
        "mean_pd_train": float(train_score["pd"].mean()),
        "mean_pd_holdout": float(holdout_score["pd"].mean()),
        "scaling": {"pdo": PDO, "target_score": TARGET_SCORE, "target_odds": TARGET_ODDS},
        "base_points": base_points,
        "features": coefficients,
        "dropped": dropped_iv + dropped_corr + dropped_logit,
        "scorecard_train": scorecard_train,
        "scorecard_holdout": scorecard_holdout,
        "gbm_train": gbm_train,
        "gbm_holdout": gbm_holdout,
        "repay_status_only_holdout": status_only,
        "psi": psi,
        "calibration_weighted_abs_gap": weighted_abs_gap(calibration),
        "expected_loss_holdout": loss,
        "grades_holdout": grades.to_dict(orient="records"),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "statsmodels": statsmodels.__version__,
        },
    }
    payload = _jsonable(metrics)
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    _print_summary(payload)
    return payload


def _fmt(metrics: dict, key: str) -> str:
    row = metrics[key]
    return f"AUC {row['auc']:.3f}   Gini {row['gini']:.3f}   KS {row['ks']:.3f}"


def _print_summary(metrics: dict) -> None:
    print(f"Train n={metrics['n_train']}  default rate={metrics['default_rate_train']:.3f}")
    print(f"Holdout n={metrics['n_holdout']}  default rate={metrics['default_rate_holdout']:.3f}")
    print("Kept: " + ", ".join(item["feature"] for item in metrics["features"]))
    dropped = ", ".join(f"{item['feature']} ({item['reason']})" for item in metrics["dropped"]) or "none"
    print("Dropped: " + dropped)
    print("Scorecard train     " + _fmt(metrics, "scorecard_train"))
    print("Scorecard holdout   " + _fmt(metrics, "scorecard_holdout"))
    print("GBM train           " + _fmt(metrics, "gbm_train"))
    print("GBM holdout         " + _fmt(metrics, "gbm_holdout"))
    if metrics["repay_status_only_holdout"] is not None:
        row = metrics["repay_status_only_holdout"]
        print(f"Status only holdout AUC {row['auc']:.3f}   Gini {row['gini']:.3f}   KS {row['ks']:.3f}")
    print(f"PSI {metrics['psi']:.4f}")
    print(
        "Holdout mean PD "
        f"{metrics['mean_pd_holdout']:.3f}  "
        f"observed {metrics['default_rate_holdout']:.3f}  "
        f"weighted |gap| {metrics['calibration_weighted_abs_gap']:.3f}"
    )
    loss = metrics["expected_loss_holdout"]
    print(
        f"Holdout EL {loss['el']:.0f}  EAD {loss['ead']:.0f}  "
        f"EL/EAD {loss['el_per_ead']:.3f}  LGD {loss['lgd']:.2f}"
    )


def main() -> None:
    import argparse

    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Fit the PD scorecard and write outputs.")
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--out-dir", type=Path, default=root / "outputs")
    args = parser.parse_args()
    build(args.data_dir, args.out_dir)
