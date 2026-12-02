"""Holdout ROC and calibration charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

SCORECARD_COLOR = "#1f4e79"
CHALLENGER_COLOR = "#b85c38"
REFERENCE_COLOR = "#8a8a8a"


def _finish(ax, path: Path) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = ax.figure
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def roc_chart(y, scorecard_pd, gbm_pd, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    for pd_hat, color, name in (
        (scorecard_pd, SCORECARD_COLOR, "Scorecard"),
        (gbm_pd, CHALLENGER_COLOR, "Gradient boosting"),
    ):
        fpr, tpr, _ = roc_curve(y, pd_hat)
        auc = roc_auc_score(y, pd_hat)
        ax.plot(fpr, tpr, color=color, lw=1.8, label=f"{name} (AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=REFERENCE_COLOR, lw=0.8, ls="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Holdout ROC")
    ax.legend(frameon=False, loc="lower right")
    ax.set_aspect("equal", adjustable="box")
    _finish(ax, path)


def calibration_chart(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    predicted = table["mean_pd"].to_numpy(dtype=float)
    observed = table["default_rate"].to_numpy(dtype=float)
    high = float(max(predicted.max(), observed.max(), 0.05) * 1.12)
    ax.plot([0, high], [0, high], color=REFERENCE_COLOR, lw=0.8, ls="--")
    ax.plot(predicted, observed, color=SCORECARD_COLOR, lw=1.4, zorder=2)
    ax.scatter(predicted, observed, s=42, color=SCORECARD_COLOR, zorder=3)
    ax.set_xlim(0, high)
    ax.set_ylim(0, high)
    ax.set_xlabel("Mean predicted PD")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Holdout calibration by decile")
    ax.set_aspect("equal", adjustable="box")
    _finish(ax, path)
