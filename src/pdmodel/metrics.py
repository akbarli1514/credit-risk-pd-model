"""Discrimination, calibration and stability measures used on a PD."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def auc_gini(y, pd_hat) -> tuple[float, float]:
    y_arr = np.asarray(y).astype(int)
    p_arr = np.asarray(pd_hat, dtype=float)
    auc = float(roc_auc_score(y_arr, p_arr))
    return auc, 2.0 * auc - 1.0


def ks_statistic(y, pd_hat) -> float:
    """Maximum gap between the default and non-default cumulative distributions."""
    y_arr = np.asarray(y).astype(int)
    p_arr = np.asarray(pd_hat, dtype=float)
    order = np.argsort(-p_arr, kind="mergesort")
    y_sorted = y_arr[order]
    n_bad = int(y_sorted.sum())
    n_good = int(y_sorted.size - n_bad)
    if n_bad == 0 or n_good == 0:
        raise ValueError("KS needs both outcomes")
    cdf_bad = np.cumsum(y_sorted == 1) / n_bad
    cdf_good = np.cumsum(y_sorted == 0) / n_good
    return float(np.max(np.abs(cdf_bad - cdf_good)))


def discrimination(y, pd_hat) -> dict[str, float]:
    auc, gini = auc_gini(y, pd_hat)
    return {"auc": auc, "gini": gini, "ks": ks_statistic(y, pd_hat)}


def calibration_table(y, pd_hat, n_bins: int = 10) -> pd.DataFrame:
    """Deciles of predicted PD. Decile 1 is the lowest predicted PD."""
    frame = pd.DataFrame({"y": np.asarray(y).astype(int), "pd": np.asarray(pd_hat, dtype=float)})
    try:
        band = pd.qcut(frame["pd"], n_bins, labels=False, duplicates="drop")
    except ValueError:
        band = pd.Series(np.zeros(len(frame), dtype=int), index=frame.index)
    frame["band"] = band.astype(int)
    rows = []
    for key, part in frame.groupby("band"):
        rows.append(
            {
                "decile": int(key) + 1,
                "n": int(len(part)),
                "mean_pd": float(part["pd"].mean()),
                "default_rate": float(part["y"].mean()),
            }
        )
    table = pd.DataFrame(rows).sort_values("mean_pd").reset_index(drop=True)
    # Renumber after the sort so decile 1 is always the safest band, including
    # when qcut's codes are not in PD order.
    table["decile"] = np.arange(1, len(table) + 1)
    table["gap"] = table["default_rate"] - table["mean_pd"]
    return table


def weighted_abs_gap(table: pd.DataFrame) -> float:
    weight = table["n"].to_numpy(dtype=float)
    gap = np.abs(table["gap"].to_numpy(dtype=float))
    return float(np.average(gap, weights=weight))


def population_stability(reference, current, n_bins: int = 10) -> tuple[float, pd.DataFrame]:
    """PSI of a score. Bins are quantiles of the reference sample.

    PSI = sum( (share_current - share_reference) * ln(share_current / share_reference) ).
    A random holdout should land well below 0.10.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    interior = np.linspace(0, 1, n_bins + 1)[1:-1]
    cuts = np.unique(np.quantile(ref, interior))
    cuts = cuts[np.isfinite(cuts)]
    if cuts.size == 0:
        raise ValueError("reference score has no spread, so PSI bins are undefined")
    edges = np.concatenate(([-np.inf], cuts, [np.inf]))
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=edges)[0].astype(float)
    ref_share = ref_counts / ref_counts.sum()
    cur_share = cur_counts / cur_counts.sum()
    # A bin can be empty in the current sample. Floor only those cells.
    ref_used = np.maximum(ref_share, 1e-6)
    cur_used = np.maximum(cur_share, 1e-6)
    contribution = (cur_used - ref_used) * np.log(cur_used / ref_used)
    rows = []
    for i in range(len(edges) - 1):
        rows.append(
            {
                "bin": i + 1,
                "left": edges[i],
                "right": edges[i + 1],
                "reference_share": ref_share[i],
                "current_share": cur_share[i],
                "contribution": contribution[i],
            }
        )
    return float(contribution.sum()), pd.DataFrame(rows)


def expected_loss(pd_hat, ead, lgd: float = 0.45) -> dict[str, float]:
    """EL = PD x LGD x EAD. LGD is an assumption. EAD is whatever was passed in.

    Negative exposures are treated as zero. Undrawn limit is not added here.
    """
    pd_arr = np.asarray(pd_hat, dtype=float)
    exposure = np.maximum(np.asarray(ead, dtype=float), 0.0)
    el = pd_arr * lgd * exposure
    total_ead = float(exposure.sum())
    total_el = float(el.sum())
    return {
        "lgd": float(lgd),
        "ead": total_ead,
        "el": total_el,
        "el_per_ead": total_el / total_ead if total_ead else np.nan,
    }
