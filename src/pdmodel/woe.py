"""Weight of evidence binning.

WoE for a bin is ln(share of non-defaults / share of defaults). A higher WoE
is a safer bin. Information value is the usual sum of (share good - share bad)
times WoE. Empty cells are floored so a zero count does not send WoE to
infinity; with the minimum bin size used here that floor should not bind.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from pdmodel.features import FeatureSpec

# Shares below this are replaced before the log. It does not change IV when
# every bin contains both outcomes.
_SHARE_FLOOR = 1e-6
# Bins smaller than this are merged into a neighbour.
MIN_BIN_COUNT = 100


@dataclass
class Bin:
    label: str
    woe: float
    n: int
    n_bad: int
    n_good: int
    iv_component: float
    left: float | None = None
    right: float | None = None
    values: tuple = ()
    is_missing: bool = False


@dataclass
class FeatureBins:
    feature: str
    kind: str
    iv: float
    bins: list[Bin] = field(default_factory=list)
    edges: np.ndarray | None = None
    # Raw category value -> label of the bin it belongs to.
    mapping: dict = field(default_factory=dict)
    missing_label: str = "Missing"


def woe_iv(n_good: float, n_bad: float, total_good: float, total_bad: float) -> tuple[float, float]:
    share_good = n_good / total_good
    share_bad = n_bad / total_bad
    share_good = max(float(share_good), _SHARE_FLOOR)
    share_bad = max(float(share_bad), _SHARE_FLOOR)
    woe = float(np.log(share_good / share_bad))
    iv = float((share_good - share_bad) * woe)
    return woe, iv


def assign_interval(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin index for right-closed intervals. edges[0] is -inf and edges[-1] is inf."""
    if len(edges) < 2:
        raise ValueError("edges must contain at least two points")
    index = np.searchsorted(edges, values, side="left") - 1
    return np.clip(index, 0, len(edges) - 2)


def _format_number(value: float) -> str:
    absolute = abs(value)
    if absolute >= 100:
        return f"{value:,.0f}"
    if float(value).is_integer():
        return f"{value:.0f}"
    if absolute >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _interval_label(left: float, right: float) -> str:
    if not np.isfinite(left) and np.isfinite(right):
        return f"<= {_format_number(right)}"
    if np.isfinite(left) and not np.isfinite(right):
        return f"> {_format_number(left)}"
    if not np.isfinite(left) and not np.isfinite(right):
        return "All"
    return f"{_format_number(left)} to {_format_number(right)}"


def _category_label(values: tuple, names: dict | None) -> str:
    parts = []
    for value in values:
        if names is not None and value in names:
            parts.append(str(names[value]))
        else:
            parts.append(str(value))
    return " or ".join(parts)


def _python_key(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _counts(y: np.ndarray) -> tuple[int, int, int]:
    n = int(y.size)
    n_bad = int(y.sum())
    return n, n_bad, n - n_bad


def _merge_pair(rows: list[dict], index: int) -> list[dict]:
    left = rows[index]
    right = rows[index + 1]
    merged = {
        "n": left["n"] + right["n"],
        "n_bad": left["n_bad"] + right["n_bad"],
        "n_good": left["n_good"] + right["n_good"],
        "left": left.get("left"),
        "right": right.get("right"),
        "values": tuple(left.get("values", ())) + tuple(right.get("values", ())),
        "is_missing": bool(left.get("is_missing") or right.get("is_missing")),
    }
    if merged["is_missing"]:
        merged["label"] = left.get("label") or right.get("label")
    return rows[:index] + [merged] + rows[index + 2 :]


def _combine(rows: list[dict], left: int, right: int) -> list[dict]:
    """Merge two bins. They do not have to be neighbours; unordered levels are not."""
    if left == right:
        raise ValueError("cannot merge a bin with itself")
    if right < left:
        left, right = right, left
    rows = [dict(row) for row in rows]
    if right != left + 1:
        moved = rows.pop(right)
        rows.insert(left + 1, moved)
    return _merge_pair(rows, left)


def _bad_rate(row: dict) -> float:
    if row["n"] == 0:
        return 0.0
    return row["n_bad"] / row["n"]


def _merge_small(rows: list[dict], min_count: int, ordered: bool) -> list[dict]:
    rows = [dict(row) for row in rows]
    guard = 0
    while len(rows) > 1 and guard < 100:
        guard += 1
        small = [i for i, row in enumerate(rows) if row["n"] < min_count]
        if not small:
            break
        index = min(small, key=lambda i: rows[i]["n"])
        if ordered:
            neighbours = []
            if index > 0:
                neighbours.append(index - 1)
            if index < len(rows) - 1:
                neighbours.append(index + 1)
            partner = min(
                neighbours,
                key=lambda j: (abs(_bad_rate(rows[j]) - _bad_rate(rows[index])), rows[j]["n"]),
            )
        else:
            partner = min(
                (j for j in range(len(rows)) if j != index),
                key=lambda j: (abs(_bad_rate(rows[j]) - _bad_rate(rows[index])), rows[j]["n"]),
            )
        rows = _combine(rows, index, partner)
    return rows


def _woes(rows: list[dict], total_good: int, total_bad: int) -> np.ndarray:
    return np.array(
        [woe_iv(row["n_good"], row["n_bad"], total_good, total_bad)[0] for row in rows]
    )


def _enforce_monotone(rows: list[dict], direction: int, total_good: int, total_bad: int) -> list[dict]:
    """Pool adjacent bins until WoE moves with `direction` (+1 rising, -1 falling)."""
    rows = [dict(row) for row in rows]
    guard = 0
    while len(rows) > 1 and guard < 100:
        guard += 1
        woes = _woes(rows, total_good, total_bad)
        gaps = np.diff(woes)
        if direction > 0:
            violations = np.flatnonzero(gaps < -1e-9)
        else:
            violations = np.flatnonzero(gaps > 1e-9)
        if violations.size == 0:
            break
        # Pool the violating pair whose WoE values are closest.
        choice = int(violations[np.argmin(np.abs(gaps[violations]))])
        rows = _merge_pair(rows, choice)
    return rows


def _rows_to_bins(
    rows: list[dict],
    total_good: int,
    total_bad: int,
    names: dict | None,
    numeric: bool,
) -> list[Bin]:
    bins: list[Bin] = []
    for row in rows:
        woe, component = woe_iv(row["n_good"], row["n_bad"], total_good, total_bad)
        if row.get("is_missing"):
            label = row["label"]
        elif numeric:
            label = _interval_label(row["left"], row["right"])
        else:
            label = _category_label(tuple(row["values"]), names)
        bins.append(
            Bin(
                label=label,
                woe=woe,
                n=int(row["n"]),
                n_bad=int(row["n_bad"]),
                n_good=int(row["n_good"]),
                iv_component=component,
                left=row.get("left"),
                right=row.get("right"),
                values=tuple(row.get("values", ())),
                is_missing=bool(row.get("is_missing")),
            )
        )
    seen: dict[str, int] = {}
    unique: list[Bin] = []
    for item in bins:
        count = seen.get(item.label, 0) + 1
        seen[item.label] = count
        if count > 1:
            item = replace(item, label=f"{item.label} ({count})")
        unique.append(item)
    return unique


def _fit_numeric(
    values: pd.Series,
    y: pd.Series,
    spec: FeatureSpec,
    min_count: int,
) -> FeatureBins:
    total_good = int((y == 0).sum())
    total_bad = int((y == 1).sum())
    observed = values.notna()
    x = values.loc[observed].to_numpy(dtype=float)
    y_obs = y.loc[observed].to_numpy(dtype=int)

    rows: list[dict] = []
    edges = None
    if x.size and np.unique(x).size > 1:
        interior = np.linspace(0, 1, spec.max_bins + 1)[1:-1]
        cuts = np.unique(np.quantile(x, interior))
        cuts = cuts[np.isfinite(cuts)]
        edges = np.concatenate(([-np.inf], cuts, [np.inf]))
        index = assign_interval(x, edges)
        for bin_index in range(len(edges) - 1):
            mask = index == bin_index
            # Keep empty intervals. They are merged into a neighbour below,
            # which leaves the cuts contiguous for scoring.
            n, n_bad, n_good = _counts(y_obs[mask])
            rows.append(
                {
                    "n": n,
                    "n_bad": n_bad,
                    "n_good": n_good,
                    "left": float(edges[bin_index]),
                    "right": float(edges[bin_index + 1]),
                    "values": (),
                }
            )
        rows = _merge_small(rows, min_count, ordered=True)
        if spec.monotone != 0 and len(rows) > 1:
            rows = _enforce_monotone(rows, spec.monotone, total_good, total_bad)
        if rows:
            edges = np.array(
                [rows[0]["left"]] + [row["right"] for row in rows],
                dtype=float,
            )
    elif x.size:
        n, n_bad, n_good = _counts(y_obs)
        rows.append(
            {
                "n": n,
                "n_bad": n_bad,
                "n_good": n_good,
                "left": -np.inf,
                "right": np.inf,
                "values": (),
            }
        )
        edges = np.array([-np.inf, np.inf])

    if (~observed).any():
        n, n_bad, n_good = _counts(y.loc[~observed].to_numpy(dtype=int))
        rows.append(
            {
                "n": n,
                "n_bad": n_bad,
                "n_good": n_good,
                "left": None,
                "right": None,
                "values": (),
                "is_missing": True,
                "label": spec.missing_label,
            }
        )

    bins = _rows_to_bins(rows, total_good, total_bad, spec.labels, numeric=True)
    iv = float(sum(item.iv_component for item in bins))
    return FeatureBins(
        feature=spec.name,
        kind="numeric",
        iv=iv,
        bins=bins,
        edges=edges,
        missing_label=spec.missing_label,
    )


def _fit_categorical(
    values: pd.Series,
    y: pd.Series,
    spec: FeatureSpec,
    min_count: int,
) -> FeatureBins:
    total_good = int((y == 0).sum())
    total_bad = int((y == 1).sum())
    frame = pd.DataFrame({"x": values.map(_python_key), "y": y.astype(int)})
    rows = []
    for key, part in frame.groupby("x", sort=False):
        n, n_bad, n_good = _counts(part["y"].to_numpy())
        rows.append(
            {
                "n": n,
                "n_bad": n_bad,
                "n_good": n_good,
                "values": (key,),
                "sort_key": key,
            }
        )
    rows.sort(key=lambda row: (str(type(row["sort_key"])), row["sort_key"]))
    ordered = spec.monotone != 0
    rows = _merge_small(rows, min_count, ordered=ordered)
    if ordered and len(rows) > 1:
        rows = _enforce_monotone(rows, spec.monotone, total_good, total_bad)

    bins = _rows_to_bins(rows, total_good, total_bad, spec.labels, numeric=False)
    mapping = {}
    for item in bins:
        for raw in item.values:
            mapping[raw] = item.label
    iv = float(sum(item.iv_component for item in bins))
    return FeatureBins(
        feature=spec.name,
        kind="categorical",
        iv=iv,
        bins=bins,
        mapping=mapping,
        missing_label=spec.missing_label,
    )


def fit_bins(
    frame: pd.DataFrame,
    y: pd.Series,
    specs: list[FeatureSpec] | tuple[FeatureSpec, ...],
    min_count: int = MIN_BIN_COUNT,
) -> list[FeatureBins]:
    fitted = []
    target = y.astype(int)
    if not target.isin([0, 1]).all():
        raise ValueError("y must be 0 or 1")
    if int((target == 1).sum()) == 0 or int((target == 0).sum()) == 0:
        raise ValueError("both outcomes are required to compute WoE")
    for spec in specs:
        if spec.kind == "numeric":
            fitted.append(_fit_numeric(frame[spec.name], target, spec, min_count))
        elif spec.kind == "categorical":
            fitted.append(_fit_categorical(frame[spec.name], target, spec, min_count))
        else:
            raise ValueError(f"unknown kind {spec.kind!r} for {spec.name}")
    return fitted


def _lookup_bins(fitted: FeatureBins) -> dict[str, Bin]:
    return {item.label: item for item in fitted.bins}


def apply_woe(
    frame: pd.DataFrame,
    fitted: list[FeatureBins],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map a frame onto the training bins.

    Unseen categories get WoE 0, which adds nothing to the logit.
    """
    woe = pd.DataFrame(index=frame.index)
    labels = pd.DataFrame(index=frame.index)
    for spec in fitted:
        by_label = _lookup_bins(spec)
        if spec.kind == "numeric":
            values = frame[spec.feature]
            bin_labels = pd.Series(index=frame.index, dtype=object)
            woe_values = pd.Series(index=frame.index, dtype=float)
            missing = values.isna()
            if (~missing).any():
                observed_bins = [item for item in spec.bins if not item.is_missing]
                if spec.edges is None or len(observed_bins) != len(spec.edges) - 1:
                    bin_labels.loc[~missing] = "Unseen"
                    woe_values.loc[~missing] = 0.0
                else:
                    index = assign_interval(values.loc[~missing].to_numpy(dtype=float), spec.edges)
                    chosen = [observed_bins[int(i)] for i in index]
                    bin_labels.loc[~missing] = [item.label for item in chosen]
                    woe_values.loc[~missing] = [item.woe for item in chosen]
            if missing.any():
                missing_bins = [item for item in spec.bins if item.is_missing]
                if missing_bins:
                    bin_labels.loc[missing] = missing_bins[0].label
                    woe_values.loc[missing] = missing_bins[0].woe
                else:
                    bin_labels.loc[missing] = spec.missing_label
                    woe_values.loc[missing] = 0.0
            labels[spec.feature] = bin_labels
            woe[spec.feature] = woe_values.astype(float)
        else:
            mapped_labels = []
            mapped_woe = []
            for value in frame[spec.feature].map(_python_key):
                label = spec.mapping.get(value)
                if label is None:
                    mapped_labels.append("Unseen")
                    mapped_woe.append(0.0)
                else:
                    mapped_labels.append(label)
                    mapped_woe.append(by_label[label].woe)
            labels[spec.feature] = mapped_labels
            woe[spec.feature] = mapped_woe
    return woe, labels


def bins_frame(fitted: list[FeatureBins]) -> pd.DataFrame:
    rows = []
    for spec in fitted:
        for item in spec.bins:
            rows.append(
                {
                    "feature": spec.feature,
                    "bin": item.label,
                    "n": item.n,
                    "defaults": item.n_bad,
                    "default_rate": item.n_bad / item.n if item.n else np.nan,
                    "woe": item.woe,
                    "iv_component": item.iv_component,
                    "iv": spec.iv,
                }
            )
    return pd.DataFrame(rows)
