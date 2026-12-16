import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_score,
)

from .data import FEATURES

SCORES = {"S": silhouette_score, "CH": calinski_harabasz_score, "DB": davies_bouldin_score}


def ari(a, b):
    return float(adjusted_rand_score(a, b))


def evaluate(z, labels):
    """Compute all internal scores in the original standardized six dimensions."""
    z, labels = np.asarray(z), np.asarray(labels)
    n, q = len(z), len(np.unique(labels))
    if z.shape != (n, 6) or labels.shape != (n,):
        raise ValueError("Expected six features and one label per customer")
    result = {"n": n, "q": q}
    reasons = []
    for key, score in SCORES.items():
        result[key] = np.nan
        try:
            if not 2 <= q < n:
                raise ValueError("requires 2 <= q < n")
            if not np.isfinite(z).all():
                raise ValueError("non-finite input")
            if key != "S":
                groups = [z[labels == c] for c in np.unique(labels)]
                centers = np.array([g.mean(axis=0) for g in groups])
                if key == "CH" and all(np.all(g == g[0]) for g in groups):
                    raise ValueError("zero within-cluster dispersion")
                if key == "DB" and len(np.unique(centers, axis=0)) < q:
                    raise ValueError("coincident centers")
            value = score(z, labels)
            if not np.isfinite(value):
                raise ValueError("non-finite score")
            result[key] = float(value)
        except (ValueError, FloatingPointError) as exc:
            reasons.append(f"{key} {exc}")
    result["reason"] = " | ".join(reasons)
    return result


def profiles(x, channel, labels, k):
    """Include missing test clusters. Shares are medians of household-level ratios."""
    if not x.index.equals(channel.index) or len(x) != len(labels):
        raise ValueError("Customer mismatch")
    levels = pd.RangeIndex(k, name="cluster")
    amounts = x[FEATURES].assign(total=x[FEATURES].sum(axis=1))
    groups = amounts.groupby(np.asarray(labels))
    table = groups.size().reindex(levels, fill_value=0).to_frame("n")
    if table.n.sum() != len(x):
        raise ValueError("Unexpected cluster id")
    table["fraction"] = table.n / len(x)
    shares = x[FEATURES].div(amounts.total, axis=0).groupby(np.asarray(labels)).median()
    table = table.join(groups.median().add_suffix("_median"))
    table = table.join((groups.quantile(.75) - groups.quantile(.25)).add_suffix("_iqr"))
    table = table.join(shares.add_suffix("_share_median"))
    for code in (1, 2):
        counts = channel.eq(code).groupby(np.asarray(labels)).sum().reindex(levels, fill_value=0)
        table[f"channel_{code}"] = counts
        table[f"channel_{code}_fraction"] = counts / table.n
    return table.reset_index()
