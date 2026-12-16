"""Shared fold evaluation, training-only k selection, and paired extensions."""
import warnings

import numpy as np
import pandas as pd

from .data import CFG, METRICS, folds, load_data, read_csv, write_csv, write_json
from .evaluate import SCORES, evaluate
from .models import gmm3, kmeans


def fit_score(pipe, train, valid, name, k):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.fit(train)
    labels = pipe.predict(valid)
    model = pipe["model"]
    z = pipe["pre"].transform(valid)
    row = {"model": name, "k": k, "n_train": len(train), "iterations": model.n_iter_,
           "inertia": getattr(model, "inertia_", np.nan),
           "converged": getattr(model, "converged_", None),
           "warning": " | ".join(str(w.message) for w in caught),
           "absent": ",".join(map(str, sorted(set(range(k)) - set(labels)))),
           **evaluate(z, labels)}
    return row, labels


def cv():
    x, _, split = load_data()
    rows, predictions = [], []
    for i, train, valid in folds(x, split):
        configs = [(f"km{k}", k, kmeans(k)) for k in CFG["candidates"]]
        configs.append(("gmm3", 3, gmm3()))
        for name, k, pipe in configs:
            row, labels = fit_score(pipe, train, valid, name, k)
            rows.append({"fold": i, **row})
            predictions.append(pd.DataFrame({"fold": i, "model": name,
                                             "row_id": valid.index, "cluster": labels}))
    write_csv(METRICS / "cv.csv", pd.DataFrame(rows))
    write_csv(METRICS / "cv_predictions.csv", pd.concat(predictions))


def summarize(scores):
    rows = []
    for (name, k), group in scores.groupby(["model", "k"]):
        if sorted(group.fold) != list(range(1, CFG["folds"] + 1)):
            raise ValueError("Missing or repeated folds")
        row = {"model": name, "k": k}
        for metric in SCORES:
            values = group[metric].to_numpy(dtype=float)
            row[metric + "_mean"] = values.mean()
            row[metric + "_std"] = values.std(ddof=0)
        rows.append(row)
    return pd.DataFrame(rows)


def select():
    load_data()
    summary = summarize(read_csv(METRICS / "cv.csv"))
    km = summary[summary.model.str.startswith("km")]
    if sorted(km.k) != CFG["candidates"]:
        raise ValueError("Incomplete k grid")
    ranked = km[np.isfinite(km.S_mean)].sort_values(["S_mean", "k"], ascending=[False, True])
    summary.loc[ranked.index, "rank"] = range(1, len(ranked) + 1)
    write_csv(METRICS / "cv_summary.csv", summary)
    best = int(ranked.k.iloc[0]) if len(ranked) else None
    decision = {"run_id": CFG["run_id"], "k": best, "same_as_km3": best == 3,
                "rule": "Five valid folds, largest unrounded mean S, smaller k on ties",
                "status": "selected" if best else "no valid candidate"}
    write_json(METRICS / "selection.json", decision)
    return decision


def extras():
    x, _aux, split = load_data()
    cv_rows = read_csv(METRICS / "cv.csv").query("model == 'km3'").set_index("fold")
    baseline = read_csv(METRICS / "cv_predictions.csv").query("model == 'km3'")
    rows, assignments, axes = [], [], []
    for i, train, valid in folds(x, split):
        pipe = kmeans(pca=True)
        row, labels = fit_score(pipe, train, valid, "pca_km3", 3)
        ref = baseline[baseline.fold == i].set_index("row_id")
        if not ref.index.equals(valid.index):
            raise ValueError("Unpaired validation customers")
        s6 = cv_rows.at[i, "S"]
        pca = pipe["pca"]
        rows.append({"fold": i, **row, "S_6d": s6, "delta_S": row["S"] - s6,
                     "evr_2d": pca.explained_variance_ratio_.sum()})
        assignments.append(ref.assign(cluster_2d=labels).reset_index())
        axes.append(pd.DataFrame(pca.components_, columns=train.columns).assign(
            fold=i, pc=[1, 2], evr=pca.explained_variance_ratio_))
    write_csv(METRICS / "e5.csv", pd.DataFrame(rows))
    write_csv(METRICS / "e5_predictions.csv", pd.concat(assignments))
    write_csv(METRICS / "e5_axes.csv", pd.concat(axes))
    from .analysis import stability
    stability()
