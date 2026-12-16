import json

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from .data import CFG, METRICS, MODELS, load_data, write_csv
from .evaluate import ari, profiles
from .models import gmm3, kmeans
from .preprocess import preprocess, projection
from .search import fit_score


def final():
    decision = json.loads((METRICS / "selection.json").read_text(encoding="utf-8"))
    best = decision["k"]
    if decision["run_id"] != CFG["run_id"] or best not in CFG["candidates"]:
        raise ValueError("No valid selection for this run")
    x, aux, split = load_data()
    train, test = x.loc[split.fold > 0], x.loc[split.fold == 0]
    channel = aux.loc[test.index, "Channel"]
    MODELS.mkdir(parents=True, exist_ok=True)
    # Only the display projection is shared across panels. E5 fits its own fold PCAs.
    display = Pipeline([("pre", preprocess()), ("pca", projection())]).fit(train)
    coords = pd.DataFrame(display.transform(test), columns=["PC1", "PC2"], index=test.index)
    coords[["evr1", "evr2"]] = display["pca"].explained_variance_ratio_
    joblib.dump(display, MODELS / "display.joblib")

    scores, tables, assignments = [], [], []
    configs = [("km3", 3, kmeans()), ("gmm3", 3, gmm3()), ("km_best", best, kmeans(best))]
    for name, k, pipe in configs:
        if name == "km_best" and best == 3:
            row, labels, pipe = dict(scores[0], model=name), coords.km3.to_numpy(), configs[0][2]
        else:
            row, labels = fit_score(pipe, train, test, name, k)
        joblib.dump(pipe, MODELS / f"{name}.joblib")
        row["ARI_channel"] = ari(channel, labels)
        scores.append(row)
        coords[name] = labels
        predicted = test.assign(model=name, cluster=labels, Channel=channel)
        if name == "gmm3":
            predicted["max_posterior"] = pipe.predict_proba(test).max(axis=1)
        assignments.append(predicted.reset_index())
        table = profiles(test, channel, labels, k)
        table["model"] = name
        tables.append(table)
    write_csv(METRICS / "test.csv", pd.DataFrame(scores))
    write_csv(METRICS / "profiles.csv", pd.concat(tables))
    write_csv(METRICS / "predictions.csv", pd.concat(assignments))
    write_csv(METRICS / "display.csv", coords.reset_index())
    for ref in ("gmm3", "km_best"):
        cross = pd.crosstab(coords.km3, coords[ref])
        write_csv(METRICS / f"km3_vs_{ref}.csv", cross.add_prefix(ref + "_").reset_index())
    from .analysis import comparison
    comparison()
