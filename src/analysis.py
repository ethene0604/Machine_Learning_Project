"""C's paired test comparison and training-only initialization experiment."""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .data import CFG, ROOT, METRICS, MODELS, load_data, read_csv, write_csv, write_json
from .evaluate import SCORES, ari
from .models import kmeans
from .search import fit_score

C_CONFIG = ROOT / "configs/c_tasks.json"


def stability():
    config = json.loads(C_CONFIG.read_text(encoding="utf-8"))
    if config["run_id"] != CFG["run_id"]:
        raise ValueError("C configuration batch mismatch")
    settings = config["stability"]
    x, _, split = load_data()
    train = x.loc[split.fold > 0]
    base = kmeans(settings["k"], seed=settings["baseline_seed"],
                  n_init=settings["baseline_n_init"])
    baseline, reference = fit_score(base, train, train, "km3_reference", settings["k"])
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(base, MODELS / "e4_reference.joblib")
    write_json(METRICS / "e4_reference.json", {
        "run_id": CFG["run_id"], **baseline,
        "converged": None, "ARI_reference": 1.0,
        "seed": settings["baseline_seed"], "n_init": settings["baseline_n_init"],
    })
    rows, predictions, crosses = [], [], []
    for n_init in settings["n_init"]:
        for seed in settings["seeds"]:
            row, labels = fit_score(kmeans(settings["k"], seed=seed, n_init=n_init),
                                    train, train, "km3", settings["k"])
            # Align solely for describing customer changes; ARI uses raw labels.
            cross = pd.crosstab(pd.Series(reference, name="reference"),
                                pd.Series(labels, name="cluster")).reindex(
                                    index=range(settings["k"]),
                                    columns=range(settings["k"]), fill_value=0)
            r, c = linear_sum_assignment(-cross.to_numpy())
            mapping = dict(zip(c.tolist(), r.tolist()))
            aligned = np.array([mapping[int(label)] for label in labels])
            rows.append({"seed": seed, "n_init": n_init, **row,
                         "ARI_reference": ari(reference, labels),
                         "changed_aligned": int(np.count_nonzero(reference != aligned))})
            predictions.append(pd.DataFrame({
                "seed": seed, "n_init": n_init, "row_id": train.index,
                "reference": reference, "cluster": labels, "aligned_cluster": aligned,
                "changed_aligned": reference != aligned,
            }))
            for ref in cross.index:
                for label in cross.columns:
                    crosses.append({"seed": seed, "n_init": n_init, "reference": ref,
                                    "cluster": label, "n": int(cross.at[ref, label]),
                                    "aligned_cluster": mapping[label]})
    frame = pd.DataFrame(rows)
    summary = []
    for n_init, group in frame.groupby("n_init"):
        row = {"n_init": n_init, "runs": len(group)}
        for col in ("ARI_reference", "S", "changed_aligned", "inertia"):
            for stat, value in (("mean", group[col].mean()),
                                ("std", group[col].std(ddof=settings["std_ddof"])),
                                ("min", group[col].min()), ("max", group[col].max())):
                row[f"{col}_{stat}"] = value
        summary.append(row)
    write_csv(METRICS / "e4.csv", frame)
    write_csv(METRICS / "e4_summary.csv", pd.DataFrame(summary))
    write_csv(METRICS / "e4_predictions.csv", pd.concat(predictions))
    write_csv(METRICS / "e4_cross.csv", pd.DataFrame(crosses))


def comparison():
    """E1 and E3 share the saved final predictions; never refit for E3."""
    scores = read_csv(METRICS / "test.csv").set_index("model")
    predictions = read_csv(METRICS / "predictions.csv")
    before = predictions.query("model == 'km3'").set_index("row_id")
    after = predictions.query("model == 'km_best'").set_index("row_id")
    if not before.index.equals(after.index) or before.index.has_duplicates:
        raise ValueError("Unpaired final customers")
    choice = json.loads((METRICS / "selection.json").read_text(encoding="utf-8"))
    if choice["run_id"] != CFG["run_id"] or choice["k"] != scores.at["km_best", "k"]:
        raise ValueError("Final model does not match registered selection")
    rows = []
    for key in SCORES:
        b, a = scores.at["km3", key], scores.at["km_best", key]
        rows.append({"metric": key, "before_model": "km3", "after_model": "km_best",
                     "before_k": 3, "after_k": choice["k"], "n": len(before),
                     "before": b, "after": a, "delta": a - b,
                     "preferred_direction": "lower" if key == "DB" else "higher",
                     "same_parameters": choice["same_as_km3"]})
    write_csv(METRICS / "e3.csv", pd.DataFrame(rows))
