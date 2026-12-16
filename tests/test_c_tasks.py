"""Acceptance checks against the experiment plan, including independent refits."""
import json
from itertools import permutations
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (adjusted_rand_score, silhouette_score,
                             calinski_harabasz_score, davies_bouldin_score)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data import ROOT, CFG, METRICS, MODELS, FIGURES, load_data, folds, read_csv
from src.search import select, summarize


def result(name):
    return read_csv(METRICS / f"{name}.csv")


class CTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.aux, cls.split = load_data()
        cls.train = cls.x.loc[cls.split.fold > 0]
        cls.test = cls.x.loc[cls.split.fold == 0]

    def test_plan_parameters(self):
        self.assertEqual(CFG["candidates"], [2, 3, 4, 5, 6])
        self.assertEqual(CFG["gmm3"], dict(n_components=3, covariance_type="full",
            n_init=5, max_iter=300, reg_covar=1e-6, tol=.001, init_params="kmeans"))
        config = json.loads((ROOT / "configs/c_tasks.json").read_text(encoding="utf-8"))
        self.assertEqual(config["run_id"], CFG["run_id"])
        self.assertEqual(config["stability"], dict(k=3, baseline_seed=42,
            baseline_n_init=20, seeds=list(range(10)), n_init=[1, 20], std_ddof=0,
            population="352 training customers only"))

    def test_selection_invalid_folds_and_ties(self):
        frame = result("cv")
        with self.assertRaises(ValueError):
            summarize(frame.iloc[1:])
        with patch("src.search.load_data"), patch("src.search.write_csv"), patch("src.search.write_json"):
            frame.loc[frame.model.str.startswith("km"), "S"] = .25
            with patch("src.search.read_csv", return_value=frame):
                self.assertEqual(select()["k"], 2)
            frame.loc[(frame.model == "km2") & (frame.fold == 1), "S"] = np.nan
            with patch("src.search.read_csv", return_value=frame):
                self.assertEqual(select()["k"], 3)
            frame.loc[frame.model.str.startswith("km"), "S"] = np.nan
            with patch("src.search.read_csv", return_value=frame):
                self.assertIsNone(select()["k"])

    @threadpool_limits.wrap(limits=1)
    def test_all_cv_refits_in_fold_space(self):
        scores, assignments = result("cv"), result("cv_predictions")
        self.assertEqual(len(scores), 30)
        self.assertEqual(len(assignments), 352 * 6)
        for fold, train, valid in folds(self.x, self.split):
            scaler = StandardScaler().fit(np.log1p(train))
            ztrain, zvalid = scaler.transform(np.log1p(train)), scaler.transform(np.log1p(valid))
            for name, k in [(f"km{k}", k) for k in range(2, 7)] + [("gmm3", 3)]:
                model = (GaussianMixture(random_state=42, **CFG["gmm3"]) if name == "gmm3"
                         else KMeans(n_clusters=k, random_state=42, **CFG["kmeans"]))
                model.fit(ztrain)
                labels = model.predict(zvalid)
                saved = assignments.query("fold == @fold and model == @name").set_index("row_id")
                self.assertTrue(saved.index.equals(valid.index))
                np.testing.assert_array_equal(labels, saved.cluster)
                row = scores.query("fold == @fold and model == @name").iloc[0]
                self.assertEqual(row.n_train, len(train))
                self.assertEqual(row.q, len(np.unique(labels)))
                self.assertEqual(row.iterations, model.n_iter_)
                self.assertTrue(pd.isna(row.warning))
                for metric, fun in [("S", silhouette_score), ("CH", calinski_harabasz_score),
                                    ("DB", davies_bouldin_score)]:
                    self.assertAlmostEqual(row[metric], fun(zvalid, labels), places=12)
                if name == "gmm3":
                    self.assertTrue(model.converged_)
                    self.assertTrue(row.converged)

    @threadpool_limits.wrap(limits=1)
    def test_gmm_final_refit_and_posterior(self):
        scaler = StandardScaler().fit(np.log1p(self.train))
        model = GaussianMixture(random_state=42, **CFG["gmm3"]).fit(scaler.transform(np.log1p(self.train)))
        z = scaler.transform(np.log1p(self.test))
        saved = result("predictions").query("model == 'gmm3'").set_index("row_id")
        self.assertTrue(saved.index.equals(self.test.index))
        np.testing.assert_array_equal(model.predict(z), saved.cluster)
        np.testing.assert_allclose(model.predict_proba(z).max(axis=1), saved.max_posterior, atol=1e-12)
        pipe = joblib.load(MODELS / "gmm3.joblib")
        self.assertTrue(pipe["model"].converged_)
        np.testing.assert_allclose(pipe["model"].weights_, model.weights_, atol=1e-12)

    def test_e3_pairing_deltas_and_cross(self):
        table, scores = result("e3"), result("test").set_index("model")
        predictions = result("predictions")
        self.assertEqual(list(table.metric), ["S", "CH", "DB"])
        for row in table.itertuples():
            self.assertEqual(row.n, 88)
            self.assertEqual(row.before_k, 3)
            self.assertEqual(row.after_k, scores.at["km_best", "k"])
            self.assertEqual(row.before, scores.at["km3", row.metric])
            self.assertEqual(row.after, scores.at["km_best", row.metric])
            self.assertAlmostEqual(row.delta, row.after - row.before, places=14)
        wide = predictions.pivot(index="row_id", columns="model", values="cluster")
        self.assertEqual(len(wide), 88)
        self.assertFalse(wide.isna().any().any())
        for ref in ("gmm3", "km_best"):
            actual = pd.crosstab(wide.km3, wide[ref]).to_numpy()
            saved = result("km3_vs_" + ref).drop(columns="km3").to_numpy()
            np.testing.assert_array_equal(saved, actual)

    @threadpool_limits.wrap(limits=1)
    def test_e4_twenty_refits_and_alignment(self):
        records, predictions, crosses = result("e4"), result("e4_predictions"), result("e4_cross")
        self.assertEqual(len(records), 20)
        self.assertEqual(set(zip(records.n_init, records.seed)),
                         {(n, s) for n in (1, 20) for s in range(10)})
        self.assertEqual(len(predictions), 20 * 352)
        self.assertEqual(len(crosses), 20 * 9)
        z = StandardScaler().fit_transform(np.log1p(self.train))
        reference = KMeans(n_clusters=3, random_state=42, **CFG["kmeans"]).fit_predict(z)
        base = joblib.load(MODELS / "e4_reference.joblib")
        np.testing.assert_array_equal(base.predict(self.train), reference)
        for row in records.itertuples():
            params = dict(CFG["kmeans"], n_init=row.n_init)
            model = KMeans(n_clusters=3, random_state=row.seed, **params).fit(z)
            labels = model.predict(z)
            group = predictions.query("n_init == @row.n_init and seed == @row.seed").set_index("row_id")
            self.assertTrue(group.index.equals(self.train.index))
            np.testing.assert_array_equal(group.cluster, labels)
            np.testing.assert_array_equal(group.reference, reference)
            self.assertAlmostEqual(row.ARI_reference, adjusted_rand_score(reference, labels), places=14)
            self.assertAlmostEqual(row.S, silhouette_score(z, labels), places=12)
            self.assertAlmostEqual(row.inertia, model.inertia_, places=9)
            changed = group.reference != group.aligned_cluster
            np.testing.assert_array_equal(group.changed_aligned, changed)
            self.assertEqual(row.changed_aligned, changed.sum())
            best_changes = min(np.count_nonzero(reference != np.array(p)[labels])
                               for p in permutations(range(3)))
            self.assertEqual(row.changed_aligned, best_changes)
            mapping = group[["cluster", "aligned_cluster"]].drop_duplicates()
            self.assertEqual(mapping.cluster.nunique(), 3)
            self.assertEqual(mapping.aligned_cluster.nunique(), 3)
            self.assertAlmostEqual(adjusted_rand_score(labels, group.aligned_cluster), 1)
            cross = crosses.query("n_init == @row.n_init and seed == @row.seed")
            actual = pd.crosstab(reference, labels).reindex(index=range(3), columns=range(3), fill_value=0)
            np.testing.assert_array_equal(cross.pivot(index="reference", columns="cluster", values="n"), actual)

    def test_e4_summary_and_c_figures(self):
        records, summary = result("e4"), result("e4_summary").set_index("n_init")
        for n_init, group in records.groupby("n_init"):
            self.assertEqual(summary.at[n_init, "runs"], 10)
            for metric in ("ARI_reference", "S", "changed_aligned", "inertia"):
                for stat, value in (("mean", group[metric].mean()),
                                    ("std", group[metric].std(ddof=0)),
                                    ("min", group[metric].min()), ("max", group[metric].max())):
                    self.assertAlmostEqual(summary.at[n_init, metric + "_" + stat], value, places=10)
        for name in ("F05_k", "F06_delta", "F07_init"):
            with Image.open(FIGURES / f"{name}.png") as im:
                self.assertAlmostEqual(im.info["dpi"][0], 300, places=1)
                self.assertGreater(im.width, 1500)
                im.verify()
