import json
import os
import unittest

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data import FEATURES, FIGURES, METRICS, MODELS, PROCESSED, folds, load_data, read_csv, validate
from src.evaluate import evaluate, profiles
from src.models import kmeans
from src.search import summarize

os.environ["LOKY_MAX_CPU_COUNT"] = "1"


def result(name):
    return read_csv(METRICS / f"{name}.csv")


class Delivery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.aux, cls.split = load_data()
        cls.train = cls.x.loc[cls.split.fold > 0]
        cls.test = cls.x.loc[cls.split.fold == 0]

    def test_raw_and_split(self):
        self.assertEqual(list(self.x), FEATURES)
        for name, frame in (("spending", self.x), ("auxiliary", self.aux)):
            pd.testing.assert_frame_equal(read_csv(PROCESSED / f"{name}.csv").set_index("row_id"), frame)
        train, test = train_test_split(np.arange(1, 441), test_size=.2, random_state=42)
        np.testing.assert_array_equal(self.test.index, sorted(test))
        self.assertEqual(self.split.fold.value_counts().sort_index().tolist(), [88, 71, 71, 70, 70, 70])
        for i, (_, idx) in enumerate(KFold(5, shuffle=True, random_state=42).split(train), 1):
            np.testing.assert_array_equal(self.split.index[self.split.fold == i], np.sort(train)[idx])

    def test_reject_bad_input(self):
        for name, value in (("Fresh", -1), ("Milk", np.nan), ("Channel", 3), ("Region", 0)):
            df = self.aux.join(self.x)
            df.loc[1, name] = value
            with self.assertRaises(ValueError):
                validate(df)

    def test_six_dimensions_only(self):
        pipe = kmeans()["pre"].fit(self.train.join(self.aux))
        augmented = self.test.assign(Channel=999, Region=-1, row_id=1000)
        expected = StandardScaler().fit(np.log1p(self.train)).transform(np.log1p(self.test))
        np.testing.assert_allclose(pipe.transform(augmented), expected)
        with self.assertRaises(ValueError):
            evaluate(expected[:, :2], np.zeros(len(expected)))

    def test_degenerate_scores_and_empty_profile(self):
        for labels in ([0] * 4, range(4)):
            row = evaluate(np.ones((4, 6)), labels)
            self.assertTrue(row["reason"])
            self.assertTrue(all(np.isnan(row[c]) for c in ("S", "CH", "DB")))
        frame = profiles(self.x.iloc[:4], self.aux.Channel.iloc[:4], [0, 0, 2, 2], 3)
        self.assertEqual(frame.n.tolist(), [2, 0, 2])
        self.assertTrue(np.isnan(frame.loc[1, "Fresh_median"]))

    def test_cv_selection(self):
        cv = result("cv")
        self.assertEqual(len(cv), 30)
        summary = result("cv_summary").set_index("model")
        for name, group in cv.groupby("model"):
            self.assertEqual(sorted(group.fold), [1, 2, 3, 4, 5])
            for key in ("S", "CH", "DB"):
                self.assertAlmostEqual(summary.loc[name, key + "_mean"], np.mean(group[key]))
                self.assertAlmostEqual(summary.loc[name, key + "_std"], np.std(group[key], ddof=0))
        winner = summary.drop(index="gmm3").sort_values(["S_mean", "k"], ascending=[False, True])
        choice = json.loads((METRICS / "selection.json").read_text(encoding="utf-8"))
        self.assertEqual(choice["k"], winner.k.iloc[0])
        cv.loc[0, "S"] = np.nan
        self.assertTrue(np.isnan(summarize(cv).set_index("model").loc[cv.model[0], "S_mean"]))

    @threadpool_limits.wrap(limits=1)
    def test_fold_pca_and_pairing(self):
        e5 = result("e5").set_index("fold")
        pairs = result("e5_predictions")
        self.assertEqual(sorted(pairs.row_id), list(self.train.index))
        for i, train, valid in folds(self.x, self.split):
            pipe = kmeans(pca=True).fit(train)
            self.assertEqual(pipe["pca"].n_samples_, len(train))
            z = StandardScaler().fit(np.log1p(train)).transform(np.log1p(valid))
            p = pairs[pairs.fold == i].set_index("row_id")
            self.assertTrue(p.index.equals(valid.index))
            np.testing.assert_array_equal(pipe.predict(valid), p.cluster_2d)
            s6 = silhouette_score(z, p.cluster)
            s2 = silhouette_score(z, p.cluster_2d)
            self.assertAlmostEqual(s6, e5.at[i, "S_6d"])
            self.assertAlmostEqual(s2, e5.at[i, "S"])
            self.assertAlmostEqual(s2 - s6, e5.at[i, "delta_S"])
            self.assertAlmostEqual(pipe["pca"].explained_variance_ratio_.sum(), e5.at[i, "evr_2d"])

    @threadpool_limits.wrap(limits=1)
    def test_final_models_metrics_and_profiles(self):
        scores = result("test").set_index("model")
        predictions = result("predictions")
        display = result("display").set_index("row_id")
        proj = joblib.load(MODELS / "display.joblib")
        self.assertEqual(proj["pca"].n_samples_, 352)
        np.testing.assert_allclose(proj.transform(self.test), display[["PC1", "PC2"]])
        self.assertEqual(set(scores.index), {"km3", "gmm3", "km_best"})
        z = StandardScaler().fit(np.log1p(self.train)).transform(np.log1p(self.test))
        for name, row in scores.iterrows():
            pipe = joblib.load(MODELS / f"{name}.joblib")
            pred = predictions[predictions.model == name].set_index("row_id")
            self.assertTrue(pred.index.equals(self.test.index))
            np.testing.assert_array_equal(pred.cluster, pipe.predict(self.test))
            np.testing.assert_array_equal(pred.cluster, display[name])
            self.assertAlmostEqual(row.S, silhouette_score(z, pred.cluster))
            self.assertAlmostEqual(row.CH, calinski_harabasz_score(z, pred.cluster))
            self.assertAlmostEqual(row.DB, davies_bouldin_score(z, pred.cluster))
            self.assertAlmostEqual(row.ARI_channel, adjusted_rand_score(pred.cluster, pred.Channel))
            p = result("profiles").query("model == @name").set_index("cluster")
            self.assertEqual(p.n.sum(), 88)
            self.assertEqual(len(p), row.k)
            np.testing.assert_array_equal(p.channel_1 + p.channel_2, p.n)
            for cluster, group in pred.groupby("cluster"):
                self.assertEqual(p.at[cluster, "n"], len(group))
                for col in FEATURES:
                    self.assertEqual(p.at[cluster, col + "_median"], group[col].median())
                    iqr = group[col].quantile(.75) - group[col].quantile(.25)
                    self.assertEqual(p.at[cluster, col + "_iqr"], iqr)

    def test_figures(self):
        for name in ["F01_spend", "F02_clusters", "F03_metrics", "F04_profiles", "F08_pca"]:
            with Image.open(FIGURES / f"{name}.png") as im:
                self.assertAlmostEqual(im.info["dpi"][0], 300, places=1)
                im.verify()
