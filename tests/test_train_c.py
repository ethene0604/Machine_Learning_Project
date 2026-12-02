import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from src.config import CLASSES, FEATURES, read_json, sha256
from src.tune import train_c


class CTrainingTests(unittest.TestCase):
    def test_c_delivery_respects_frozen_folds_and_ignores_test_rows(self):
        train_labels = np.repeat(CLASSES, 10)
        train = pd.DataFrame(1. + np.arange(len(train_labels))[:, None] *
                             np.arange(1, len(FEATURES) + 1), columns=FEATURES)
        train = train.assign(Class=train_labels, fold=np.tile(np.arange(5), 14),
                             row_id=np.arange(len(train)), split='train')
        test = train.iloc[:7].assign(row_id=np.arange(70, 77), split='test', fold=-1,
                                     Class='UNSEEN', Area=1e12)
        data = pd.concat([test, train])

        with tempfile.TemporaryDirectory() as temp, patch('src.tune.load_data', return_value=data):
            directory = Path(temp)
            train_c(directory)
            manifest = read_json(directory / 'manifest.json')
            self.assertFalse(manifest['test_used_for_selection'])
            self.assertEqual(set(manifest['models']), {'svm', 'rf', 'svm_tuned'})
            for model_id, entry in manifest['models'].items():
                path = directory / entry['file']
                self.assertEqual(sha256(path), entry['sha256'])
                model = joblib.load(path)
                self.assertEqual(list(model.feature_names_in_), FEATURES)
                self.assertEqual(list(model.classes_), CLASSES)
                if model_id != 'rf':
                    scaler = model.named_steps['preprocess'].named_transformers_['numeric']
                    self.assertEqual(scaler.n_samples_seen_, 70)
                    np.testing.assert_allclose(scaler.mean_, train[FEATURES].mean())

            cv = pd.read_csv(directory / 'cv_folds_c.csv')
            self.assertEqual(cv.groupby('model_id').fold.apply(list).to_dict(),
                             {'rf': list(range(5)), 'svm': list(range(5))})
            self.assertEqual(set(cv.n_validation), {14})
            grid = pd.read_csv(directory / 'grid_results.csv')
            self.assertEqual(len(grid), 9)
            self.assertEqual(list(zip(grid.C, grid.gamma)),
                             [(c, g) for c in [.1, 1., 10.] for g in ['scale', '0.01', '0.1']])
            validation = grid[[f'split{i}_validation_macro_f1' for i in range(5)]]
            np.testing.assert_allclose(grid.validation_macro_f1_mean, validation.mean(axis=1))
            best = grid.iloc[grid.validation_macro_f1_mean.argmax()]
            chosen = read_json(directory / 'best_params.json')['best_params']
            self.assertEqual(chosen['C'], best.C)
            self.assertEqual(str(chosen['gamma']), best.gamma)
