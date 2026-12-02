"""Meaningful checks for split leakage, metric reconstruction and C handoff joins."""
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.config import ROOT, FEATURES, CLASSES, read_json, sha256
from src.data import load_data, frozen_cv
from src.models import make_model
from src.evaluate import aligned_predictions, metrics, detailed_metrics
from src.experiment import context


class DataContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.train = cls.data[cls.data.split == 'train'].reset_index(drop=True)
        cls.test = cls.data[cls.data.split == 'test'].reset_index(drop=True)

    def test_disjoint_features_and_complete_folds(self):
        self.assertEqual((len(self.train), len(self.test)), (10834, 2709))
        self.assertFalse(set(self.train.row_id) & set(self.test.row_id))
        tr = set(map(tuple, self.train[FEATURES].to_numpy()))
        te = set(map(tuple, self.test[FEATURES].to_numpy()))
        self.assertFalse(tr & te)
        validation_positions = []
        for ti, vi in frozen_cv(self.train):
            self.assertFalse(set(ti) & set(vi))
            self.assertEqual(len(ti) + len(vi), len(self.train))
            self.assertEqual(set(self.train.iloc[vi].Class), set(CLASSES))
            validation_positions.extend(vi)
        self.assertEqual(sorted(validation_positions), list(range(len(self.train))))

    def test_duplicate_audit_and_sample_contract(self):
        removed = pd.read_csv(ROOT / 'data/processed/removed_duplicates.csv')
        self.assertEqual(len(removed), 68)
        self.assertEqual(set(removed.Class), {'HOROZ'})
        self.assertTrue((removed.row_id > removed.retained_row_id).all())
        self.assertFalse(set(removed.row_id) & set(self.data.row_id))
        samples = pd.read_csv(ROOT / 'data/processed/display_samples.csv')
        self.assertEqual(len(samples.row_id.unique()), 35)
        self.assertTrue(set(samples.row_id) <= set(self.test.row_id))
        self.assertTrue((samples.y_true.value_counts() == 5).all())

    def test_scaler_is_fit_on_training_only_and_metadata_is_dropped(self):
        model = make_model('lr')
        transformer = model.named_steps['preprocess']
        frame = self.train.iloc[:100].copy()
        transformer.fit(frame)
        scaler = transformer.named_transformers_['numeric']
        np.testing.assert_allclose(scaler.mean_, frame[FEATURES].mean().to_numpy())
        self.assertEqual(scaler.n_samples_seen_, 100)
        changed = frame.copy()
        changed['row_id'] = -1e30
        changed['Class'] = 'INVALID'
        np.testing.assert_array_equal(transformer.transform(frame), transformer.transform(changed))
        self.assertEqual(transformer.transform(frame).shape, (100,16))

    def test_prediction_alignment_is_order_independent_and_strict(self):
        pred = pd.read_csv(ROOT / 'results/predictions/lr_test.csv')
        aligned = aligned_predictions(self.test, pred.sample(frac=1, random_state=42))
        self.assertEqual(aligned.row_id.tolist(), sorted(self.test.row_id))
        with self.assertRaises(ValueError):
            aligned_predictions(self.test, pred.iloc[:-1])
        with self.assertRaises(ValueError):
            aligned_predictions(self.test, pd.concat([pred, pred.iloc[:1]]))
        bad = pred.copy()
        bad.loc[0,'y_true'] = 'WRONG'
        with self.assertRaises(ValueError):
            aligned_predictions(self.test, bad)

    def test_cv_oof_and_ablation_can_be_recomputed(self):
        oof = pd.read_csv(ROOT / 'results/metrics/oof_predictions.csv')
        cv = pd.read_csv(ROOT / 'results/metrics/cv_folds.csv')
        self.assertEqual(len(cv), 15)
        self.assertEqual(len(oof), 3 * len(self.train))
        for (mid, fold), group in oof.groupby(['model_id','fold']):
            expected_ids = set(self.train.loc[self.train.fold == fold,'row_id'])
            self.assertEqual(set(group.row_id), expected_ids)
            value = f1_score(group.y_true, group.y_pred, labels=CLASSES, average='macro', zero_division=0)
            recorded = cv[(cv.model_id == mid) & (cv.fold == fold)].iloc[0].validation_macro_f1
            self.assertAlmostEqual(value, recorded, places=12)
        ab = pd.read_csv(ROOT / 'results/metrics/ablation_folds.csv')
        np.testing.assert_allclose(ab.delta_13_minus_16, ab.validation_macro_f1_13 - ab.validation_macro_f1_16, atol=1e-14)
        for row in ab.itertuples():
            self.assertAlmostEqual(row.validation_macro_f1_16, cv[(cv.model_id=='lr') & (cv.fold==row.fold)].iloc[0].validation_macro_f1)
            self.assertAlmostEqual(row.validation_macro_f1_13, cv[(cv.model_id=='lr_13') & (cv.fold==row.fold)].iloc[0].validation_macro_f1)

    def test_test_metrics_and_confusions_reconstruct_from_predictions(self):
        summary = pd.read_csv(ROOT / 'results/metrics/b_test_metrics.csv').set_index('model_id')
        recorded = pd.read_csv(ROOT / 'results/metrics/b_confusion.csv')
        for mid in ['dummy','lr']:
            pred = pd.read_csv(ROOT / f'results/predictions/{mid}_test.csv')
            aligned = aligned_predictions(self.test, pred)
            for key, value in metrics(aligned.Class, aligned.y_pred).items():
                self.assertAlmostEqual(value, summary.loc[mid,key], places=12)
            self.assertAlmostEqual(summary.loc[mid,'accuracy'], summary.loc[mid,'micro_f1'])
            pc, cm = detailed_metrics(aligned.Class, aligned.y_pred)
            self.assertEqual(cm['count'].sum(), 2709)
            self.assertEqual(pc.support.sum(), 2709)
            np.testing.assert_array_equal(cm['count'], recorded[recorded.model_id == mid]['count'])
            np.testing.assert_allclose(cm.groupby('true_class').row_fraction.sum(), 1.)

    def test_frozen_hashes(self):
        lock = read_json(ROOT / 'results/b_selection_lock.json')
        self.assertEqual(context()['run_id'], lock['run_id'])
        self.assertEqual(sha256(ROOT / 'results/metrics/cv_folds.csv'), lock['cv_folds_sha256'])
        self.assertFalse(lock['test_used_for_selection'])
        self.assertEqual(lock['model_ids'], ['dummy','lr'])


class CombinedFigureTests(unittest.TestCase):
    def test_pending_figures_with_temporary_contract_fixtures(self):
        # Synthetic model-ID fixtures exercise plotting only, never delivered as C results.
        import src.figures as figures
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp)
            (target / 'results/metrics').mkdir(parents=True)
            (target / 'data/processed').mkdir(parents=True)
            (target / 'results/b_selection_lock.json').write_bytes((ROOT / 'results/b_selection_lock.json').read_bytes())
            base = pd.read_csv(ROOT / 'results/predictions/lr_test.csv')
            predictions, summaries, matrices = [], [], []
            for mid in ['dummy','lr','svm','rf','svm_tuned']:
                frame = base.copy()
                frame['model_id'] = mid
                predictions.append(frame)
                summaries.append({'model_id':mid, **metrics(frame.y_true, frame.y_pred)})
                _, cm = detailed_metrics(frame.y_true, frame.y_pred)
                cm['model_id'] = mid
                matrices.append(cm)
            pd.concat(predictions).to_csv(target / 'results/metrics/all_predictions.csv', index=False)
            pd.DataFrame(summaries).to_csv(target / 'results/metrics/all_test_metrics.csv', index=False)
            pd.concat(matrices).to_csv(target / 'results/metrics/all_confusion.csv', index=False)
            pd.read_csv(ROOT / 'data/processed/display_samples.csv').to_csv(target / 'data/processed/display_samples.csv', index=False)
            with patch.object(figures, 'ROOT', target), patch.object(figures, 'OUT', target/'figures'), patch.object(figures, 'SOURCE', target/'sources'):
                figures.make_combined_figures()
            self.assertEqual(len(list((target/'figures').glob('*.png'))), 3)
            displayed = pd.read_csv(target/'sources/F06_pairs.csv')
            self.assertEqual(len(displayed), 175)
            self.assertEqual(displayed.groupby('model_id').row_id.nunique().tolist(), [35]*5)


if __name__ == '__main__':
    unittest.main()
