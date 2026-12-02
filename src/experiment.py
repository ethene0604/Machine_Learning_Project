import importlib.metadata
import os
import platform
import time
import warnings
from datetime import datetime, timezone
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
from .config import (ROOT, RAW, FEATURES, FEATURES_13, CLASSES, sha256,
                     write_json, read_json, save_csv)
from .data import load_data, frozen_cv
from .models import make_model
from .evaluate import metrics, detailed_metrics, aligned_predictions


def code_hash():
    files = [ROOT / 'main.py'] + sorted((ROOT / 'src').glob('*.py'))
    return hashlib.sha256(b''.join(p.name.encode() + p.read_bytes() for p in files)).hexdigest()


def context():
    audit = read_json(ROOT / 'data/processed/audit.json')
    run_id = 'b_' + hashlib.sha256((audit['raw_sha256'] + audit['split_sha256'] + code_hash()).encode()).hexdigest()[:12]
    return {'run_id': run_id, 'raw_sha256': sha256(RAW), 'split_sha256': audit['split_sha256'],
            'code_sha256': code_hash(), 'seed': 42, 'features': FEATURES, 'classes': CLASSES,
            'software': {p: importlib.metadata.version(p) for p in
                         ['numpy', 'scipy', 'pandas', 'scikit-learn', 'matplotlib', 'openpyxl', 'joblib', 'threadpoolctl',
                          'pillow', 'contourpy', 'cycler', 'fonttools', 'kiwisolver', 'packaging', 'pyparsing',
                          'python-dateutil', 'six', 'et-xmlfile']},
            'python': platform.python_version(), 'os': platform.platform(),
            'cpu': platform.processor(), 'logical_cpu_count': os.cpu_count(),
            'parallelism': 'serial fits, BLAS/OpenMP threads limited to 1',
            'timing': 'perf_counter wall seconds, fit only; predict measured separately; no IO included',
            'timestamp_utc': datetime.now(timezone.utc).isoformat()}


def tagged(frame, meta):
    frame = frame.copy()
    frame.insert(0, 'run_id', meta['run_id'])
    return frame


def train_eda(train):
    rows = []
    for label, group in train.groupby('Class'):
        for feature in FEATURES:
            q = group[feature].quantile([.25, .5, .75])
            rows.append({'Class': label, 'feature': feature, 'n': len(group),
                         'q25': q.loc[.25], 'median': q.loc[.5], 'q75': q.loc[.75]})
    save_csv(pd.DataFrame(rows), ROOT / 'results/metrics/train_feature_summary.csv')
    corr = train[FEATURES].corr(method='spearman').rename_axis('feature').reset_index()
    save_csv(corr, ROOT / 'results/metrics/train_spearman.csv')
    save_csv(train[['row_id', 'Class', 'Area', 'Compactness']], ROOT / 'results/metrics/train_shape.csv')
    # Outlier flags are descriptive only; no sample is removed.
    flags = []
    for feature in FEATURES:
        q1, q3 = train[feature].quantile([.25, .75])
        mask = (train[feature] < q1 - 1.5 * (q3 - q1)) | (train[feature] > q3 + 1.5 * (q3 - q1))
        for row in train.loc[mask, ['row_id', 'Class', feature]].itertuples(index=False, name=None):
            flags.append({'row_id': row[0], 'Class': row[1], 'feature': feature, 'value': row[2]})
    save_csv(pd.DataFrame(flags), ROOT / 'results/metrics/train_outlier_flags.csv')


def cross_validate():
    data = load_data()
    train = data[data.split == 'train'].sort_values('row_id').reset_index(drop=True)
    meta = context()
    train_eda(train)
    records, oof = [], []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for mid, features in [('dummy', FEATURES), ('lr', FEATURES), ('lr_13', FEATURES_13)]:
            for fold, (ti, vi) in enumerate(frozen_cv(train)):
                a, b = train.iloc[ti], train.iloc[vi]
                model = make_model('lr' if mid == 'lr_13' else mid, features)
                start = time.perf_counter()
                model.fit(a[FEATURES], a.Class)
                fit_seconds = time.perf_counter() - start
                start = time.perf_counter()
                pred_train, pred_val = model.predict(a[FEATURES]), model.predict(b[FEATURES])
                predict_seconds = time.perf_counter() - start
                row = {'model_id': mid, 'fold': fold, 'n_features': len(features),
                       'n_train': len(a), 'n_validation': len(b), 'fit_seconds': fit_seconds,
                       'predict_seconds': predict_seconds}
                for prefix, y, pred in [('train', a.Class, pred_train), ('validation', b.Class, pred_val)]:
                    row.update({prefix + '_' + k: v for k, v in metrics(y, pred).items()})
                records.append(row)
                oof.extend({'model_id': mid, 'fold': fold, 'row_id': rid, 'y_true': y, 'y_pred': p}
                           for rid, y, p in zip(b.row_id, b.Class, pred_val))
                print(f'{mid} fold {fold}: validation macro F1={row["validation_macro_f1"]:.6f}', flush=True)
    scores = pd.DataFrame(records)
    save_csv(tagged(scores, meta), ROOT / 'results/metrics/cv_folds.csv')
    save_csv(tagged(pd.DataFrame(oof), meta), ROOT / 'results/metrics/oof_predictions.csv')
    summary = scores.groupby('model_id')[['train_macro_f1', 'validation_macro_f1', 'fit_seconds']].agg(['mean', 'std'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    save_csv(tagged(summary.reset_index(), meta), ROOT / 'results/metrics/cv_summary.csv')
    paired = scores[scores.model_id == 'lr'][['fold', 'validation_macro_f1']].merge(
        scores[scores.model_id == 'lr_13'][['fold', 'validation_macro_f1']], on='fold', suffixes=('_16', '_13'))
    paired['delta_13_minus_16'] = paired.validation_macro_f1_13 - paired.validation_macro_f1_16
    save_csv(tagged(paired, meta), ROOT / 'results/metrics/ablation_folds.csv')
    write_json(ROOT / 'results/run_metadata.json', meta)
    # Pin exact installed versions used, rather than claiming the proposed 1.5.2 was used.
    (ROOT / 'requirements.txt').write_text(
        '# Actual experimental environment: Python ' + meta['python'] + '\n' +
        '\n'.join(k + '==' + v for k, v in meta['software'].items()) + '\n', encoding='utf-8')


def freeze():
    meta = read_json(ROOT / 'results/run_metadata.json')
    current = context()
    for key in ['run_id', 'code_sha256', 'raw_sha256', 'split_sha256', 'software', 'python']:
        if current[key] != meta[key]:
            raise ValueError('CV provenance differs from current code/data/environment; rerun cv.')
    # Freeze B's predetermined configurations BEFORE independent test inference.
    lock = {**meta, 'model_ids': ['dummy', 'lr'],
            'parameters': {'dummy': {'strategy': 'most_frequent'},
                           'lr': {'C': 1., 'solver': 'lbfgs', 'max_iter': 2000, 'class_weight': None}},
            'test_used_for_selection': False, 'cv_folds_sha256': sha256(ROOT / 'results/metrics/cv_folds.csv')}
    write_json(ROOT / 'results/b_selection_lock.json', lock)
    # Concrete machine-readable C contract; placeholders must be replaced by C.
    contract = {k: lock[k] for k in ['raw_sha256', 'split_sha256', 'features', 'classes']}
    contract.update({'sklearn_version': lock['software']['scikit-learn'], 'test_used_for_selection': False,
                     'models': {m: {'file': m + '.joblib', 'sha256': 'REPLACE_WITH_ACTUAL_SHA256'}
                                for m in ['svm', 'rf', 'svm_tuned']}})
    write_json(ROOT / 'configs/c_manifest.template.json', contract)


def evaluate_b():
    lock = read_json(ROOT / 'results/b_selection_lock.json')
    if sha256(RAW) != lock['raw_sha256'] or sha256(ROOT / 'data/processed/split.csv') != lock['split_sha256']:
        raise ValueError('B frozen source/split changed.')
    if context()['run_id'] != lock['run_id'] or context()['software'] != lock['software']:
        raise ValueError('Frozen provenance differs; rerun cv and freeze.')
    if sha256(ROOT / 'results/metrics/cv_folds.csv') != lock['cv_folds_sha256']:
        raise ValueError('CV results changed after freeze.')
    data = load_data()
    train, test = data[data.split == 'train'], data[data.split == 'test']
    overall, class_rows, confusion_rows = [], [], []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for mid in ['dummy', 'lr']:
            model = make_model(mid)
            start = time.perf_counter()
            model.fit(train[FEATURES], train.Class)
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            pred = model.predict(test[FEATURES])
            predict_seconds = time.perf_counter() - start
            predictions = pd.DataFrame({'row_id': test.row_id, 'y_true': test.Class, 'y_pred': pred})
            predictions = tagged(predictions, lock)
            predictions.insert(1, 'model_id', mid)
            save_csv(predictions, ROOT / f'results/predictions/{mid}_test.csv')
            job_path = ROOT / f'results/models/{mid}.joblib'
            job_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, job_path)
            overall.append({'model_id': mid, 'n_test': len(test), 'fit_seconds': fit_seconds,
                            'predict_seconds': predict_seconds, **metrics(test.Class, pred)})
            per_class, cm = detailed_metrics(test.Class, pred)
            per_class.insert(0, 'model_id', mid)
            cm.insert(0, 'model_id', mid)
            class_rows.append(per_class)
            confusion_rows.append(cm)
            if mid == 'lr':
                coefs = pd.DataFrame(model.named_steps['clf'].coef_, columns=FEATURES)
                coefs.insert(0, 'Class', model.named_steps['clf'].classes_)
                coefs['intercept'] = model.named_steps['clf'].intercept_
                save_csv(tagged(coefs, lock), ROOT / 'results/metrics/lr_coefficients.csv')
            print(f'{mid}: test macro F1={overall[-1]["macro_f1"]:.6f}', flush=True)
    for name, frame in [('b_test_metrics', pd.DataFrame(overall)), ('b_per_class', pd.concat(class_rows)),
                        ('b_confusion', pd.concat(confusion_rows))]:
        save_csv(tagged(frame, lock), ROOT / f'results/metrics/{name}.csv')
    # Error trace includes original values for D's analysis. Never used for parameter selection.
    lr = pd.read_csv(ROOT / 'results/predictions/lr_test.csv')
    errors = lr[lr.y_true != lr.y_pred].merge(test[['row_id'] + FEATURES], on='row_id', validate='one_to_one')
    save_csv(errors, ROOT / 'results/metrics/lr_error_trace.csv')


def integrate_c(directory):
    """Consume C's selected, FITTED pipelines. No fitting or tuning occurs here."""
    from pathlib import Path
    directory = Path(directory).resolve()
    manifest = read_json(directory / 'manifest.json')
    lock = read_json(ROOT / 'results/b_selection_lock.json')
    for key in ['raw_sha256', 'split_sha256', 'features', 'classes']:
        if manifest[key] != lock[key]:
            raise ValueError('C manifest mismatch: ' + key)
    if manifest.get('run_id', lock['run_id']) != lock['run_id']:
        raise ValueError('C manifest does not match the frozen run.')
    if manifest['sklearn_version'] != lock['software']['scikit-learn'] or (
        manifest['sklearn_version'] != importlib.metadata.version('scikit-learn')
    ):
        raise ValueError('C pipelines require the same scikit-learn version.')
    if manifest.get('test_used_for_selection') is not False:
        raise ValueError('C must confirm test was not used for selection.')
    if set(manifest['models']) != {'svm', 'rf', 'svm_tuned'}:
        raise ValueError('Require all three C models.')
    resolved = {}
    for mid, entry in manifest['models'].items():
        path = (directory / entry['file']).resolve()
        if not path.is_relative_to(directory) or sha256(path) != entry['sha256']:
            raise ValueError('Invalid model path/hash: ' + mid)
        resolved[mid] = path
    # Save signed-by-hash model configuration before any C test inference.
    write_json(ROOT / 'results/c_integration_lock.json', manifest)
    data = load_data()
    test = data[data.split == 'test']
    all_predictions = [pd.read_csv(ROOT / f'results/predictions/{m}_test.csv') for m in ['dummy', 'lr']]
    for frame in all_predictions:
        if set(frame.run_id) != {lock['run_id']}:
            raise ValueError('B predictions do not match the frozen run.')
        aligned_predictions(test, frame)
    for mid in ['svm', 'rf', 'svm_tuned']:
        model = joblib.load(resolved[mid])  # Only load artifacts supplied by trusted teammate C.
        if list(model.feature_names_in_) != FEATURES:
            raise ValueError('C fitted inputs must be exactly the 16 feature whitelist.')
        with threadpool_limits(limits=1):
            pred = model.predict(test[FEATURES])
        frame = tagged(pd.DataFrame({'row_id': test.row_id, 'y_true': test.Class, 'y_pred': pred}), lock)
        frame.insert(1, 'model_id', mid)
        aligned_predictions(test, frame)
        all_predictions.append(frame)
    combined = pd.concat(all_predictions, ignore_index=True)
    summaries, per_classes, matrices = [], [], []
    for mid, group in combined.groupby('model_id', sort=False):
        aligned = aligned_predictions(test, group)
        summaries.append({'model_id': mid, 'n_test': len(aligned), **metrics(aligned.Class, aligned.y_pred)})
        pc, cm = detailed_metrics(aligned.Class, aligned.y_pred)
        pc.insert(0, 'model_id', mid)
        cm.insert(0, 'model_id', mid)
        per_classes.append(pc)
        matrices.append(cm)
    save_csv(combined, ROOT / 'results/metrics/all_predictions.csv')
    save_csv(tagged(pd.DataFrame(summaries), lock), ROOT / 'results/metrics/all_test_metrics.csv')
    save_csv(tagged(pd.concat(per_classes), lock), ROOT / 'results/metrics/all_per_class.csv')
    save_csv(tagged(pd.concat(matrices), lock), ROOT / 'results/metrics/all_confusion.csv')
    print('Integrated C fitted models; no C training/tuning executed.', flush=True)
