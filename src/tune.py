"""Train C models using the frozen training split and produce the B handoff."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .config import CLASSES, FEATURES, ROOT, read_json, save_csv, sha256, write_json
from .data import frozen_cv, load_data
from .evaluate import metrics
from .experiment import context, tagged
from .models import make_pipeline


def baseline_folds(models, X, y, folds):
    records = []
    for model_id, pipeline in models.items():
        for fold, (ti, vi) in enumerate(folds):
            model = clone(pipeline)
            X_train, y_train, X_val, y_val = X.iloc[ti], y.iloc[ti], X.iloc[vi], y.iloc[vi]
            start = perf_counter()
            model.fit(X_train, y_train)
            fit_seconds = perf_counter() - start
            start = perf_counter()
            pred_train, pred_val = model.predict(X_train), model.predict(X_val)
            predict_seconds = perf_counter() - start
            scores = {'model_id': model_id, 'fold': fold, 'n_features': len(FEATURES),
                      'n_train': len(ti), 'n_validation': len(vi),
                      'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds}
            scores.update({f'train_{key}': value for key, value in metrics(y_train, pred_train).items()})
            scores.update({f'validation_{key}': value for key, value in metrics(y_val, pred_val).items()})
            records.append(scores)
            print(f'{model_id} fold {fold}: validation macro F1={scores["validation_macro_f1"]:.6f}',
                  flush=True)
    return pd.DataFrame(records)


def grid_table(search, n_folds):
    results = search.cv_results_
    table = pd.DataFrame([{'C': p['clf__C'], 'gamma': p['clf__gamma']} for p in results['params']])
    for name, key in [('train', 'train'), ('validation', 'test')]:
        fold_columns = []
        for fold in range(n_folds):
            column = f'split{fold}_{name}_macro_f1'
            table[column] = results[f'split{fold}_{key}_score']
            fold_columns.append(column)
        table[f'{name}_macro_f1_mean'] = results[f'mean_{key}_score']
        table[f'{name}_macro_f1_std'] = table[fold_columns].std(axis=1, ddof=1)
    for name in ('mean_fit_time', 'std_fit_time', 'mean_score_time', 'std_score_time'):
        table[name] = results[name]
    table['rank'] = results['rank_test_score']
    return table


def train_c(directory):
    directory = Path(directory).resolve()
    config = read_json(ROOT / 'configs/experiment.json')['c']
    meta = context()
    data = load_data()
    train = data.loc[data.split == 'train'].sort_values('row_id').reset_index(drop=True)
    X, y = train[FEATURES], train.Class
    folds = list(frozen_cv(train))
    models = {
        'svm': make_pipeline(SVC(**config['svm'])),
        'rf': make_pipeline(RandomForestClassifier(**config['rf'], n_jobs=1), scale=False),
    }
    # ParameterGrid iterates the configured C values in order, then gamma values.
    # With refit=True, GridSearchCV selects the first candidate in an exact tie.
    search = GridSearchCV(
        models['svm'], config['grid'], cv=folds, n_jobs=1, refit=True,
        scoring=make_scorer(f1_score, labels=CLASSES, average='macro', zero_division=0, pos_label=None),
        return_train_score=True, error_score='raise', verbose=1,
    )
    with threadpool_limits(limits=1):
        baseline = baseline_folds(models, X, y, folds)
        search.fit(X, y)
        fit_seconds = {'svm_tuned': search.refit_time_}
        for model_id, model in models.items():
            start = perf_counter()
            model.fit(X, y)
            fit_seconds[model_id] = perf_counter() - start
    fitted = {**models, 'svm_tuned': search.best_estimator_}
    grid = grid_table(search, len(folds))
    best = {key.removeprefix('clf__'): value for key, value in search.best_params_.items()}
    print(f'Best SVM: {best}, mean validation macro F1={search.best_score_:.6f}', flush=True)
    manifest = {key: meta[key] for key in ('run_id', 'raw_sha256', 'split_sha256', 'features', 'classes')}
    manifest.update(sklearn_version=meta['software']['scikit-learn'],
                    test_used_for_selection=False, models={})
    best_params = {**meta, 'best_params': best, 'best_index': int(search.best_index_),
                   'validation_macro_f1': search.best_score_, 'selection': config['selection'],
                   'n_train': len(train), 'n_folds': len(folds), 'fit_seconds': fit_seconds,
                   'grid_timing': 'GridSearchCV wall seconds; score time includes validation prediction and scoring',
                   'test_used_for_selection': False}
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as stage:
        stage = Path(stage)
        for model_id, model in fitted.items():
            path = stage / f'{model_id}.joblib'
            joblib.dump(model, path, compress=3)
            manifest['models'][model_id] = {'file': path.name, 'sha256': sha256(path)}
        save_csv(tagged(baseline, meta), stage / 'cv_folds_c.csv')
        save_csv(tagged(grid, meta), stage / 'grid_results.csv')
        write_json(stage / 'best_params.json', best_params)
        for path in stage.iterdir():
            path.replace(directory / path.name)
        write_json(directory / 'manifest.json', manifest)
