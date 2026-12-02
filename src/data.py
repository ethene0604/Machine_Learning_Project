"""Read original XLSX without rounding; freeze row IDs and CV folds."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from .config import ROOT, RAW, FEATURES, CLASSES, SEED, sha256, write_json, read_json, save_csv


def audit_frame(frame):
    if list(frame.columns) != FEATURES + ['Class']:
        raise ValueError('Unexpected columns/order; require original XLSX spelling and 17 columns.')
    if set(frame.Class) != set(CLASSES):
        raise ValueError('Unexpected class labels.')
    x = frame[FEATURES]
    if not all(pd.api.types.is_numeric_dtype(x[c]) for c in FEATURES):
        raise ValueError('All 16 inputs must be numeric.')
    checks = {
        'missing_cells': int(frame.isna().sum().sum()),
        'nonfinite_inputs': int((~np.isfinite(x.to_numpy())).sum()),
        'nonpositive_inputs': int((x <= 0).sum().sum()),
        'major_below_minor': int((x.MajorAxisLength < x.MinorAxisLength).sum()),
        'convex_below_area': int((x.ConvexArea < x.Area).sum()),
        'invalid_eccentricity': int((~x.Eccentricity.between(0, 1)).sum()),
        'invalid_extent': int(((x.Extent <= 0) | (x.Extent > 1)).sum()),
        'invalid_solidity': int(((x.Solidity <= 0) | (x.Solidity > 1)).sum()),
        'noninteger_area': int(((x.Area % 1 != 0) | (x.ConvexArea % 1 != 0)).sum()),
    }
    if any(checks.values()):
        raise ValueError(f'Original data quality mismatch; investigate before splitting: {checks}')
    return checks


def read_raw(path=RAW):
    book = pd.ExcelFile(path, engine='openpyxl')
    if 'Dry_Beans_Dataset' not in book.sheet_names:
        raise ValueError('Required worksheet Dry_Beans_Dataset not found.')
    frame = pd.read_excel(book, sheet_name='Dry_Beans_Dataset')
    audit_frame(frame)
    # Excel row 1 is the header. IDs locate physical source rows, never features.
    frame.insert(0, 'row_id', np.arange(2, len(frame) + 2))
    return frame


def prepare():
    raw = read_raw()
    audit = audit_frame(raw[FEATURES + ['Class']])
    out = ROOT / 'data/processed'
    out.mkdir(parents=True, exist_ok=True)
    # Quarantine every member of a conflicting feature group, then stop for version review.
    conflict = raw.groupby(FEATURES, dropna=False)['Class'].transform('nunique') > 1
    save_csv(raw.loc[conflict], out / 'conflicting_labels.csv')
    if conflict.any():
        raise ValueError('Conflicting feature groups quarantined; source version requires review.')
    duplicate = raw.duplicated(FEATURES + ['Class'], keep='first')
    duplicate_log = raw.loc[duplicate, ['row_id', 'Class']].copy()
    retained = raw.groupby(FEATURES + ['Class'], sort=False)['row_id'].transform('first')
    duplicate_log['retained_row_id'] = retained[duplicate]
    save_csv(duplicate_log, out / 'removed_duplicates.csv')
    unique = raw.loc[~duplicate].copy()
    expected = dict(zip(CLASSES, [1322, 522, 1630, 3546, 1860, 2027, 2636]))
    if len(raw) != 13611 or unique.Class.value_counts().to_dict() != expected:
        raise ValueError('Counts differ from the proposal; do not silently use a new dataset version.')
    train_ids, test_ids = train_test_split(
        unique.row_id.to_numpy(), test_size=.2, stratify=unique.Class, random_state=SEED,
    )
    split = unique[['row_id', 'Class']].copy()
    split['split'] = np.where(split.row_id.isin(train_ids), 'train', 'test')
    split['fold'] = -1
    train = unique[unique.row_id.isin(train_ids)].sort_values('row_id')
    for fold, (_, val) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, train.Class)):
        split.loc[split.row_id.isin(train.iloc[val].row_id), 'fold'] = fold
    split = split.sort_values('row_id').reset_index(drop=True)
    target = out / 'split.csv'
    # Never silently rewrite a frozen manifest with different row assignments.
    if target.exists() and not pd.read_csv(target).equals(split):
        raise ValueError('Existing split differs; preserve it and investigate environment/version.')
    save_csv(split, target)
    counts = pd.DataFrame({'Class': CLASSES})
    for name, df in [('raw', raw), ('deduplicated', unique), ('train', train),
                     ('test', unique[unique.row_id.isin(test_ids)])]:
        counts[name] = counts.Class.map(df.Class.value_counts()).astype(int)
    save_csv(counts, out / 'class_counts.csv')
    save_csv(unique, out / 'unique.csv')
    info = {'seed': SEED, 'row_id_definition': 'original Excel row number, header=1',
            'raw_sha256': sha256(RAW), 'split_sha256': sha256(target), 'sheet': 'Dry_Beans_Dataset',
            'n_raw': len(raw), 'n_unique': len(unique), 'n_removed': int(duplicate.sum()),
            'n_train': len(train_ids), 'n_test': len(test_ids), 'conflicting_rows': int(conflict.sum()),
            'features': FEATURES, 'classes': CLASSES, 'checks': audit}
    write_json(out / 'audit.json', info)
    # Fix F06 sample IDs before model predictions exist. One RNG used across classes.
    test = unique[unique.row_id.isin(test_ids)]
    rng = np.random.default_rng(SEED)
    samples = []
    for label in CLASSES:
        pool = test.loc[test.Class == label, 'row_id'].sort_values().to_numpy()
        for rid in sorted(rng.choice(pool, size=5, replace=False)):
            samples.append({'position': len(samples) + 1, 'row_id': int(rid), 'y_true': label})
    save_csv(pd.DataFrame(samples), out / 'display_samples.csv')
    print(f'Prepared {len(raw)} -> {len(unique)}; train={len(train_ids)}, test={len(test_ids)}', flush=True)


def load_data():
    info = read_json(ROOT / 'data/processed/audit.json')
    if sha256(RAW) != info['raw_sha256'] or sha256(ROOT / 'data/processed/split.csv') != info['split_sha256']:
        raise ValueError('Raw workbook or frozen split hash changed.')
    # Re-read original measurements, avoiding CSV parse differences in model inputs.
    raw = read_raw()
    split = pd.read_csv(ROOT / 'data/processed/split.csv')
    data = split.merge(raw, on=['row_id', 'Class'], validate='one_to_one').sort_values('row_id')
    if len(data) != info['n_unique']:
        raise ValueError('Split rows missing from raw workbook.')
    return data


def frozen_cv(train):
    """Positional indices relative to train sorted by row_id; fold IDs are 0..4."""
    for fold in range(5):
        yield np.flatnonzero(train.fold.to_numpy() != fold), np.flatnonzero(train.fold.to_numpy() == fold)
