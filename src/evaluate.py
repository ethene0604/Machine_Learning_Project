import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, f1_score
from .config import CLASSES


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, average='macro', zero_division=0)
    return {'accuracy': float(accuracy_score(y_true, y_pred)), 'macro_precision': float(p),
            'macro_recall': float(r), 'macro_f1': float(f),
            'micro_f1': float(f1_score(y_true, y_pred, labels=CLASSES, average='micro', zero_division=0))}


def aligned_predictions(truth, predictions):
    """Strict join: reject missing, extra, duplicated IDs or changed ground truth."""
    if truth.row_id.duplicated().any() or predictions.row_id.duplicated().any():
        raise ValueError('Duplicate row_id.')
    if set(truth.row_id) != set(predictions.row_id):
        raise ValueError('Predictions must cover exactly the frozen test rows.')
    joined = truth[['row_id', 'Class']].merge(predictions, on='row_id', validate='one_to_one').sort_values('row_id')
    if 'y_true' in joined and not (joined.Class == joined.y_true).all():
        raise ValueError('Ground truth mismatch.')
    if not joined.y_pred.isin(CLASSES).all():
        raise ValueError('Unknown predicted label.')
    return joined


def detailed_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    per_class = pd.DataFrame({'Class': CLASSES, 'precision': p, 'recall': r, 'f1': f,
                              'support': support, 'tp': tp, 'fp': predicted - tp, 'fn': support - tp})
    rows = []
    for i, actual in enumerate(CLASSES):
        for j, predicted_class in enumerate(CLASSES):
            rows.append({'true_class': actual, 'predicted_class': predicted_class,
                         'count': int(cm[i, j]), 'row_fraction': float(cm[i, j] / support[i]) if support[i] else 0.})
    return per_class, pd.DataFrame(rows)
