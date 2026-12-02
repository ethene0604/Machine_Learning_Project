"""Draw F07 and F08 from the frozen test and grid-search results."""
import numpy as np
import pandas as pd

from src.config import ROOT, read_json
from src.figures import finish, plt, source


def plot_tuning(scores, params):
    metric_labels = {
        'accuracy': 'Accuracy',
        'macro_precision': 'Macro precision',
        'macro_recall': 'Macro recall',
        'macro_f1': 'Macro F1',
    }
    pair = scores.set_index('model_id').loc[['svm', 'svm_tuned']]
    if not pair.index.is_unique:
        raise ValueError('F07 requires exactly one metric row per model.')
    if pair.n_test.nunique() != 1:
        raise ValueError('F07 requires the same test sample count for both models.')
    n_test = int(pair.n_test.iloc[0])
    before = pair.loc['svm', list(metric_labels)].to_numpy(dtype=float)
    after = pair.loc['svm_tuned', list(metric_labels)].to_numpy(dtype=float)
    delta = after - before
    data = pd.DataFrame({'run_id': pair.run_id.iloc[0], 'n_test': n_test,
                         'metric': list(metric_labels), 'svm': before,
                         'svm_tuned': after, 'delta_tuned_minus_default': delta})

    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout='constrained')
    x = np.arange(len(metric_labels))
    for i, improvement in enumerate(delta):
        ax.plot([i - .1, i + .1], [before[i], after[i]], color='#a0a8af', zorder=2)
        ax.annotate(f'{improvement:+.4f}', (i, max(before[i], after[i])),
                    xytext=(0, 7), textcoords='offset points', ha='center', fontsize=10)
    ax.scatter(x - .1, before, facecolors='white', edgecolors='#35658b',
               s=55, label='Default SVM', zorder=3)
    ax.scatter(x + .1, after, color='#bd601b', s=42,
               label=f"Tuned SVM (C={params['C']:g}, gamma={params['gamma']})", zorder=3)
    ax.set(xticks=x, xticklabels=list(metric_labels.values()), xlim=(-.5, 3.5),
           ylim=(0, 1), ylabel='Test score',
           title=f'F07  SVM before and after tuning (n={n_test:,})')
    ax.grid(axis='y', color='#e1e6ea')
    fig.legend(frameon=False, loc='outside lower center', ncols=2)
    finish(fig, 'F07_tuning.png')
    source(data, 'F07_tuning.csv')


def plot_complexity(grid):
    data = grid[grid.gamma.eq('0.1')].sort_values('C').copy()
    if data.C.tolist() != [.1, 1., 10.]:
        raise ValueError('F08 requires C=0.1, 1, and 10 at fixed gamma=0.1.')
    data['train_minus_validation_macro_f1'] = (
        data.train_macro_f1_mean - data.validation_macro_f1_mean
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout='constrained')
    for key, label, color, style in [
        ('train', 'Training', '#35658b', 'o-'),
        ('validation', 'Validation', '#bd601b', 's--'),
    ]:
        ax.errorbar(data.C, data[f'{key}_macro_f1_mean'], yerr=data[f'{key}_macro_f1_std'],
                    fmt=style, color=color, capsize=4, linewidth=1.5, label=label)
    ax.set(xscale='log', xlim=(.07, 14), xlabel='C (log scale)',
           ylabel='Macro F1 (mean ± SD across five folds)',
           title='F08  SVM complexity at fixed gamma = 0.1')
    ax.set_xticks(data.C, labels=['0.1', '1', '10'])
    ax.grid(axis='y', color='#e1e6ea')
    fig.legend(frameon=False, loc='outside lower center', ncols=2)
    finish(fig, 'F08_complexity.png')
    source(data, 'F08_complexity.csv')


def main():
    metadata = read_json(ROOT / 'results/run_metadata.json')
    best = read_json(ROOT / 'results/c_training/best_params.json')
    scores = pd.read_csv(ROOT / 'results/metrics/all_test_metrics.csv', float_precision='round_trip')
    grid = pd.read_csv(ROOT / 'results/c_training/grid_results.csv',
                       dtype={'gamma': 'string'}, float_precision='round_trip')
    run_id = metadata['run_id']
    if set(scores.run_id) != {run_id} or set(grid.run_id) != {run_id} or best['run_id'] != run_id:
        raise ValueError('Test metrics, grid and selected parameters must come from the same run.')
    plot_tuning(scores, best['best_params'])
    plot_complexity(grid)


if __name__ == '__main__':
    main()
