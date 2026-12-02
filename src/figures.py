"""B figures; F04-F06 are generated only after all C predictions are available."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .config import ROOT, CLASSES, FEATURES, MODEL_IDS, save_csv, read_json

ABBR = dict(zip(CLASSES, ['BAR', 'BOM', 'CAL', 'DER', 'HOR', 'SEK', 'SIR']))
COLORS = ['#35658b', '#e59743', '#509a84', '#ad6485', '#8371a3', '#7c8743', '#987358']
OUT = ROOT / 'results/figures'
SOURCE = ROOT / 'results/figure_data'


def finish(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def source(frame, name):
    save_csv(frame, SOURCE / name)


def make_figures():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    counts = pd.read_csv(ROOT / 'data/processed/class_counts.csv')
    source(counts, 'F01_class.csv')
    fig, ax = plt.subplots(figsize=(10, 4.5), layout='constrained')
    x = np.arange(7)
    for offset, key, label, color in [(-.2, 'raw', 'Original (n=13,611)', '#9baebb'),
                                       (.2, 'deduplicated', 'Exact deduplication (n=13,543)', '#35658b')]:
        bars = ax.bar(x + offset, counts[key], width=.38, label=label, color=color)
        ax.bar_label(bars, fontsize=8, padding=2)
    ax.set(xticks=x, xticklabels=CLASSES, ylabel='Bean count', ylim=(0, 4100), title='F01  Class counts before and after exact deduplication')
    ax.tick_params(axis='x', labelsize=9)
    ax.legend(frameon=False)
    finish(fig, 'F01_class.png')

    shape = pd.read_csv(ROOT / 'results/metrics/train_shape.csv')
    source(shape, 'F02_shape.csv')
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout='constrained')
    for ax, feature in zip(axes, ['Area', 'Compactness']):
        boxes = ax.boxplot([shape.loc[shape.Class == c, feature] for c in CLASSES],
                           tick_labels=CLASSES, patch_artist=True, showfliers=True,
                           flierprops={'markersize': 1.5, 'alpha': .25})
        for box, color in zip(boxes['boxes'], COLORS):
            box.set_facecolor(color)
            box.set_alpha(.65)
        ax.set_ylabel('Area (pixels)' if feature == 'Area' else 'Compactness (ratio)')
    axes[0].set_title('F02  Shape distributions by class, training only (n=10,834)')
    finish(fig, 'F02_shape.png')

    corr = pd.read_csv(ROOT / 'results/metrics/train_spearman.csv')
    source(corr, 'F03_corr.csv')
    fig, ax = plt.subplots(figsize=(12, 10), layout='constrained')
    vals = corr[FEATURES].to_numpy()
    im = ax.imshow(vals, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set(xticks=range(16), yticks=range(16), xticklabels=FEATURES, yticklabels=FEATURES,
           title='F03  Spearman correlation, training only (n=10,834)')
    plt.setp(ax.get_xticklabels(), rotation=65, ha='right', fontsize=9)
    for i in range(16):
        for j in range(16):
            ax.text(j, i, f'{vals[i,j]:.2f}', ha='center', va='center', fontsize=6.5,
                    color='white' if abs(vals[i,j]) > .65 else '#182b36')
    fig.colorbar(im, ax=ax, shrink=.8, label='Spearman correlation')
    finish(fig, 'F03_corr.png')

    ab = pd.read_csv(ROOT / 'results/metrics/ablation_folds.csv')
    source(ab, 'F09_ablation.csv')
    fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
    for row in ab.itertuples():
        ax.plot([row.fold, row.fold], [row.validation_macro_f1_16, row.validation_macro_f1_13], color='#b8bec2')
    ax.scatter(ab.fold, ab.validation_macro_f1_16, facecolors='none', edgecolors='#35658b', s=80, label='16 features')
    ax.scatter(ab.fold, ab.validation_macro_f1_13, color='#d98434', s=40, label='13 features')
    for row in ab.itertuples():
        ax.annotate(f'{row.delta_13_minus_16:+.5f}', (row.fold, max(row.validation_macro_f1_16, row.validation_macro_f1_13)),
                    xytext=(0, 8), textcoords='offset points', ha='center', fontsize=9)
    ax.margins(y=.3)
    ax.set(xticks=range(5), xlabel='Frozen validation fold (0-based)', ylabel='Validation macro F1',
           title='F09  Paired LR ablation; labels = 13 minus 16 features')
    ax.legend(frameon=False)
    finish(fig, 'F09_ablation.png')
    if (ROOT / 'results/metrics/all_predictions.csv').exists():
        make_combined_figures()
    else:
        print('F04-F06 pending C: no complete five-model predictions. No placeholder figures created.', flush=True)


def make_combined_figures():
    scores = pd.read_csv(ROOT / 'results/metrics/all_test_metrics.csv').set_index('model_id')
    predictions = pd.read_csv(ROOT / 'results/metrics/all_predictions.csv')
    lock = read_json(ROOT / 'results/b_selection_lock.json')
    if set(predictions.run_id) != {lock['run_id']}:
        raise ValueError('Combined predictions are stale relative to the B frozen run.')
    if set(predictions.model_id) != set(MODEL_IDS) or set(scores.index) != set(MODEL_IDS):
        raise ValueError('F04-F06 require all five model configurations.')
    # All test metrics are regenerated by integrate_c with strict row joins.
    base = scores.loc[MODEL_IDS[:4]].reset_index()
    source(base, 'F04_models.csv')
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    x = np.arange(4)
    for offset, key, label, hatch in [(-.2, 'accuracy', 'Accuracy', '//'),
                                      (.2, 'macro_f1', 'Macro F1', '..')]:
        bars = ax.bar(x + offset, base[key], width=.38, label=label, hatch=hatch, alpha=.85)
        ax.bar_label(bars, fmt='%.4f', fontsize=9, padding=3)
    ax.set(xticks=x, xticklabels=base.model_id, ylim=(0, 1), ylabel='Test score', title='F04  Baseline models, same 2,709 test beans')
    fig.legend(frameon=False, loc='outside lower center', ncols=2)
    finish(fig, 'F04_models.png')

    matrix = pd.read_csv(ROOT / 'results/metrics/all_confusion.csv')
    source(matrix, 'F05_confusion.csv')
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), layout='constrained')
    for ax, mid in zip(axes.flat, MODEL_IDS):
        part = matrix[matrix.model_id == mid]
        counts = part.pivot(index='true_class', columns='predicted_class', values='count').loc[CLASSES, CLASSES].to_numpy()
        rates = counts / counts.sum(axis=1, keepdims=True)
        im = ax.imshow(rates, cmap='Blues', vmin=0, vmax=1)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, str(counts[i,j]), ha='center', va='center', fontsize=8,
                        color='white' if rates[i,j] > .5 else 'black')
        ax.set(xticks=range(7), yticks=range(7), xticklabels=[ABBR[c] for c in CLASSES],
               yticklabels=[ABBR[c] for c in CLASSES], title=mid, xlabel='Predicted', ylabel='True')
    axes.flat[-1].axis('off')
    fig.colorbar(im, ax=list(axes.flat[:5]), shrink=.8, label='Fraction within true class')
    fig.suptitle('F05  Frozen test set (n=2,709), counts and row-normalized color')
    finish(fig, 'F05_confusion.png')

    samples = pd.read_csv(ROOT / 'data/processed/display_samples.csv')
    shown = samples.merge(predictions, on=['row_id', 'y_true'], validate='one_to_many')
    source(shown, 'F06_pairs.csv')
    rows = ['true'] + MODEL_IDS
    labels = [samples.y_true.tolist()] + [shown[shown.model_id == mid].sort_values('position').y_pred.tolist() for mid in MODEL_IDS]
    values = np.array([[CLASSES.index(v) for v in row] for row in labels])
    fig, ax = plt.subplots(figsize=(18, 5), layout='constrained')
    ax.imshow(values, cmap=matplotlib.colors.ListedColormap(COLORS), vmin=-.5, vmax=6.5, aspect='auto', alpha=.35)
    for i in range(6):
        for j in range(35):
            ax.text(j, i, ABBR[labels[i][j]], ha='center', va='center', fontsize=8)
            if i and labels[i][j] != labels[0][j]:
                ax.add_patch(Rectangle((j-.5, i-.5), 1, 1, fill=False, edgecolor='black', linewidth=1.5))
    ax.set(xticks=range(35), xticklabels=range(1,36), yticks=range(6), yticklabels=rows,
           xlabel='Preselected display position (IDs in F06_pairs.csv); black border = error',
           title='F06  Same 35 beans, five per class; fixed before predictions')
    fig.supxlabel('; '.join(f'{v}={k}' for k,v in ABBR.items()), fontsize=9)
    finish(fig, 'F06_pairs.png')
