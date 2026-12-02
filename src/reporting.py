import pandas as pd
from .config import ROOT, read_json


def write_findings():
    scores = pd.read_csv(ROOT / 'results/metrics/b_test_metrics.csv').set_index('model_id')
    ab = pd.read_csv(ROOT / 'results/metrics/ablation_folds.csv')
    cv = pd.read_csv(ROOT / 'results/metrics/cv_summary.csv')
    counts = pd.read_csv(ROOT / 'data/processed/class_counts.csv')
    confusion = pd.read_csv(ROOT / 'results/metrics/b_confusion.csv')
    lr = confusion[(confusion.model_id == 'lr') & (confusion.true_class != confusion.predicted_class)].nlargest(5, 'count')
    per_class = pd.read_csv(ROOT / 'results/metrics/b_per_class.csv')
    meta = read_json(ROOT / 'results/run_metadata.json')
    lines = ['干豆七分类实验实测记录', '=' * 36, f'run_id: {meta["run_id"]}',
             '各模型按冻结配置在同一测试集上评价，选参使用训练侧五折。',
             '数据：原表13611行，移除68条完全重复记录，保留13543行；训练10834，测试2709。',
             'row_id 为 Excel 原始行号，表头为第1行；fold=0..4是训练侧验证折，测试fold=-1。',
             '缩放在每折训练侧拟合；不删除异常值、不做类别加权；所有模型复用同一划分。', '',
             '数据来源：Murat Koklu、Ilker Ali Ozkan，UCI Dry Bean，2020。',
             'DOI: https://doi.org/10.24432/C50S4B',
             '许可 CC BY 4.0: https://creativecommons.org/licenses/by/4.0/',
             '本项目改动：精确去重、分层划分、训练侧统计与建模；原始XLSX保留不改。', '',
             '1. 类别计数', counts.to_string(index=False), '', '2. 五折交叉验证', cv.to_string(index=False),
             'std 为 pandas 样本标准差（ddof=1），不是独立测试置信区间。', '', '3. 独立测试总体指标',
             scores.to_string(), '', '4. 逐类指标', per_class.to_string(index=False), '', '5. E5 派生特征消融',
             ab.to_string(index=False),
             f'验证宏F1平均差（13减16）={ab.delta_13_minus_16.mean():+.8f}；五折差值样本标准差={ab.delta_13_minus_16.std():.8f}。',
             '去掉 EquivDiameter、Solidity、ShapeFactor3，模型参数和折号保持一致。',
             '派生量虽可由保留列计算，在线性打分中仍可能提供有用表达；仅从实测差值描述影响，不据此改动测试模型。', '',
             '6. LR 最大的单向错分', lr[['true_class','predicted_class','count','row_fraction']].to_string(index=False),
             '形态重叠可参照F02训练集分布，但相关性和错分方向不构成因果证据。',
             '没有批次、农场、时间标识，结论限于当前数据条件下七个品种，不能外推跨批次或未知品种。', '',
             '7. 五配置统一测试']
    combined = ROOT / 'results/metrics/all_test_metrics.csv'
    if combined.exists():
        scores = pd.read_csv(combined)
        if set(scores.run_id) == {meta['run_id']}:
            lines.extend(combined_findings(scores))
        else:
            lines.append('现有五配置总表来自其他运行批次，等待本批次接入。')
    else:
        lines.append('使用 train-c 和 integrate-c 生成五配置总表及 F04–F06。')
    lines.extend(['', '软件版本与源文件/划分/代码哈希：results/run_metadata.json；实际依赖：requirements.txt。'])
    (ROOT / 'docs/results_analysis.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def combined_findings(scores):
    metric_columns = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']
    scores = scores.set_index('model_id')
    predictions = pd.read_csv(ROOT / 'results/metrics/all_predictions.csv')
    correct = predictions.assign(correct=predictions.y_true == predictions.y_pred).pivot(
        index='row_id', columns='model_id', values='correct')
    fixed = (~correct.svm & correct.svm_tuned).sum()
    introduced = (correct.svm & ~correct.svm_tuned).sum()
    delta = scores.loc['svm_tuned', metric_columns] - scores.loc['svm', metric_columns]
    return [
        scores[['n_test', *metric_columns]].to_string(),
        '',
        '调优 SVM 相对默认 SVM 的变化（调优减默认）',
        delta.to_string(float_format=lambda value: f'{value:+.6f}'),
        f'同一测试粒配对后，调优 SVM 纠正 {fixed} 粒、增加 {introduced} 粒错分。',
        'F04 对比四个基础模型，F05 覆盖五个配置的全部预测，F06 展示预先固定的 35 个样本。',
    ]
