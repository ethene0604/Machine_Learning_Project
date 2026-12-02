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
    lines = ['B 同学实验实测记录', '=' * 36, f'run_id: {meta["run_id"]}',
             '所有数值由运行结果生成；独立测试仅评价预先冻结的 Dummy/LR。',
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
             '7. 待 C 交付', 'SVM/RF/调优SVM尚未运行；F04、F05、F06等待C交付已拟合管道后统一推断。',
             'F07、F08、E2网格搜索、E4复杂度分析仍归C。详见 docs/handoff.md。', '',
             '软件版本与源文件/划分/代码哈希：results/run_metadata.json；实际依赖：requirements.txt。']
    (ROOT / 'docs/results_analysis.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
