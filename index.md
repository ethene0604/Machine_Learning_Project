# B 交付索引

共同命令均在项目根目录运行。当前正式图只有F01/F02/F03/F09；F04/F05/F06代码可接C，但还没有正式结果。F07/F08归C。

| 图号 | 相对路径 | 范围/源CSV | 生成命令 | 图注 |
| --- | --- | --- | --- | --- |
| F01 | `results/figures/F01_class.png` | 原始13611与去重13543；`results/figure_data/F01_class.csv` | `python main.py figures` | 七类原始及精确去重计数；68条移除记录全部属于HOROZ |
| F02 | `results/figures/F02_shape.png` | 仅10834训练行；`results/figure_data/F02_shape.csv` | 同上 | 各品种Area与Compactness箱线分布；散点为1.5IQR以外值，保留这些样本 |
| F03 | `results/figures/F03_corr.png` | 仅训练16列；`results/figure_data/F03_corr.csv` | 同上 | Spearman相关矩阵，色标固定−1至1；高相关不等于可以直接删列 |
| F04 待C | `results/figures/F04_models.png` | 相同2709测试行，四基础模型；待生成`F04_models.csv` | `python main.py integrate-c --c-dir ./delivery_C` | Accuracy与宏F1并列对照，纵轴0至1；当前不提供缺模型的成品图 |
| F05 待C | `results/figures/F05_confusion.png` | 相同2709测试行，五配置；待生成`F05_confusion.csv` | 同上 | 行真实、列预测，格中计数、颜色行占比；同一色标0至1 |
| F06 待C | `results/figures/F06_pairs.png` | 固定35测试粒，五配置；待生成`F06_pairs.csv` | 同上 | 每类固定抽5粒，展示真值与预测；黑框表示错分。行号与位置已预先冻结 |
| F09 | `results/figures/F09_ablation.png` | 训练内五折；`results/figure_data/F09_ablation.csv` | `python main.py figures` | LR保留16列与移除3个派生列的逐折宏F1，标注13减16的有符号差值 |

F06缩写：BAR=BARBUNYA，BOM=BOMBAY，CAL=CALI，DER=DERMASON，HOR=HOROZ，SEK=SEKER，SIR=SIRA。

## 数据、结果与复现

- 一键复跑：`python main.py all`，只执行B的17次拟合（15次CV和2次全训练）。
- 数据审计/冻结名单：`data/processed/audit.json`、`split.csv`、`removed_duplicates.csv`、`display_samples.csv`。
- 训练统计：`results/metrics/train_feature_summary.csv`、`train_shape.csv`、`train_spearman.csv`、`train_outlier_flags.csv`。
- B逐折与消融：`cv_folds.csv`、`cv_summary.csv`、`oof_predictions.csv`、`ablation_folds.csv`，均在`results/metrics/`。
- B测试：`b_test_metrics.csv`、`b_per_class.csv`、`b_confusion.csv`、`lr_error_trace.csv`，均在`results/metrics/`；完整预测位于`results/predictions/`。
- 模型：`results/models/dummy.joblib`、`lr.joblib`；LR标准化空间系数位于`results/metrics/lr_coefficients.csv`。
- 配置冻结：`results/b_selection_lock.json`；版本与计时环境：`results/run_metadata.json`、`requirements.txt`。
- 交接合同：`docs/handoff.md`、`configs/c_manifest.template.json`。
- 实测文字：`docs/results_analysis.txt`；验证命令：`python -m unittest discover -s tests -v`。
- 原始来源及许可：`README.md`和`data/raw/README.md`；ZIP包含原版文件，不需要另行取数。
