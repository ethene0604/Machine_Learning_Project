# 干豆七分类交付索引

共同命令均在项目根目录运行。F04–F06 共用五配置在冻结测试集上的预测。

| 图号 | 相对路径 | 范围/源CSV | 生成命令 | 图注 |
| --- | --- | --- | --- | --- |
| F01 | `results/figures/F01_class.png` | 原始13611与去重13543；`results/figure_data/F01_class.csv` | `python main.py figures` | 七类原始及精确去重计数；68条移除记录全部属于HOROZ |
| F02 | `results/figures/F02_shape.png` | 仅10834训练行；`results/figure_data/F02_shape.csv` | 同上 | 各品种Area与Compactness箱线分布；散点为1.5IQR以外值，保留这些样本 |
| F03 | `results/figures/F03_corr.png` | 仅训练16列；`results/figure_data/F03_corr.csv` | 同上 | Spearman相关矩阵，色标固定−1至1；高相关不等于可以直接删列 |
| F04 | `results/figures/F04_models.png` | 相同2709测试行，四基础模型；`results/figure_data/F04_models.csv` | `python main.py integrate-c --c-dir ./results/c_training` | Accuracy 与宏 F1 并列对照，纵轴 0 至 1 |
| F05 | `results/figures/F05_confusion.png` | 相同2709测试行，五配置；`results/figure_data/F05_confusion.csv` | 同上 | 行真实、列预测，格中计数、颜色为行占比，统一色标 0 至 1 |
| F06 | `results/figures/F06_pairs.png` | 固定35测试粒，五配置；`results/figure_data/F06_pairs.csv` | 同上 | 每类固定抽 5 粒，展示真值与预测，黑框表示错分 |
| F07 | `results/figures/F07_tuning.png` | 同一批 2709 个测试样本；`results/figure_data/F07_tuning.csv` | `python plot_svm.py` | 按四项指标比较默认与调优 SVM，标注调优减默认 |
| F08 | `results/figures/F08_complexity.png` | 固定 gamma=0.1 的三组训练侧记录；`results/figure_data/F08_complexity.csv` | 同上 | C 使用对数坐标，误差线表示五折宏 F1 样本标准差 |
| F09 | `results/figures/F09_ablation.png` | 训练内五折；`results/figure_data/F09_ablation.csv` | `python main.py figures` | LR保留16列与移除3个派生列的逐折宏F1，标注13减16的有符号差值 |

F06缩写：BAR=BARBUNYA，BOM=BOMBAY，CAL=CALI，DER=DERMASON，HOR=HOROZ，SEK=SEKER，SIR=SIRA。

## 数据、结果与复现

- 完整复跑命令见 `README.md`。`python main.py all` 执行 B 的 15 次 CV 和 2 次全训练拟合。
- 数据审计/冻结名单：`data/processed/audit.json`、`split.csv`、`removed_duplicates.csv`、`display_samples.csv`。
- 训练统计：`results/metrics/train_feature_summary.csv`、`train_shape.csv`、`train_spearman.csv`、`train_outlier_flags.csv`。
- B逐折与消融：`cv_folds.csv`、`cv_summary.csv`、`oof_predictions.csv`、`ablation_folds.csv`，均在`results/metrics/`。
- B测试：`b_test_metrics.csv`、`b_per_class.csv`、`b_confusion.csv`、`lr_error_trace.csv`，均在`results/metrics/`；完整预测位于`results/predictions/`。
- 五配置测试：`all_test_metrics.csv`、`all_per_class.csv`、`all_confusion.csv`、`all_predictions.csv`，均在 `results/metrics/`。
- C 训练：`results/c_training/` 包含三套模型及清单、`cv_folds_c.csv`、`grid_results.csv` 和 `best_params.json`。
- 模型：`results/models/dummy.joblib`、`lr.joblib`；LR标准化空间系数位于`results/metrics/lr_coefficients.csv`。
- 配置冻结：`results/b_selection_lock.json`；版本与计时环境：`results/run_metadata.json`、`requirements.txt`。
- 交接合同：`docs/handoff.md`、`configs/c_manifest.template.json`。
- 实测文字：`docs/results_analysis.txt`；验证命令：`python -m unittest discover -s tests -v`。
- 原始来源及许可：`README.md`和`data/raw/README.md`；ZIP包含原版文件，不需要另行取数。
