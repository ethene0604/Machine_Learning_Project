# 批次 wholesale-292-v1

> 报告同学请优先阅读 [统一交接总稿](report_handoff.md)，本文件保留为实验记录与核查依据。

本页对应 [运行配置](../configs/experiment.json) 与 [哈希清单](../configs/manifest.json)。复现命令和代码接口见 [README](../README.md)。实验采用同一组训练及测试行号。C 已独立复核 gmm3 与 km_best，并补齐 E3、E4、F05–F07；详见 [C 实验交接及逐项验收](c_delivery.md)。

## 数据与实验记录

[原表](../data/raw/Wholesale%20customers%20data.csv) 含 440 户。无缺失、完整行重复或六项金额重复。总额中位数 27,492 m.u.，范围 904 至 199,891 m.u.。保留所有合法极端值。Channel 的 1、2 分别对应餐饮住宿、零售，Region 的 1、2、3 分别对应里斯本、波尔图、其他。

| 文件 | 用途 |
| --- | --- |
| [audit.json](../data/processed/audit.json) · [spending.csv](../data/processed/spending.csv) · [auxiliary.csv](../data/processed/auxiliary.csv) | 核验原表统计、六项原额与单独存放的渠道和地区 |
| [split.csv](../data/processed/split.csv) | 种子 42，随机留出 88 户。其余 352 户按行号排序后打乱做五折，验证户数为 71、71、70、70、70 |
| [cv.csv](../results/metrics/cv.csv) · [cv_predictions.csv](../results/metrics/cv_predictions.csv) | 每折的拟合诊断、指定 k、实际簇数 q、缺席簇、三项指标、异常原因与逐户分配 |
| [cv_summary.csv](../results/metrics/cv_summary.csv) · [selection.json](../results/metrics/selection.json) | 五折等权均值、总体标准差与选择记录。仅五折 S 均有效的 K-means 候选参与排序，均值相同取较小 k |
| [e5.csv](../results/metrics/e5.csv) · [e5_predictions.csv](../results/metrics/e5_predictions.csv) · [e5_axes.csv](../results/metrics/e5_axes.csv) | 同一验证户的六维与二维簇号、原六维空间评分、两主成分方向及解释方差比 |
| [test.csv](../results/metrics/test.csv) · [predictions.csv](../results/metrics/predictions.csv) | 测试总表和 264 条逐户记录。每套配置覆盖相同的 88 户，GMM 另附最大后验概率 |
| [profiles.csv](../results/metrics/profiles.csv) | 各簇户数、占比、各品类与合计的中位数及四分位距、户内品类占比的中位数、渠道计数和行占比 |
| [km3 与 gmm3](../results/metrics/km3_vs_gmm3.csv) · [km3 与 km_best](../results/metrics/km3_vs_km_best.csv) | 按行号对齐的交叉表，行表示 km3 簇号，列表示另一配置的簇号 |
| [models/](../results/models/) | km3、gmm3、km_best 三套含预处理的管道。display 仅作共同展示投影 |
| [e3.csv](../results/metrics/e3.csv) | 同一批 88 户的三指标前值、后值和有符号差值 |
| [e4.csv](../results/metrics/e4.csv) · [e4_summary.csv](../results/metrics/e4_summary.csv) | 初始化 20 次训练记录，按 n_init 汇总 ARI、训练 S、簇内平方和及对齐后变动户数；总体标准差 |
| [e4_predictions.csv](../results/metrics/e4_predictions.csv) · [e4_cross.csv](../results/metrics/e4_cross.csv) | 7,040 条逐户训练分配、20 份 3×3 交叉表（含零格）和簇号对齐映射 |
| [e4_reference.json](../results/metrics/e4_reference.json) · [e4_reference.joblib](../results/models/e4_reference.joblib) | 种子 42、n_init=20 的 352 户训练基准；与最终 km3 采用相同设置 |
| [verification.json](../results/verification/verification.json) · [tests.txt](../results/verification/tests.txt) | 全部验收结果、环境版本、文件哈希及逐项测试日志 |

## 可用于报告的结果

S 为轮廓系数，CH 为 Calinski–Harabasz 指数，均越高越好。DB 为 Davies–Bouldin 指数，越低越好。三项均按当前评估户的六维标准化金额计算。ARI 衡量与渠道划分的一致性。下表按展示精度舍入，复算用 CSV 原值。

| 配置 | 五折 S 均值 ± 总体标准差 | 测试 S | 测试 CH | 测试 DB | 渠道 ARI | 测试各簇户数 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| km3 | 0.2416 ± 0.0293 | 0.2585 | 30.881 | 1.243 | 0.3264 | 45、16、27 |
| gmm3 | 0.2210 ± 0.0268 | 0.2160 | 17.985 | 2.091 | 0.3377 | 14、28、46 |
| km_best（k=2） | 0.2916 ± 0.0170 | 0.2843 | 36.019 | 1.321 | 0.4550 | 35、53 |

三簇比较中，km3 的三项内部指标均优于 gmm3，渠道 ARI 略低。由训练集验证选出的两簇方案相对 km3 提高了测试 S 和 CH，DB 上升 0.078，显示不同指标对这次合并的评价有分歧。km3 的 27 户高总额组在两簇方案中分到两侧，分别为 20 户和 7 户。

### 八张图及图注

**[F01　训练客户采购额分布](../results/figures/F01_spend.png)**

源表为 [spending.csv](../data/processed/spending.csv) 与 [split.csv](../data/processed/split.csv) 的训练行。左图的生鲜、乳品和杂货存在明显高额尾部。右图做 ln(1+x) 后，大额点与主体的差距缩小。箱线图外的观测仍参与训练。

**[F02　同一批测试户的三种分配](../results/figures/F02_clusters.png)**

源表为 [display.csv](../results/metrics/display.csv) 与 [test.csv](../results/metrics/test.csv)。用全部 352 户训练数据拟合共同展示投影，前两轴分别解释 43.7% 和 26.7% 的训练方差。三幅图中点的位置相同，形状按各自模型簇号编码。相同点形不代表跨模型的同一客群。

**[F03　测试集内部指标](../results/figures/F03_metrics.png)**

源表为 [test.csv](../results/metrics/test.csv)。三个面板使用独立刻度，箭头表示优劣方向。两簇方案的 S 和 CH 最高，km3 的 DB 最低。测试结果仅用于评价。

**[F04　各簇采购额中位数](../results/figures/F04_profiles.png)**

源表为 [profiles.csv](../results/metrics/profiles.csv)。数字单位为 m.u.，每列单独缩放灰度。km3 的 0 簇有 45 户，均属餐饮住宿，生鲜采购占比中位数为 57.7%。1 簇有 16 户，杂货占比中位数达 40.0%，其中 10 户属零售。2 簇有 27 户，总额中位数达 49,039，高于前两簇的 19,789 和 26,040.5。品类占比先逐户计算再取中位数，六列之和未必等于 1。

**[F08　折内 PCA 对三簇 K-means 的影响](../results/figures/F08_pca.png)**

源表为 [e5.csv](../results/metrics/e5.csv)。每折用训练户拟合标准化和完整奇异值分解，验证时两套标签都回到六维空间评分。两主成分平均解释 70.45% 的训练方差。二维输入的平均 S 为 0.24595，六维为 0.24162，平均差为 +0.00433。第 1、3 折上升，第 2、5 折下降，第 4 折持平，无法据此认定降维带来稳定改善。

F05–F07 的源表、图注、结果解释及方案条款对照见 [C 交接说明](c_delivery.md)。

本批数据来自单一来源的年度汇总，不能检验季节性、利润或营销效果。测试集只含 88 户，细分客群的描述应同时报告户数。
