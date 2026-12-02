# B → C / D 交接说明

## 范围和当前状态

B 已完成数据读取/审计、精确去重、名单和五折冻结、Dummy/LR、统一指标、F01–F03、E5/F09。`docs/results_analysis.txt` 是可供D使用的实测文字，包含每类指标和主要错分方向。

**C 的模型尚未训练，本次没有做 C 的实验。F04、F05、F06 的代码已完成，正式图像及全模型表等待 C 交付后生成。** F07、F08、E2九格搜索和E4复杂度分析归C；D负责最终报告与姓名学号。

## C 必须复用的输入

1. 精确依赖 `requirements.txt`，原始文件和 `data/processed/split.csv`。训练10834，测试2709。绝不能重新划分或按CSV默认索引当行号。
2. `configs/c_manifest.template.json` 已填入当前原始文件哈希、名单哈希、16列顺序和七类顺序。复制为交付文件夹的 `manifest.json`，填写真实模型哈希。
3. `src.data.load_data()` 返回带 `row_id`、`Class`、`split`、`fold` 的数据。必须先过滤训练侧并按 row_id 排序。
4. `src.data.frozen_cv(train)` 生成相对当前训练DataFrame的整数位置索引，适用于 `GridSearchCV(cv=list(frozen_cv(train)))`。输入前先按下例重设索引。
5. `src.models.make_pipeline(clf, scale=True)` 构建SVM管道，`scale=False`构建森林管道；最终估计器命名为 `clf`，预处理名 `preprocess`。每次fit只传16列白名单，不传元数据。

```python
from src.config import FEATURES
from src.data import load_data, frozen_cv
from src.models import make_pipeline
from src.evaluate import metrics, detailed_metrics

data = load_data()
train = data[data['split'] == 'train'].sort_values('row_id').reset_index(drop=True)
X_train, y_train = train[FEATURES], train['Class']
folds = list(frozen_cv(train))
# C在此用自己的SVC/RandomForestClassifier完成CV、网格选择、全训练拟合。
# 搜索仅用 X_train、y_train、folds；不得取测试表现返回调参。
```

默认SVM：RBF、C=1、gamma='scale'、probability=False；默认RF：200棵、max_features='sqrt'、max_depth=None、min_samples_leaf=1、seed=42；均无类别加权。网格 `{C: [0.1,1,10], gamma: ['scale',0.01,0.1]}`，最多2个并行进程。主指标为固定七类 macro F1，zero_division=0；精确并列先较小C，再scale/0.01/0.1。

**B的测试结果已经形成；C仍须只根据训练内CV选择超参数，不能根据B的测试分数修改候选范围或规则。**

## C 交付文件合同

目录建议命名 `delivery_C/`：

| 文件 | 要求 |
| --- | --- |
| `manifest.json` | 由模板复制；保留全部已填字段，3个模型项各填写真实文件名和SHA-256；`test_used_for_selection`为false |
| `svm.joblib` | 16列、折内标准化的默认SVM完整管道，已在全部10834训练样本上拟合 |
| `rf.joblib` | 16列原尺度的默认森林完整管道，已在全部训练样本上拟合 |
| `svm_tuned.joblib` | 根据训练五折宏F1选定参数后，已在全部训练样本上拟合 |
| `cv_folds_c.csv` | SVM/RF逐折训练和验证宏F1、样本数、fit/predict时间；model_id、fold等主键与B一致 |
| `grid_results.csv` | 9组×5折完整训练/验证分数、均值、标准差、排序、耗时，可反推最优项 |
| `best_params.json` | 所选参数、选参依据、并列规则、软件版本与计时并行配置 |
| F07/F08及源CSV | C的优化前后图和固定gamma=0.1的复杂度图，可在B统一测试结果产生后完成F07 |

前三个joblib和manifest是 `integrate-c` 的必需输入；其余记录仍由C交D，不会由B代做或伪造。manifest校验确认来源合同，不能自动证明C的训练过程，需要C保留CV原始记录。模型应使用相同scikit-learn版本；joblib只能来自可信队友。

文件SHA-256可用 `Get-FileHash ./delivery_C/svm.joblib -Algorithm SHA256`，填入manifest时转换为小写。三个管道的 `feature_names_in_` 必须恰好等于16列顺序；不要在拟合前转为无列名的数组。

## B 收到 C 后的操作

```powershell
python main.py integrate-c --c-dir ./delivery_C
```

该命令检查原文件/名单/类序/列序/软件版本/模型哈希，先写 `results/c_integration_lock.json` 冻结C交付，再对固定测试集 predict。不会 fit、GridSearch 或用测试分数选择模型。C管道自带已拟合预处理，测试侧只调用transform/predict。

输出 `results/metrics/all_predictions.csv`、`all_test_metrics.csv`、`all_per_class.csv`、`all_confusion.csv`，各表由run_id/model_id/row_id或类别对关联。随后生成F04/F05/F06与源CSV。E1和E3应共同使用这批结果；C可据同一总表绘制F07，无需再预测测试集。

F04只展示四个基础模型；F05为五配置全测试混淆矩阵（真实为行，预测为列，颜色为行占比，文字为计数）；F06固定35粒，七类各5粒，不挑选成功样例。抽样名单在模型预测前写入 `data/processed/display_samples.csv`，同一 `default_rng(42)` 按固定类序依次抽取，每类池与最终类内展示均按 row_id 排序。

两种模型的错分改善可从 `all_predictions.csv` 按row_id配对计算“纠正错误数”和“新增错误数”；分数差的正负都应保留。不要把F06的35粒当总体错误率依据。

## D 可直接使用的材料与限制

- 索引和图注：`index.md`；实测论述：`docs/results_analysis.txt`。
- 数据核查：`data/processed/audit.json`、`class_counts.csv`、`removed_duplicates.csv`。
- 实测模型：`results/metrics/cv_folds.csv`、`cv_summary.csv`、`b_test_metrics.csv`、`b_per_class.csv`、`b_confusion.csv`。
- E5：`ablation_folds.csv`，差值定义为13列减16列；图F09用同折配对，16列分数复用E1。
- 所有B测试预测：`results/predictions/`；LR错分及其原始测量值：`lr_error_trace.csv`。
- 图像英文标签避免中文字体依赖；英文全名/缩写及中文图注见索引。PNG为300dpi；每图配套源CSV。
- 原数据无批次或时间标识，不能据此宣称跨批次泛化。相关特征的系数不代表独立物理因果。CV标准差不是独立测试置信区间。
- 原版许可及DOI保留；姓名学号仍由本人填写；最终课程报告归D。本交付没有改写A的方案。
