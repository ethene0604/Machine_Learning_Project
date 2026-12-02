# 干豆七分类

本工程包含数据审计与冻结划分、Dummy/LR 基线、默认 SVM 和随机森林、SVM 九组参数搜索与五配置统一评价。F04–F06 使用同一批独立测试结果，LR 的 E5 消融使用训练侧五折。

## 快速复现

在本目录打开终端。本次用 Windows、Python 3.14.0 和 scikit-learn 1.8.0 重跑全部模型，精确依赖见 `requirements.txt`。测试行号与五个验证折复用原交付的名单。请使用相同版本复现，跨版本可能改变数值与模型序列化兼容性。

```powershell
python -m venv .venv
$beanPython = '.\.venv\Scripts\python.exe'
& $beanPython -m pip install -r requirements.txt
& $beanPython main.py cv
& $beanPython main.py freeze
& $beanPython main.py train-c --c-dir ./results/c_training
& $beanPython main.py evaluate
& $beanPython main.py integrate-c --c-dir ./results/c_training
& $beanPython plot_svm.py
& $beanPython main.py report
& $beanPython -m unittest discover -s tests -v
```

仓库已包含原始工作簿和冻结名单，依赖就绪后可离线重跑。`main.py all` 仍是 B 的复跑入口，执行 `prepare → cv → freeze → evaluate → figures → report`。完整对比按上方顺序运行，先完成选参和模型拟合，再进行测试。`train-c` 按已保存的五折运行，网格和随机森林均串行，BLAS/OpenMP 限为单线程。

## 数据与划分

- 来源：[UCI Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)，Murat Koklu、Ilker Ali Ozkan，2020，[DOI 10.24432/C50S4B](https://doi.org/10.24432/C50S4B)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- 官方下载：[原始 ZIP](https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip)。原文件与 ZIP 保留在 `data/raw/`，不对原始测量值舍入或改写。
- 读取 `DryBeanDataset/Dry_Bean_Dataset.xlsx` 的 `Dry_Beans_Dataset`，严格断言 XLSX 的 `AspectRation`、`roundness` 和 `DERMASON` 等真实名称。
- 精确重复按全特征和标签保留首条，13611→13543；移除的 68 行均为 HOROZ，保留/移除原始行号可查。近似样本保留，异常值只标记不删除。
- `row_id` 为工作表原始行号，表头第1行，首个数据记录第2行。它随品种排序，必须排除出模型输入。
- 按原始顺序、Class 分层、seed=42 划分训练10834/测试2709；训练按 row_id 升序，用分层五折生成 `fold=0..4`；测试为 `fold=-1`。
- `data/processed/split.csv` 是所有成员必须复用的唯一名单。不得重新 `train_test_split` 或重新定义折号。原始文件和名单的 SHA-256 都受检查。
- `src/preprocess.py` 返回未拟合的 ColumnTransformer，显式白名单、余列丢弃。LR 折内 StandardScaler，无填补、无类别输入、无独热编码、无类别加权。测试从不参与参数选择。

如需重新下载且本地原始文件丢失：

```powershell
Invoke-WebRequest -Uri 'https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip' -OutFile data/raw/dry_bean_dataset.zip
Expand-Archive -LiteralPath data/raw/dry_bean_dataset.zip -DestinationPath data/raw
python main.py prepare
```

## 交付内容

| 位置 | 内容 |
| --- | --- |
| `src/data.py`、`src/preprocess.py` | 质检、冲突组隔离、精确去重、冻结划分、折内转换 |
| `src/models.py`、`src/experiment.py`、`src/tune.py` | Dummy/LR 实验、默认 SVM/RF 五折与重拟合、SVM 网格、模型冻结与接入 |
| `src/evaluate.py` | 固定七类顺序，Accuracy、宏P/R/F1、micro-F1、每类TP/FP/FN与支持数、两种混淆矩阵 |
| `results/metrics/`、`results/predictions/` | B 五折与 OOF、消融、五配置独立测试预测、总体及逐类指标、混淆计数 |
| `results/models/`、`results/c_training/` | 五个完整拟合管道、C 的逐折表、九组网格逐折分数、最佳参数及模型清单 |
| `results/figures/`、`results/figure_data/` | F01–F09 的 PNG 及源 CSV |
| `docs/results_analysis.txt` | 根据实测自动生成的数值、错分方向与结论限制 |
| `docs/handoff.md`、`index.md` | C/D 交接合同、图注、文件索引 |
| `results/run_metadata.json` | run_id、软件/CPU/并行度、原始/名单/代码哈希 |

CV 得分的标准差为样本标准差（ddof=1）。基线的 `fit_seconds` 计 Pipeline 拟合墙钟时间，`predict_seconds` 计训练折和验证折的两次预测。网格的 `mean_score_time` 使用 scikit-learn 的验证折预测及评分时间。默认 SVM 同时在基线与网格中运行，基线逐折时间与网格分数分别保留。

## 接入 C

见 `docs/handoff.md`。C 使用本工程锁定的环境、名单、列序、类序和评价接口，交付三个在全训练集拟合完成的可信 `.joblib` 管道与 manifest。B 的命令仅 predict，不执行 C 的 fit/tune：

```powershell
python main.py integrate-c --c-dir ./delivery_C
```

校验通过后输出全五配置同一批2709条预测、总表、每类表、混淆矩阵、F04–F06与源CSV。不完整交付会报错，不填造缺失分数。只加载可信同组成员的 joblib 文件。

打包命令：`python package_delivery.py`。测试会把 F04–F06 的接口检查放在自动清理的临时目录，测试样例不会进入实验结果。
