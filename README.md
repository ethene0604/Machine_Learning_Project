# 干豆七分类：B 同学交付

本工程实现方案中 B 的数据处理、Dummy/LR、统一评价、E5 特征消融及作图接口。没有执行 C 的 SVM、随机森林、网格搜索或调参。原始方案保留不改。

## 快速复现

在本目录打开终端。实测环境为 Windows、Python 3.14.6、scikit-learn 1.9.0，精确依赖见 `requirements.txt`。方案中的 Python 3.11/scikit-learn 1.5.2 是拟用版本，本次没有声称在该版本运行。推荐使用相同 Python 和锁定依赖复现；跨版本会改变数值与序列化兼容性。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py all
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

当前机器也可使用：

```powershell
& 'C:\ProgramData\anaconda3\python.exe' main.py all
& 'C:\ProgramData\anaconda3\python.exe' -m unittest discover -s tests -v
```

完整实测文件已包含在交付中，不需要联网才能复跑。执行顺序是 `prepare → cv → freeze → evaluate → figures → report`；也可将 `all` 换成任一阶段。`all` 只训练 Dummy、16 列 LR、13 列 LR；后者仅用于训练内消融，不增加独立测试配置。收敛警告会中止运行，不会被静默忽略。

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
| `src/models.py`、`src/experiment.py` | Dummy/LR、15次CV拟合、2次全训练重拟合、冻结与C模型接入 |
| `src/evaluate.py` | 固定七类顺序，Accuracy、宏P/R/F1、micro-F1、每类TP/FP/FN与支持数、两种混淆矩阵 |
| `results/metrics/`、`results/predictions/` | 五折记录、完整OOF、独立测试预测、消融配对、每类计数、错分原值 |
| `results/models/` | Dummy/LR 的完整拟合管道，可直接 predict 原始16列 |
| `results/figures/`、`results/figure_data/` | F01、F02、F03、F09真实PNG及作图源CSV；F04–F06待C |
| `docs/results_analysis.txt` | 根据实测自动生成的数值、错分方向与结论限制 |
| `docs/handoff.md`、`index.md` | C/D交接合同、待办、图注、文件索引 |
| `results/run_metadata.json` | run_id、软件/CPU/并行度、原始/名单/代码哈希 |

CV 的 std 统一为样本标准差（ddof=1），不作独立测试置信区间。fit_seconds 只计 fit 墙钟时间，predict 单独计时，均不含文件读写；串行拟合，BLAS/OpenMP限1线程。代码无Git仓库时以内容 SHA-256 标记代码版本。

## 接入 C

见 `docs/handoff.md`。C 使用本工程锁定的环境、名单、列序、类序和评价接口，交付三个在全训练集拟合完成的可信 `.joblib` 管道与 manifest。B 的命令仅 predict，不执行 C 的 fit/tune：

```powershell
python main.py integrate-c --c-dir ./delivery_C
```

校验通过后输出全五配置同一批2709条预测、总表、每类表、混淆矩阵、F04–F06与源CSV。不完整交付会报错，不填造缺失分数。只加载可信同组成员的 joblib 文件。

打包命令：`python package_delivery.py`。测试会把 F04–F06 的接口检查放在自动清理的临时目录，测试样例不会进入实验结果。
