# 基于年度采购额的批发客户分群

本仓库交付 B 部分。用六项年采购额聚类，比较三簇 K-means 与二维 PCA 输入的差异，并提供可复用的分折、评价、画像和绘图代码。数据、结果表、拟合管道、五张图均已入库。只查看结果无需安装环境。

- **接手实验**　从 [配置](configs/experiment.json)、[固定划分](data/processed/split.csv) 和下方接口开始。
- **撰写报告**　见 [批次索引、图注与分析](docs/index.md)、[测试总表](results/metrics/test.csv)、[逐户预测](results/metrics/predictions.csv) 和 [簇画像](results/metrics/profiles.csv)。
- **分工边界**　B 提供 km3、E5、公共评价及 F01–F04、F08。为使三模型图表可直接复现，随附 gmm3 和 k 网格选择的参考实现，供 C 复核。E3 专项分析、E4 稳定性和 F05–F07 由 C 接续。E1 与 E3 共用已保存的测试预测。

## 复现

在仓库根目录使用 Python 3.11。验证环境为 Windows x64、CPython 3.11.18、单线程 CPU。PowerShell 可直接运行以下命令。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py all
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Linux 和 macOS 可用 `python3.11 -m venv .venv` 创建环境，后续解释器路径换成 `.venv/bin/python`。依赖安装完成后可离线运行。已有结果会被同名覆盖，复核现有结果可仅执行测试命令。若只需改图，运行 `python main.py figures`。

| 阶段 | 输入和产物 |
| --- | --- |
| `prepare` | 校验原件、写入质检记录、六列金额、辅助表、固定划分和哈希清单 |
| `cv` | 每折拟合五个 k 和 gmm3，共 30 条评分。km3 直接复用网格结果 |
| `select` | 按五折未舍入的平均轮廓系数选择 k，写入排名和决策记录 |
| `extras` | 只用训练集做 E5，写出逐折配对结果、逐户簇号和主成分方向 |
| `final` | 读取已登记的 k，全训练集上拟合后统一预测测试户，保存模型、指标、画像和交叉表 |
| `figures` | 从已保存的表格重绘五张 300 dpi 灰度图 |

`all` 按表中顺序执行。分阶段可用 `python main.py cv` 等命令。换数据、划分或参数时应更新批次标识，在独立副本从头运行，避免混用结果。不要根据测试表现回调参数。若所有候选均失效，保留验证记录并暂停最终比较。

## 公共接口

```python
from src.data import load_data, folds
from src.models import kmeans
from src.search import fit_score

x, aux, split = load_data()  # 三张表均以 row_id 为索引
for i, train, valid in folds(x, split):
    row, labels = fit_score(kmeans(), train, valid, "km3", 3)
    print(i, row["S"], row["q"])
```

- `row_id` 从 1 开始，按原 CSV 行序编号。折号 0 为封存测试集，1–5 各作一次验证集。按行号取数，禁止用行号作为输入特征。
- `src.preprocess.preprocess()` 返回未拟合的六列变换器。接入其他模型时使用 `Pipeline([("pre", preprocess()), ("model", estimator)])`。最后一步应支持 `predict` 并提供 `n_iter_`。参考 GMM 位于 [models.py](src/models.py)。
- `src.evaluate.evaluate(z, labels)` 接收当前评估户的六维标准化矩阵和同序簇号。另有 `ari(a, b)`、`profiles(x, channel, labels, k)`。渠道只用于事后比较，地区只作背景统计。
- C 可在训练集调用 `kmeans(seed=0, n_init=1)` 等设置进行初始化实验。对照基准为 `kmeans()`。用 ARI 比较分组，簇编号仅在当前模型内有效。
- 新客户需提供同周期、同单位、非负且完整的六列金额，列名见 [spending.csv](data/processed/spending.csv)。只加载可信来源的 joblib 文件，使用锁定的依赖环境。例如已有六列 DataFrame `customers` 时，调用 `joblib.load("results/models/km3.joblib").predict(customers)`，无需提前变换。

## 数据及许可

Cardoso, M. (2013). [Wholesale customers](https://doi.org/10.24432/C5030X). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原始 CSV 原样保留。派生表增加行号、训练与测试标记、验证折号及聚类统计。模型依次使用六列采购额、自然对数变换 ln(1+x) 和折内标准化。

重取时从 [UCI 数据卡](https://archive.ics.uci.edu/dataset/292/wholesale+customers) 下载 [官方 ZIP](https://archive.ics.uci.edu/static/public/292/wholesale+customers.zip)，将其中的 `Wholesale customers data.csv` 原样放入 `data/raw/`。运行 `prepare` 会对照 [原件 SHA-256](configs/experiment.json) 校验字节。避免用电子表格另存。
