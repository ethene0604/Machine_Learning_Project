# 基于年度采购额的批发客户分群

本仓库交付 B、C 两部分。用六项年采购额聚类，完成三簇 K-means 与 GMM 比较、k=2～6 的验证选参、调参前后对照、初始化稳定性与折内 PCA 对照。数据、结果表、拟合管道和 F01–F08 八张图均已保存。只查看结果无需安装环境。

- **接手实验**　从 [配置](configs/experiment.json)、[固定划分](data/processed/split.csv) 和下方接口开始。
- **撰写报告**　从 [给 D 同学的统一交接总稿](docs/report_handoff.md) 开始：包含完成状态、写作结构建议、统一实验口径、E1–E5 结论、八图图注、源表索引、引用与提交前核对。原 [批次索引](docs/index.md) 和 [C 验收说明](docs/c_delivery.md) 保留供追溯。
- **C 的交付与验收**　见 [C 实验交接说明](docs/c_delivery.md)。C 已复核 B 提供的 gmm3 与 k 网格参考实现，补齐 E3、E4、F05–F07 和独立重拟合检查。E1 与 E3 共用测试预测；E4 仅使用训练户。

## 复现

在仓库根目录使用 Python 3.11。验证环境为 Windows x64、CPython 3.11.18、单线程 CPU。PowerShell 可直接运行以下命令。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py all
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.verify
```

Linux 和 macOS 可用 `python3.11 -m venv .venv` 创建环境，后续解释器路径换成 `.venv/bin/python`。依赖安装完成后可离线运行。已有结果会被同名覆盖，复核现有结果可仅执行测试命令。若只需改图，运行 `python main.py figures`。

| 阶段 | 输入和产物 |
| --- | --- |
| `prepare` | 校验原件、写入质检记录、六列金额、辅助表、固定划分和哈希清单 |
| `cv` | 每折拟合五个 k 和 gmm3，共 30 条评分。km3 直接复用网格结果 |
| `select` | 按五折未舍入的平均轮廓系数选择 k，写入排名和决策记录 |
| `extras` | 只用训练集做 E5 和 E4；E4 保存 20 次初始化、汇总、逐户簇号、交叉表和基准模型 |
| `final` | 读取已登记的 k，全训练集上拟合后统一预测测试户，保存模型、指标、画像、交叉表与 E3 后减前差值 |
| `figures` | 从已保存的表格重绘 F01–F08 八张 300 dpi 灰度图 |

`all` 按表中顺序执行。分阶段可用 `python main.py cv` 等命令。换数据、划分或参数时应更新批次标识，在独立副本从头运行，避免混用结果。不要根据测试表现回调参数。若所有候选均失效，保留验证记录并暂停最终比较。

C 本次在仓库内创建了匹配原环境的 Conda 环境 `.venv-c`（Python 3.11.18，依赖逐项匹配 `requirements.txt`）。当前电脑可直接用 `.\.venv-c\python.exe main.py all` 和 `.\.venv-c\python.exe -m src.verify`，无需激活环境。只补做 E4 或从现有测试结果生成 E3 时，可分别运行 `main.py stability`、`main.py comparison`。`all` 已包含这两项，不会重复执行。E4 配置见 [c_tasks.json](configs/c_tasks.json)。

`src.verify` 会独立重拟合全部 30 个验证配置、GMM 最终配置和 E4 的 20 次设置，并核对源表、预测、差值、画像和图片；结果写入 `results/verification/`，同时记录 Python、依赖版本和交付文件 SHA-256。验证时重新对固定测试集做相同配置的预测仅用于复核，不参与选参。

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
