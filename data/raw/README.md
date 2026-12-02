# 原始数据保留说明

作者：Murat Koklu、Ilker Ali Ozkan。Dry Bean，UCI Machine Learning Repository，2020。数据DOI：https://doi.org/10.24432/C50S4B 。许可：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

官方数据卡：https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

官方原ZIP：https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip

读取文件：`DryBeanDataset/Dry_Bean_Dataset.xlsx`，仅`Dry_Beans_Dataset`工作表。下载日期：2026-12-02。ZIP和解压出的XLSX均保持原样；本工程不改写任何原单元格。原始文件哈希见`../../results/run_metadata.json`。

派生处理：精确去重68行、生成行号/分层划分/折号；记录保存在`../processed/`。Citation_Request为原工作簿引用说明，不作样本读取。
