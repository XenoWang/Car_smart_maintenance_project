# data/ 目录说明

原始数据**不提交到 git**（体积大、许可证不一），仅保留本说明文件。
重新拉取数据：`smart-maintenance data` 或 `python scripts/download_data.py`。

## 目录约定

| 目录 | 数据集 | 来源与许可证 |
|---|---|---|
| `vehicle-maintenance-data/` | Kaggle Vehicle Maintenance Data（`Need_Maintenance` 目标） | [Kaggle](https://www.kaggle.com/datasets/chavindudulaj/vehicle-maintenance-data) |
| `logistics-vehicle-maintenance/` | Logistics Vehicle Maintenance History（3 个 CSV，含严重度分级） | [Kaggle](https://www.kaggle.com/datasets/datasetengineer/logistics-vehicle-maintenance-history-dataset) |
| `scania-aps/` | APS Failure at Scania Trucks（成本矩阵评估基准） | [UCI](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) · GPL v3 |
| `nasa-cmapss/` | NASA C-MAPSS 涡轮发动机退化（FD001~FD004） | [NASA PCoE](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) |
| `VED/` | Vehicle Energy Dataset（383 车 OBD 自然驾驶数据） | [GitHub](https://github.com/gsoh/VED) · Apache-2.0 |

## 手动下载项

- **KIT Automotive OBD-II**：[RADAR4KIT](https://www.radar-service.eu/radar/en/dataset/bCtGxdTklQlfQcAq)（需注册登录）· CC BY 4.0
- **UAH-DriveSet**：[官网](http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/)（需勾选协议并填邮箱，非商业用途）· 体积巨大，按需下载

## VED 解压

`data/VED/Data/` 下是分卷 7z（Part1 + Part2），运行 `python scripts/extract_ved.py` 解压到
`data/VED/DynamicData/`（约 2.8GB，请预留磁盘空间）。
