

# smart-maintenance · 车辆智能保养周期推荐系统

> 针对传统汽车保养周期「一刀切」导致**过度保养**或**保养不足**的痛点，
> 构建从数据处理、特征工程、模型训练到推荐策略落地的**全链路个性化保养推荐系统**。

## ✨ 核心亮点

- **分层建模**：车型静态信息 → 随机森林训练各保养模块权重 `β_i`；OBD 驾驶行为数据 → 岭回归 0-1 标准化驾驶评分 `s`
- **动态推荐策略**：`T_i = T_base,i × clamp(1 + β_i·(s − s̄), 0.7, 1.3)` 双端调节（驾驶优于平均则延长周期，劣于平均则缩短），里程/时间**双条件先到为准**，安全件（制动液、正时皮带）**硬上限不放松**
- **成本敏感评估**：借鉴 Scania APS 竞赛成本矩阵（不必要检查 10 vs 漏检故障 500），历史回测对比固定基准周期的故障率与总成本
- **模型持久化与增强训练**：模型产物落盘 `outputs/artifacts/`；再次训练时自动加载已有模型，通过 `warm_start` 在现有森林上追加新树（增量训练），并有树数量上限保护
- **生产级工程化**：src 分层 + Hydra 配置 + Typer CLI + MLflow 实验追踪 + pytest/ruff/mypy + GitHub Actions CI + Docker

## 📐 系统架构

```mermaid
flowchart LR
    subgraph 数据层
        A1[车型数据<br/>Kaggle / CarAPI] --> B[数据清洗与<br/>特征工程]
        A2[OBD 驾驶行为<br/>KIT / VED] --> B
    end
    B --> D1[随机森林<br/>模块权重 β]
    B --> D2[岭回归<br/>驾驶评分 s]
    D1 --> E[动态推荐策略<br/>双端调节 + 双条件触发]
    D2 --> E
    E --> F[分模块个性化<br/>保养周期]
    F --> G[历史回测<br/>成本矩阵评估]
```

## 📦 项目结构

```
.
├── pyproject.toml            # 依赖与工具配置 (唯一事实来源)
├── Makefile                  # 常用任务入口
├── Dockerfile / docker-compose.yml
├── .github/workflows/ci.yml  # 推送即跑 ruff/mypy/pytest
├── configs/                  # Hydra 分层配置 (data / model / policy)
├── src/smart_maintenance/    # 源码包 (src 布局)
│   ├── cli.py                # Typer 命令行入口
│   ├── pipeline.py           # 端到端流水线编排
│   ├── data/                 # 加载器 / 清洗 / 特征工程 / 下载
│   ├── models/               # 模块权重(RF) / 驾驶评分(岭回归) / 生存分析(CoxPH)
│   ├── recommend/            # 动态推荐策略 (纯函数, 单测覆盖)
│   ├── evaluate/             # 成本矩阵 / 历史回测
│   └── utils/                # 日志(structlog) / 产物IO / MLflow 封装
├── scripts/                  # 数据下载与解压脚本
├── notebooks/                # EDA 与策略仿真 (VSCode % 格式)
├── tests/                    # 单元测试 (合成数据, 不依赖真实数据)
├── data/                     # 原始数据 (git 忽略, 见 data/README.md)
└── outputs/                  # 模型产物与回测报告 (git 忽略)
```

## 📊 数据源

| 数据集 | 规模 | 用途 | 位置 |
|---|---|---|---|
| Kaggle Vehicle Maintenance Data | ~6.3MB | 车型保养需求分类（目标 `Need_Maintenance`） | `data/vehicle-maintenance-data/` |
| Logistics Vehicle Maintenance History | 3 个 CSV / ~200MB | 保养需求 + 严重度分级（`Maintenance_Required` / `Maintenance_Severity`） | `data/logistics-vehicle-maintenance/` |
| Scania APS Failure (UCI) | 6 万行 / 171 维 | 成本矩阵评估范式、极端不平衡处理（59:1） | `data/scania-aps/` |
| NASA C-MAPSS | FD001~FD004 | 退化建模 / RUL 方法论参考 | `data/nasa-cmapss/` |
| VED (Vehicle Energy Dataset) | 383 车 / 37 万英里 | OBD 驾驶行为特征工程（转速/油门/环境温度） | `data/VED/` |
| KIT Automotive OBD-II | 81 次行程 | 驾驶行为特征（需 RADAR4KIT 注册手动下载） | — |
| UAH-DriveSet | 6 名驾驶员带标签 | 驾驶评分标签参考（官网协议+邮箱手动下载） | — |

## 🚀 快速开始

```bash
# 1. 环境 (Python 3.12, GPU 可选)
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -e ".[dev,notebook,download]"           # 开发 + Notebook + 数据下载

# 2. 数据 (外网走加速代理: set HTTPS_PROXY=http://127.0.0.1:7897)
smart-maintenance data                             # 下载缺失数据集 + 解压 VED

# 3. 训练 / 评估 / 推荐
smart-maintenance train                            # 默认 data=vehicle_maintenance model=module_weights
smart-maintenance train -o experiment.resume=false # 从零重训 (默认 resume=true: 有模型则增强训练)
smart-maintenance train data=logistics model=survival   # Hydra 覆写切换数据集/模型
smart-maintenance evaluate                         # 回测 + 成本矩阵
smart-maintenance recommend                        # 生成分模块个性化周期表

# 4. 测试与代码质量
make test && make lint
```

## 🧪 MLflow 实验追踪

```bash
docker compose up -d mlflow        # 启动追踪服务 (http://localhost:5000)
smart-maintenance train -o mlflow_enabled=true
```

## 📓 Notebook

用 VSCode 打开 `notebooks/` 下的 `.py`（`# %%` 单元格格式）即可交互运行 EDA。

## 🛣️ 路线图

- [ ] KIT OBD-II / UAH-DriveSet 数据接入与驾驶评分标签校准
- [ ] C-MAPSS LSTM/Transformer RUL 建模（GPU: torch cu128）
- [ ] FastAPI 推理服务 + 前端展示

## 🙏 数据鸣谢

本项目使用了以下公开数据集，特此致谢：

- **Vehicle Maintenance Data** — [Kaggle](https://www.kaggle.com/datasets/chavindudulaj/vehicle-maintenance-data) (chavindudulaj)
- **Logistics Vehicle Maintenance History Dataset** — [Kaggle](https://www.kaggle.com/datasets/datasetengineer/logistics-vehicle-maintenance-history-dataset) (DatasetEngineer)
- **APS Failure at Scania Trucks** — Scania CV AB / Tony Lindgren & Jonas Biteus，[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks)（GPL v3）
- **NASA C-MAPSS (Turbofan Engine Degradation Simulation)** — NASA Ames Prognostics Center of Excellence（Saxena et al., PHM08）
- **Vehicle Energy Dataset (VED)** — G. Oh, D. LeBlanc, H. Peng (University of Michigan)，[IEEE T-ITS 2020](https://doi.org/10.1109/TITS.2020.3035596)，[GitHub](https://github.com/gsoh/VED)（Apache-2.0）
- **Automotive OBD-II Dataset** — Marc Weber (KIT)，[RADAR4KIT](https://www.radar-service.eu/radar/en/dataset/bCtGxdTklQlfQcAq)（CC BY 4.0）
- **UAH-DriveSet** — E. Romera, L. Bergasa, R. Arroyo (University of Alcalá)，ITSC 2016（非商业用途）
