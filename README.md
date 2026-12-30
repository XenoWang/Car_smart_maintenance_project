# smart-maintenance · 车辆智能保养周期推荐系统

首批交付面向二分类基线。APS 预测指定空气压力系统故障，其他表格任务沿用各自的二分类标签。车型、模块周期和真实保养费用待业务数据确认。独立的推荐接口仅生成手写规则演示表。

## 分类流程

1. 读取原始表。APS 保留官方训练和测试文件边界；其他任务按配置做分层留出。
2. 缺失率筛选、中位数、类别词表和监督特征选择均从对应训练折拟合。高相关特征优先保留与标签相关性强的列，已排除的列不再参与筛选。APS 仅在训练集折外概率上比较配置的候选网格，同分取第一个候选。公开测试集曾用于历史探索，复评须披露这段历史。
3. APS 报告误报数、漏报数及官方成本 `10 × FP + 500 × FN`。其他任务按配置阈值（默认 0.5）只报两种错误数。
4. 每次从零训练，在 `outputs/artifacts/classification/<数据集>/<实验>/<运行编号>/` 保存 `model.joblib`、`manifest.json` 和 `metrics.json`。清单记录数据摘要、配置、输入列、保留特征、阈值和指标摘要。查看报告时会检查运行身份、错误数和计分，并比对指标摘要。缺少摘要的旧清单会给出提示，无法据此确认指标文件是否曾被替换。
5. 用 `joblib.load(可信运行目录 / "model.joblib")` 加载本项目生成的新模型，向 `predict(raw_dataframe)` 或 `predict_proba(raw_dataframe)` 传入原始特征。模型按训练时的列和变换输出标签、概率。旧版仅接受数值矩阵的产物不能充当新基线。

数据配置位于 `configs/data/`，模型参数位于 `configs/model/module_weights.yaml`，折数、阈值、搜索范围、数据和产物根目录位于 `configs/config.yaml`。同一套配置随 wheel 安装。历史的 7,560 为内部留出成本，10,180 来自查看官方测试结果后的阈值探索，两者不用于排名或证明收益。

读取 CSV 时按文件扩展名识别压缩格式，去掉字段名两端的空白，拒绝重名或空列名。加载前会流式核对每条记录的字段数。缺失值请保留对应的分隔符。大文件会多一次顺序读取。

APS 使用 `class` 作为目标。普通分类和官方复评按含标签的完整记录计数，若整份测试表可从训练表中抽出，即使重排行列也会拒绝。部分重叠保留原样，重合条数见 `aps_shared_records`。这项检查无法证明所有来源独立。车辆和物流数据使用配置中的目标列，训练时同时排除源数据默认标签。向独立模型提供带索引的训练目标时，索引和行顺序须与特征一致。预测时须保留训练时的特征顺序，分类基线仍可按原始列名自动重排。

普通安装包只包含 `pyproject.toml` 中逐个列出的公开配置。新增配置组时请同步更新 `wheel.force-include` 中的文件映射。

## 📦 项目结构

```
.
├── pyproject.toml            # 依赖与工具配置 (唯一事实来源)
├── Makefile                  # 常用任务入口
├── Dockerfile / docker-compose.yml
├── .github/workflows/ci.yml  # 纳入版本库后用于 main 推送和 PR
├── configs/                  # Hydra 分层配置 (data / model / policy)
├── src/smart_maintenance/    # 源码包 (src 布局)
│   ├── cli.py                # Typer 命令行入口
│   ├── pipeline.py           # 端到端流水线编排
│   ├── data/                 # 加载器 / 清洗 / 特征工程 / 下载
│   ├── models/               # 模块权重(RF) / 驾驶评分(岭回归) / 生存分析(CoxPH)
│   ├── recommend/            # 动态推荐策略 (纯函数, 单测覆盖)
│   ├── evaluate/             # 成本矩阵 / 历史回测
│   └── utils/                # 日志(structlog) / 产物IO / MLflow 封装
├── scripts/                  # 数据获取、论文检索与 APS 对照实验
├── notebooks/                # EDA 与策略仿真 (VSCode % 格式)
├── tests/                    # 单元测试 (合成数据, 不依赖真实数据)
├── data/                     # 原始数据 (git 忽略, 见 data/README.md)
└── outputs/                  # 模型产物与分类报告 (git 忽略)
```

## 📊 数据源

| 数据集 | 规模 | 用途 | 位置 |
|---|---|---|---|
| Kaggle Vehicle Maintenance Data | ~6.3MB | 车型保养需求分类（目标 `Need_Maintenance`） | `data/vehicle-maintenance-data/` |
| Logistics Vehicle Maintenance History | 3 个 CSV / ~200MB | 保养需求 + 严重度分级（`Maintenance_Required` / `Maintenance_Severity`） | `data/logistics-vehicle-maintenance/` |
| Scania APS Failure (UCI) | 训练表 6 万行，170 个特征和 1 个标签 | 成本矩阵评估范式、极端不平衡处理（59:1） | `data/scania-aps/` |
| NASA C-MAPSS | FD001~FD004 | 退化建模 / RUL 方法论参考 | `data/nasa-cmapss/` |
| VED (Vehicle Energy Dataset) | 383 车 / 37 万英里 | OBD 驾驶行为特征工程（转速/油门/环境温度） | `data/VED/` |
| KIT Automotive OBD-II | 81 次行程 | 驾驶行为特征（需 RADAR4KIT 注册手动下载） | — |
| UAH-DriveSet | 6 名驾驶员带标签 | 驾驶评分标签参考（官网协议+邮箱手动下载） | — |

## 🚀 快速开始

```bash
# 1. 环境 (Python 3.12, GPU 可选)
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -e ".[dev,notebook,download]"           # 开发 + Notebook + 数据下载

# 2. 数据 (可用 PROXY 覆盖代理，用 SM_DATA_DIR 指定下载和训练共用的目录)
smart-maintenance data                             # 下载缺失数据集 + 解压 VED

# 3. 训练 / 评估 / 推荐
smart-maintenance train                            # 默认 data=vehicle_maintenance model=module_weights
smart-maintenance train -o data=scania_aps          # APS 官方划分与计分
smart-maintenance train -o data=logistics           # 非 APS 只报误报、漏报数
smart-maintenance evaluate                         # 查看当前数据集、实验的最近分类报告
smart-maintenance recommend                        # 生成旧规则演示表

# 4. 测试与代码质量
make test && make lint
```

`smart-maintenance evaluate` 将最近一份同时有清单和指标的报告以 JSON 写入标准输出，日志级别不影响结果输出。旧报告缺少摘要时，`metrics_digest_verified` 为 `false`，提示信息写入标准错误。报告内容不合法时会报错，不会用更旧的结果替代。

## APS 三组特征对照

[实验入口](scripts/run_aps_experiments.py)仅供源码仓库使用。普通 `smart-maintenance train` 会读取官方测试表。开发阶段的 `preflight` 和 `compare` 只使用训练文件。以下命令按需分别执行，训练与复评需要单独授权。

```powershell
python -X utf8 scripts/run_aps_experiments.py preflight
python -X utf8 scripts/run_aps_experiments.py preflight --resume "已有运行目录"
python -X utf8 scripts/run_aps_experiments.py compare
python -X utf8 scripts/run_aps_experiments.py compare --resume "已有运行目录"
python -X utf8 scripts/run_aps_experiments.py preflight --include-a3
python -X utf8 scripts/run_aps_experiments.py compare --include-a3
python -X utf8 scripts/run_aps_experiments.py reevaluate --run-dir "完整运行目录" --candidate A1
```

将引号内的目录换成实际路径。`preflight` 输出 JSON，列出训练数据和划分摘要、各折正负样本数、已完成的组别、剩余拟合次数和预计树数。它不会拟合或创建实验目录。带 `--resume` 时核验已有归档，`report_verified` 仅在完整报告与逐折重算结果一致时为真。剩余拟合为零且报告未完成时，用 `compare --resume` 补写报告。

| 组别 | 相对现有基线的变化 |
|---|---|
| A0 | 复用原基线的缺失过滤、中位数、方差和相关性筛选、随机森林。 |
| A1 | 对训练折保留且有缺测的数值列增加缺失标记，验证时不新增列。 |
| A2 | 在填充前对 ag、ay、az、ba、cn、cs、ee 的十个原始分箱分别计算总量和占比。部分缺失则整组衍生量缺失，零总量保留 0、比例缺失。最多新增 77 列。 |
| A3（可选） | 同时保留 A1 的原始数值缺失标记和 A2 的直方图衍生量。未定义的衍生量不再添加缺失标记。 |

默认运行 A0、A1、A2。加 `--include-a3` 后四组共享相同划分，共需 80 次拟合。恢复、只读核验和单独授权的复评须使用与建档时相同的开关。四组报告会列出 A3 各折实际入选的两类新增特征，以及前三组共同漏报中被 A3 检出的数量。至少一折同时选中两类新增特征才能视为组合有效，晋级仍须满足下方全部条件。共同漏报子集只用于诊断。

[实验配置](configs/experiments/aps_feature_ablation.yaml)继承 [APS 数据与计分](configs/data/scania_aps.yaml)、[模型](configs/model/module_weights.yaml)和[基线全局参数](configs/config.yaml)。仅实验入口读取这份附加配置。路径默认相对仓库根目录，可用 `SM_DATA_DIR` 指定数据根目录。

- 固定种子 42，各组共享外层五折和每个训练部分的内层三折。组和折顺序执行，每次重新建林。拟合时树并行，推理时固定树累加顺序，以便核对序列化往返。每个外层折独立在内层折外概率上比较 0.01 至 0.99 共 99 个阈值，同分选较低者。默认三组共需 60 次拟合。
- 在 `outputs/experiments/aps_feature_ablation/<运行编号>/` 查看 `report.md`、`summary.json`、`comparison.png` 和 `precision_recall.png`。每组每折的 `fold.json` 记录参数、特征、分数和资源使用。`inner_oof.csv` 只含该折的训练样本，`predictions.csv` 只含外层验证样本。`splits.csv` 中的行号是从 0 起的原始记录序号，内层列中的 0 表示外层留出。模型接收原始字段。
- 阅读报告时，先看相对 A0 纠正和新增的漏报、误报，再比较不同缺失程度下的漏报率和误报率。分母分别为各层正例数和负例数，分母为零时记为无样本。精确率与召回率图每折单独绘制，圆点来自内层已选阈值。外层曲线只供诊断，不用于重新选阈值或修改晋级规则。依据见 [Fu 等的类别不平衡评估研究](https://pubmed.ncbi.nlm.nih.gov/30548291/)和 [APS 缺失值比较研究](https://www.mecs-press.org/ijitcs/ijitcs-v11-n2/v11n2-3.html)。
- 按折恢复要求训练文件、有效配置、源码、环境版本和划分一致。先核验所有已完成折的文件摘要、内层分配、阈值、外层预测与指标，通过后才重训未完成折。不会载入旧森林。已完成文件缺失或摘要冲突时停止，保留原目录供排查。源码变化后请新建运行。只使用自己可信的本机目录。
- 同一批外层样本按类别做 10,000 次配对重采样，报告候选减 A0 的成本差和 95% 区间。区间只反映固定外层预测的抽样波动。要求成本下降、至少四折改善、累计漏报不增加、区间上界小于零且新增特征实际入选。成本下降但漏报增加的结果单列。默认按成本、漏报数和组名依次排序，建议结果不会自动修改普通训练入口。
- `reevaluate` 单独校验完整对照结果，全程锁定该运行目录。`--candidate A0` 只复评基线，指定合格的 A1、A2 或 A3 时同时复评 A0 与该候选。对全部训练样本重新做三折阈值选择并拟合，所有模型冻结后才读取官方测试文件。结果单独保存至 `official/<复评编号>/official.json`。对照与复评都以各自目录的 `complete.json` 为完成标记。公开测试集曾用于历史探索，本次属于复评。

## APS 梯度提升树对照

开启 `--boost` 时，重跑 A0、A2 两个随机森林对照和 B0、B1 两个 XGBoost 候选，共 80 次拟合。该模式与 `--include-a3` 互斥，比较过程只读取训练表。默认使用 CPU，显卡训练可指定 `--device cuda`。实际训练设备会写入每折记录，预测和归档读回使用 CPU。

```powershell
python -X utf8 scripts/run_aps_experiments.py preflight --boost --device cuda
python -X utf8 scripts/run_aps_experiments.py compare --boost --device cuda
python -X utf8 scripts/run_aps_experiments.py preflight --boost --device cuda --resume "提升树运行目录"
python -X utf8 scripts/run_aps_experiments.py misses --reference-run "历史四组目录" --boost-run "提升树运行目录"
```

- B0 与 A0 使用相同的训练折中位数填补、筛选及平衡类别权重。B1 用完全相同的入选列，保留缺失值供树分裂处理。每次拟合只使用本训练部分的标签。报告会核对三组的内外层特征记录。
- 主比较沿用 99 点成本网格。附加对照仅以 A2 在该折内层的误报次数为上限，候选阈值取内层不同分数和端点。先减少漏报，再减少误报，仍并列取较低阈值。分数等于阈值时判正，不能拆开同分样本。无可行阈值时明确报告。
- 外层按 A2 的误报数和漏报数分别验收。内层达标不保证外层达标。保存的模型和逐行决策使用主比较阈值，附加阈值及各折误报上限见 `summary.json` 各提升树组的 `limited.folds`。附加结果不自动切换模型。
- `misses` 只在两次对照都完成后读取可信归档。它核对文件摘要、行号与分折，按内层折外概率重算成本阈值、A2 预算和提升树限误报阈值，再检查外层决策、分数、两次对照的逐行标签和 A0、A2 复现情况。字段 `joint` 是 B1 在历史样本上同时超过或等于两个阈值的结果，供回顾分析。名单不参与训练或选阈值。
- 加 `--profile` 后另读本地配置指定的训练表，首先核对训练文件摘要，再计算七组归一化直方图的分布差异。参照原型只使用所在外层折以外的有效行。搬运距离和对称卡方距离均以到负类的距离减到正类的距离，正值表示更接近正类。没有可用组时留空。该诊断借鉴 [Gondek 等的 APS 研究](https://doi.org/10.1007/978-3-319-46349-0_36)，不会变更预测。

### B2 分布距离实验

```powershell
python -X utf8 scripts/run_aps_experiments.py preflight --b2 --device cuda
python -X utf8 scripts/run_aps_experiments.py compare --b2 --device cuda
python -X utf8 scripts/run_aps_experiments.py preflight --b2 --device cuda --resume "B2 运行目录"
python -X utf8 scripts/run_aps_experiments.py misses --reference-run "历史四组目录" --boost-run "历史提升树目录" --b2-run "B2 运行目录"
```

独立选项 `--b2` 使用 A0、A2、B1、B2 四组。B2 保留 B1 的原始字段和缺失处理，增加七组直方图分别到负类和正类原型的搬运距离与对称卡方距离，共 28 列。每次模型拟合内部另做三折交叉拟合，按位置随机划分，训练行只与其他折构造的原型比较。验证和推理仅使用该模型训练部分的原型。分箱不完整、零总量或该类无有效原型时，对应的距离留空。

主报告对 B1、B2 使用共同报警，即在每折取成本门槛与限误报门槛的较大值。两组分别与同表 A2 比较误报和漏报，另报 B2 相对 B1 的配对变化。`summary.json` 中 `groups.B2.joint` 保存主结果，`limited` 保存限误报结果，组的顶层指标及逐折模型仍对应原成本门槛。查看历史困难样本时，`misses` 先按旧归档固定名单，再核对训练表、分折、对照复现和 B1 漂移。该名单不参与模型拟合、门槛选择或自动发布。该实验不打开官方测试表。

### B3 分层多原型与困难样本邻域

```powershell
python -X utf8 scripts/run_aps_experiments.py preflight --b3 --device cuda
python -X utf8 scripts/run_aps_experiments.py compare --b3 --device cuda
python -X utf8 scripts/run_aps_experiments.py preflight --b3 --device cuda --resume "B3 运行目录"
python -X utf8 scripts/run_aps_experiments.py misses --reference-run "历史四组目录" --boost-run "历史提升树目录" --b3-run "B3 运行目录" --neighbors
```

`--b3` 单独运行 A0、A2、B1、B2、B3 五组。B3 保留 B2 的 28 个全局距离，再增加 28 个同层距离。每次构造原型只使用相应训练部分，按匿名字段 `aa_000` 的中位数与第 95 百分位划分三层，边界相等时归低侧。每层每组每类至少需要 5 条有效记录，否则回退到同一训练部分的全局原型。分层值缺失时同样回退。训练行的分层边界及原型都经三折交叉拟合，不使用本折记录。外层模型的边界与各组有效数量保存在 `fold.json`，恢复时重新核对。

主比较沿用共同报警，见 `groups.B3.joint`。分别核对同表 A2 误报和漏报上限，并报告相对 B1、B2 的逐条错误变化。若某组在任一折无可行阈值，保留该组原成本结果，明确标出共同报警不可用，不参与共同报警排名或绘图。

`--neighbors` 对上轮限误报规则仍漏掉的固定样本做只读诊断，不参与训练。邻居仅取其他外层折。原始字段按训练部分的经验分位数比较，只用双方都有记录的非常量列，至少覆盖一半有效列。形状距离采用至少四组共同可用直方图的平均搬运距离。每路返回前 20 条邻居、前 20 和 100 条中的正例数、最近正例名次及同分情况。候选不足时不补齐，距离相同时按原始行号排序。两路距离的绝对值不可直接比较。

### B4 自适应原型与 N1 邻域密度独立对照

```powershell
python -X utf8 scripts/run_aps_experiments.py preflight --b4 --device cuda
python -X utf8 scripts/run_aps_experiments.py compare --b4 --device cuda
python -X utf8 scripts/run_aps_experiments.py preflight --b4 --device cuda --resume "本轮运行目录"
python -X utf8 scripts/run_aps_experiments.py misses --reference-run "历史四组目录" --boost-run "历史提升树目录" --b4-run "本轮运行目录" --profile
```

`--b4` 对照 A0、A2、B1、B2、B3、B4 和 N1。仅用训练表，沿用相同的五个外层折、内层三折选阈值和共同报警规则。主结果见 `groups.B4.joint` 和 `groups.N1.joint`。A2 是误报和漏报上限，另按相同行号与 B1、B2、B3 逐一比较。已完成的旧实验仍按原协议读取，新版源码请新建运行。

- B4 的输入列与 B3 相同。每个层、每个直方图组、每个类别单独计算有效样本数 n，用 n/(n+5) 作为局部原型权重，再与同一训练部分的全局原型混合。分层字段缺失或层内没有有效样本时回退到全局原型。
- N1 使用 B1 的原始特征加 10 个邻域特征，不与原型距离叠加。原始字段经验分位数和直方图形状两路分别提取最近正负例距离、负减正的距离差、前 20 和 100 名实际邻居中的正例比例。距离覆盖不足时保留缺失。训练行的参照库和分位数仅来自其他交叉拟合子折，验证和预测采用所属模型的完整训练参照库。历史困难名单仅用于事后分析。
- N1 以 CPU 分块计算距离，提升树可使用 CUDA。精确搜索随参照行数增加而变慢。**N1 模型含训练参照值、分布及对应标签**，文件较大，请将其视同训练数据，仅保存在受信任的本机目录。

### B1 共同报警复评

仅在另获官方复评授权后执行 `python -X utf8 scripts/run_aps_experiments.py joint-review --boost-run "提升树运行目录" --device cuda --official`。设备须与原对照一致。程序先核验历史运行，再仅用完整训练表、相同内层划分重训 A2 和 B1。共同报警取 B1 成本网格阈值与按 A2 预算所得阈值的较大值。若无可行阈值，评估前停止。

重训模型、折外预测、配置与阈值写入新建的 `joint_review/<运行编号>/` 目录。全部冻结后才读官方表，使用同表 A2 的误报、漏报分别作为上限，比较结果保存在 `official.json`，完成标记为 `complete.json`。公开测试表曾用于历史探索，结果须按复评解读。经验计数达标不构成总体误报率保证，[Neyman–Pearson 方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/)所需的独立负例校准样本不能由已参与训练的样本替代。

## 论文检索

在项目根目录运行 [crawl_papers.py](scripts/crawl_papers.py)。脚本只依赖 Python 标准库，不加载车辆数据、训练模型或安装新包。默认查询 Crossref 和 arXiv，按主题筛选、合并重复记录，生成 `outputs/papers/<运行编号>/index.md` 和 `papers.json`。每次运行创建新目录。

```powershell
python -X utf8 scripts/crawl_papers.py
python -X utf8 scripts/crawl_papers.py --topics aps missing cost --since 2016 --limit 15
python -X utf8 scripts/crawl_papers.py --query "Scania Component X" --sources crossref
python -X utf8 scripts/crawl_papers.py --arxiv-ids 2202.10580 1603.02754 2401.15199 2606.12486 1902.06931 --download
python -X utf8 scripts/crawl_papers.py --reading-list --download
```

[检索配置](configs/paper_crawler.json)中的 `aps`、`missing`、`cost`、`fleet`、`service` 分别覆盖 APS 故障分类、缺失数据、误判代价、卡车时序和维修寿命。每次只查两库的前若干条，`--limit` 是合并后的最大输出数。每个主题的每组关键词至少匹配一个，标题限制用于排除偏题记录。自定义检索词直接发给所选公开接口，请勿输入私有信息。

普通检索优先按 DOI 或 arXiv 编号去重，无法比较这些标识时才按题名合并。指定带版本的 arXiv 编号时只收该版本。定向编号或精选清单受输出上限截断时，报告列出未交付的条目并标为部分完成。

默认不下载全文。`--download` 只获取命中的 arXiv 论文或 `--reading-list` 中明确列出的开放原文，记录 SHA-256。仅有 DOI 的普通检索记录提供出版方链接。可用 `--reading-list aps-boost --download` 单独补收一篇。精选模式不按年份过滤。论文和运行记录由 Git 忽略，检索配置只供仓库脚本使用。

需要代理时可对当前进程设置 `PROXY`。退出码 0 表示取得候选且本次请求全部完成，1 表示部分请求失败，2 表示没有候选、全部失败或参数不合法。请先查看索引中的失败记录。候选排序仅衡量关键词相关性，引用前请核对原文中的数据集、划分及指标。

## 🧪 MLflow 实验追踪

```bash
docker compose up -d mlflow        # 启动追踪服务 (http://localhost:5000)
smart-maintenance train -o experiment.mlflow_enabled=true
```

## 📓 Notebook

用 VSCode 打开 `notebooks/` 下的 `.py`（`# %%` 单元格格式）即可交互运行 EDA。

### 独立实验的结果如何解读

- **VED** 按车辆汇总，无法据此区分同一辆车的不同驾驶员。行程内按毫秒时间戳计算相邻采样点的秒差，以两端平均速度累计里程。连续急加速或急减速各计一次。超速和怠速按区间起点的状态累计时长，怠速占比只使用转速有观测的区间。没有有效里程或缺少必要信号的车辆不参加评分。低温起步只是环境温度指标。
- **规则与回放** 仅供离线演示。每辆车需要一项观察期前已知的固定评分，接口不能核实生成时间。每个模块首次出现按零间隔处理。未知模块不参与统计。日期请使用日期对象或日期字符串。周期保留实际用于判断的数值，展示时可另行取整。历史字段 `cost_saving` 表示基准罚分减演示罚分。单纯延长周期也能让同一次故障不再计分，分差不能证明节省费用或减少故障。缺失、非有限或负的上次保养后里程和月数会被拒绝。
- **生存分析** 读取具名的事件和持续时间字段。`expected_time_to_service` 从观测起点积分到最后一次训练事件，不外推此后的生存时间。

## 🛣️ 路线图

- [ ] KIT OBD-II / UAH-DriveSet 数据接入与驾驶评分标签校准
- [ ] C-MAPSS LSTM/Transformer RUL 建模（GPU: torch cu128）
- [ ] FastAPI 推理服务 + 前端展示

## 许可证

本项目原创代码和文档采用 [MITNC-1.0（MIT + NO CLAUDE）](LICENSE)。第三方依赖和数据集仍遵循各自的许可条款，详见[数据说明](data/README.md)。

## 🙏 数据鸣谢

本项目使用了以下公开数据集，特此致谢：

- **Vehicle Maintenance Data** — [Kaggle](https://www.kaggle.com/datasets/chavindudulaj/vehicle-maintenance-data) (chavindudulaj)
- **Logistics Vehicle Maintenance History Dataset** — [Kaggle](https://www.kaggle.com/datasets/datasetengineer/logistics-vehicle-maintenance-history-dataset) (DatasetEngineer)
- **APS Failure at Scania Trucks** — Scania CV AB / Tony Lindgren & Jonas Biteus，[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks)（GPL v3）
- **NASA C-MAPSS (Turbofan Engine Degradation Simulation)** — NASA Ames Prognostics Center of Excellence（Saxena et al., PHM08）
- **Vehicle Energy Dataset (VED)** — G. Oh, D. LeBlanc, H. Peng (University of Michigan)，[IEEE T-ITS 2020](https://doi.org/10.1109/TITS.2020.3035596)，[GitHub](https://github.com/gsoh/VED)（Apache-2.0）
- **Automotive OBD-II Dataset** — Marc Weber (KIT)，[RADAR4KIT](https://www.radar-service.eu/radar/en/dataset/bCtGxdTklQlfQcAq)（CC BY 4.0）
- **UAH-DriveSet** — E. Romera, L. Bergasa, R. Arroyo (University of Alcalá)，ITSC 2016（非商业用途）
