# 在 ReChorus 中复现 nCLG

研究问题是物品向量分得更开以后，推荐榜单会不会更准。我们实现了 [Chen 等人，WSDM 2024](https://arxiv.org/html/2312.17468v1) 第 4.3 节的共现图版本 nCLG。对照模型为 LightGCN 和 DirectAU。HybridCF、物品共现加分与按用户历史长度融合属于扩展实验。

## 先看一个例子

在含 `main.py` 的目录打开终端。下面三条命令只需要 Python 3.12 标准库。

```sh
python main.py demo
python main.py check
python -m unittest discover -s tests -v
```

- `demo` 给出四位观众的虚构记录，解释为什么电影 C 排在 D 前面，以及把 C 从第一名移到第三名后 NDCG 为何减半。示例分数不进入实验表。
- `check` 对照现有逐次记录，核对模型选择、组人数和统计量。直接执行 `python main.py` 也会进行这项检查。这个过程不训练模型。
- `tests` 检查示例计算、输入缺失和结果路径隔离。

## 读表时看哪些文件

| 报告 | 对应代码 | 已保存的记录 |
| --- | --- | --- |
| 表 1 数据规模 | `experiments/prepare_movielens.py`、`prepare_beauty.py` | `results/data_*.json`、`results/beauty_benchmark/dataset.json` |
| 表 2 打分对照、图 2 配对差值 | `experiments/run_extension.py` 中的 `choose`、`evaluate_scorers` | `results/extension/test_summary.csv` 和 `test_by_seed.csv` |
| 表 3 消融、图 3 方差 | `experiments/run_experiments.py` 中的 `spectrum` | `results/metrics_summary.csv`、`results/runs/` |
| 表 4、图 4 融合 | `experiments/run_adaptive_fusion.py` 中的 `select`、`score` | `results/adaptive_fusion/` |
| 表 5 Beauty | `experiments/run_beauty_benchmark.py`、`run_beauty_linear.py` | `results/beauty_benchmark/`、`results/beauty_linear/`、`results/beauty_weighted/` |

模型在 `ReChorus-master/src/models/general/`。先读 `NCLG.py` 的 `positive_objective`。对齐按交互对计算，用户和物品各自去重后计算紧致性。`sample_membership` 处理重叠邻域，`compactness` 对未覆盖节点使用单点簇。后两项是本次复现选择。`HybridCF.py` 把这项损失加到 BPR 上。`StudyRunner` 继承框架的 `BaseRunner`，复用训练流程和抽样评估，扩展了批处理与全物品排序。

表 2 的 `dot` 和 `selected` 共用同一模型。MovieLens-1M 的 nCLG 全物品 NDCG@10 从 0.06866 变为 0.08335，后者同时使用余弦与共现加分。表 3 使用另一套固定参数和较短训练预算。表 4 的 nCLG 一律用内积。Beauty 的固定融合得到 0.06711，纯 nCLG 为 0.04837，原文与本实验的划分不同。

## 仅重画报告图

需要 NumPy、Matplotlib 和可用的中文字体（微软雅黑、黑体、思源黑体或 Noto Sans CJK SC）。预先绘好的四幅图在 `figures/`。图 1 是概念示意，图 2 至图 4 分别使用配对成绩、协方差特征值和验证记录。

```sh
python -m pip install numpy matplotlib
python main.py plot --source results --out runs/figs01
```

## 用原始数据重新训练

实测环境为 Python 3.12、PyTorch 2.6.0+cu118、NumPy 2.1.2、pandas 2.3.3、SciPy 1.16.3。先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择适合机器的 PyTorch，再安装科学计算依赖。训练会优先使用 CUDA，无 CUDA 时改用 CPU。完整实验包括全物品打分和稠密物品矩阵，建议使用 GPU。

```sh
python -m pip install -r requirements-experiment.txt
```

数据和训练权重未放入公开仓库。按范围准备下列文件，可用 `--raw` 替换默认的 `raw` 目录。

1. 从 [ReChorus 固定版本](https://github.com/THUwangcy/ReChorus/archive/c164ec4303cc20ddcfbd1b57de366a481811d1e5.zip) 的 `data/Grocery_and_Gourmet_Food/` 复制 `train.csv`、`dev.csv`、`test.csv` 到 `raw/Grocery/`。快速检查只需这三份文件。
2. 课程主实验还需 [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) 的 `raw/ml-1m.zip`，无需解压。
3. 完整实验还需 [DirectAU 的 Beauty.inter](https://github.com/THUwangcy/DirectAU/blob/main/dataset/Beauty/Beauty.inter) 放在 `raw/Beauty.inter`。

以下命令按需要任选一条。每次指定一个新目录，避免复用之前的模型和选参记录。

```sh
python main.py run --scope smoke --out runs/smoke01
python main.py run --scope course --out runs/course01
python main.py run --scope all --out runs/all01
```

| 范围 | 执行内容 |
| --- | --- |
| `smoke` | Grocery 四个模型各跑一轮，随后核验。只用于检查环境 |
| `course` | 两套课程数据，初轮消融、验证选参、两种排名协议，核验并重画图 1 至图 3 |
| `all` | 包含课程实验和 Beauty、EASE、随机游走、分组融合，核验并重画四幅图 |

每个新目录保存自己的 `data/`、`runs/`、配置与统计文件。训练后的核验和画图自动读取本次目录，绘图写入其中的 `figures/`。若只想检查某次重跑，可用 `python main.py check --source runs/course01 --scope course`。公开结果保存在独立的 `results/`，其中的 JSON 和 CSV 可直接核验。模型的 `best.pt` 由重训生成。

## 怎样理解实验

- 初轮消融用相同图编码器和内积，比较 α=0 和 0.10。课程主实验先用种子 17 的抽样验证 NDCG@10 选训练配置，再选打分规则。按固定配置训练三次，种子为 17、29、43。只改变训练随机性。
- 抽样榜单每条记录包含一个目标和 99 个候选位置，Grocery 保留原列表中的重复位置。全物品榜单按用户评估，测试前过滤训练与验证历史。两个协议的数值不能混比。
- [EASE](https://arxiv.org/abs/1905.03375) 只拟合训练记录。加权正则参数来自 Beauty 验证集。分组融合按有训练记录用户的交互次数中位数划分，以全物品验证 NDCG@10 选权重，测试时保持不变。
- 数据切分、候选范围和训练轮数会影响结果。Beauty 使用种子 0 重建逐用户划分，与原论文只作同名数据对照。

框架来自 [ReChorus 2.0](https://github.com/THUwangcy/ReChorus)，保留上游许可。LightGCN 增加全图编码接口，DirectAU 使用等价的矩阵形式计算均匀性。
