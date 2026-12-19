# ReChorus 上的 nCLG 协同过滤复现

课程选题序号 29，*Towards Mitigating Dimensional Collapse of Representations in Collaborative Filtering*（WSDM 2024）。项目复现论文 §4.3 Option I 的图共现变体 nCLG，并比较 ReChorus 内置的 LightGCN、DirectAU。`Alignment-only` 是移除紧致性项的消融。

## 文件

- `ReChorus-master/src/models/general/NCLG.py` 实现 nCLG、码率损失和共现簇。
- `run_experiments.py` 使用 ReChorus 的 `BaseReader`、模型接口和 `BaseRunner.train/evaluate` 运行并汇总实验。批处理覆盖了官方 Runner 的逐条数据整理，验证与测试继续使用官方指标计算函数。LightGCN 提取了全图编码接口，DirectAU 保留原来的成对目标并改用等价矩阵计算。
- `prepare_movielens.py` 将 GroupLens 的 `ml-1m.zip` 转为 ReChorus Top-K 输入。Grocery 的三份 TSV 由官方 ReChorus 仓库提供。
- `results/metrics_summary.csv`、`metrics_by_seed.csv` 分别是三种子统计和逐次结果。`results/runs/` 含每次完整训练日志、配置、检查点与谱数据。
- `make_figures.py` 和 `make_report.py` 分别从实验输出生成谱图和 Word 报告。

## 复跑

使用 Python 3.12 和支持当前显卡的 PyTorch。本次实跑环境为 PyTorch 2.6.0+cu118、NumPy 2.1.2、SciPy 1.16.3、pandas 2.3.3、tqdm 4.66.5、scikit-learn 1.8.0。GPU 推荐。涉及 `requirements-experiment.txt` 的安装请在单独环境进行，先按 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 安装适合系统的 PyTorch，再安装科学计算依赖。

```powershell
python -m pip install -r requirements-experiment.txt
python prepare_movielens.py --archive ml-1m.zip
python run_experiments.py --models LightGCN DirectAU nCLG Alignment-only
python make_figures.py
python make_report.py
```

`run_experiments.py` 默认使用随机种子 17、29、43，每次最多 12 轮，重新运行时按 `result.json` 跳过已完成的配置。变更超参数请使用新 `--output`，或显式指定 `--rerun`。`--device cpu` 可用于小规模检查。预处理程序需要本地 GroupLens ZIP，获取地址为 [MovieLens 1M 数据页](https://grouplens.org/datasets/movielens/1m/)。

从发布用代码 ZIP 解压后复跑时，先从固定的 [ReChorus 上游快照](https://github.com/THUwangcy/ReChorus/archive/c164ec4303cc20ddcfbd1b57de366a481811d1e5.zip) 取出 `data/Grocery_and_Gourmet_Food/` 下的 `train.csv`、`dev.csv` 和 `test.csv`，复制到本项目 `ReChorus-master/data/Grocery_and_Gourmet_Food/`。复跑数据路径、行数和哈希记录在 `results/data_manifest.json`。发布包含已完成的运行 JSON，要在一个新结果目录重跑时使用 `--output results_rerun`。

本机实验使用独立的 CUDA conda 环境，并通过可选变量 `RECHORUS_DEPS_PREFIX=D:/anaconda` 借用同为 Python 3.12 的基础科学库。普通完整环境不设置该变量。报告脚本需要 `python-docx`，图表脚本需要 `matplotlib`。

## 改进实验

```powershell
python run_extension.py --output results/extension_rerun
python prepare_beauty.py --input validation/Beauty.inter
python run_beauty_benchmark.py --output results/beauty_benchmark_rerun
python run_beauty_linear.py --benchmark results/beauty_benchmark_rerun --output results/beauty_linear_rerun
python run_beauty_linear.py --degree-weighted --fuse-nclg --benchmark results/beauty_benchmark_rerun --output results/beauty_linear_rerun --weighted-output results/beauty_weighted_rerun
python run_beauty_walk.py --output results/beauty_walk_rerun
python make_figures.py --extended
python make_report.py --extended
```

`run_extension.py` 先以种子 17 筛选每个模型家族的训练参数和打分规则，选择依据为固定抽样验证集的 NDCG@10。锁定后用种子 17、29、43 跑测试，在原抽样协议和全物品协议下分别汇报。全物品评估按用户计算，验证时过滤训练历史，测试时过滤训练及验证历史。`HybridCF` 是 BPR 与 nCLG 正样本目标的组合。`nCLG` 行始终保留原变体训练目标。各家族都能在验证中选择余弦、训练热度或训练共现加分。

Beauty 为补充数据。请从 [DirectAU 的公开仓库](https://github.com/THUwangcy/DirectAU/blob/main/dataset/Beauty/Beauty.inter) 下载 `Beauty.inter`。预处理以种子 0 按用户重建 8∶1∶1 随机划分，验证与测试各保留至少一条交互。`results/beauty_benchmark` 使用全物品验证和测试。`results/beauty_linear` 比较 [EASE](https://arxiv.org/abs/1905.03375) 和联合模型加 EASE 的得分融合。EASE 只用训练矩阵，正则系数和融合比例由验证集确定。原论文逐条数据划分未公开，因此 Beauty 分数仅作同名数据、同指标的对照参考。

`results/beauty_walk` 保存带流行度惩罚与邻域截断的三步图游走。[三步游走来源](https://recsys.acm.org/recsys15/session-4b/)。`results/beauty_weighted` 比较按用户活跃度加权的 EASE 及其与纯 nCLG 的融合。两者在同一 Beauty 验证集选配置，锁定后用同一全物品指标做测试。上述复跑命令使用新的结果目录，保护交付时的实测记录。`make_report.py --extended` 从交付目录生成报告。

### 按用户历史长度融合

`run_adaptive_fusion.py` 读取前序实验训练好的 nCLG 检查点，在 Grocery、MovieLens-1M 和 Beauty 上比较纯 nCLG、加权 EASE、全局固定权重和按训练历史分组的权重。两种融合使用同一批检查点和相同的线性分数。权重仅由全物品验证集选择。结果目录含每组人数、验证锁定记录、逐种子测试结果和汇总。图表中的差值以固定融合为参照。

```powershell
python run_adaptive_fusion.py --course-checkpoints results/extension_rerun --beauty-checkpoints results/beauty_benchmark_rerun --linear-selection results/beauty_weighted_rerun/selected_configs.json --output results/adaptive_fusion_rerun
python make_figures.py --adaptive
```

`make_figures.py --adaptive` 读取交付目录中的实测结果。复现运行需要先重新训练检查点，或使用已有本地检查点。公开代码包包含生成报告的 `make_paper_report.py`，该脚本接受组号、组员、仓库和输出位置参数。

## 实验口径

- 隐式反馈 Top-K，验证集和测试集每条交互使用 1 个正物品和固定的 99 个未交互候选位置。所有模型使用同一份候选文件。保留 Grocery 的官方列表及其中原有重复项。MovieLens-1M 按 ReChorus notebook 的评分阈值、5-core 和时间边界规则生成，候选按种子 1 和 2 无放回采样。
- nCLG 对正交互直接优化式（10），使用批内共现簇。重叠簇的权重按节点归一化，零覆盖节点设为单点簇。这两处是为实现式（6）的权重和约束所作的复现选择。训练和推断均保留 LightGCN 的两层编码结构，排序打分使用内积。
- 在验证集按 NDCG@10 选检查点，报告测试 HR/NDCG@10/20、有效秩和样本标准差。结果是课程数据与候选协议下的复现实验。

## 数据与引用

ReChorus 2.0 上游 [THUwangcy/ReChorus](https://github.com/THUwangcy/ReChorus)，快照提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5`。上游 MIT 许可保留在框架目录。MovieLens 原始数据与预处理交互用于本地实验，公开代码包应排除这些数据文件和检查点。发布前在报告中填入自己的仓库地址。

- Chen et al. (2024). [Towards Mitigating Dimensional Collapse of Representations in Collaborative Filtering](https://doi.org/10.1145/3616855.3635832).
- Li et al. (2024). [ReChorus2.0: A Modular and Task-Flexible Recommendation Library](https://arxiv.org/abs/2405.18058).
- Harper and Konstan (2015). [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).
