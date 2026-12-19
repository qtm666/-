"""Word-report sections derived from the completed follow-up experiments."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
COURSE = ROOT / 'results' / 'extension'
BEAUTY = ROOT / 'results' / 'beauty_benchmark'
LINEAR = ROOT / 'results' / 'beauty_linear'
WALK = ROOT / 'results' / 'beauty_walk'
WEIGHTED = ROOT / 'results' / 'beauty_weighted'
FAMILIES = ('LightGCN', 'DirectAU', 'nCLG', 'HybridCF')
DATASETS = ('Grocery', 'MovieLens-1M')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_extensions():
    main = {(r['dataset'], r['family'], r['track']): r for r in read(COURSE / 'summary.json')}
    beauty = {(r['family'], r['track']): r for r in read(BEAUTY / 'summary.json')}
    if len(main) != 16 or len(beauty) != 8:
        raise ValueError('Expected two course datasets and the Beauty comparison, each with four model families.')
    return main, beauty, read(LINEAR / 'summary.json'), read(WALK / 'summary.json'), read(WEIGHTED / 'summary.json')


def phrase_change(change, digits=4):
    return f'提高 {change:.{digits}f}' if change >= 0 else f'下降 {-change:.{digits}f}'


def add_extension(doc, table, extensions, initial, link, figure):
    main, beauty, linear, walk, weighted = extensions
    doc.add_heading('4.2　参数筛选与联合排序', level=2)
    doc.add_paragraph('第一轮实验为两套数据固定了同一紧致性权重。补充实验把 nCLG 的 α 改为 0.01、0.05、0.10 三档，将 DirectAU 的均匀性权重设为 0.3、1.0 两档。另实现 HybridCF，把 nCLG 的正样本目标作为辅助项加到 BPR，上述辅助项权重试 0.02 和 0.10，内部 α 固定为 0.05。BPR 提供直接的正负物品顺序信号，辅助项继续约束图表示结构。复现模型 nCLG 保留无训练负采样的性质，HybridCF 单独作为扩展。')
    doc.add_paragraph('每个候选先用种子 17 训练，在验证集按内积排序的 NDCG@10 选训练配置。对选定检查点再用验证集比较内积、余弦、流行度和共现加分，随后锁定配置并在种子 17、29、43 上评估。共现加分累计历史物品和候选之间的相似度，用物品交互次数归一，并降低低支持配对的权重。流行度来自训练交互数。两种加分均以标准化分数相加，基线也参与同样的排序规则搜索。')
    doc.add_paragraph('补充实验给 nCLG 最多 20 轮，其余模型最多 28 轮，验证得分连续 6 轮未改善则停止。抽样排名沿用第一轮候选列表。全物品排名以用户为单位，在验证时过滤训练交互，在测试时过滤训练和验证交互，并同时评估每位用户的所有测试正物品。')
    figure(doc, 'nclg_alpha_validation.png',
           '图 2　紧致性权重对验证集抽样 NDCG@10 的影响，红点标出各数据集选中的权重。',
           'Grocery 的验证集最高点在 0.05，MovieLens-1M 的最高点在 0.10。两个面板的纵轴范围各自设定。')

    scores = {'dot': '内积', 'cosine': '余弦', 'dot+pop0.15': '内积+热度', 'dot+pop0.40': '内积+热度',
              'dot+cooc0.25': '内积+共现', 'dot+cooc0.75': '内积+共现',
              'cos+cooc0.25': '余弦+共现', 'cos+cooc0.75': '余弦+共现'}
    rows = []
    for name in DATASETS:
        for model in FAMILIES:
            dot, selected = (main[name, model, track] for track in ('dot', 'selected'))
            rows.append([name, model, scores[selected['scorer']],
                         f"{dot['sample_NDCG@10_mean']:.4f}", f"{selected['sample_NDCG@10_mean']:.4f}",
                         f"{selected['full_NDCG@10_mean']:.4f}"])
    table(doc, '表 4　课程数据补充实验的测试 NDCG@10（三个种子的均值）',
          ['数据集', '方法', '所选打分', '抽样内积', '抽样所选', '全物品所选'], rows,
          [3.00, 2.55, 3.05, 2.45, 2.60, 2.65], labels=3)
    figure(doc, 'course_ranking_comparison.png',
           '图 3　课程数据两种候选口径的测试 NDCG@10。误差棒为三个种子的样本标准差。',
           '抽样排名中 Grocery 的 DirectAU 和 MovieLens-1M 的 LightGCN 领先。全物品排名的最高均值分别来自 HybridCF 和采用共现打分的 nCLG。')
    for name in DATASETS:
        plain = main[name, 'nCLG', 'dot']['sample_NDCG@10_mean']
        hybrid = main[name, 'HybridCF', 'selected']['sample_NDCG@10_mean']
        baseline_name = max(('LightGCN', 'DirectAU'),
                            key=lambda model: main[name, model, 'selected']['sample_NDCG@10_mean'])
        baseline = main[name, baseline_name, 'selected']['sample_NDCG@10_mean']
        comp = '高' if hybrid >= baseline else '低'
        doc.add_paragraph(f'{name} 上纯 nCLG 的抽样内积得分为 {plain:.4f}，相对第一轮 '
                          f'{phrase_change(plain-float(initial[name, "nCLG"]["NDCG@10_mean"]))}。'
                          f'HybridCF 采用验证集所选排序方式后得分为 {hybrid:.4f}，比同轮得分较高的基线 '
                          f'{baseline_name}（{baseline:.4f}）{comp} {abs(hybrid-baseline):.4f}。')
    grocery = {name: main['Grocery', name, 'selected'] for name in FAMILIES}
    movie = {name: main['MovieLens-1M', name, 'selected'] for name in FAMILIES}
    doc.add_paragraph(f'按全物品排序，Grocery 的 HybridCF 达到 {grocery["HybridCF"]["full_NDCG@10_mean"]:.4f}，'
                      f'比该列最强基线 LightGCN 的 {grocery["LightGCN"]["full_NDCG@10_mean"]:.4f} 略高。'
                      f'MovieLens-1M 的最高全物品分数来自 nCLG 加共现打分，为 {movie["nCLG"]["full_NDCG@10_mean"]:.4f}。'
                      '这些差异与抽样候选上的模型次序不同。')
    doc.add_paragraph(f'Grocery 的 HybridCF 物品有效秩为 {grocery["HybridCF"]["item_effective_rank_mean"]:.2f}，'
                      f'介于 LightGCN 的 {grocery["LightGCN"]["item_effective_rank_mean"]:.2f} '
                      f'和纯 nCLG 的 {grocery["nCLG"]["item_effective_rank_mean"]:.2f} 之间。'
                      '有效秩与排序指标的模型次序不同。测试标准差和验证曲线随代码保存。')

    doc.add_heading('4.3　Beauty 全物品补充对照', level=2)
    data = read(BEAUTY / 'dataset.json')
    p = doc.add_paragraph('为获得更接近论文的对照，采用 ')
    link(p, 'DirectAU 公开的 Beauty 交互文件', data['source'])
    p.add_run(f'。该文件有 {data["n_users"]:,} 个用户、{data["n_items"]:,} 件物品和 {data["n_events"]:,} 条交互，与论文表 2 的规模一致。按用户以 8∶1∶1 为目标随机划分，验证和测试各保留至少一条正反馈。'
              f'由种子 0 重建一次划分，取整后训练、验证、测试分别有 {data["parts"]["train"]:,}、{data["parts"]["dev"]:,}、{data["parts"]["test"]:,} 条。'
              '图模型仍在 ReChorus 内训练。模型选择用全物品验证 NDCG@10，训练重复三个种子。论文提供了十次平均结果。')
    rows = []
    for family in FAMILIES:
        dot, selected = (beauty[family, track] for track in ('dot', 'selected'))
        rows.append([family, scores[selected['scorer']], f"{dot['NDCG@10_mean']:.4f}",
                     f"{selected['NDCG@10_mean']:.4f}", f"{selected['Recall@10_mean']:.4f}"])
    rows += [['三步随机游走', '三步路径', '—', f"{walk['test']['NDCG@10']:.4f}", f"{walk['test']['Recall@10']:.4f}"],
             ['EASE', '线性关联', '—', f"{linear['ease']['NDCG@10']:.4f}", f"{linear['ease']['Recall@10']:.4f}"],
             ['加权 EASE', '线性关联', '—', f"{weighted['test']['NDCG@10']:.4f}", f"{weighted['test']['Recall@10']:.4f}"],
             ['HybridCF–EASE', '分数融合', '—', f"{linear['fusion']['NDCG@10_mean']:.4f}",
              f"{linear['fusion']['Recall@10_mean']:.4f}"],
             ['nCLG–加权 EASE', '分数融合', '—', f"{weighted['fusion']['NDCG@10_mean']:.4f}",
              f"{weighted['fusion']['Recall@10_mean']:.4f}"],
             ['论文 nCLG', '论文设置', '—', '0.0650', '0.1116'], ['论文 nCL', '论文设置', '—', '0.0671', '0.1164']]
    table(doc, '表 5　Beauty 全物品测试对照', ['方法', '打分方式', '内积 NDCG@10', '最终 NDCG@10', '最终 Recall@10'],
          rows, [3.35, 2.70, 3.30, 3.35, 3.60], labels=2)
    figure(doc, 'beauty_fusion_comparison.png',
           '图 4　Beauty 打分方法对照。圆点表示三种子均值，方点表示确定性模型，虚线为论文 nCLG 公布值。',
           '融合在本地 Beauty 划分上的 NDCG@10 为 0.0671，Recall@10 为 0.1102。论文 nCLG 的两个参考值分别为 0.0650 和 0.1116。')
    pure = beauty['nCLG', 'dot']['NDCG@10_mean']
    hybrid = beauty['HybridCF', 'selected']['NDCG@10_mean']
    fused = linear['fusion']['NDCG@10_mean']
    ease = linear['ease']['NDCG@10']
    doc.add_paragraph(f'纯 nCLG 得分为 {pure:.4f}，带验证集所选打分的 HybridCF 为 {hybrid:.4f}。'
                      f'另外用 EASE[6] 在训练交互上求正则化的线性物品关联，将标准化线性分数与联合模型的标准化内积分数融合。'
                      f'正则系数比较 20、80 和 200，融合权重比较 0.25、0.50、0.75 和 0.90，验证集选定线性分数权重 '
                      f'{linear["fusion_linear_weight"]:.2f}。EASE 单独得分为 {ease:.4f}，融合后 {phrase_change(fused-ease)}。')
    doc.add_paragraph(f'三步随机游走[7]沿用户–物品–用户–物品路径传播，验证集选定热度惩罚指数 {walk["penalty"]:g}、'
                      f'每个历史物品保留 {walk["neighbors"]} 个邻居。加权 EASE 按训练交互数的负幂为用户加权，'
                      f'验证集选定指数参数 {weighted["user_exponent"]:g}。'
                      f'与纯 nCLG 融合时，验证集选定加权线性分数比例 {weighted["linear_weight"]:.2f}。'
                      '这些方法使用同一物品范围和历史屏蔽。')
    weighted_score = weighted['test']['NDCG@10']
    nclg_mix = weighted['fusion']['NDCG@10_mean']
    recall = weighted['fusion']['Recall@10_mean']
    doc.add_paragraph(f'加权 EASE 得分为 {weighted_score:.4f}，与纯 nCLG 融合后为 {nclg_mix:.4f}，'
                      f'Recall@10 为 {recall:.4f}。论文 nCLG 的相应数值为 0.0650 和 0.1116。'
                      '线性关联贡献了融合的大部分提升，图表示还带来较小的额外提升。'
                      'Beauty 的逐条划分无法核对，分差用于衡量接近程度。')
