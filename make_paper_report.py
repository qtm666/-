"""Build the revised course report from the frozen experiment records."""
import argparse
from pathlib import Path
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from extension_report import DATASETS, FAMILIES, load_extensions, read
from make_report import ROOT, RESULTS, add_figure, link, load_results, style_document, table


ADAPTIVE = RESULTS / 'adaptive_fusion'
BENCHMARKS = (*DATASETS, 'Beauty')
NDCG, RECALL = 'NDCG@10', 'Recall@10'
FUSIONS = ('nCLG', 'Weighted EASE', 'Fixed fusion', 'Adaptive fusion')
NAMES = ('nCLG', '加权 EASE', '固定融合', '分组融合')


def scores_table(doc, caption, headings, names, values, spans):
    emphasis = {}
    for column, scores in enumerate(zip(*values), 1):
        ranks = sorted({round(score, 4) for score in scores}, reverse=True)
        for row, score in enumerate(scores):
            rank = ranks.index(round(score, 4))
            if rank < 2:
                emphasis[row, column] = ('best', 'second')[rank]
    rows = [[name, *(f'{score:.4f}' for score in row)] for name, row in zip(names, values)]
    table(doc, caption, ['方法', *headings], rows,
          [3.65] + [12.65 / len(headings)] * len(headings),
          groups=[('', 1), *spans], emphasis=emphasis)
    doc.add_paragraph('各列最高值用粗体标出，次高值用下划线标出。', 'Caption')


def main(group, members, repository, output):
    initial, datasets, _ = load_results()
    course, _, linear, walk, _ = load_extensions()
    benchmark = read(RESULTS / 'beauty_benchmark' / 'dataset.json')
    adaptive = {(r['dataset'], r['method'], r['group']): r for r in read(ADAPTIVE / 'summary.json')}
    choice = {name: read(ADAPTIVE / name / 'selection.json') for name in BENCHMARKS}
    doc = Document()
    style_document(doc)
    normal = doc.styles['Normal'].paragraph_format
    normal.line_spacing = 1.10
    normal.space_after = Pt(5)
    doc.core_properties.title = '协同过滤中的表示维度坍缩'
    doc.core_properties.subject = 'ReChorus 课程复现与融合实验'
    doc.core_properties.author = ''
    para, heading = doc.add_paragraph, doc.add_heading

    def fusion(dataset, method, metric=NDCG, group='all'):
        return adaptive[dataset, method, group][metric + '_mean']

    para('协同过滤中的表示维度坍缩', 'Title')
    para('基于 ReChorus 的 nCLG 复现与排序融合实验', 'Subtitle')
    para(f'机器学习课程期末大作业　选题序号 29　组号 {group}', 'Subtitle')
    para('　　'.join(f'{name}（{sid}）' for name, sid, _ in members), 'Subtitle')
    heading('摘要', level=1)
    para('本文在 ReChorus 中复现图共现变体 nCLG，考察表示空间的维度利用率与推荐排序的关系。'
         '在 Grocery 和 MovieLens-1M 上与 LightGCN、DirectAU 比较，并去掉紧致性项检验其作用。'
         '补充实验将 nCLG 与加权线性物品关联融合，比较统一权重和按用户历史长度选权重。'
         f'在重建的 Beauty 全物品测试中，两者的 NDCG@10 分别为 {fusion("Beauty", "Fixed fusion"):.5f} '
         f'和 {fusion("Beauty", "Adaptive fusion"):.5f}。'
         '分组带来的变化较小，且随数据和指标而异。表示谱分析进一步表明，维度利用率需要与总方差及排序指标一起解读。')
    para('关键词　协同过滤，维度坍缩，编码率，用户活跃度，ReChorus', 'Subtitle')

    heading('1　引言', level=1)
    para('隐式反馈推荐根据已有点击、购买或高分记录推断用户偏好。常见做法是在同一个低维空间里表示用户和物品，再用向量相似度为候选排序。'
         '图协同过滤进一步把历史交互看成二部图，使共享物品的用户和共享用户的物品通过邻居传播获得关联。'
         '例如两部电影经常被相同用户观看，即使某位用户只看过其中一部，另一部也可能通过图邻域得到更高的推荐分数。')
    para('预设嵌入维度较高时，训练后的向量仍可能主要分布在少数方向上。Chen 等人[1]把这种现象称为维度坍缩，并通过协方差谱观察各方向的贡献。'
         '本文复现其基于共现图构造簇的 nCLG。原论文还提出用可学习的簇分配构造 nCL，本作业的实现、消融和调参围绕 nCLG 展开。')
    para('实验回答三个问题。第一，ReChorus 上的 nCLG 能否改变表示的方差分布并改善排序。第二，训练损失和推断打分分别带来什么变化。'
         '第三，短历史和长历史用户是否应使用不同的分数融合权重。对第三个问题，固定图模型检查点和线性关联矩阵，使比较只涉及打分权重。')

    heading('2　复现方法与扩展', level=1)
    heading('2.1　LightGCN 编码与 nCLG 目标', level=2)
    para('令 R 为训练集的用户–物品二值矩阵。LightGCN[2] 在对称归一化的邻接矩阵上聚合邻居向量，取初始层和两层传播结果的平均作为最终表示。'
         '验证和测试时，用户向量与物品向量的内积作为基础分数。训练目标中的对齐项取正交互对归一化后向量的平方距离均值，使发生交互的节点表征靠近。')
    para('给定含 m 个单位向量的矩阵 E，向量按列排列，维度为 d。全局编码率用正定矩阵的对数行列式衡量表示所占空间。'
         '失真参数 ε² 控制其尺度。当变化集中在少数方向时，其余较小特征值对编码率的贡献也小。')
    equation = para('R(E) = ½ log det[I + d/(mε²) · EEᵀ]')
    equation.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para('簇内编码率用成员权重计算各簇的 Gram 矩阵，再按簇的成员质量加权平均。两类编码率相减得到紧致性损失。'
         '最小化簇内码率与全局码率之差，一方面压缩相似节点占据的空间，另一方面鼓励整批表示在多个方向上展开。'
         '用户和物品分别计算紧致性，两项之和乘以 α 后加入对齐损失。α 为零时得到只对齐的消融模型。')
    para('分别计算训练交互的 RRᵀ 和 RᵀR，以共享邻居数构造用户簇与物品簇。阈值取 2，每批从出现的不同节点中抽取最多 50 个中心。'
         '实现中给重叠成员的权重按节点归一化，将没有覆盖的节点视为单点簇。对齐项保留批内每条交互，码率计算使用去重节点。'
         '加权 Gram 矩阵由嵌入矩阵直接计算，对数行列式通过 Cholesky 分解求值，训练不需要为 nCLG 抽取负样本。')

    heading('2.2　排序约束与按历史长度融合', level=2)
    para('HybridCF 以 BPR 为主目标，用未交互物品作负例，并将 nCLG 正样本目标作为辅助项。它检验图表示约束与显式排序约束能否配合。'
         '推断阶段另比较内积、余弦、流行度和共现加分。后二者只从训练交互计算，基线使用同样的打分规则搜索。')
    para('共现加分先统计两个物品共享的训练用户数，再按物品各自的交互次数归一化。'
         '共享用户很少的物品对会进一步降权，因而偶然共现不会获得过高的相似度。'
         '对一个候选，将它与用户已交互物品的相似度相加，作为内积或余弦的补充。'
         '这一步不改变已训练的嵌入，便于比较同一个检查点在不同打分方式下的成绩。')
    para('加权 EASE 在训练矩阵上拟合物品之间的线性系数，通过正则化控制系数大小，并将每个物品预测自己的系数设为零[5]。'
         '用户权重取训练交互次数相对中位数的负平方根，降低高活跃用户对物品系数的影响。'
         '本轮固定正则系数为 80、活跃度指数为 0.5，这两个数来自先前 Beauty 的验证集，对两个课程数据直接沿用。')
    eq = para('s(u, i) = (1 − w(u)) · z(sₙ(u, i)) + w(u) · z(sₑ(u, i))')
    eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para('其中 z 表示在每位用户的物品分数上进行标准化，sₙ 与 sₑ 分别是 nCLG 内积和加权 EASE 分数。'
         '固定融合给所有用户共用一个线性分数权重。分组融合以训练中有交互用户的历史长度中位数为边界，在短历史组和长历史组分别选权重。'
         '两种融合都在全物品验证集从 0.25、0.50、0.75、0.90 中按 NDCG@10 选择，不训练第二个图模型。')
    para('新方案的额外推断开销来自物品关联打分。线性系数的拟合需要处理物品数平方规模的矩阵，因此全量 EASE 的内存开销会随物品库迅速增长。'
         '这组实验将其用于可完整评估的课程和补充数据，以观察融合收益。')

    heading('3　实验设置', level=1)
    heading('3.1　数据与候选范围', level=2)
    para('课程数据为 ReChorus 提供的 Grocery 划分和按 ReChorus Top-K 规则处理的 MovieLens-1M[6]。'
         'MovieLens 保留评分至少为 4 的交互，做 5-core 筛选，并按时间范围划分。测试时只保留训练中已见的用户和物品，因此后段评估覆盖的用户较少。'
         '补充数据 Beauty 取 DirectAU 公开的 5-core 交互[7]，逐用户随机留出验证和测试目标，两者至少各一条。按 8∶1∶1 目标取整后，实际行数见表 1。')
    scale = [[name, f'{datasets[name]["users"]:,}', f'{datasets[name]["items"]:,}',
              *(f'{datasets[name]["splits"][part]:,}' for part in ('train', 'dev', 'test'))] for name in DATASETS]
    scale.append(['Beauty', f'{benchmark["n_users"]:,}', f'{benchmark["n_items"]:,}',
                  *(f'{benchmark["parts"][part]:,}' for part in ('train', 'dev', 'test'))])
    table(doc, '表 1　数据规模与交互划分', ['数据集','用户数','物品数','训练','验证','测试'],
          scale, [3.4, 2.55, 2.55, 2.6, 2.6, 2.6])
    para('抽样评估将一个正物品和 99 个未交互候选位置一起排序，保留 Grocery 发布列表中的重复位置。'
         '全物品评估按用户排序，验证时屏蔽训练历史，测试时额外屏蔽验证交互，再以测试期的所有正物品计算指标。'
         '两种候选范围各自比较。Beauty 使用全物品协议，逐条划分由我们用种子 0 重建。')

    heading('3.2　指标、基线与重复实验', level=2)
    para('HR@10 衡量前十中是否至少命中一个正物品。Recall@10 把前十命中的个数除以该用户的正物品总数。'
         'NDCG@10 将命中按 1/log₂(名次+1) 折损，然后除以理想排序的折损和，因而更重视靠前命中。'
         '另取嵌入协方差的特征值，归一化比例后用指数熵计算有效秩，并记录中心化总方差。有效秩衡量方差分散在多少方向，总方差描述向量实际分散的程度。')
    para('对照采用 ReChorus 的 LightGCN 和 DirectAU[3,4]。LightGCN 按成对排序目标训练，DirectAU 直接优化对齐与均匀性。'
         '模型使用 64 维嵌入、批大小 2048、Adam 学习率 0.001。初轮固定参数，最多训练 12 轮。'
         '补充实验按验证 NDCG@10 选配置和检查点，课程主实验使用种子 17、29、43 汇总测试。'
         '分组融合继续使用这三套图模型检查点，划分、候选和 EASE 系数保持相同。')
    para('这里的三个种子改变初始化和批次顺序，数据划分保持固定。各表的均值用于描述当前设置下的差异，标准差反映对这些训练随机性的敏感程度。'
         '同批种子的结果在不同打分器之间可以配对核对。少量种子和一次划分不足以度量对换一批用户、换一次划分所带来的变化。')

    heading('4　结果与分析', level=1)
    heading('4.1　总体推荐性能', level=2)
    metrics = ('sample_NDCG@10', 'full_NDCG@10', 'full_Recall@10')
    values = [[course[name, method, 'selected'][metric + '_mean'] for name in DATASETS for metric in metrics]
              for method in FAMILIES]
    scores_table(doc, '表 2　课程测试集总体性能（三个随机种子的均值）',
                 ['抽样 N@10','全物品 N@10','全物品 R@10'] * 2, FAMILIES, values,
                 [(name, 3) for name in DATASETS])
    para('表 2 中 N@10 和 R@10 分别表示 NDCG@10 和 Recall@10。Grocery 上 DirectAU 在抽样排名领先，HybridCF 在全物品排名的 NDCG@10 略高于 LightGCN。'
         'MovieLens-1M 上，抽样排名由 LightGCN 领先，采用余弦加共现打分的 nCLG 取得最高全物品 NDCG@10。'
         '两种候选协议改变了模型的相对次序，尤其是抽样时不存在于候选中的高分物品不会挤占真实目标的前十位置。')
    add_figure(doc, 'course_ranking_comparison.png',
               '图 1　课程数据的 NDCG@10。误差棒表示三个种子的样本标准差。上排为抽样，下排为全物品。',
               '按数据集与候选协议分成四个面板，展示 LightGCN、DirectAU、nCLG 和 HybridCF 的得分。')

    heading('4.2　紧致性消融与参数敏感性', level=2)
    rows = []
    for name in DATASETS:
        for method in ('Alignment-only', 'nCLG'):
            r = initial[name, method]
            rows.append([name, method, f'{float(r["NDCG@10_mean"]):.4f}',
                         f'{float(r["user_effective_rank_mean"]):.2f}', f'{float(r["item_effective_rank_mean"]):.2f}'])
    table(doc, '表 3　初轮实验的紧致性消融', ['数据集','方法','抽样 N@10','用户有效秩','物品有效秩'],
          rows, [3.3, 3.4, 3.2, 3.2, 3.2], labels=2)
    para('在相同编码器和内积打分下，加入紧致性让 Grocery 的抽样 NDCG@10 从 0.1823 提高到 0.2085，'
         'MovieLens-1M 则从 0.2732 降到 0.2575。紧致性作用于训练表示的几何结构，'
         '其对排序的影响还取决于邻域覆盖、损失权重和数据条件。对照图 2 可见，谱展开程度与排序成绩的次序可以不同。'
         '初轮 MovieLens 的只对齐模型有较平坦的物品谱，其物品总方差仅约 0.0065，nCLG 的对应数值为 0.4114。')
    add_figure(doc, 'embedding_spectra.png',
               '图 2　累计解释方差随主成分数的变化。曲线较早接近 1 表示方差更集中。',
               '分别显示 Grocery 与 MovieLens-1M 的用户侧和物品侧谱。')
    alpha = para('Grocery 的验证集在 α 为 0.05 时得分最高，MovieLens-1M 在 0.10 时最高。MovieLens 的三档验证分数差异较小。')
    alpha.paragraph_format.keep_with_next = True
    add_figure(doc, 'nclg_alpha_validation.png',
               '图 3　紧致性权重的验证集敏感性分析。红点表示所选权重，两面板纵轴刻度各自设定。',
               'Grocery 在 0.05 处最高，MovieLens-1M 在 0.10 处最高。')

    heading('4.3　融合消融与用户历史分组', level=2)
    values = [[fusion(name, method, key) for name in BENCHMARKS for key in (NDCG, RECALL)] for method in FUSIONS]
    scores_table(doc, '表 4　统一候选协议下的全物品测试成绩',
                 ['N@10','R@10'] * 3, NAMES, values, [(name, 2) for name in BENCHMARKS])
    para('表 4 用两个单独打分器检验融合收益，再固定打分器比较统一权重和分组权重。'
         f'Grocery 的固定融合 NDCG@10 为 {fusion("Grocery", "Fixed fusion"):.5f}，分组后变为 {fusion("Grocery", "Adaptive fusion"):.5f}。'
         f'MovieLens-1M 从 {fusion("MovieLens-1M", "Fixed fusion"):.5f} 提高到 {fusion("MovieLens-1M", "Adaptive fusion"):.5f}，'
         '该变化来自较短历史组。该组验证和测试用户分别只有 18 位和 39 位，当前证据不足以判断在新划分上能否保持收益。'
         '课程数据上的融合方案得分仍低于表 2 中表现最好的全物品配置。')
    add_figure(doc, 'adaptive_fusion_by_history.png',
               '图 4　按训练历史长度分组的测试差值。柱高为分组融合减去固定融合，括号内为各组测试用户数。',
               'MovieLens-1M 短历史组的 NDCG@10 提升最明显。Grocery 长历史组略有下降。')
    rows = [[name, str(option['cutoff']), f'{option["global_weight"]:.2f}',
             *(f'{option["adaptive_weights"][g]:.2f}' for g in ('short','long')),
             ' / '.join(f'{option["validation_users"][g]:,}' for g in ('short','long'))]
            for name, option in choice.items()]
    table(doc, '表 5　用户历史分组边界与验证集所选线性权重', ['数据集','交互中位数','全局','短历史','长历史','验证人数（短 / 长）'],
          rows, [3.2, 2.55, 1.7, 2.15, 2.15, 4.55])
    para(f'在 Beauty 上，nCLG 内积、加权 EASE 和固定融合的 NDCG@10 依次为 '
         f'{fusion("Beauty", "nCLG"):.4f}、{fusion("Beauty", "Weighted EASE"):.4f} 和 {fusion("Beauty", "Fixed fusion"):.4f}。'
         '加权线性关联提供了大部分收益。分组权重让 NDCG@10 增加约 0.00009，Recall@10 则从 0.1102 降到 0.1094。'
         '如果关注两个指标的均衡，固定融合在这组实验中更合适。三步随机游走和 HybridCF–EASE 的 NDCG@10 分别为 '
         f'{walk["test"][NDCG]:.4f} 和 {linear["fusion"][NDCG+"_mean"]:.4f}，其对照也保存在复现结果中。')
    para('原论文 Beauty 表 3 的 nCLG 为 0.0650 NDCG@10、0.1116 Recall@10，nCL 为 0.0671 和 0.1164。'
         '本地 Beauty 的固定融合与分组融合都达到接近的 NDCG@10，Recall@10 仍略低。'
         '本实验使用重建划分和三个种子，论文使用其划分和十次重复。表 4 的同划分对照比跨论文的绝对差值更能说明融合带来的收益。')

    heading('5　结论', level=1)
    para('在 ReChorus 上，nCLG 的紧致性项改变了向量的分布，但两套课程数据对这一约束的排序响应不同。'
         '共现打分和联合训练分别在部分全物品设置取得领先。线性物品关联与图表示在 Beauty 上有互补性。'
         '按历史长度调整权重对个别群组有效，对总体结果的帮助依赖数据和指标。后续若增加独立划分，应优先检验小样本组的权重稳定性。')

    heading('小组分工与代码地址', level=1)
    for name, _, responsibility in members:
        para(f'{name}负责{responsibility}。')
    link(para('复现代码与实验结果　'), repository, repository)
    heading('参考文献', level=1)
    refs = [
        ('Chen H, Lai V, Jin H, et al. Towards Mitigating Dimensional Collapse of Representations in Collaborative Filtering. WSDM, 2024. ', 'https://doi.org/10.1145/3616855.3635832'),
        ('He X, Deng K, Wang X, et al. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR, 2020. ', 'https://arxiv.org/abs/2002.02126'),
        ('Wang C, Yu Y, Ma W, et al. Towards Representation Alignment and Uniformity in Collaborative Filtering. KDD, 2022. ', 'https://arxiv.org/abs/2206.12811'),
        ('Li J, Li H, He Z, et al. ReChorus2.0: A Modular and Task-Flexible Recommendation Library. RecSys, 2024. ', 'https://arxiv.org/abs/2405.18058'),
        ('Steck H. Embarrassingly Shallow Autoencoders for Sparse Data. The Web Conference, 2019. ', 'https://arxiv.org/abs/1905.03375'),
        ('GroupLens. MovieLens 1M Dataset. ', 'https://grouplens.org/datasets/movielens/1m/'),
        ('DirectAU. Amazon Beauty dataset. ', benchmark['source']),
    ]
    for number, (item, url) in enumerate(refs, 1):
        p = para()
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.05
        run = p.add_run(f'[{number}] {item}')
        run.font.size = Pt(10)
        link(p, '链接', url)
    count = len(re.findall(r'[\u4e00-\u9fff]', '\n'.join(p.text for p in doc.paragraphs)))
    if not 3000 <= count <= 5000:
        raise ValueError(f'Expected 3000–5000 Chinese characters, found {count}.')
    doc.save(output)
    print(output, count, 'Chinese characters')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', required=True)
    parser.add_argument('--member', action='append', nargs=3, required=True)
    parser.add_argument('--repository', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.group, args.member, args.repository, args.output)
