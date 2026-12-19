"""Build the Chinese course report from completed runs (requires python-docx)."""
from pathlib import Path
import csv
import json
import re
import statistics

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
DATASETS = ('Grocery', 'MovieLens-1M')
MODELS = ('LightGCN', 'DirectAU', 'nCLG', 'Alignment-only')


def font(style, size, chinese='宋体', bold=False):
    style.font.name = 'Times New Roman'
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string('1D252D')
    fonts = style.element.get_or_add_rPr().rFonts
    fonts.set(qn('w:eastAsia'), chinese)
    for key in ('asciiTheme', 'hAnsiTheme', 'eastAsiaTheme', 'cstheme'):
        fonts.attrib.pop(qn('w:' + key), None)


def style_document(doc):
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.35)
    section.top_margin, section.bottom_margin = Cm(2), Cm(2)
    section.footer_distance = Cm(.9)
    normal = doc.styles['Normal']
    font(normal, 12)
    normal.paragraph_format.line_spacing = 1.18
    normal.paragraph_format.space_after = Pt(6)
    title = doc.styles['Title']
    font(title, 20, '黑体', True)
    title.paragraph_format.space_before = Pt(0)
    title.paragraph_format.space_after = Pt(7)
    for border in title.element.xpath('./w:pPr/w:pBdr/w:bottom'):
        border.set(qn('w:val'), 'nil')
    for name, size in [('Heading 1', 15), ('Heading 2', 12)]:
        st = doc.styles[name]
        font(st, size, '黑体', True)
        st.paragraph_format.space_before = Pt(10)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.keep_with_next = True
    for name, size in [('Subtitle', 11), ('Caption', 10), ('Footer', 10)]:
        st = doc.styles[name]
        font(st, size)
        st.font.italic = False
        st.paragraph_format.space_before = Pt(0)
        st.paragraph_format.space_after = Pt(4)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    page = OxmlElement('w:fldSimple')
    page.set(qn('w:instr'), 'PAGE')
    footer._p.append(page)


def link(paragraph, label, url):
    element = OxmlElement('w:hyperlink')
    element.set(qn('r:id'), paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = OxmlElement('w:r')
    props = OxmlElement('w:rPr')
    color = OxmlElement('w:color')
    color.set(qn('w:val'), '23537A')
    props.append(color)
    run.append(props)
    text = OxmlElement('w:t')
    text.text = label
    run.append(text)
    element.append(run)
    paragraph._p.append(element)


def table(doc, caption, headings, rows, widths, labels=1, groups=(), emphasis=None):
    cap = doc.add_paragraph(caption, 'Caption')
    cap.paragraph_format.space_before = Pt(4)
    cap.paragraph_format.keep_with_next = True
    result = doc.add_table(rows=1, cols=len(headings))
    result.style = 'Table Grid'
    result.autofit = False
    for column, width in zip(result.columns, widths):
        column.width = Cm(width)
    result.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    borders = OxmlElement('w:tblBorders')
    for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        edge = OxmlElement('w:' + side)
        edge.set(qn('w:val'), 'single' if side in ('bottom', 'top', 'insideH') else 'nil')
        edge.set(qn('w:sz'), '4')
        edge.set(qn('w:color'), 'CCD3D9')
        borders.append(edge)
    result._tbl.tblPr.append(borders)
    for row_index, values in enumerate([headings] + rows):
        row = result.rows[0] if row_index == 0 else result.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for col, (cell, value, width) in enumerate(zip(row.cells, values, widths)):
            cell.width = Cm(width)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if col < labels else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = row_index < len(rows)
            r = p.add_run(str(value))
            r.font.size = Pt(10)
            r.bold = row_index == 0
            if emphasis and row_index:
                mark = emphasis.get((row_index - 1, col))
                r.bold = mark == 'best'
                r.underline = mark == 'second'
            if row_index == 0 or row_index % 2 == 0:
                fill = OxmlElement('w:shd')
                fill.set(qn('w:fill'), 'E7EDF3' if row_index == 0 else 'F7F9FB')
                cell._tc.get_or_add_tcPr().append(fill)
    if groups:
        row = result.add_row()
        for col, width in zip(row.cells, widths):
            col.width = Cm(width)
        row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        index = 0
        for title, span in groups:
            cell = row.cells[index]
            if span > 1:
                cell = cell.merge(row.cells[index + span - 1])
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.paragraph_format.space_before = Pt(2)
            run = paragraph.add_run(title)
            run.bold = True
            run.font.size = Pt(10)
            index += span
        result.rows[0]._tr.addprevious(row._tr)


def add_figure(doc, filename, caption, description):
    figure = doc.add_paragraph()
    figure.alignment = WD_ALIGN_PARAGRAPH.CENTER
    figure.paragraph_format.keep_with_next = True
    picture = figure.add_run().add_picture(str(RESULTS / filename), width=Cm(15.65))
    picture._inline.docPr.set('descr', description)
    cap = doc.add_paragraph(caption, 'Caption')
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER


def load_results():
    with (RESULTS / 'metrics_summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        results = {(row['dataset'], row['model']): row for row in csv.DictReader(stream)}
    if set(results) != {(dataset, model) for dataset in DATASETS for model in MODELS}:
        raise ValueError('Missing experiment combinations.')
    if any(row['n_seeds'] != '3' for row in results.values()):
        raise ValueError('Each experiment combination must contain three completed seeds.')
    counts = {name: json.loads((RESULTS / f'data_{name}.json').read_text(encoding='utf-8')) for name in DATASETS}
    runs = [json.loads(path.read_text(encoding='utf-8')) for path in (RESULTS / 'runs').glob('*/*/*/result.json')]
    return results, counts, runs


def main(extended=False, group=None, members=(), repository=None, output=None):
    results, counts, runs = load_results()
    if extended:
        from extension_report import add_extension, load_extensions
        extensions = load_extensions()
    doc = Document()
    style_document(doc)
    doc.core_properties.title = '协同过滤中的表示维度坍缩'
    doc.core_properties.subject = '机器学习课程期末大作业'
    doc.core_properties.author = ''
    add = doc.add_paragraph
    heading = doc.add_heading

    def metric(dataset, model, key):
        return float(results[dataset, model][key + '_mean'])

    def describe_difference(a, b, digits=4):
        return f'高 {a-b:.{digits}f}' if a >= b else f'低 {b-a:.{digits}f}'

    add('协同过滤中的表示维度坍缩', 'Title')
    add('基于 ReChorus 的 nCLG 复现与改进实验' if extended else '基于 ReChorus 的 nCLG 复现与对比实验', 'Subtitle')
    add(f'机器学习课程期末大作业　选题序号 29　组号 {group or "________"}', 'Subtitle')
    if members:
        add('　　'.join(f'{name}（{student_id}）' for name, student_id, _ in members), 'Subtitle')
    else:
        add('成员一及学号：________________　　成员二及学号：________________', 'Subtitle')

    heading('摘要', level=1)
    pairs = [(name, metric(name, 'nCLG', 'NDCG@10')) for name in DATASETS]
    abstract = (f'本文复现 Chen 等人在 WSDM 2024 提出的 nCLG，研究协同过滤中表示维度利用率与排序质量之间的关系。'
        f'我们在 ReChorus 的 LightGCN 编码器上实现由对齐和紧致性组成的训练目标，用训练交互共现构造用户簇、物品簇。'
        f'在 Amazon Grocery 和 MovieLens-1M 两套数据上，以框架内置的 LightGCN、DirectAU 为基线，并移除紧致性项做消融。'
        f'三个随机种子下，nCLG 的平均 NDCG@10 分别为 {pairs[0][1]:.4f} 和 {pairs[1][1]:.4f}。'
        '测试同时记录协方差谱和有效秩，用于辨别更多维度被激活时，模型的前列排序是否同步改善。')
    if extended:
        main_results, _, _, _, weighted_results = extensions
        grocery = main_results['Grocery', 'HybridCF', 'selected']['sample_NDCG@10_mean']
        movie = main_results['MovieLens-1M', 'HybridCF', 'selected']['sample_NDCG@10_mean']
        beauty = weighted_results['fusion']['NDCG@10_mean']
        abstract += (f'补充实验加入成对排序目标与排序校准。联合模型在两套课程数据的抽样排名中分别得到 '
                     f'{grocery:.4f} 和 {movie:.4f}。在重建的 Beauty 全物品排名中，nCLG 与加权线性物品关联融合后为 {beauty:.4f}。')
    add(abstract)
    add('关键词　协同过滤，维度坍缩，编码率，图共现，ReChorus', 'Subtitle')

    heading('1　问题背景', level=1)
    add('协同过滤用用户和物品的历史交互学习偏好。例如两个用户经常和相同物品发生交互，他们在共享表示空间内可能更接近。隐式反馈包含评分达到阈值、点击或购买等可观测事件。一次交互能作为正反馈，未出现的交互既可能表示用户不感兴趣，也可能源于从未见过该物品。用大量未交互样本做排序训练时，如何挑选样本会影响模型学到的信息。')
    add('LightGCN 将用户和物品表示为二部图中的节点，每层聚合邻居的向量，多层平均后的表示包含高阶协同信号[2]。共享邻居能改善稀疏用户的表示，不过反复聚合和对比学习的目标都可能把变化限制在少数方向。即使模型设置了 64 维嵌入，若大部分方差集中在前几个主方向，其余维度对区分偏好所作的贡献也很有限。Chen 等人将这种现象称为维度坍缩，并用协方差谱说明它与所有向量完全相同的情形有所区别[1]。')
    add('本文关注三个问题。首先，ReChorus 已有的图编码和评估模块能否支撑无训练负采样的 nCLG。其次，控制编码器后，紧致性项是否影响最终排序。最后，表示谱变得更平坦时，模型在不同数据上的推荐指标如何变化。第一个问题通过框架集成和运行日志检验，后两个问题分别通过损失消融与表示谱诊断检验。')

    heading('2　模型与复现方法', level=1)
    heading('2.1　训练图与正交互对齐', level=2)
    add('令 R 为训练集的用户–物品二值交互矩阵，同一训练交互只产生一条图边。LightGCN 用对称归一化的邻接矩阵传播初始嵌入，本文统一使用两层传播，将初始、第一层和第二层向量取平均。训练时，对批次内每对正交互取得相应用户和物品的表示并作 L2 归一化，再计算两向量的平方欧氏距离。对齐项取这批距离的均值，对正交互施加相似性约束。测试时沿用框架中 LightGCN 的内积打分。')
    add('若训练目标只要求正样本靠近，将许多节点映射到相近方向也能降低损失。这个过程中对齐损失可能继续下降，而推荐排序可能变差。为了检验这种风险，我们保留相同的编码器、训练批次与打分方式，以权重 α = 0 得到 Alignment-only 消融。它与 nCLG 共用实现，差异集中在紧致性项。')

    heading('2.2　全局码率与簇内码率', level=2)
    add('将一个批次里互不重复的用户或物品的归一化向量按列排成矩阵 E。样本数为 m，向量长度为 d，失真参数为 ε²。论文式（5）通过正定矩阵的对数行列式衡量全局编码率。若 E 的某些奇异值持续接近零，它们对这一量的贡献也趋近于零。优化时增加全局编码率，能够给原本利用不足的方向提供梯度。')
    p = add('R(E) = ½ log det[I + d/(mε²) · EEᵀ]')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add('簇内编码率采用同样的形式，但把全局 Gram 矩阵替换为按簇成员权重计算的协方差型矩阵，分母中的 m 也由该簇的总成员权重替换。不同簇的编码率按其成员质量加权平均。最小化“簇内编码率减去全局编码率”会同时鼓励簇内的方向相近和整体在多个方向展开。用户与物品具有不同的邻域和分布，因此两个紧致性项分别计算，并与正交互对齐项按式（10）求和。')
    add('代码不构造维度随节点总数增长的对角成员矩阵。它用成员权重平方根乘嵌入后计算 d×d 的加权 Gram 矩阵，再用 Cholesky 对角元素的对数和得到半对数行列式。单位矩阵保证理论上的正定性。单点簇的 Gram 矩阵只有一个非零特征值，可直接计算其码率。用小矩阵分别代入该实现和 PyTorch 的 slogdet，计算值相符，反向梯度有限。')

    heading('2.3　共现簇和框架接入', level=2)
    add('论文第 4.3 节给出两种成员分配方法，本文复现第一种 nCLG。它计算 RRᵀ 和 RᵀR，分别得到用户共享物品数、物品共享用户数。两节点共有至少 η 次交互时视为同一中心邻域的成员。每批从出现的不同用户和物品中分别随机抽取至多 50 个中心，并让每个中心属于自身邻域。图和簇均由训练集构造，验证与测试仅提供排序目标和候选。')
    add('共现邻域可能重叠，也可能有节点没有被该批抽到的中心覆盖。本文对重叠邻域的每行权重归一化，未覆盖的节点归入各自的单点簇，使簇内码率的权重满足每个节点总质量为一。这是将图阈值成员关系接入论文式（6）时采用的实现选择。去重操作仅用于编码率估计，正样本对齐仍按批内全部交互求平均。一位用户多次出现时，每条正交互仍提供自己的对齐信号。')
    add('框架部分使用 ReChorus 2.0 的 BaseReader 读取数据，使用其内置模型类与 BaseRunner 的优化器、验证、早停和检查点逻辑[4]。实验 Runner 在张量中组织批次，并在评估阶段一次计算全图嵌入，再复用原有的候选排名指标。LightGCN 的 BPR 基线训练时为每条正交互均匀抽取一个训练中未交互物品，DirectAU 和 nCLG 都仅使用正交互。DirectAU 的均匀性仍是单位向量间的成对核平均[3]，矩阵写法与原 pdist 写法的数值及梯度已对照。')

    heading('3　实验数据与评估', level=1)
    add('Grocery 使用 ReChorus 发布的 Amazon Grocery and Gourmet Food 预处理划分。MovieLens-1M 来自 GroupLens[5]。按框架 notebook 的 Top-K 规则，将评分至少 4 的记录视为正交互并迭代进行 5-core 筛选，使保留用户和物品至少有五次正反馈。然后按正交互覆盖的日历时间范围取 80% 和 90% 两处作为时间边界，验证或测试中训练未见的用户及物品被剔除。时间边界是按日计算，各划分的交互条数因此无需接近 8∶1∶1。')
    table(doc, '表 1　ReChorus Top-K 数据规模', ['数据集', '用户', '物品', '训练交互', '验证交互', '测试交互'],
          [[name, f"{counts[name]['users']:,}", f"{counts[name]['items']:,}",
            *(f"{counts[name]['splits'][p]:,}" for p in ('train', 'dev', 'test'))] for name in DATASETS],
          [4.05, 2.00, 2.00, 2.75, 2.75, 2.75])
    audit = json.loads((RESULTS / 'data_manifest.json').read_text(encoding='utf-8'))
    duplicates = [audit['Grocery'][p]['rows_with_duplicate_candidates'] for p in ('dev', 'test')]
    add('两套数据的验证和测试都为每条交互提供一个真实物品和 99 个未交互候选位置。MovieLens-1M 用固定种子无放回采样候选。'
        f'Grocery 保留框架附带的候选列表，其中验证和测试分别有 {duplicates[0]:,} 和 {duplicates[1]:,} 条列表包含重复物品。'
        '原框架按位置计算名次，重复候选可能占据多个位置。同一数据集的各模型使用同一候选表。HR@K 统计真实物品进入前 K 的比例。'
        'NDCG@K 对进入前 K 的目标按 1/log₂(名次+1) 加权，因而更重视靠前的命中。')
    if extended:
        add('全物品评估时，一个用户可能有多件测试正物品。若三件中有两件出现在前十名，该用户的 HR@10 为 1，Recall@10 为 2/3。'
            'NDCG@10 把命中的位置折损相加，再除以理想排序的分数。候选范围、数据划分和指标相同的成绩可以直接比较。'
            '三个随机种子的标准差反映初始化和训练顺序带来的波动，检验微小差异还需要更多独立重复。')
    add('优化器为 Adam，学习率 0.001、权重衰减 0.000001，嵌入 64 维、批大小 2048。每次最多 12 轮，验证 NDCG@10 的早停耐心为 4，最终加载验证最优检查点做测试。所有模型分别以 17、29、43 三个种子运行。DirectAU 的均匀性权重取 0.3，nCLG 取 α = 0.1、ε² = 0.1、η = 2，采用固定参数方案以控制运行预算。实测在 RTX 4060 Laptop GPU 上完成，使用 PyTorch 2.6.0 与 CUDA 11.8。日志记录每轮损失、验证得分与最终配置。')

    heading('4　结果与分析', level=1)
    methods = ['HR@10', 'NDCG@10', 'HR@20', 'NDCG@20']
    perf_rows = [[name, model,
                  *(f"{metric(name, model, k):.4f}±{float(results[name, model][k + '_sd']):.4f}" for k in methods)]
                 for name in DATASETS for model in MODELS]
    table(doc, '表 2　测试排序指标（三个随机种子的均值 ± 样本标准差）', ['数据集', '模型', *methods],
          perf_rows, [3.05, 2.85, 2.60, 2.60, 2.60, 2.60], labels=2)
    for name in DATASETS:
        ncl = metric(name, 'nCLG', 'NDCG@10')
        best = max(('LightGCN', 'DirectAU'), key=lambda model: metric(name, model, 'NDCG@10'))
        abl = metric(name, 'Alignment-only', 'NDCG@10')
        hr = metric(name, 'nCLG', 'HR@10')
        add(f'{name} 上 nCLG 的 HR@10 为 {hr:.4f}，NDCG@10 为 {ncl:.4f}。以 NDCG@10 衡量，'
            f'nCLG 比同一编码器的 Alignment-only {describe_difference(ncl, abl)}，'
            f'比两条基线中得分较高的 {best} {describe_difference(ncl, metric(name, best, "NDCG@10"))}。')
    add('消融比较表明，紧致性项在 Grocery 上提高了前十名排序质量，在 MovieLens-1M 上却使该指标下降。两条内置基线的相对次序也随数据集变化。因而，本次实验支持分别报告各数据集的结果，并用表示统计解释紧致性项带来的变化。')
    add('这里的标准差描述三个随机初始化与采样顺序导致的变化，在固定候选和固定划分上计算。候选质量、稀疏程度和测试目标的分布都可能随数据集变化。尤其是时间后段过滤掉新用户和冷物品后，MovieLens 测试集只覆盖部分用户。两套数据的绝对得分反映不同排序任务，比较方法时应以同一数据集内的差值为主。')

    heading('4.1　表示谱与有效秩', level=2)
    add('对验证集选出的每个检查点，取训练中出现过的节点，对单位向量逐维中心化，计算协方差的特征值。将特征值除以总和得比例 p，使用 exp(−Σ p log p) 表示有效秩。若多维贡献相近，有效秩接近可用维数。若少量方向解释了绝大多数方差，有效秩明显降低。归一化谱关心相对分布，向量彼此很接近时仍有必要结合总方差判断。')
    ranks = [[name, model, *(f'{metric(name, model, k):.2f}' for k in ('user_effective_rank', 'item_effective_rank'))]
             for name in DATASETS for model in MODELS]
    table(doc, '表 3　验证最优检查点的测试用表示有效秩（三种子均值，上限 64）',
          ['数据集', '模型', '用户', '物品'], ranks, [4.25, 4.15, 3.90, 4.00], labels=2)
    figure = add()
    figure.alignment = WD_ALIGN_PARAGRAPH.CENTER
    figure.paragraph_format.keep_with_next = True
    figure.add_run().add_picture(str(RESULTS / 'embedding_spectra.png'), width=Cm(14.75))
    cap = add('图 1　按主成分个数计算的累计解释方差，曲线为三个种子的平均。曲线越早接近 1，方差越集中。', 'Caption')
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

    for name in DATASETS:
        n_u, n_i = (metric(name, 'nCLG', key) for key in ('user_effective_rank', 'item_effective_rank'))
        b_u, b_i = (metric(name, 'LightGCN', key) for key in ('user_effective_rank', 'item_effective_rank'))
        a_i = metric(name, 'Alignment-only', 'item_effective_rank')
        var = {m: statistics.mean(sum(r['spectrum']['item']['eigenvalues']) for r in runs
                                  if r['dataset'] == name and r['model'] == m) for m in ('nCLG', 'Alignment-only')}
        add(f'{name} 的 nCLG 在用户侧和物品侧有效秩分别为 {n_u:.2f}、{n_i:.2f}，LightGCN 则为 {b_u:.2f}、{b_i:.2f}。'
            f'Alignment-only 的物品侧有效秩为 {a_i:.2f}。nCLG 和 Alignment-only 的物品侧中心化总方差分别为 '
            f'{var["nCLG"]:.4f} 和 {var["Alignment-only"]:.4f}。')
    add('MovieLens-1M 的 Alignment-only 结果尤其说明了联合诊断的必要性。其物品谱较平坦，但总方差很小，许多物品向量聚在很小的范围内。nCLG 在这个数据集上保留了更大的物品离散程度，同时有效秩有所降低。')
    add('排序由用户向量与不同候选物品的相对打分决定，有效秩描述的是节点群体本身的协方差形状。全局展开后的额外方向可能对应个性化偏好，也可能对应共现图噪声或分散的长尾行为。共现阈值在两个数据集上相同，得到的邻域覆盖却可能不同。仅凭当前对比无法将指标变化归因于某一项，尤其是三种方法还存在 BPR、均匀性和簇内码率等目标差异。')

    if extended:
        add_extension(doc, table, extensions, results, link, add_figure)
    heading('5　结论与局限', level=1)
    if extended:
        add('实验在 ReChorus 内复现 nCLG，并通过有效秩、总方差和排序指标检验其效果。紧致性权重和打分方式都影响排名。'
            '课程数据上，两种候选范围的领先方法不同。Beauty 上，加权物品关联提高了全物品 NDCG@10，融合 nCLG 后进一步改善。'
            'Beauty 的划分由公开交互重建，与论文数值的比较仍受数据划分和训练重复次数限制。')
    else:
        add('实验在 ReChorus 内完成了 nCLG 复现、两个内置基线对比和一组损失消融。论文所关注的维度利用率通过有效秩和累计解释方差得到直接量化，推荐质量则通过同一候选协议下的 HR、NDCG 检验。对工程复现而言，主要工作是明确批次中各项损失的样本单位、簇权重以及只用训练图构簇。对实验解释而言，需要把嵌入分布和排序结果并列，避免从某一项的改善推断另一项必然改善。')
        add('原论文使用 MovieLens-10M、Beauty、Book、Yelp 等数据和全物品排序，本文采用课程框架的数据和采样候选，数值的比较仅限于本实验。本文实现的是共现图变体 nCLG。原文的 nCL 使用深度聚类与最优传输生成成员分配，仍可作为独立后续试验。当前只有三种种子和一组固定超参数，特别是较短训练预算可能对收敛速度不同的模型产生影响。可以使用更长训练上限与全物品评估，或者按训练交互数分组检测长尾用户和物品，再判断收益发生在哪类目标上。')

    heading('小组分工与代码地址', level=1)
    if members:
        for name, _, responsibility in members:
            add(f'{name}负责{responsibility}。')
    else:
        add('成员一实际负责：____________________________________________________________')
        add('成员二实际负责：____________________________________________________________')
    if repository:
        p = add('代码仓库　')
        link(p, repository, repository)
    else:
        add('GitHub 或 Gitee 仓库链接待补。')

    heading('参考文献', level=1)
    refs = [
        ('[1] Chen H, Lai V, Jin H, et al. Towards Mitigating Dimensional Collapse of Representations in Collaborative Filtering. WSDM, 2024, 106–115. ', '论文', 'https://doi.org/10.1145/3616855.3635832'),
        ('[2] He X, Deng K, Wang X, et al. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR, 2020. ', '论文', 'https://arxiv.org/abs/2002.02126'),
        ('[3] Wang C, Yu Y, Ma W, et al. Towards Representation Alignment and Uniformity in Collaborative Filtering. KDD, 2022. ', '论文', 'https://arxiv.org/abs/2206.12811'),
        ('[4] Li J, Li H, He Z, et al. ReChorus2.0: A Modular and Task-Flexible Recommendation Library. RecSys, 2024. ', '框架仓库', 'https://github.com/THUwangcy/ReChorus'),
        ('[5] Harper F M, Konstan J A. The MovieLens Datasets: History and Context. ACM TiiS, 2015. ', '数据页' if extended else 'MovieLens-1M 数据', 'https://grouplens.org/datasets/movielens/1m/'),
    ]
    if extended:
        refs.append(('[6] Steck H. Embarrassingly Shallow Autoencoders for Sparse Data. The Web Conference, 2019. ',
                     '论文', 'https://arxiv.org/abs/1905.03375'))
        refs.append(('[7] Christoffel F, Paudel B, Newell C, Bernstein A. Blockbusters and Wallflowers: Accurate, Diverse, '
                     'and Scalable Recommendations with Random Walks. RecSys, 2015. ', '论文',
                     'https://doi.org/10.1145/2792838.2800180'))
        bibliography = doc.styles.add_style('Bibliography', WD_STYLE_TYPE.PARAGRAPH)
        bibliography.base_style = doc.styles['Normal']
        font(bibliography, 10)
    for citation, label, url in refs:
        paragraph = add(citation, 'Bibliography') if extended else add(citation)
        paragraph.paragraph_format.space_after = Pt(3)
        paragraph.paragraph_format.line_spacing = 1.05
        link(paragraph, label, url)

    body = '\n'.join(paragraph.text for paragraph in doc.paragraphs)
    chinese_count = len(re.findall(r'[\u4e00-\u9fff]', body))
    if not 3000 <= chinese_count <= 5000:
        raise ValueError(f'Expected a report containing 3000–5000 Chinese characters, found {chinese_count}.')
    if output is None:
        output = ROOT / ('期末作业报告-nCLG改进版.docx' if extended else '期末作业报告-nCLG协同过滤.docx')
    doc.save(output)
    print(f'{output.name}: {chinese_count} Chinese characters in paragraph text')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended', action='store_true')
    parser.add_argument('--group')
    parser.add_argument('--member', action='append', nargs=3, metavar=('NAME', 'STUDENT_ID', 'RESPONSIBILITY'),
                        default=[])
    parser.add_argument('--repository')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    main(args.extended, args.group, args.member, args.repository, args.output)
