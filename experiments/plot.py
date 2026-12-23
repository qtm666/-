"""重画报告图 1 至 4。课程实验只生成前三幅图。"""
import argparse
import json
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def rows(source, name):
    with (source / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read(p):
    return json.loads(p.read_text(encoding='utf8'))

for name in ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'Source Han Sans CN']:
    if name in {x.name for x in fm.fontManager.ttflist}:
        cn = name
        break
else:
    raise ValueError('Please install an available Chinese font')

ink = '#172631'
blue = '#18578B'
red = '#B7441F'
teal = '#007C71'
gray = '#5A6976'
plt.rcParams.update({
    'font.family': ['DejaVu Sans', cn], 'font.size': 9.2, 'mathtext.fontset': 'stix',
    'axes.edgecolor': '#738392', 'axes.linewidth': 0.6, 'axes.labelcolor': ink,
    'axes.titlesize': 9.6, 'axes.titlecolor': ink, 'text.color': ink,
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.unicode_minus': True,
    'xtick.color': ink, 'xtick.labelsize': 8.4, 'xtick.major.size': 2.4,
    'ytick.color': ink, 'ytick.labelsize': 8.4, 'ytick.major.size': 2.4,
    'legend.frameon': False,
})
DATASETS = ['Grocery', 'MovieLens-1M', 'Beauty']


def save(fig, out, n):
    fig.savefig(out / f'f{n}.png', dpi=370, facecolor='white', bbox_inches='tight', pad_inches=0.045)
    plt.close(fig)


def axis(a, ax='y'):
    a.set_axisbelow(True)
    a.grid(axis=ax, color='#D6DDE0', lw=0.52)


def idea(out):
    """图 1 只解释概念，示意点不来自训练集。"""
    f, aa = plt.subplots(1, 3, figsize=(7.15, 1.82))
    f.subplots_adjust(wspace=0.26, bottom=0.23, top=0.96, left=0.04, right=0.98)
    rng = np.random.default_rng(42)
    x = np.linspace(-0.85, 0.85, 24)
    for j, a in enumerate(aa):
        a.set(xlim=(-1.04, 1.04), ylim=(-0.9, 0.9), xticks=[], yticks=[])
        a.spines[['left', 'bottom']].set_visible(False)
        a.annotate('', xy=(0.98, -0.79), xytext=(-0.94, -0.79), arrowprops={'arrowstyle': '->', 'lw': 0.8, 'color': gray})
        a.annotate('', xy=(-0.93, 0.84), xytext=(-0.93, -0.8), arrowprops={'arrowstyle': '->', 'lw': 0.8, 'color': gray})
        a.text(0.92, -0.73, '$x_1$', ha='center', fontsize=10)
        a.text(-0.88, 0.68, '$x_2$', fontsize=10)
        if j == 1:
            a.plot([-0.85, 0.85], [-0.51, 0.51], color='#A1AAB3', ls='--', lw=1)
        for k, (mk, c) in enumerate(zip(['o', 's', '^'], [blue, red, teal])):
            xx = x[k * 8:k * 8 + 8]
            if j == 0:
                xx, yy = rng.normal(0, 0.033, (2, 8))
            elif j == 1:
                yy = 0.6 * xx + rng.normal(0, 0.028, 8)
            else:
                center = [[-0.49, -0.29], [0.48, -0.25], [0.0, 0.48]][k]
                xx, yy = np.array(center)[:, None] + rng.normal(0, 0.115, (2, 8))
            a.scatter(xx, yy, s=22, c=c, marker=mk, lw=0.5, edgecolors='white', alpha=0.95, zorder=3)
        a.text(0.5, -0.09, ['(a) 几乎重合', '(b) 主要沿一个方向变化', '(c) 两个方向均有差异'][j],
               transform=a.transAxes, ha='center', va='top', fontsize=9.4)
    save(f, out, 1)


def delta(source, out):
    """同模型、同种子配对，得到打分规则单独改变时的差值。"""
    rr = rows(source, 'extension/test_by_seed.csv')
    v = {(r['dataset'], r['family'], int(r['seed']), r['track']): float(r['full_NDCG@10']) for r in rr}
    models = ['LightGCN', 'DirectAU', 'nCLG', 'HybridCF']
    fig, axs = plt.subplots(1, 2, figsize=(7.25, 2.21), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.29, top=0.83, wspace=0.12)
    for i, ax in enumerate(axs):
        axis(ax, 'x')
        ax.axvline(0, c=gray, lw=1)
        for y, m in enumerate(models):
            # 图 2 横轴以千分之一为单位，正值表示所选打分改善了排序。
            dd = np.array([(v[DATASETS[i], m, s, 'selected'] - v[DATASETS[i], m, s, 'dot']) * 1000 for s in [17, 29, 43]])
            ax.barh(3 - y, dd.mean(), color='#C8DBEB', height=0.63, zorder=2)
            for j, dx in enumerate(dd):
                ax.scatter(dx, 3 - y + 0.19 * (1 - j), s=20, marker=['o', 's', '^'][j],
                           color=[blue, red, teal][j], edgecolors='white', lw=0.45, zorder=3)
        ax.set_xlim(-2.2, 11.8 if i == 0 else 39.5)
        ax.set_xticks([0, 2, 4, 6, 8, 10] if i == 0 else [0, 10, 20, 30])
        ax.set_ylim(-0.5, 3.5)
        ax.set_yticks([3, 2, 1, 0], models)
        ax.tick_params(axis='y', length=0, pad=5)
        ax.set_title(f"({'ab'[i]}) {DATASETS[i]}", loc='left', pad=5)
        ax.spines.left.set_visible(False)
    handles = [Line2D([0], [0], color='#C8DBEB', lw=6, label='三次均值')]
    for seed, marker, color in zip([17, 29, 43], 'os^', [blue, red, teal]):
        handles.append(Line2D([0], [0], ls='', marker=marker, ms=5, color=color, label=f'种子 {seed}'))
    fig.legend(handles=handles, ncol=4, loc='lower center', bbox_to_anchor=(0.52, -0.018),
               columnspacing=1.9, handlelength=1.45)
    save(fig, out, 2)


def spectrum(source, out):
    """每轮先累加特征值。上排除以该次的方差和，下排保留绝对大小。"""
    files = [read(p) for p in source.glob('runs/*/*/*/result.json')]
    f, axs = plt.subplots(2, 2, figsize=(7.17, 3.98), sharex=True, sharey=True)
    f.subplots_adjust(left=0.106, right=0.988, bottom=0.235, top=0.9, wspace=0.106, hspace=0.21)
    for j, d in enumerate(DATASETS[:2]):
        for row in range(2):
            a = axs[row, j]
            axis(a)
            for m, c, ls in [('LightGCN', gray, ':'), ('DirectAU', teal, '-.'), ('Alignment-only', blue, '--'), ('nCLG', red, '-')]:
                arr = np.array([e['spectrum']['item']['eigenvalues'] for e in files if e['dataset'] == d and e['model'] == m])
                assert arr.shape == (3, 64)
                acc = np.cumsum(arr, axis=1)
                if row == 0:
                    acc = acc / acc[:, [-1]]
                a.plot(np.arange(1, 65), acc.mean(axis=0), c=c, ls=ls, lw=1.78 if m == 'nCLG' else 1.42,
                       label='仅对齐' if m == 'Alignment-only' else m)
            a.set(ylim=(-0.034, 1.035), xlim=(1, 64), xticks=[1, 16, 32, 48, 64], yticks=[0, 0.25, 0.5, 0.75, 1])
            if j == 0:
                a.set_ylabel(['累计方差占比', '累计方差'][row], labelpad=6)
            if row == 0:
                a.set_title(f"({'ab'[j]}) {d}", loc='left', pad=5)
            else:
                a.set_xlabel('主成分数', labelpad=2)
    f.legend(*axs[0, 0].get_legend_handles_labels(), ncol=4, loc='lower center', bbox_to_anchor=(0.52, -0.006),
             handlelength=2.5, columnspacing=1.8)
    save(f, out, 3)


def validation(source, out):
    """只读取验证分数。圈出各组权重，竖线标记全局权重。"""
    f, axs = plt.subplots(1, 3, figsize=(7.22, 2.32))
    f.subplots_adjust(left=0.108, right=0.983, bottom=0.29, top=0.83, wspace=0.39)
    for j, (ax, d) in enumerate(zip(axs, DATASETS)):
        r = read(source / 'adaptive_fusion' / d / 'selection.json')
        x = np.array([0.25, 0.5, 0.75, 0.9])
        axis(ax)
        ax.axvline(r['global_weight'], lw=1, ls=':', c=gray)
        for g, cc, m, ls, label in [('short', blue, 'o', '-', '短历史'), ('long', red, 's', '--', '长历史')]:
            v = r['validation'][g]
            y = [v[str(w)]['NDCG@10'] for w in x]
            ax.plot(x, y, lw=1.3, c=cc, marker=m, ms=4, ls=ls, label=label)
            i = list(x).index(r['adaptive_weights'][g])
            ax.scatter(x[i], y[i], marker='o', s=77, facecolors='none', edgecolors=cc, lw=1, zorder=5)
        ax.set_xlim(0.19, 0.967)
        ax.set_xticks(x, ['.25', '.50', '.75', '.90'])
        ax.margins(y=0.18)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.tick_params(labelsize=8)
        if j == 0:
            ax.set_ylabel('验证集 NDCG@10', labelpad=5)
        ax.set_title(f"({'abc'[j]}) {d}", loc='left', pad=5)
    handles, labels = axs[0].get_legend_handles_labels()
    handles += [Line2D([0], [0], color=gray, ls=':', lw=1.4), Line2D([0], [0], color=gray, marker='o', mfc='none', ms=7, ls='')]
    f.legend(handles, labels + ['全体所选权重', '各组所选权重'], loc='lower center', bbox_to_anchor=(0.52, -0.012),
             ncol=4, columnspacing=1.4, handlelength=1.9)
    save(f, out, 4)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scope', choices=['course', 'all'], required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    idea(args.out)
    delta(args.source, args.out)
    spectrum(args.source, args.out)
    if args.scope == 'all':
        validation(args.source, args.out)


if __name__ == '__main__':
    main()
