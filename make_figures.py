"""Plot eigenspectra from the selected checkpoints in the completed runs."""
import argparse
import csv
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from extension_report import COURSE, DATASETS, FAMILIES, load_extensions
from extension_report import read

ROOT = Path(__file__).resolve().parent
COLORS = {'LightGCN': '#40536b', 'DirectAU': '#008779', 'nCLG': '#b84832', 'HybridCF': '#8468a5'}


def save(fig, name):
    fig.savefig(ROOT / 'results' / name, dpi=280, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    records = [json.loads(path.read_text(encoding='utf-8'))
               for path in (ROOT / 'results').glob('runs/*/*/*/result.json')]
    colors = {'LightGCN': '#40536b', 'DirectAU': '#008779', 'nCLG': '#b84832', 'Alignment-only': '#8468a5'}
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.5), sharex=True, sharey=True)
    for row, dataset in enumerate(('Grocery', 'MovieLens-1M')):
        for col, kind in enumerate(('user', 'item')):
            ax = axes[row, col]
            for model, color in colors.items():
                curves = []
                for record in records:
                    if record['dataset'] == dataset and record['model'] == model:
                        eig = np.asarray(record['spectrum'][kind]['eigenvalues'])
                        curves.append(np.cumsum(eig) / eig.sum())
                if len(curves) != 3:
                    raise ValueError(f'Expected three runs for {dataset}/{model}, found {len(curves)}.')
                ax.plot(np.arange(1, 1 + len(curves[0])), np.mean(curves, axis=0),
                        color=color, linewidth=1.65, linestyle='--' if model == 'Alignment-only' else '-', label=model)
            ax.set_title(f'{dataset} / {kind}s', loc='left', fontsize=10)
            ax.set_xlim(1, 64)
            ax.set_ylim(0, 1.015)
            ax.grid(alpha=.19)
            ax.spines[['top', 'right']].set_visible(False)
            if row == 1:
                ax.set_xlabel('Number of leading components', fontsize=9)
            if col == 0:
                ax.set_ylabel('Cumulative variance', fontsize=9)
            ax.tick_params(labelsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncols=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, 1), pad=0.9)
    save(fig, 'embedding_spectra.png')


def clean_axis(ax, grid='y'):
    ax.grid(axis=grid, color='#dde3e8', linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=9)


def course_rankings(main):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.35), layout='constrained')
    x = np.arange(len(FAMILIES))
    for column, dataset in enumerate(DATASETS):
        for row, (protocol, title, limit) in enumerate((('sample', 'Sampled candidates', .37),
                                                        ('full', 'Full catalog', .100))):
            ax = axes[row, column]
            values = [main[dataset, model, 'selected'] for model in FAMILIES]
            means = [value[protocol + '_NDCG@10_mean'] for value in values]
            deviations = [value[protocol + '_NDCG@10_sd'] for value in values]
            bars = ax.bar(x, means, width=.62, color=[COLORS[m] for m in FAMILIES],
                          yerr=deviations, capsize=2.5, error_kw={'elinewidth': .85})
            for bar, score, sd in zip(bars, means, deviations):
                ax.annotate(f'{score:.4f}', (bar.get_x() + bar.get_width()/2, score + sd),
                            xytext=(0, 4), textcoords='offset points', ha='center', fontsize=8)
            ax.set_title(f'{dataset}  /  {title}', loc='left', fontsize=10)
            ax.set_ylim(0, limit)
            ax.set_xticks(x, FAMILIES)
            if column == 0:
                ax.set_ylabel('Test NDCG@10', fontsize=9)
            clean_axis(ax)
    save(fig, 'course_ranking_comparison.png')


def weight_search():
    with (COURSE / 'validation_trials.csv').open(encoding='utf-8-sig', newline='') as stream:
        validation = {(r['dataset'], r['config_id']): float(r['dev_NDCG@10']) for r in csv.DictReader(stream)
                      if r['family'] == 'nCLG' and r['scorer'] == 'dot'}
    trials = ('nclg-001', 'nclg-005', 'nclg-010')
    labels = ('0.01', '0.05', '0.10')
    x = np.arange(len(trials))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), layout='constrained')
    for ax, dataset in zip(axes, DATASETS):
        scores = [validation[dataset, key] for key in trials]
        ax.plot(x, scores, color='#40536b', marker='o', markersize=4, linewidth=1.25)
        best = int(np.argmax(scores))
        ax.scatter(best, scores[best], s=55, color=COLORS['nCLG'], zorder=4)
        for i, score in enumerate(scores):
            ax.annotate(f'{score:.4f}', (i, score), xytext=(0, 8), textcoords='offset points',
                        ha='center', fontsize=8)
        span = max(max(scores) - min(scores), .002)
        ax.set_ylim(min(scores) - span * .37, max(scores) + span * .68)
        ax.set_xlim(-.35, 2.35)
        ax.set_title(dataset, loc='left', fontsize=10)
        ax.set_xticks(x, labels)
        ax.set_xlabel('Compactness weight α', fontsize=9)
        clean_axis(ax)
    axes[0].set_ylabel('Validation NDCG@10', fontsize=9)
    save(fig, 'nclg_alpha_validation.png')


def beauty_rankings(beauty, linear, weighted):
    methods = (
        ('nCLG (dot)', beauty['nCLG', 'dot'], True),
        ('nCLG + co-occurrence', beauty['nCLG', 'selected'], True),
        ('EASE', linear['ease'], False),
        ('Weighted EASE', weighted['test'], False),
        ('nCLG + weighted EASE', weighted['fusion'], True),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.58), sharey=True, layout='constrained')
    for ax, metric, reference, bounds in zip(axes, ('NDCG@10', 'Recall@10'), (.0650, .1116),
                                            ((.045, .073), (.075, .120))):
        ax.axvline(reference, color='#8b6b33', linestyle='--', linewidth=1.15, label='Paper nCLG')
        for position, (_, result, repeated) in enumerate(methods):
            value = result[metric + '_mean'] if repeated else result[metric]
            sd = result[metric + '_sd'] if repeated else None
            ax.errorbar(value, position, xerr=sd, fmt='o' if repeated else 's', markersize=4.5,
                        capsize=2.5, color=COLORS['nCLG'] if position == len(methods)-1 else '#40536b')
            ax.annotate(f'{value:.4f}', (value, position), xytext=(4, 5), textcoords='offset points',
                        fontsize=8)
        ax.set_title(metric, loc='left', fontsize=10)
        ax.set_xlim(*bounds)
        ax.set_yticks(np.arange(len(methods)), [label for label, _, _ in methods])
        clean_axis(ax, 'x')
    axes[0].set_ylim(len(methods)-.42, -.55)
    axes[0].legend(loc='lower left', fontsize=7.5, frameon=False)
    save(fig, 'beauty_fusion_comparison.png')


def adaptive_rankings():
    folder = ROOT / 'results' / 'adaptive_fusion'
    results = read(folder / 'summary.json')
    indexed = {(r['dataset'], r['method'], r['group']): r for r in results}
    labels = ('Grocery', 'MovieLens-1M', 'Beauty')
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.75), sharey=True, layout='constrained')
    for ax, dataset in zip(axes, labels):
        config = read(folder / dataset / 'selection.json')
        groups = ('short', 'long')
        fixed = [indexed[dataset, 'Fixed fusion', g] for g in groups]
        adaptive = [indexed[dataset, 'Adaptive fusion', g] for g in groups]
        delta = [1000 * (a['NDCG@10_mean'] - f['NDCG@10_mean']) for a, f in zip(adaptive, fixed)]
        bars = ax.bar(groups, delta, width=.55, color=['#365c78', '#a2563c'])
        ax.axhline(0, color='#424c53', linewidth=.8)
        for bar, change in zip(bars, delta):
            label = f'{change:+.2f}' if change else '0.00'
            ax.annotate(label, (bar.get_x() + bar.get_width() / 2, change),
                        xytext=(0, 4 if change >= 0 else -4), textcoords='offset points',
                        va='bottom' if change >= 0 else 'top', ha='center', fontsize=9)
        ax.set_xticks(range(2), [f'{op} {config["cutoff"]}\n(n={row["users"]:,})'
                                 for op, row in zip(('≤', '>'), fixed)])
        ax.set_title(dataset, loc='left', fontsize=10)
        clean_axis(ax)
    # One shared y scale makes the small shifts directly comparable across panels.
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(min(lo, -1.55), max(hi, 10))
    axes[0].set_ylabel('Δ NDCG@10  (× 1,000)', fontsize=9)
    save(fig, 'adaptive_fusion_by_history.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended', action='store_true', help='Draw the follow-up experiment figures.')
    parser.add_argument('--adaptive', action='store_true', help='Draw the history-group fusion comparison.')
    args = parser.parse_args()
    if args.adaptive:
        adaptive_rankings()
    elif args.extended:
        main_results, beauty, linear, _, weighted = load_extensions()
        weight_search()
        course_rankings(main_results)
        beauty_rankings(beauty, linear, weighted)
    else:
        main()
