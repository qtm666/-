"""从逐次运行记录独立核对选参和汇总，仅需标准库。"""
from math import isclose
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean, stdev
import argparse
import json


SEEDS = (17, 29, 43)
FAMILIES = ('LightGCN', 'DirectAU', 'nCLG', 'HybridCF')
COURSE_GROUPS = {'LightGCN': ['lightgcn'], 'DirectAU': ['directau-03', 'directau-10'],
                 'nCLG': ['nclg-001', 'nclg-005', 'nclg-010'], 'HybridCF': ['hybrid-002', 'hybrid-010']}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_group(summary, results, metric, key):
    values = [value[metric] for value in results]
    assert all(0 <= value <= 1 for value in values)
    assert isclose(summary[key + '_mean'], mean(values), abs_tol=1e-10)
    assert isclose(summary[key + '_sd'], stdev(values), abs_tol=1e-10)


def verify_course(root):
    base = root / 'extension'
    locked = read(base / 'selected_configs.json')
    rows = {(r['dataset'], r['family'], r['track']): r for r in read(base / 'summary.json')}
    assert len(rows) == 16
    for dataset in ('Grocery', 'MovieLens-1M'):
        for family, config_choices in COURSE_GROUPS.items():
            pilot = {key: read(base / 'runs' / dataset / key / 'seed_17' / 'validation.json')
                     for key in config_choices}
            selection = locked[dataset][family]
            dot = lambda key: pilot[key]['scores']['dot']['sample']['NDCG@10']
            key = selection['config_id']
            assert key == max(config_choices, key=dot)
            valid = pilot[key]['scores']
            value = lambda name: valid[name]['sample']['NDCG@10']
            assert isclose(value(selection['scorer']), max(map(value, valid)), abs_tol=1e-10)
            assert all('test' not in candidate for candidate in pilot.values())
            result = [read(base / 'runs' / dataset / key / f'seed_{seed}' / 'evaluation.json') for seed in SEEDS]
            assert [row['seed'] for row in result] == list(SEEDS)
            for track in ('dot', 'selected'):
                summary = rows[dataset, family, track]
                scorer = 'dot' if track == 'dot' else selection['scorer']
                assert summary['scorer'] == scorer and summary['config_id'] == key
                for protocol in ('sample', 'full'):
                    group = [row['test'][scorer][protocol] for row in result]
                    for metric in group[0]:
                        check_group(summary, group, metric, protocol + '_' + metric)


def verify_beauty(root):
    base = root / 'beauty_benchmark'
    raw = read(base / 'dataset.json')
    assert (raw['n_events'], raw['n_users'], raw['n_items']) == (198502, 22363, 12101)
    assert sum(raw['parts'].values()) == raw['n_events'] and raw['split_seed'] == 0
    summary = {(r['family'], r['track']): r for r in read(base / 'summary.json')}
    locked = read(base / 'selected_configs.json')
    assert len(summary) == 8 and len(locked) == 4
    for family in FAMILIES:
        selection = locked[family]
        key = selection['config_id']
        valid = selection['validation']
        configs = [candidate for candidate in COURSE_GROUPS[family] if candidate not in {'directau-10', 'hybrid-010'}]
        dev_scores = {candidate: read(base / 'runs' / 'Beauty' / candidate / 'seed_17' / 'validation.json')['scores']
                      for candidate in configs}
        assert key == max(configs, key=lambda candidate: dev_scores[candidate]['dot']['NDCG@10'])
        assert isclose(valid[selection['scorer']]['NDCG@10'], max(row['NDCG@10'] for row in valid.values()))
        result = [read(base / 'runs' / 'Beauty' / key / f'seed_{seed}' / 'evaluation.json') for seed in SEEDS]
        for track in ('dot', 'selected'):
            scorer = 'dot' if track == 'dot' else selection['scorer']
            group = [row['test'][scorer] for row in result]
            for metric in group[0]:
                check_group(summary[family, track], group, metric, metric)
    linear = root / 'beauty_linear'
    result = read(linear / 'summary.json')
    choice = read(linear / 'selected_configs.json')
    pair = str(choice['fusion_reg']), str(choice['fusion_linear_weight'])
    assert 'test' not in choice and isclose(choice['validation'][pair[0]][pair[1]]['NDCG@10'],
                                          max(report['NDCG@10'] for group in choice['validation'].values()
                                              for weight, report in group.items() if 0 < float(weight) < 1))
    assert [r['seed'] for r in result['fusion_runs']] == list(SEEDS)
    for metric in result['ease']:
        check_group(result['fusion'], result['fusion_runs'], metric, metric)
    weighted = root / 'beauty_weighted'
    choice = read(weighted / 'selected_configs.json')
    result = read(weighted / 'summary.json')
    assert result['user_exponent'] == choice['user_exponent']
    assert result['regularization'] == choice['regularization']
    assert isclose(choice['validation'][str(choice['user_exponent'])]['NDCG@10'],
                   max(trial['NDCG@10'] for trial in choice['validation'].values()))
    assert all(0 <= value <= 1 for value in result['test'].values())
    fusion_choice = read(weighted / 'fusion_config.json')
    assert fusion_choice['nclg_config'] == result['nclg_config'] == locked['nCLG']['config_id']
    assert fusion_choice['linear_weight'] == result['linear_weight']
    assert isclose(fusion_choice['validation'][str(result['linear_weight'])]['NDCG@10'],
                   max(metrics['NDCG@10'] for fraction, metrics in fusion_choice['validation'].items()
                       if 0 < float(fraction) < 1))
    assert [r['seed'] for r in result['fusion_runs']] == list(SEEDS)
    for metric in result['test']:
        check_group(result['fusion'], result['fusion_runs'], metric, metric)
    walk = root / 'beauty_walk'
    choice = read(walk / 'selected_configs.json')
    result = read(walk / 'summary.json')
    assert choice['selected'] == max(choice['trials'], key=lambda trial: trial['metrics']['NDCG@10'])
    assert all(result[key] == choice['selected'][key] for key in ('penalty', 'neighbors'))
    assert all(0 <= value <= 1 for value in result['test'].values())


def verify_adaptive(root):
    base = root / 'adaptive_fusion'
    methods = ('nCLG', 'Weighted EASE', 'Fixed fusion', 'Adaptive fusion')
    cohorts = ('all', 'short', 'long')
    summary = read(base / 'summary.json')
    dataset_names = ('Grocery', 'MovieLens-1M', 'Beauty')
    keys = {(d, m, c) for d in dataset_names for m in methods for c in cohorts}
    totals = {(r['dataset'], r['method'], r['group']): r for r in summary}
    assert len(summary) == len(keys) and totals.keys() == keys
    runs = defaultdict(list)
    with (base / 'test_by_seed.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in DictReader(stream):
            runs[row['dataset'], row['method'], row['group']].append(row)
    assert runs.keys() == keys
    for key, rows in runs.items():
        assert tuple(int(row['seed']) for row in rows) == SEEDS
        assert all(int(row['users']) == totals[key]['users'] for row in rows)
        for metric in (name for name in rows[0] if '@' in name):
            check_group(totals[key], [{metric: float(row[metric])} for row in rows], metric, metric)
    for name in dataset_names:
        choice = read(base / name / 'selection.json')
        counts = choice['validation_users']
        curves = choice['validation']
        fractions = ('0.25', '0.5', '0.75', '0.9')
        fixed = str(choice['global_weight'])
        total = lambda w: sum(counts[g] * curves[g][w]['NDCG@10'] for g in cohorts[1:])
        assert choice['validation_seed'] == SEEDS[0] and 'test' not in choice
        assert isclose(total(fixed), max(map(total, fractions)))
        for group in cohorts[1:]:
            weight = str(choice['adaptive_weights'][group])
            assert isclose(curves[group][weight]['NDCG@10'], max(curves[group][w]['NDCG@10'] for w in fractions))
        for method in methods:
            all_users = totals[name, method, 'all']
            groups = [totals[name, method, g] for g in cohorts[1:]]
            assert sum(g['users'] for g in groups) == all_users['users']
            for metric in (key for key in all_users if key.endswith('_mean')):
                assert isclose(all_users[metric], sum(g['users'] * g[metric] for g in groups) / all_users['users'])
    beauty = read(root / 'beauty_weighted' / 'summary.json')
    fixed_weight = read(base / 'Beauty' / 'selection.json')['global_weight']
    if fixed_weight == beauty['linear_weight']:
        assert isclose(totals['Beauty', 'Fixed fusion', 'all']['NDCG@10_mean'],
                       beauty['fusion']['NDCG@10_mean'], abs_tol=1e-7)



def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(DictReader(stream))


def verify_initial(root, smoke):
    datasets = ['Grocery'] if smoke else ['Grocery', 'MovieLens-1M']
    seeds = (17,) if smoke else SEEDS
    models = ('nCLG', 'Alignment-only', 'DirectAU', 'LightGCN')
    table = csv_rows(root / 'metrics_summary.csv')
    assert len(table) == len(datasets) * len(models)
    for dataset in datasets:
        for model in models:
            summary, = [r for r in table if (r['dataset'], r['model']) == (dataset, model)]
            assert int(summary['n_seeds']) == len(seeds)
            runs = [read(root / 'runs' / dataset / model / f'seed_{s}' / 'result.json') for s in seeds]
            for seed, r in zip(seeds, runs):
                assert (r['dataset'], r['model'], r['seed']) == (dataset, model, seed)
                assert r['epochs'] == len(r['history']) <= (1 if smoke else 12)
                best = max(r['history'], key=lambda t: (t['dev_NDCG@10'], t['epoch']))
                assert r['best_epoch'] == best['epoch']
                for side in ('user', 'item'):
                    assert len(r['spectrum'][side]['eigenvalues']) == 64
            for metric in ('HR@10', 'NDCG@10', 'HR@20', 'NDCG@20'):
                values = [r['test'][metric] for r in runs]
                assert all(0 <= x <= 1 for x in values)
                assert isclose(mean(values), float(summary[metric + '_mean']))
                if not smoke:
                    assert isclose(stdev(values), float(summary[metric + '_sd']))


def compare_exports(folder, keys):
    # 表格取自 CSV，选择记录取自 JSON。两份导出必须指向相同的运行。
    rows = csv_rows(folder / 'test_summary.csv')
    record = read(folder / 'summary.json')
    key = lambda r: tuple(r[k] for k in keys)
    expected = {key(r): r for r in record}
    assert len(rows) == len(expected) == len(record)
    assert set(map(key, rows)) == set(expected)
    for row in rows:
        for col, value in expected[key(row)].items():
            if isinstance(value, (int, float)):
                assert isclose(float(row[col]), value, abs_tol=1e-10), (key(row), col)
            else:
                assert row[col] == value


def verify(root, scope):
    if not __debug__:
        raise RuntimeError('请关闭 Python 的 -O 优化再核验。')
    print('读取', root, flush=True)
    verify_initial(root, scope == 'smoke')
    if scope == 'smoke':
        print('Grocery 上的四个模型各完成一轮。仅检查流程，不用来报告成绩。')
        return
    verify_course(root)
    compare_exports(root / 'extension', ('dataset', 'family', 'track'))
    # 图 2 读取逐种子 CSV，另与模型输出逐项比较。
    runs = csv_rows(root / 'extension' / 'test_by_seed.csv')
    keys = {(row['dataset'], row['family'], row['track'], int(row['seed'])) for row in runs}
    assert len(keys) == len(runs) == 48
    for row in runs:
        folder = root / 'extension' / 'runs' / row['dataset'] / row['config_id']
        actual = read(folder / ('seed_' + row['seed']) / 'evaluation.json')
        scorer = 'dot' if row['track'] == 'dot' else actual['selected_scorer']
        assert row['scorer'] == scorer
        assert isclose(float(row['full_NDCG@10']), actual['test'][scorer]['full']['NDCG@10'])
    for r in read(root / 'extension' / 'summary.json'):
        if r['family'] == 'nCLG':
            print(r['dataset'], r['scorer'], '全物品 NDCG@10', round(r['full_NDCG@10_mean'], 5))
    if scope == 'all':
        verify_beauty(root)
        verify_adaptive(root)
        compare_exports(root / 'beauty_benchmark', ('family', 'track'))
        compare_exports(root / 'adaptive_fusion', ('dataset', 'method', 'group'))
        print('已核验 Beauty 对照、线性模型及三个数据集的融合。')
    print('逐次成绩、选参记录和汇总一致。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--scope', choices=('smoke', 'course', 'all'), required=True)
    args = parser.parse_args()
    verify(args.source, args.scope)
