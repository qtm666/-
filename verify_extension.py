"""Check all locked results and package the updated assignment artifacts."""
from math import isclose
from collections import defaultdict
from csv import DictReader
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZIP_DEFLATED, ZipFile
import json


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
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


def verify_course():
    base = RESULTS / 'extension'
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


def verify_beauty():
    base = RESULTS / 'beauty_benchmark'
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
    linear = RESULTS / 'beauty_linear'
    result = read(linear / 'summary.json')
    choice = read(linear / 'selected_configs.json')
    pair = str(choice['fusion_reg']), str(choice['fusion_linear_weight'])
    assert 'test' not in choice and isclose(choice['validation'][pair[0]][pair[1]]['NDCG@10'],
                                          max(report['NDCG@10'] for group in choice['validation'].values()
                                              for weight, report in group.items() if 0 < float(weight) < 1))
    assert [r['seed'] for r in result['fusion_runs']] == list(SEEDS)
    for metric in result['ease']:
        check_group(result['fusion'], result['fusion_runs'], metric, metric)
    weighted = RESULTS / 'beauty_weighted'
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
    walk = RESULTS / 'beauty_walk'
    choice = read(walk / 'selected_configs.json')
    result = read(walk / 'summary.json')
    assert choice['selected'] == max(choice['trials'], key=lambda trial: trial['metrics']['NDCG@10'])
    assert all(result[key] == choice['selected'][key] for key in ('penalty', 'neighbors'))
    assert all(0 <= value <= 1 for value in result['test'].values())


def verify_adaptive():
    base = RESULTS / 'adaptive_fusion'
    if not base.is_dir():
        return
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
    beauty = read(RESULTS / 'beauty_weighted' / 'summary.json')
    assert isclose(totals['Beauty', 'Fixed fusion', 'all']['NDCG@10_mean'],
                   beauty['fusion']['NDCG@10_mean'], abs_tol=1e-7)


def pack(report, submission):
    assert report.is_file(), report
    source_zip = ROOT / '复现代码-改进版.zip'
    fixed = ['.gitignore', 'README.md', 'requirements-experiment.txt', 'prepare_movielens.py',
             'run_experiments.py', 'make_figures.py', 'make_report.py', 'run_extension.py',
             'prepare_beauty.py', 'run_beauty_benchmark.py', 'run_beauty_linear.py', 'run_beauty_walk.py',
             'extension_report.py', 'verify_extension.py', 'run_adaptive_fusion.py', 'make_paper_report.py']
    framework = ROOT / 'ReChorus-master'
    with ZipFile(source_zip, 'w', compression=ZIP_DEFLATED) as archive:
        for name in fixed:
            archive.write(ROOT / name, name)
        for path in sorted(framework.rglob('*')):
            if (path.is_file() and path.suffix not in {'.pyc', '.csv', '.pkl', '.zip', '.dat', '.inter', '.pt', '.pth'}
                    and '__pycache__' not in path.parts):
                archive.write(path, path.relative_to(ROOT).as_posix())
        for path in sorted(RESULTS.rglob('*')):
            if path.is_file() and path.suffix in {'.csv', '.json', '.png'}:
                archive.write(path, path.relative_to(ROOT).as_posix())
    with ZipFile(submission, 'w', compression=ZIP_DEFLATED) as archive:
        archive.write(report, report.name)
        for path in (source_zip, RESULTS / 'extension' / 'test_summary.csv',
                     RESULTS / 'beauty_benchmark' / 'test_summary.csv', RESULTS / 'beauty_linear' / 'summary.json',
                     RESULTS / 'beauty_walk' / 'summary.json', RESULTS / 'beauty_weighted' / 'summary.json'):
            archive.write(path, path.relative_to(ROOT).as_posix())
        adaptive = RESULTS / 'adaptive_fusion' / 'test_summary.csv'
        if adaptive.is_file():
            archive.write(adaptive, adaptive.relative_to(ROOT).as_posix())
    with ZipFile(source_zip) as archive:
        assert archive.testzip() is None
        assert all(Path(name).suffix not in {'.dat', '.inter', '.pt', '.pth', '.pkl'}
                   and ('/data/' not in name or not name.endswith('.csv')) for name in archive.namelist())
    with ZipFile(submission) as archive:
        assert archive.testzip() is None
        assert archive.read(report.name) == report.read_bytes()
        assert archive.read(source_zip.name) == source_zip.read_bytes()
    print('Verified validation-only selection, test score aggregation, and both archives.')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=ROOT / '期末作业报告-nCLG改进版.docx')
    parser.add_argument('--submission', type=Path, default=ROOT / '期末作业改进版-待补组号与姓名.zip')
    args = parser.parse_args()
    verify_course()
    verify_beauty()
    verify_adaptive()
    pack(args.report, args.submission)
