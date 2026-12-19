"""Compare fixed and user-history-dependent fusion of frozen nCLG and weighted EASE."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import run_extension as ext
from run_beauty_benchmark import Catalog
from run_beauty_linear import MIX, ease_weights
from run_extension import (Data, FINAL_SEEDS, ROOT, build_model, catalog_metrics, csr_tensor,
                           dump, encode_all, load, np, torch, write_csv, zscore)


RESULTS = ROOT / 'results'
DATASETS = ('Grocery', 'MovieLens-1M', 'Beauty')
GROUPS = ('short', 'long')
METRIC = 'NDCG@10'
METHODS = ('nCLG', 'Weighted EASE', 'Fixed fusion', 'Adaptive fusion')


@torch.no_grad()
def embeddings(data, checkpoint_root, config, seed):
    ext.OUT = checkpoint_root
    path = ext.run_dir(data, config, seed) / 'best.pt'
    if not path.is_file():
        raise FileNotFoundError(f'Train the selected nCLG checkpoint first: {path}')
    model, _ = build_model(data, config, seed)
    model.load_model()
    model.eval()
    return encode_all(model)


@torch.no_grad()
def score(catalog, phase, vectors, weights, degree, cutoff, fractions):
    """Evaluate each fraction in each group. Group means recover the overall mean."""
    data = catalog.data
    sums = {(group, fraction): defaultdict(float)
            for group, options in fractions.items() for fraction in options}
    counts = dict.fromkeys(GROUPS, 0)
    users, items = vectors
    missing = ~data.catalog_mask
    for ids, history, truth in catalog.batches_for(phase):
        train = data.ratings[ids, 1:]
        linear = zscore(torch.sparse.mm(csr_tensor(train, data.device), weights))
        neural = zscore(users[ids] @ items[1:].T)
        short = degree[ids] <= cutoff
        groups = {'short': short, 'long': ~short}
        for group, mask in groups.items():
            counts[group] += int(mask.sum())
        for fraction in sorted(set().union(*fractions.values())):
            ranking = torch.lerp(neural, linear, fraction)
            ranking[:, missing] = -torch.inf
            ranking[history] = -torch.inf
            for group, mask in groups.items():
                size = int(mask.sum())
                if not size or fraction not in fractions[group]:
                    continue
                for metric, average in catalog_metrics(ranking[mask], truth[mask]).items():
                    sums[group, fraction][metric] += average * size
    if not all(counts.values()):
        raise ValueError(f'Empty history group in {data.name} {phase}.')
    return counts, {group: {fraction: {metric: value / counts[group] for metric, value in values.items()}
                            for (cohort, fraction), values in sums.items() if cohort == group}
                    for group in GROUPS}


def combined(counts, metrics):
    total = sum(counts.values())
    return {metric: sum(counts[group] * metrics[group][metric] for group in GROUPS) / total
            for metric in metrics[GROUPS[0]]}


def select(counts, curves):
    fractions = MIX[1:-1]
    # Ties stay at the global proportion, so a tied cohort does not introduce an extra parameter.
    fixed = max(fractions, key=lambda w: (combined(counts, {g: curves[g][w] for g in GROUPS})[METRIC],
                                          -abs(w - 0.5)))
    adaptive = {g: max(fractions, key=lambda w: (curves[g][w][METRIC], -abs(w - fixed))) for g in GROUPS}
    return fixed, adaptive


def run_dataset(dataset, args, regularization, exponent):
    beauty = dataset == 'Beauty'
    checkpoint_root = args.beauty_checkpoints if beauty else args.course_checkpoints
    locked = load(checkpoint_root / 'selected_configs.json')
    config = (locked if beauty else locked[dataset])['nCLG']['config_id']
    data = Data(dataset, torch.device(args.device), 'Beauty_DirectAU' if beauty else None)
    catalog = Catalog(data)
    degree = np.asarray(data.ratings.sum(axis=1)).ravel()
    cutoff = int(np.median(degree[degree > 0]))
    weights = ease_weights(data, regularization, exponent)
    pilot = embeddings(data, checkpoint_root, config, FINAL_SEEDS[0])
    dev_counts, curves = score(catalog, 'dev', pilot, weights, degree, cutoff, dict.fromkeys(GROUPS, MIX))
    del pilot
    fixed, adaptive = select(dev_counts, curves)
    choice = {'checkpoint': config, 'regularization': regularization, 'user_exponent': exponent,
              'cutoff': cutoff, 'validation_seed': FINAL_SEEDS[0], 'validation_users': dev_counts,
              'validation': curves, 'global_weight': fixed, 'adaptive_weights': adaptive}
    dump(args.output / dataset / 'selection.json', choice)
    print(dataset, 'cutoff', cutoff, 'validation users', dev_counts, 'global', fixed, 'adaptive', adaptive, flush=True)
    policies = {METHODS[0]: dict.fromkeys(GROUPS, 0.), METHODS[1]: dict.fromkeys(GROUPS, 1.),
                METHODS[2]: dict.fromkeys(GROUPS, fixed), METHODS[3]: adaptive}
    options = {g: tuple(sorted({policy[g] for policy in policies.values()})) for g in GROUPS}
    runs = []
    for seed in FINAL_SEEDS:
        vectors = embeddings(data, checkpoint_root, config, seed)
        counts, scores = score(catalog, 'test', vectors, weights, degree, cutoff, options)
        for name, policy in policies.items():
            by_group = {group: scores[group][policy[group]] for group in GROUPS}
            cohorts = {'all': combined(counts, by_group), **by_group}
            for group, metrics in cohorts.items():
                runs.append({'dataset': dataset, 'seed': seed, 'method': name, 'group': group,
                             'users': counts[group] if group in counts else sum(counts.values()), **metrics})
        del vectors
    return runs


def summarize(runs):
    groups = defaultdict(list)
    for row in runs:
        groups[row['dataset'], row['method'], row['group']].append(row)
    return [{'dataset': key[0], 'method': key[1], 'group': key[2], 'users': rows[0]['users'],
             **{metric + suffix: fn([row[metric] for row in rows])
                for metric in rows[0] if '@' in metric
                for suffix, fn in (('_mean', mean), ('_sd', stdev))}}
            for key, rows in groups.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, default=RESULTS / 'adaptive_fusion')
    parser.add_argument('--course-checkpoints', type=Path, default=RESULTS / 'extension')
    parser.add_argument('--beauty-checkpoints', type=Path, default=RESULTS / 'beauty_benchmark')
    parser.add_argument('--linear-selection', type=Path, default=RESULTS / 'beauty_weighted' / 'selected_configs.json')
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    linear = load(args.linear_selection)
    runs = []
    for dataset in DATASETS:
        runs.extend(run_dataset(dataset, args, linear['regularization'], linear['user_exponent']))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    report = summarize(runs)
    write_csv(args.output / 'test_by_seed.csv', runs)
    write_csv(args.output / 'test_summary.csv', report)
    dump(args.output / 'summary.json', report)
    for row in report:
        if row['group'] == 'all':
            print(row['dataset'], row['method'], f'NDCG@10={row[METRIC+"_mean"]:.5f}', flush=True)


if __name__ == '__main__':
    main()
