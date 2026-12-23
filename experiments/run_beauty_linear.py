"""Beauty 上的 EASE、活跃度加权和分数融合。"""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import run_extension as ext
from run_beauty_benchmark import Catalog, OUT as BENCHMARK
from run_extension import (Data, FINAL_SEEDS, build_model, catalog_metrics, csr_tensor,
                           dump, load, np, torch, zscore)


OUT = ext.ROOT / 'runs' / 'manual' / 'beauty_linear'
REGULARIZATION = (20.0, 80.0, 200.0)
MIX = (0.0, 0.25, 0.50, 0.75, 0.90, 1.0)
WEIGHTED_OUT = OUT.parent / 'beauty_weighted'
USER_EXPONENTS = (-0.5, 0.5, 1.0)


@torch.no_grad()
def ease_weights(data, penalty, user_exponent=0.0):
    train = data.ratings[:, 1:]
    weighted = train
    # 只在拟合物品关联时给训练行加权。实际推荐仍用用户原始历史。
    if user_exponent:
        degree = np.asarray(train.sum(axis=1)).ravel().clip(min=1)
        weight = (degree / np.median(degree)) ** -user_exponent
        weighted = train.multiply(weight[:, None]).tocsr()
    gram = torch.from_numpy((train.T @ weighted).toarray()).to(data.device)
    gram.diagonal().add_(penalty)
    chol = torch.linalg.cholesky(gram)
    del gram
    precision = torch.cholesky_inverse(chol)
    del chol
    # B_ij = -P_ij/P_jj for i != j, B_jj = 0 (Steck 2019 Eq. 5).
    denominator = precision.diagonal().clone().neg()
    precision.div_(denominator)
    precision.diagonal().zero_()
    return precision


@torch.no_grad()
def evaluate(catalog, phase, weights, embedding=None, fractions=(1.0,)):
    data = catalog.data
    totals = {amount: defaultdict(float) for amount in fractions}
    size = 0
    for ids, history, truth in catalog.batches_for(phase):
        positive_history = data.ratings[ids, 1:].tocsr()
        linear = torch.sparse.mm(csr_tensor(positive_history, data.device), weights)
        neural = zscore(embedding[0][ids] @ embedding[1][1:].T) if embedding is not None else None
        size += len(ids)
        for fraction in fractions:
            if fraction == 1.0:
                scores = linear.clone()
            elif fraction == 0.0:
                scores = neural.clone()
            else:
                scores = (1.0 - fraction) * neural + fraction * zscore(linear)
            scores[history] = -torch.inf
            for metric, value in catalog_metrics(scores, truth).items():
                totals[fraction][metric] += len(ids) * value
    return {fraction: {metric: value / size for metric, value in totals[fraction].items()}
            for fraction in fractions}


@torch.no_grad()
def model_embeddings(data, config_id, seed):
    ext.OUT = BENCHMARK
    model, _ = build_model(data, config_id, seed)
    model.load_model()
    return ext.encode_all(model)


def compare_weighted(catalog, penalty, output):
    path = output / 'selected_configs.json'
    if path.is_file():
        config = load(path)
    else:
        trials = {}
        for exponent in USER_EXPONENTS:
            weights = ease_weights(catalog.data, penalty, exponent)
            trials[exponent] = evaluate(catalog, 'dev', weights)[1.0]
            print('Beauty weighted EASE validation', exponent, trials[exponent]['NDCG@10'], flush=True)
            del weights
        choice = max(USER_EXPONENTS, key=lambda exponent: trials[exponent]['NDCG@10'])
        config = {'regularization': penalty, 'user_exponent': choice, 'validation': trials}
        dump(path, config)
    exponent = config['user_exponent']
    weights = ease_weights(catalog.data, config['regularization'], exponent)
    result = {'regularization': config['regularization'], 'user_exponent': exponent,
              'test': evaluate(catalog, 'test', weights)[1.0]}
    dump(output / 'summary.json', result)
    print('Beauty weighted EASE test', result, flush=True)


def fuse_weighted_with_nclg(catalog, output):
    config_id = load(BENCHMARK / 'selected_configs.json')['nCLG']['config_id']
    weighted = load(output / 'summary.json')
    weights = ease_weights(catalog.data, weighted['regularization'], weighted['user_exponent'])
    path = output / 'fusion_config.json'
    if path.is_file():
        config = load(path)
        if config['nclg_config'] != config_id:
            raise ValueError('Weighted fusion has been locked for another nCLG training configuration.')
    else:
        vectors = model_embeddings(catalog.data, config_id, FINAL_SEEDS[0])
        trials = evaluate(catalog, 'dev', weights, vectors, MIX)
        selected = max(MIX[1:-1], key=lambda fraction: trials[fraction]['NDCG@10'])
        config = {'nclg_config': config_id, 'linear_weight': selected, 'validation': trials}
        dump(path, config)
    selected = config['linear_weight']
    runs = []
    for seed in FINAL_SEEDS:
        vectors = model_embeddings(catalog.data, config_id, seed)
        result = evaluate(catalog, 'test', weights, vectors, (selected,))[selected]
        runs.append({'seed': seed, **result})
    aggregate = {key + '_' + label: fn([r[key] for r in runs]) for key in weighted['test']
                 for label, fn in (('mean', mean), ('sd', stdev))}
    weighted.update({'fusion': aggregate, 'fusion_runs': runs, 'linear_weight': selected, 'nclg_config': config_id})
    dump(output / 'summary.json', weighted)
    print('Beauty nCLG + weighted EASE test', aggregate, flush=True)


def main():
    global OUT, BENCHMARK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', action='store_true', help='Fit and validate EASE without reading any test scores.')
    parser.add_argument('--tune-only', action='store_true', help='Lock fusion settings on validation and stop.')
    parser.add_argument('--degree-weighted', action='store_true', help='Compare user-degree-weighted EASE separately.')
    parser.add_argument('--fuse-nclg', action='store_true', help='Also mix the weighted model with the locked nCLG.')
    parser.add_argument('--benchmark', type=Path, default=BENCHMARK)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--weighted-output', type=Path, default=WEIGHTED_OUT)
    args = parser.parse_args()
    OUT, BENCHMARK = args.output.resolve(), args.benchmark.resolve()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    data = Data('Beauty', torch.device('cuda' if torch.cuda.is_available() else 'cpu'), 'Beauty_DirectAU')
    catalog = Catalog(data)
    last_fit = {}

    def validation(penalty, get_weights):
        path = OUT / f'ease-validation-{int(penalty)}.json'
        if not path.is_file():
            score = evaluate(catalog, 'dev', get_weights(penalty))[1.0]
            dump(path, score)
        return load(path)

    def get_weights(penalty):
        if penalty not in last_fit:
            last_fit.clear()
            last_fit[penalty] = ease_weights(data, penalty)
        return last_fit[penalty]

    ease_scores = {penalty: validation(penalty, get_weights) for penalty in REGULARIZATION}
    print('Beauty EASE validation NDCG@10', {key: val['NDCG@10'] for key, val in ease_scores.items()}, flush=True)
    if args.degree_weighted:
        penalty = max(REGULARIZATION, key=lambda key: ease_scores[key]['NDCG@10'])
        last_fit.clear()
        weighted_output = args.weighted_output.resolve()
        if not (weighted_output / 'summary.json').is_file():
            compare_weighted(catalog, penalty, weighted_output)
        if args.fuse_nclg:
            fuse_weighted_with_nclg(catalog, weighted_output)
        return
    if args.pilot:
        return

    lock = OUT / 'selected_configs.json'
    fixed = load(BENCHMARK / 'selected_configs.json')['HybridCF']['config_id']
    if lock.is_file():
        choice = load(lock)
        if fixed != choice['hybrid_config']:
            raise ValueError('Fusion has been locked for another HybridCF training configuration.')
        strength = (choice['fusion_reg'], choice['fusion_linear_weight'])
        ease = choice['linear_reg']
    else:
        emb = model_embeddings(data, fixed, FINAL_SEEDS[0])
        pilot = {penalty: evaluate(catalog, 'dev', get_weights(penalty), emb, MIX) for penalty in REGULARIZATION}
        del emb
        strength = max(((reg, fraction) for reg in REGULARIZATION for fraction in MIX[1:-1]),
                       key=lambda key: pilot[key[0]][key[1]]['NDCG@10'])
        ease = max(REGULARIZATION, key=lambda key: ease_scores[key]['NDCG@10'])
        dump(lock, {'hybrid_config': fixed, 'linear_reg': ease, 'fusion_reg': strength[0],
                    'fusion_linear_weight': strength[1], 'validation': pilot})
        print('Beauty fusion validation NDCG@10', pilot[strength[0]][strength[1]]['NDCG@10'],
              f'(regularization={strength[0]}, mix={strength[1]})', flush=True)
    if args.tune_only:
        return
    ease_test = evaluate(catalog, 'test', get_weights(ease))[1.0]
    runs = []
    for seed in FINAL_SEEDS:
        emb = model_embeddings(data, fixed, seed)
        result = evaluate(catalog, 'test', get_weights(strength[0]), emb, (strength[1],))[strength[1]]
        runs.append({'seed': seed, **result})
        del emb
    metrics = {key + '_' + label: fn([r[key] for r in runs]) for key in ease_test
               for label, fn in (('mean', mean), ('sd', stdev))}
    summary = {'ease': ease_test, 'fusion': metrics, 'fusion_runs': runs, 'linear_reg': ease,
               'fusion_reg': strength[0], 'fusion_linear_weight': strength[1], 'hybrid_config': fixed}
    dump(OUT / 'summary.json', summary)
    print('Beauty EASE TEST', ease_test, 'HybridCF-EASE TEST', metrics, flush=True)


if __name__ == '__main__':
    main()
