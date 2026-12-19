"""Validate and evaluate a three-step random walk with a popularity penalty."""
import argparse
from collections import defaultdict
from pathlib import Path

from run_beauty_benchmark import Catalog
from run_extension import Data, ROOT, catalog_metrics, dump, load, np, torch
import scipy.sparse as sp


OUT = ROOT / 'results' / 'beauty_walk'
PENALTIES = (0.0, 0.25, 0.50, 0.75, 1.0)
NEIGHBORS = (100, 300)


def transitions(train):
    user_degree = np.asarray(train.sum(axis=1)).ravel().clip(min=1)
    item_degree = np.asarray(train.sum(axis=0)).ravel().clip(min=1)
    user_to_item = sp.diags(1 / user_degree) @ train
    item_to_item = sp.diags(1 / item_degree) @ train.T @ user_to_item
    item_to_item.setdiag(0)
    item_to_item.eliminate_zeros()
    return item_to_item.tocsr(), item_degree


def top_neighbors(similarities, degree, penalty, neighbors):
    graph = similarities.multiply(degree ** -penalty).tocsr()
    for start, stop in zip(graph.indptr[:-1], graph.indptr[1:]):
        if stop - start > neighbors:
            values = graph.data[start:stop]
            values[np.argpartition(values, -neighbors)[:-neighbors]] = 0
    graph.eliminate_zeros()
    return graph


def evaluate(catalog, phase, graph):
    totals, count = defaultdict(float), 0
    for ids, history, truth in catalog.batches_for(phase):
        interactions = catalog.data.ratings[ids, 1:]
        scores = torch.from_numpy((interactions @ graph).toarray())
        scores[history] = -torch.inf
        count += len(ids)
        for name, value in catalog_metrics(scores, truth).items():
            totals[name] += len(ids) * value
    return {key: value / count for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    data = Data('Beauty', torch.device('cpu'), 'Beauty_DirectAU')
    catalog = Catalog(data)
    transition, degree = transitions(data.ratings[:, 1:])
    path = args.output / 'selected_configs.json'
    if not path.is_file():
        trials = []
        for penalty in PENALTIES:
            for neighbors in NEIGHBORS:
                graph = top_neighbors(transition, degree, penalty, neighbors)
                metrics = evaluate(catalog, 'dev', graph)
                print('Beauty walk validation', penalty, neighbors, metrics['NDCG@10'], flush=True)
                trials.append({'penalty': penalty, 'neighbors': neighbors, 'metrics': metrics})
        selected = max(trials, key=lambda row: row['metrics']['NDCG@10'])
        dump(path, {'selected': selected, 'trials': trials})
    choice = load(path)['selected']
    graph = top_neighbors(transition, degree, choice['penalty'], choice['neighbors'])
    final = {'penalty': choice['penalty'], 'neighbors': choice['neighbors'],
             'test': evaluate(catalog, 'test', graph)}
    dump(args.output / 'summary.json', final)
    print('Beauty walk test', final, flush=True)


if __name__ == '__main__':
    main()
