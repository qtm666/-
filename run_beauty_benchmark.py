"""Paper-style full-catalog experiment on a reconstructed Beauty split."""
from collections import defaultdict
import argparse
import logging
from pathlib import Path
from statistics import mean, stdev

import run_extension as ext
from run_extension import (Data, FINAL_SEEDS, FAMILIES, TrialRunner, build_model, catalog_metrics,
                           dump, encode_all, load, np, spectrum, torch, write_csv, zscore)
import torch.nn.functional as F


OUT = ext.ROOT / 'results' / 'beauty_benchmark'
CONFIGS = ('lightgcn', 'directau-03', 'nclg-001', 'nclg-005', 'nclg-010', 'hybrid-002')
SCORERS = ('dot', 'cosine', 'dot+cooc0.25', 'dot+cooc0.75', 'cos+cooc0.25', 'cos+cooc0.75')
BATCH = 512


class Catalog:
    def __init__(self, data):
        self.data = data
        self.batches = {}
        self.cooc = {}

    def batches_for(self, phase):
        if phase not in self.batches:
            frame = self.data.corpus.data_df[phase]
            groups = frame.groupby('user_id').item_id.agg(list).to_dict()
            dev = (self.data.corpus.data_df['dev'].groupby('user_id').item_id.agg(list).to_dict()
                   if phase == 'test' else {})
            users = np.array(sorted(groups))
            batches = []
            for offset in range(0, len(users), BATCH):
                ids = users[offset:offset+BATCH]
                train = self.data.ratings[ids, 1:].tocoo()
                hrow, hcol = train.row.tolist(), train.col.tolist()
                truth = np.zeros(train.shape, dtype=np.bool_)
                for row, user in enumerate(ids):
                    relevant = np.asarray(groups[user]) - 1
                    truth[row, relevant] = True
                    heldout_dev = dev.get(user, ())
                    hrow.extend([row] * len(heldout_dev))
                    hcol.extend(iid-1 for iid in heldout_dev)
                history = tuple(torch.as_tensor(x, device=self.data.device) for x in (hrow, hcol))
                if truth[hrow, hcol].any():
                    raise ValueError('Observed history intersects with holdout targets.')
                batches.append((ids, history, torch.from_numpy(truth).to(self.data.device)))
            self.batches[phase] = batches
        return self.batches[phase]

    @torch.no_grad()
    def score(self, model, phase, scorers):
        model.eval()
        users, items = encode_all(model)
        items = items[1:]
        cos_items = F.normalize(items) if any(ext.SCORERS[s].cosine for s in scorers) else None
        totals = {s: defaultdict(float) for s in scorers}
        count = 0
        for i, (ids, history, truth) in enumerate(self.batches_for(phase)):
            vectors = users[ids]
            all_dot = vectors @ items.T
            all_cos = F.normalize(vectors) @ cos_items.T if cos_items is not None else None
            count += len(ids)
            for s in scorers:
                spec = ext.SCORERS[s]
                scores = all_cos if spec.cosine else all_dot
                if spec.prior:
                    key = (phase, i)
                    if key not in self.cooc:
                        self.cooc[key] = self.data.cooc_scores(ids)
                    scores = torch.add(zscore(scores), self.cooc[key], alpha=spec.strength)
                else:
                    scores = scores.clone()
                scores[history] = -torch.inf
                result = catalog_metrics(scores, truth)
                for key, value in result.items():
                    totals[s][key] += len(ids) * value
        return {s: {key: value/count for key, value in table.items()} for s, table in totals.items()}


class FullRunner(TrialRunner):
    def __init__(self, args, catalog):
        super().__init__(args)
        self.catalog = catalog

    def evaluate(self, dataset, topks, metrics):
        result = self.catalog.score(dataset.model, dataset.phase, ('dot',))['dot']
        if self.history and dataset.phase == 'dev':
            self.history[-1].update({'dev_' + key: value for key, value in result.items()})
        return result


def fit(data, catalog, key, seed):
    model, args = build_model(data, key, seed)
    record = ext.run_dir(data, key, seed) / 'validation.json'
    if record.is_file():
        model.load_model()
        return model, load(record)
    record.parent.mkdir(parents=True, exist_ok=True)
    logging.info('Beauty %s seed=%s', key, seed)
    args.epoch, args.early_stop = (65 if ext.CONFIGS[key].family in ('LightGCN', 'DirectAU', 'HybridCF') else 45), 8
    args.metric = 'NDCG,Recall,HR'
    runner = FullRunner(args, catalog)
    runner.train({key: model.Dataset(model, data.corpus, key) for key in ('train', 'dev')})
    result = {'history': runner.history, 'scores': catalog.score(model, 'dev', SCORERS)}
    dump(record, result)
    return model, result


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    OUT = parser.parse_args().output.resolve()
    ext.OUT = OUT
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    torch.set_num_threads(min(4, torch.get_num_threads()))
    data = Data('Beauty', torch.device('cuda' if torch.cuda.is_available() else 'cpu'), 'Beauty_DirectAU')
    catalog = Catalog(data)
    trials, choices = {}, {}
    for key in CONFIGS:
        model, trial = fit(data, catalog, key, FINAL_SEEDS[0])
        trials[key] = trial['scores']
        del model
    for family in FAMILIES:
        options = [k for k in CONFIGS if ext.CONFIGS[k].family == family]
        key = max(options, key=lambda k: trials[k]['dot']['NDCG@10'])
        scorer = max(SCORERS, key=lambda s: trials[key][s]['NDCG@10'])
        choices[family] = {'config_id': key, 'scorer': scorer, 'validation': trials[key]}
    dump(OUT / 'selected_configs.json', choices)
    summary, detail = [], []
    for family, choice in choices.items():
        key, scorer = choice['config_id'], choice['scorer']
        evaluated = []
        for seed in FINAL_SEEDS:
            path = ext.run_dir(data, key, seed) / 'evaluation.json'
            if path.is_file():
                row = load(path)
            else:
                model, _ = fit(data, catalog, key, seed)
                row = {'seed': seed, 'test': catalog.score(model, 'test', tuple(dict.fromkeys(('dot', scorer)))),
                       'spectrum': spectrum(model, data.corpus)}
                dump(path, row)
                logging.info('Beauty TEST %s seed=%s dot=%.4f selected(%s)=%.4f', family, seed,
                             row['test']['dot']['NDCG@10'], scorer, row['test'][scorer]['NDCG@10'])
                del model
            evaluated.append(row)
        for track, label in [('dot', 'dot'), ('selected', scorer)]:
            prefix = {'family': family, 'config_id': key, 'track': track, 'scorer': label}
            metrics = {key: [r['test'][label][key] for r in evaluated] for key in evaluated[0]['test'][label]}
            summary.append({**prefix, **{key + tag: func(values) for key, values in metrics.items()
                                        for tag, func in (('_mean', mean), ('_sd', stdev))}})
            detail.extend({**prefix, 'seed': row['seed'], **row['test'][label]} for row in evaluated)
    write_csv(OUT / 'test_summary.csv', summary)
    write_csv(OUT / 'test_by_seed.csv', detail)
    dump(OUT / 'summary.json', summary)


if __name__ == '__main__':
    main()
