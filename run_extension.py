"""Validation-only tuning, locked three-seed evaluation, and full-catalog ranking."""
import argparse
import csv
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from statistics import mean, stdev

from run_experiments import (BaseReader, BaseRunner, DATASETS, DirectAU, FRAMEWORK,
                             LightGCN, NCLG, ROOT, StudyRunner, encode_all, np,
                             spectrum, torch, utils)
import scipy.sparse as sp
import torch.nn.functional as F
from models.general.HybridCF import HybridCF
from models.general.NCLG import threshold_graphs


OUT = ROOT / 'results' / 'extension'
PILOT_SEED = 17
FINAL_SEEDS = (17, 29, 43)
TOPKS = (10, 20)
SELECTION_METRIC = 'NDCG@10'


@dataclass(frozen=True)
class Config:
    family: str
    epochs: int
    alpha: float = 0.1
    auxiliary: float = 0.0
    gamma: float = 0.3


CONFIGS = {
    'lightgcn': Config('LightGCN', 28),
    'directau-03': Config('DirectAU', 28),
    'directau-10': Config('DirectAU', 28, gamma=1.0),
    'nclg-001': Config('nCLG', 20, alpha=0.01),
    'nclg-005': Config('nCLG', 20, alpha=0.05),
    'nclg-010': Config('nCLG', 20),
    'hybrid-002': Config('HybridCF', 28, alpha=0.05, auxiliary=0.02),
    'hybrid-010': Config('HybridCF', 28, alpha=0.05, auxiliary=0.10),
}
FAMILIES = {'LightGCN': LightGCN, 'DirectAU': DirectAU, 'nCLG': NCLG, 'HybridCF': HybridCF}


@dataclass(frozen=True)
class Score:
    cosine: bool = False
    prior: str = ''
    strength: float = 0.0


SCORERS = {
    'dot': Score(),
    'cosine': Score(cosine=True),
    'dot+pop0.15': Score(prior='pop', strength=0.15),
    'dot+pop0.40': Score(prior='pop', strength=0.40),
    'dot+cooc0.25': Score(prior='cooc', strength=0.25),
    'dot+cooc0.75': Score(prior='cooc', strength=0.75),
    'cos+cooc0.25': Score(cosine=True, prior='cooc', strength=0.25),
    'cos+cooc0.75': Score(cosine=True, prior='cooc', strength=0.75),
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix('.tmp')
    staging.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    staging.replace(path)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def zscore(values):
    return (values - values.mean(dim=-1, keepdim=True)) / values.std(
        dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)


def csr_tensor(matrix, device):
    return torch.sparse_csr_tensor(torch.from_numpy(matrix.indptr), torch.from_numpy(matrix.indices),
                                   torch.from_numpy(matrix.data), size=matrix.shape, device=device)


class Data:
    def __init__(self, name, device, folder=None):
        self.name, self.device = name, device
        dataset = DATASETS[name] if folder is None else folder
        self.corpus = BaseReader(argparse.Namespace(dataset=dataset, path=str(FRAMEWORK / 'data'), sep='\t'))
        train = self.corpus.data_df['train']
        self.ratings = sp.csr_matrix((np.ones(len(train), dtype=np.float32),
                                      (train.user_id.to_numpy(), train.item_id.to_numpy())),
                                     shape=(self.corpus.n_users, self.corpus.n_items))
        self.ratings.data.fill(1)
        self.ratings.sort_indices()
        graph = sp.bmat([[None, self.ratings], [self.ratings.T, None]], format='csr', dtype=np.float32)
        degree = np.asarray(graph.sum(axis=1)).ravel().clip(min=1)
        inv_degree = sp.diags(1 / np.sqrt(degree))
        self.train_graph = (inv_degree @ graph @ inv_degree).tocsr()
        self.freq = np.asarray(self.ratings.sum(axis=0)).ravel()
        self.popularity = zscore(torch.from_numpy(np.log1p(self.freq[1:])).to(device))
        catalog = np.zeros(self.corpus.n_items - 1, dtype=np.bool_)
        catalog[self.corpus.all_df.item_id.unique() - 1] = True
        self.catalog_mask = torch.from_numpy(catalog).to(device)
        self.ncl_graph = None
        self.item_similarity = None
        self.scoring_cache = {}

    def setup_ncl(self):
        if self.ncl_graph is None:
            self.ncl_graph = [x.to(self.device) for x in threshold_graphs(self.corpus, eta=2)]
        return self.ncl_graph

    def cooc_scores(self, users):
        if self.item_similarity is None:
            cooc = (self.ratings.T @ self.ratings).toarray()
            np.fill_diagonal(cooc, 0)
            freq = np.sqrt(np.maximum(self.freq, 1))
            # Cosine association of item columns with low-support shrinkage.
            cooc *= cooc / (cooc + 10)
            cooc /= freq[:, None]
            cooc /= freq[None, :]
            self.item_similarity = torch.from_numpy(cooc[:, 1:].copy()).to(self.device)
        history = self.ratings[users].tocsr()
        return zscore(torch.sparse.mm(csr_tensor(history, self.device), self.item_similarity))

    def get_scoring_data(self, phase, use_cooc, full=False):
        if phase not in self.scoring_cache:
            frame = self.corpus.data_df[phase]
            ids, inverse = np.unique(frame.user_id.to_numpy(), return_inverse=True)
            # IDs are converted from ReChorus's one-based catalog to matrix columns.
            targets = frame.item_id.to_numpy() - 1
            candidates = np.column_stack((targets, np.asarray(frame.neg_items.to_list()) - 1))
            self.scoring_cache[phase] = {
                'ids': ids, 'rows': torch.from_numpy(inverse).to(self.device),
                'candidate_items': torch.from_numpy(candidates).to(self.device),
                'observed': targets,
            }
        cache = self.scoring_cache[phase]
        if use_cooc and 'cooc' not in cache:
            cache['cooc'] = torch.cat([self.cooc_scores(u) for u in np.array_split(cache['ids'],
                                      max(1, (len(cache['ids']) + 511) // 512))])
        if full and 'ground_truth' not in cache:
            ids = cache['ids']
            mapping = {int(uid): row for row, uid in enumerate(ids)}
            history = self.ratings[ids, 1:].tocoo()
            hrow, hcol = history.row.tolist(), history.col.tolist()
            if phase == 'test':
                for uid, iid in zip(self.corpus.data_df['dev'].user_id, self.corpus.data_df['dev'].item_id):
                    if uid in mapping:
                        hrow.append(mapping[uid])
                        hcol.append(iid - 1)
            truth = np.zeros((len(ids), self.corpus.n_items - 1), dtype=np.bool_)
            truth[cache['rows'].cpu().numpy(), cache['observed']] = True
            if truth[hrow, hcol].any():
                raise ValueError('Observed history contains a held-out relevant item.')
            cache['history'] = tuple(torch.as_tensor(a, device=self.device) for a in (hrow, hcol))
            cache['ground_truth'] = torch.from_numpy(truth).to(self.device)
        return cache


def catalog_metrics(scores, relevance):
    total = relevance.sum(dim=1)
    top_items = scores.topk(max(TOPKS), dim=1).indices
    hits = relevance.gather(1, top_items)
    discounts = torch.log2(torch.arange(2, 2 + max(TOPKS), device=scores.device)).reciprocal()
    results = {}
    for k in TOPKS:
        count = hits[:, :k].sum(dim=1)
        dcg = (hits[:, :k] * discounts[:k]).sum(dim=1)
        ideal = discounts.cumsum(0)[total.clamp(max=k) - 1]
        results[f'HR@{k}'] = count.gt(0).float().mean().item()
        results[f'Recall@{k}'] = (count / total).mean().item()
        results[f'NDCG@{k}'] = (dcg / ideal).mean().item()
    return results


@torch.no_grad()
def evaluate_scorers(model, data, phase, names, full=False):
    model.eval()
    cache = data.get_scoring_data(phase, any(SCORERS[name].prior == 'cooc' for name in names), full=full)
    ids = cache['ids']
    users, items = encode_all(model)
    users, items = users[ids], items[1:]
    results = {}
    for cosine in (False, True):
        current = [name for name in names if SCORERS[name].cosine == cosine]
        if not current:
            continue
        left, right = (F.normalize(users), F.normalize(items)) if cosine else (users, items)
        raw_scores = left @ right.T
        scaled = zscore(raw_scores) if any(SCORERS[name].prior for name in current) else None
        for name in current:
            spec = SCORERS[name]
            if spec.prior:
                prior = data.popularity if spec.prior == 'pop' else cache['cooc']
                scores = torch.add(scaled, prior, alpha=spec.strength)
            else:
                scores = raw_scores
            sample = scores[cache['rows'][:, None], cache['candidate_items']].cpu().numpy()
            result = {'sample': BaseRunner.evaluate_method(sample, TOPKS, ('NDCG', 'HR'))}
            if full:
                eligible = scores.clone()
                eligible[:, ~data.catalog_mask] = -torch.inf
                eligible[cache['history']] = -torch.inf
                result['full'] = catalog_metrics(eligible, cache['ground_truth'])
            results[name] = result
    return results


class TrialRunner(StudyRunner):
    def __init__(self, args):
        super().__init__(args)
        self.batch_rng = torch.Generator(device=args.device).manual_seed(args.random_seed + 501)

    def eval_termination(self, criterion):
        best_epoch = max(range(len(criterion)), key=lambda index: (criterion[index], index))
        return len(criterion) - 1 - best_epoch >= self.early_stop


def run_dir(data, config_id, seed):
    return OUT / 'runs' / data.name / config_id / f'seed_{seed}'


def build_model(data, config_id, seed):
    config = CONFIGS[config_id]
    model_type = FAMILIES[config.family]
    parser = argparse.ArgumentParser()
    args = model_type.parse_model_args(BaseRunner.parse_runner_args(parser)).parse_args([])
    args.device, args.random_seed = data.device, seed
    args.train, args.buffer, args.num_workers, args.check_epoch, args.test_epoch = 1, 0, 0, 0, -1
    args.epoch, args.early_stop, args.batch_size = config.epochs, 6, 2048
    args.emb_size, args.n_layers, args.l2, args.num_neg = 64, 2, 1e-6, 1
    args.gamma, args.alpha, args.aux_weight = config.gamma, config.alpha, config.auxiliary
    args.topk, args.main_metric = '10,20', SELECTION_METRIC
    args.normalized_train_graph = data.train_graph
    if config.family in ('nCLG', 'HybridCF'):
        args.cooccurrence_graphs = data.setup_ncl()
    path = run_dir(data, config_id, seed)
    args.log_file, args.model_path = str(path / 'train.log'), str(path / 'best.pt')
    utils.init_seed(seed)
    model = model_type(args, data.corpus).to(data.device)
    if isinstance(model, LightGCN) and data.device.type == 'cuda':
        model.encoder.sparse_norm_adj = model.encoder.sparse_norm_adj.to_sparse_csr()
    return model, args


def train(model, args, data, config_id, seed):
    path = run_dir(data, config_id, seed)
    validation_file = path / 'validation.json'
    if validation_file.is_file():
        model.load_model()
        return load(validation_file)
    path.mkdir(parents=True, exist_ok=True)
    log = logging.FileHandler(args.log_file, mode='w', encoding='utf-8')
    log.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logging.getLogger().addHandler(log)
    try:
        logging.info('RUN %s %s seed=%s', data.name, config_id, seed)
        splits = {part: model.Dataset(model, data.corpus, part) for part in ('train', 'dev')}
        runner = TrialRunner(args)
        runner.train(splits)
        history = runner.history
        best = max(history, key=lambda row: (row['dev_NDCG@10'], row['epoch']))
        validation = {'dataset': data.name, 'config_id': config_id, 'seed': seed,
                      'history': history, 'best_epoch': best['epoch'],
                      'scores': evaluate_scorers(model, data, 'dev', SCORERS)}
        dump(validation_file, validation)
        return validation
    finally:
        logging.getLogger().removeHandler(log)
        log.close()


def run_pilot(data):
    trials = {}
    for config_id in CONFIGS:
        model, args = build_model(data, config_id, PILOT_SEED)
        trials[config_id] = train(model, args, data, config_id, PILOT_SEED)
        del model, args
    return trials


def choose(trials):
    """Select training on validation dot scores, then choose a scoring rule."""
    best = {}
    for family in FAMILIES:
        candidates = [key for key in trials if CONFIGS[key].family == family]
        key = max(candidates, key=lambda c: trials[c]['scores']['dot']['sample'][SELECTION_METRIC])
        scores = trials[key]['scores']
        scorer = max(SCORERS, key=lambda name: scores[name]['sample'][SELECTION_METRIC])
        best[family] = {'config_id': key, 'scorer': scorer,
                        'dev_dot': scores['dot']['sample'][SELECTION_METRIC],
                        'dev_selected': scores[scorer]['sample'][SELECTION_METRIC]}
    return best


def run_final(data, selected):
    # Also evaluate the original method on the same split and full-catalog protocol.
    settings = [(family, spec['config_id'], spec['scorer']) for family, spec in selected.items()]
    for family, key, selection in settings:
        for seed in FINAL_SEEDS:
            path = run_dir(data, key, seed)
            result_file = path / 'evaluation.json'
            scorers = tuple(dict.fromkeys(('dot', selection)))
            if result_file.exists() and set(load(result_file)['test']) == set(scorers):
                continue
            model, args = build_model(data, key, seed)
            run = train(model, args, data, key, seed)
            result = {'dataset': data.name, 'family': family, 'config_id': key, 'seed': seed,
                      'best_epoch': run['best_epoch'], 'selected_scorer': selection,
                      'test': evaluate_scorers(model, data, 'test', scorers, full=True),
                      'spectrum': spectrum(model, data.corpus)}
            dump(result_file, result)
            logging.info('FINAL %s %s seed=%s dot=%.4f selected=%.4f', data.name, family, seed,
                         result['test']['dot']['sample'][SELECTION_METRIC],
                         result['test'][selection]['sample'][SELECTION_METRIC])
            del model, args


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(selection):
    pilots, summary, per_seed = [], [], []
    for dataset, specs in selection.items():
        for key, config in CONFIGS.items():
            data = load(OUT / 'runs' / dataset / key / f'seed_{PILOT_SEED}' / 'validation.json')
            for name, by_protocol in data['scores'].items():
                pilots.append({'dataset': dataset, 'family': config.family, 'config_id': key, 'scorer': name,
                              'best_epoch': data['best_epoch'], 'dev_NDCG@10': by_protocol['sample'][SELECTION_METRIC]})
        for family, spec in specs.items():
            key = spec['config_id']
            results = [load(OUT / 'runs' / dataset / key / f'seed_{seed}' / 'evaluation.json') for seed in FINAL_SEEDS]
            for track, scorer in [('dot', 'dot'), ('selected', spec['scorer'])]:
                test = [run['test'][scorer] for run in results]
                metrics = {f'{protocol}_{metric}': [t[protocol][metric] for t in test]
                           for protocol in ('sample', 'full') for metric in test[0][protocol]}
                metrics['item_effective_rank'] = [run['spectrum']['item']['effective_rank'] for run in results]
                metrics['item_total_variance'] = [sum(run['spectrum']['item']['eigenvalues']) for run in results]
                group = {'dataset': dataset, 'family': family, 'config_id': key, 'track': track, 'scorer': scorer}
                summary.append({**group, **{k + suffix: func(v) for k, v in metrics.items()
                                          for suffix, func in (('_mean', mean), ('_sd', stdev))}})
                for i, seed in enumerate(FINAL_SEEDS):
                    per_seed.append({**group, 'seed': seed, 'best_epoch': results[i]['best_epoch'],
                                     **{k: v[i] for k, v in metrics.items()}})
    write_csv(OUT / 'validation_trials.csv', pilots)
    write_csv(OUT / 'test_summary.csv', summary)
    write_csv(OUT / 'test_by_seed.csv', per_seed)
    dump(OUT / 'summary.json', summary)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--datasets', nargs='+', default=list(DATASETS), choices=DATASETS)
    args = parser.parse_args()
    OUT = args.output.resolve()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    lock_path = OUT / 'selected_configs.json'
    locked = load(lock_path) if lock_path.exists() else {}
    for name in args.datasets:
        data = Data(name, torch.device(args.device))
        if name not in locked:
            locked[name] = choose(run_pilot(data))
            dump(lock_path, locked)
        logging.info('LOCKED %s %s', name, locked[name])
        run_final(data, locked[name])
        summarize({name: locked[name] for name in args.datasets if name in locked and
                   all((OUT / 'runs' / name / spec['config_id'] / f'seed_{seed}' / 'evaluation.json').is_file()
                       for spec in locked[name].values() for seed in FINAL_SEEDS)})
        del data
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
