"""Train ReChorus models and save the experiment metrics, logs and spectra."""
import argparse
import copy
import csv
import json
import logging
import os
from pathlib import Path
import sys
import time

# Optional for a CUDA conda environment that gets its scientific packages from
# a separate compatible conda prefix. A normal single environment needs no flag.
import torch

if os.environ.get('RECHORUS_DEPS_PREFIX'):
    prefix = Path(os.environ['RECHORUS_DEPS_PREFIX'])
    dll_handle = os.add_dll_directory(str(prefix / 'Library' / 'bin')) if os.name == 'nt' else None
    sys.path.append(str(prefix / 'Lib' / 'site-packages' if os.name == 'nt' else prefix))

import numpy as np
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
FRAMEWORK = ROOT / 'ReChorus-master'
sys.path.insert(0, str(FRAMEWORK / 'src'))

from helpers.BaseReader import BaseReader
from helpers.BaseRunner import BaseRunner
from models.general.DirectAU import DirectAU
from models.general.LightGCN import LightGCN
from models.general.NCLG import NCLG
from utils import utils

DATASETS = {'Grocery': 'Grocery_and_Gourmet_Food', 'MovieLens-1M': 'MovieLens_1M/ML_1MTOPK'}
MODELS = {'LightGCN': LightGCN, 'DirectAU': DirectAU, 'nCLG': NCLG, 'Alignment-only': NCLG}


def encode_all(model):
    if isinstance(model, LightGCN):
        return model.encoder.encode_all()
    return model.u_embeddings.weight, model.i_embeddings.weight


class StudyRunner(BaseRunner):
    """Retains ReChorus evaluation, model interfaces and best-checkpoint loop."""

    def __init__(self, args):
        super().__init__(args)
        self.batches = {}
        self.train_pairs = None
        self.train_mask = None
        self.history = []
        self.batch_rng = None

    def fit(self, dataset, epoch=-1):
        model = dataset.model
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        if self.train_pairs is None:
            self.train_pairs = tuple(torch.as_tensor(dataset.data[key], device=model.device)
                                     for key in ('user_id', 'item_id'))
            if type(model) is LightGCN or getattr(model, 'needs_training_negatives', False):
                self.train_mask = torch.zeros((model.user_num, model.item_num), dtype=torch.bool, device=model.device)
                self.train_mask[self.train_pairs] = True

        model.train()
        users, items = self.train_pairs
        order = torch.randperm(len(users), device=model.device, generator=self.batch_rng)
        total = torch.zeros((), device=model.device)
        for indices in order.split(self.batch_size):
            user_ids, positives = users[indices], items[indices]
            item_ids = positives[:, None]
            if self.train_mask is not None:
                # Same uniform one-negative policy as GeneralModel.Dataset, batched on device.
                negatives = torch.randint(1, model.item_num, (len(positives), model.num_neg), device=model.device)
                bad = self.train_mask[user_ids[:, None], negatives]
                while bad.any():
                    negatives[bad] = torch.randint(1, model.item_num, negatives[bad].shape, device=model.device)
                    bad = self.train_mask[user_ids[:, None], negatives]
                item_ids = torch.cat((item_ids, negatives), dim=1)
            elif len(indices) == 1 and isinstance(model, DirectAU):
                continue  # Pairwise uniformity requires two rows.

            model.optimizer.zero_grad(set_to_none=True)
            output = model({'user_id': user_ids, 'item_id': item_ids, 'batch_size': len(indices), 'phase': 'train'})
            loss = model.loss(output)
            loss.backward()
            model.optimizer.step()
            total += loss.detach() * len(indices)
        average = float(total.item() / len(users))
        if not np.isfinite(average):
            raise FloatingPointError(f'Non-finite loss in epoch {epoch}.')
        self.history.append({'epoch': epoch, 'loss': average})
        return average

    @torch.no_grad()
    def predict(self, dataset, save_prediction=False):
        model = dataset.model
        model.eval()
        if dataset.phase not in self.batches:
            users = torch.as_tensor(dataset.data['user_id'], device=model.device)
            targets = np.asarray(dataset.data['item_id'])[:, None]
            negatives = np.asarray(dataset.data['neg_items'], dtype=np.int64)
            if negatives.ndim != 2 or negatives.shape[1] != 99:
                raise ValueError('Expected 99 fixed negative candidates per evaluation interaction.')
            candidates = torch.as_tensor(np.concatenate((targets, negatives), axis=1), device=model.device)
            self.batches[dataset.phase] = users, candidates
        users, candidates = self.batches[dataset.phase]
        user_vecs, item_vecs = encode_all(model)
        scores = []
        for start in range(0, len(users), self.eval_batch_size):
            stop = start + self.eval_batch_size
            user_rows = user_vecs[users[start:stop], None, :]
            item_rows = item_vecs[candidates[start:stop]]
            scores.append((user_rows * item_rows).sum(-1).cpu().numpy())
        return np.concatenate(scores)

    def evaluate(self, dataset, topks, metrics):
        result = super().evaluate(dataset, topks, metrics)
        if dataset.phase == 'dev' and self.history:
            self.history[-1].update({f'dev_{metric}': value for metric, value in result.items()})
        return result


@torch.no_grad()
def spectrum(model, corpus):
    model.eval()
    user_vecs, item_vecs = encode_all(model)
    result = {}
    for kind, vecs in [('user', user_vecs), ('item', item_vecs)]:
        valid = np.unique(corpus.data_df['train'][f'{kind}_id'])
        values = F.normalize(vecs[valid]).cpu().numpy().astype(np.float64)
        values -= values.mean(axis=0)
        covariance = values.T @ values / len(values)
        eigenvalues = np.maximum(np.linalg.eigvalsh(covariance)[::-1], 0)
        p = eigenvalues[eigenvalues > 0] / eigenvalues.sum()
        result[kind] = {'effective_rank': float(np.exp(-(p * np.log(p)).sum())),
                        'eigenvalues': eigenvalues.tolist()}
    return result


def run_config(settings, corpus, dataset_name, model_name, seed):
    model_type = MODELS[model_name]
    path = settings.output / 'runs' / dataset_name / model_name / f'seed_{seed}'
    path.mkdir(parents=True, exist_ok=True)
    if (path / 'result.json').is_file() and not settings.rerun:
        return json.loads((path / 'result.json').read_text(encoding='utf-8'))

    parser = argparse.ArgumentParser()
    args = model_type.parse_model_args(BaseRunner.parse_runner_args(parser)).parse_args([])
    args.train, args.random_seed, args.device = 1, seed, torch.device(settings.device)
    args.buffer, args.num_workers = 0, 0
    args.epoch, args.early_stop, args.batch_size = settings.epochs, settings.patience, settings.batch_size
    args.emb_size, args.l2 = settings.dimension, 1e-6
    args.num_neg, args.topk, args.main_metric = 1, '10,20', 'NDCG@10'
    args.log_file, args.model_path = str(path / 'train.log'), str(path / 'best.pt')
    if model_type is not DirectAU:
        args.n_layers = 2
    else:
        args.gamma = 0.3
    if model_type is NCLG:
        args.alpha = 0 if model_name == 'Alignment-only' else settings.alpha
        args.eta, args.clusters, args.eps2 = settings.eta, settings.clusters, settings.eps2

    handler = logging.FileHandler(args.log_file, mode='w', encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logging.getLogger().addHandler(handler)
    try:
        logging.info('RUN %s %s seed %s', dataset_name, model_name, seed)
        utils.init_seed(seed)
        model = model_type(args, corpus).to(args.device)
        splits = {name: model_type.Dataset(model, corpus, name) for name in ('train', 'dev', 'test')}
        runner = StudyRunner(args)
        started = time.perf_counter()
        runner.train(splits)
        elapsed = time.perf_counter() - started
        history = copy.deepcopy(runner.history)
        # ReChorus saves the latest checkpoint in the event of a validation tie.
        best = max(history, key=lambda row: (row['dev_NDCG@10'], row['epoch']))
        result = {'dataset': dataset_name, 'model': model_name, 'seed': seed, 'epochs': len(history),
                  'best_epoch': best['epoch'], 'seconds': elapsed,
                  'test': runner.evaluate(splits['test'], runner.topk, runner.metrics),
                  'dev': runner.evaluate(splits['dev'], runner.topk, runner.metrics),
                  'spectrum': spectrum(model, corpus), 'history': history,
                  'configuration': {key: str(value) if isinstance(value, torch.device) else value
                                    for key, value in vars(args).items() if key not in {'log_file', 'model_path'}}}
        logging.info('TEST %s', result['test'])
        (path / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        return result
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def collect(output):
    all_runs = [json.loads(path.read_text(encoding='utf-8')) for path in sorted(output.glob('runs/*/*/*/result.json'))]
    rows = []
    summary = []
    for row in all_runs:
        rows.append({**{key: row[key] for key in ('dataset', 'model', 'seed', 'epochs', 'best_epoch', 'seconds')},
                     **row['test'], **{f'{kind}_effective_rank': row['spectrum'][kind]['effective_rank']
                                       for kind in ('user', 'item')}})
    for dataset in DATASETS:
        for model in MODELS:
            group = [row for row in rows if row['dataset'] == dataset and row['model'] == model]
            if group:
                stats = {'dataset': dataset, 'model': model, 'n_seeds': len(group)}
                for key in ('HR@10', 'NDCG@10', 'HR@20', 'NDCG@20', 'user_effective_rank', 'item_effective_rank', 'seconds'):
                    scores = [row[key] for row in group]
                    stats[key + '_mean'] = float(np.mean(scores))
                    stats[key + '_sd'] = float(np.std(scores, ddof=1)) if len(scores) > 1 else None
                summary.append(stats)
    for name, data in [('metrics_by_seed.csv', rows), ('metrics_summary.csv', summary)]:
        if data:
            staging = output / (name + '.tmp')
            with staging.open('w', newline='', encoding='utf-8-sig') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
            staging.replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS)[:3])
    parser.add_argument('--seeds', nargs='+', type=int, default=[17, 29, 43])
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--dimension', type=int, default=64)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--eta', type=int, default=2)
    parser.add_argument('--eps2', type=float, default=0.1)
    parser.add_argument('--clusters', type=int, default=50)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--rerun', action='store_true')
    settings = parser.parse_args()
    settings.output = settings.output.resolve()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    for name in settings.datasets:
        corpus = BaseReader(argparse.Namespace(dataset=DATASETS[name], path=str(FRAMEWORK / 'data'), sep='\t'))
        settings.output.mkdir(parents=True, exist_ok=True)
        data_info = {'dataset': name, 'users': int(corpus.n_users - 1), 'items': int(corpus.n_items - 1),
                     'splits': {key: len(value) for key, value in corpus.data_df.items()}}
        (settings.output / f'data_{name}.json').write_text(json.dumps(data_info, indent=2), encoding='utf-8')
        for seed in settings.seeds:
            for model in settings.models:
                run_config(settings, corpus, name, model, seed)
                collect(settings.output)


if __name__ == '__main__':
    main()
