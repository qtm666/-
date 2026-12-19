"""Prepare MovieLens-1M for ReChorus Top-K recommendation."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'ReChorus-master' / 'data' / 'MovieLens_1M' / 'ML_1MTOPK'


def prepare(archive, output):
    cols = ['user_id', 'item_id', 'rating', 'time']
    with ZipFile(archive) as source, source.open('ml-1m/ratings.dat') as ratings:
        events = pd.read_csv(ratings, sep='::', engine='python', names=cols)
    # ReChorus MovieLens notebook treats ratings >= 4 as positives.
    events = events.loc[events.rating >= 4, ['user_id', 'item_id', 'time']]
    while True:
        users = events.user_id.value_counts()
        items = events.item_id.value_counts()
        kept = events[events.user_id.isin(users[users >= 5].index)
                      & events.item_id.isin(items[items >= 5].index)]
        if len(kept) == len(events):
            break
        events = kept

    # Use the notebook's 80%/90% boundaries on elapsed calendar days.
    local_day = pd.to_datetime(events.time, unit='s', utc=True).dt.tz_convert('Asia/Hong_Kong').dt.normalize()
    day = (local_day - local_day.min()).dt.days
    train = events[day <= int(day.max() * .8)].copy()
    dev = events[(day > int(day.max() * .8)) & (day <= int(day.max() * .9))].copy()
    test = events[day > int(day.max() * .9)].copy()
    mapping = {col: {val: idx for idx, val in enumerate(sorted(train[col].unique()), 1)}
               for col in ('user_id', 'item_id')}
    splits = {}
    for name, frame in [('train', train), ('dev', dev), ('test', test)]:
        for col, lookup in mapping.items():
            frame[col] = frame[col].map(lookup)
        frame = frame.dropna().astype('int64').sort_values(['user_id', 'time', 'item_id'])
        splits[name] = frame

    # Draw fixed 99 distinct unobserved candidates per held-out interaction.
    seen = pd.concat(splits.values()).groupby('user_id').item_id.agg(set)
    catalog = np.arange(1, 1 + len(mapping['item_id']))
    for name, seed in [('dev', 1), ('test', 2)]:
        rng = np.random.default_rng(seed)
        pools = {uid: np.setdiff1d(catalog, list(seen[uid]), assume_unique=True)
                 for uid in splits[name].user_id.unique()}
        splits[name]['neg_items'] = [rng.choice(pools[uid], 99, replace=False).tolist()
                                      for uid in splits[name].user_id]

    output.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(output / f'{name}.csv', sep='\t', index=False)
        print(name, len(frame), frame.user_id.nunique(), frame.item_id.nunique(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT / 'ml-1m.zip')
    parser.add_argument('--output', type=Path, default=DATA)
    args = parser.parse_args()
    prepare(args.archive, args.output)
