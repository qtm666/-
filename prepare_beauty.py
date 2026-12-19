"""Convert DirectAU's Beauty.inter into a per-user random ReChorus split."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DESTINATION = ROOT / 'ReChorus-master' / 'data' / 'Beauty_DirectAU'
SOURCE = 'https://github.com/THUwangcy/DirectAU/blob/main/dataset/Beauty/Beauty.inter'


def prepare(path):
    source = pd.read_csv(path, sep='\t')
    source.columns = ['user_id', 'item_id', 'time']
    source = source.astype(np.int64)
    fields = ['user_id', 'item_id']
    if source.duplicated(fields).any():
        raise ValueError('Expected distinct user–item pairs.')
    for col in fields:
        source[col] = pd.factorize(source[col], sort=True)[0] + 1
        if source[col].value_counts().min() < 5:
            raise ValueError('The input dataset is expected to be 5-core.')
    seed = 0
    # RO_RS used by the public DirectAU configuration: randomize records,
    # then apply the 8:1:1 per-user allocation, rounding holdouts down to
    # integer sizes and retaining at least one in each holdout.
    order = np.random.RandomState(seed).permutation(len(source))
    shuffled = source.iloc[order]
    position = shuffled.groupby('user_id', sort=False).cumcount()
    total = shuffled.groupby('user_id', sort=False).item_id.transform('size')
    holdout = (total // 10).clip(lower=1)
    parts = {'train': shuffled[position < total-2*holdout],
             'dev': shuffled[(position >= total-2*holdout) & (position < total-holdout)],
             'test': shuffled[position >= total-holdout]}
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for split, frame in parts.items():
        frame.to_csv(DESTINATION / f'{split}.csv', index=False, sep='\t')
    manifest = {'source': SOURCE, 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'split_seed': seed, 'allocation': [0.8, 0.1, 0.1], 'n_events': len(source),
                'n_users': int(source.user_id.nunique()), 'n_items': int(source.item_id.nunique()),
                'parts': {part: len(frame) for part, frame in parts.items()}}
    results = ROOT / 'results' / 'beauty_benchmark'
    results.mkdir(parents=True, exist_ok=True)
    (results / 'dataset.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'validation' / 'Beauty.inter')
    prepare(parser.parse_args().input)
