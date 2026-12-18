"""Population identity and grouping for held-out HeadAxis evaluation."""
import hashlib
import json
from pathlib import Path

from .protocol import feature_input_sha256

VERSION = 'headaxis_public_v1'


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def population_hash(rows):
    fields = [dict(uid=str(r['uid']), source_id=str(r['source_id']),
                   label=int(r['is_hallucinated']), input_sha256=feature_input_sha256(r))
              for r in rows]
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def evaluation_group(row, dataset):
    if dataset == 'ragbench':
        query = str(row.get('query', '')).strip()
        if not query:
            raise ValueError('RAGBench question is missing; cannot establish question groups.')
        return hashlib.sha256((str(row.get('task_type', '')) + chr(0) + query).encode()).hexdigest()
    return str(row['source_id'])


def validate_fit(train, test, dataset, model, inner_folds, seed):
    if inner_folds != 3 or seed != 0:
        raise ValueError('The main-table protocol uses three grouped inner folds and seed 0.')
    for split, rows in [('train', train), ('test', test)]:
        if not rows or len({r['uid'] for r in rows}) != len(rows):
            raise ValueError(f'{split} is empty or contains duplicate identities.')
        if any(r.get('split') != split for r in rows):
            raise ValueError(f'{split} split markers do not match their role.')
        if set(int(r['is_hallucinated']) for r in rows) != {0, 1}:
            raise ValueError(f'{split} must contain both classes.')
    if {r['uid'] for r in train} & {r['uid'] for r in test}:
        raise ValueError('Train/test identity overlap.')
    if {(r['prompt'], r['response']) for r in train} & {(r['prompt'], r['response']) for r in test}:
        raise ValueError('Train/test prompt-response overlap.')
    if dataset != 'ragbench' and {evaluation_group(r, dataset) for r in train} & {evaluation_group(r, dataset) for r in test}:
        raise ValueError('Train/test source overlap.')
    return dict(version=VERSION, evaluation='in_domain',
                source=dict(dataset=dataset, model=model, population_sha256=population_hash(train)),
                target=dict(dataset=dataset, model=model, population_sha256=population_hash(test)))
