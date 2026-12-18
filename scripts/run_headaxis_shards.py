"""Fit HeadAxis on complete extraction shards and score held-out responses."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from headaxis import HeadAxis
from headaxis.protocol import feature_input_sha256
from headaxis.workflow import VERSION, evaluation_group, file_hash, validate_fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extractions', type=Path, required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--extraction-model', help='Expected model ID if --model is a custom table label.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--inner-folds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    code_root = Path(__file__).resolve().parents[1]
    workflow_sources = ['scripts/run_headaxis_shards.py', 'src/headaxis/estimator.py',
                        'src/headaxis/workflow.py', 'src/headaxis/protocol.py']
    source_paths = [code_root/name for name in workflow_sources]
    source_before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths]
    input_before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.train,args.test]]
    torch.set_num_threads(1)
    extraction_model = args.extraction_model or {
        '7b': 'meta-llama/Llama-2-7b-chat-hf',
        'mistral': 'mistralai/Mistral-7B-Instruct-v0.1',
        'qwen': 'Qwen/Qwen3-4B-Instruct-2507',
    }.get(args.model, args.model)
    train = [json.loads(s) for s in args.train.read_text().splitlines()]
    test = [json.loads(s) for s in args.test.read_text().splitlines()]
    workflow = validate_fit(train, test, args.dataset, args.model,
                            args.inner_folds, args.seed)
    expected = {r['uid']: r for r in train + test}
    assert len(expected) == len(train) + len(test)
    train_ids = {r['uid'] for r in train}
    test_index = {r['uid']: i for i, r in enumerate(test)}
    files = []
    extraction_reports = []
    for path in sorted(args.extractions.rglob('runtime.json')):
        report = json.loads(path.read_text())
        assert report['status'] == 'completed' and report['sample_limit'] is None
        assert report['pooling'] == 'response'
        if report.get('model') != extraction_model:
            raise ValueError('Extraction model differs from the requested model.')
        code_root = Path(__file__).resolve().parents[1]
        for name in ['scripts/extract_headaxis.py','src/headaxis/extraction.py','src/headaxis/protocol.py']:
            digest = hashlib.sha256((code_root/name).read_bytes()).hexdigest()
            if report.get('source_sha256', {}).get(name) != digest:
                raise ValueError('Extraction source is missing or differs from the reviewed code; '
                                 're-extract into a new directory. Do not retrofit old cache manifests.')
        extraction_reports.append(report)
        files.extend(path.parent / name for name in report['chunks'])
    assert files, 'No completed extraction shards.'
    seen = set()
    vectors, labels, fit_uids = [], [], []
    token_hashes = {}
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            uids = list(data['uid'].astype(str))
            assert not seen.intersection(uids) and len(set(uids)) == len(uids)
            seen.update(uids)
            for uid, y in zip(uids, data['y']):
                assert uid in expected and int(y) == int(expected[uid]['is_hallucinated'])
            if 'input_sha256' not in data or not np.array_equal(
                    data['input_sha256'], [feature_input_sha256(expected[uid]) for uid in uids]):
                raise ValueError('Cached extraction inputs differ from the requested prompt/response.')
            assert np.array_equal(data['group'].astype(str), [str(expected[uid]['source_id']) for uid in uids])
            if 'token_ids_sha256' not in data:
                raise ValueError('Missing executed-token provenance')
            token_hashes.update(zip(uids,data['token_ids_sha256'].astype(str)))
            keep = [i for i, uid in enumerate(uids) if uid in train_ids]
            if keep:
                vectors.append(data['vectors'][keep])
                labels.extend(data['y'][keep])
                fit_uids.extend(uids[i] for i in keep)
    assert seen == set(expected), 'Missing or unexpected extraction identities.'
    x = np.concatenate(vectors)
    del vectors
    assert len(x) == len(train)
    # Shard discovery order is not the declared training order. Row order can
    # affect grouped folds and floating-point fitting, so restore it explicitly.
    fit_index = {uid: i for i, uid in enumerate(fit_uids)}
    canonical_uids = [r['uid'] for r in train]
    order = [fit_index[uid] for uid in canonical_uids]
    x = x[order]
    labels = np.asarray(labels)[order]
    fit_uids = canonical_uids
    t = time.perf_counter()
    fit_groups = np.asarray([str(expected[u]['source_id']) for u in fit_uids])
    group_field = 'source_id'
    if args.dataset == 'ragbench':
        # RAGBench source IDs identify rows; repeated questions must remain
        # together within the training-only reader cross-validation.
        fit_groups = np.asarray([
            hashlib.sha256((str(r.get('task_type', ''))+'\0'+str(r.get('query', ''))).strip().encode()).hexdigest()
            if str(r.get('query', '')).strip() else str(r['source_id']) for r in train])
        group_field = 'task_type + query'
    detector = HeadAxis(n_jobs=args.jobs, inner_folds=args.inner_folds, random_state=args.seed).fit(x, np.asarray(labels), groups=fit_groups)
    fit_s = time.perf_counter() - t
    del x
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output/'reader_training.npz', uid=np.asarray(fit_uids), group=fit_groups, y=np.asarray(labels), fold=detector.inner_fold_, oof_logits=detector.reader_training_scores_, in_sample_logits=detector.in_sample_scores_, reader_coef=detector.reader_.coef_)
    with (args.output / 'detector.pkl').open('wb') as handle:
        pickle.dump(detector, handle)
    fit_id = file_hash(args.output/'detector.pkl')
    scores = np.full(len(test), np.nan)
    scoring_s = 0.
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            uids = list(data['uid'].astype(str))
            keep = [i for i, uid in enumerate(uids) if uid in test_index]
            if not keep:
                continue
            batch = data['vectors'][keep]
            t = time.perf_counter()
            values = detector.decision_function(batch)
            scoring_s += time.perf_counter() - t
            scores[[test_index[uids[i]] for i in keep]] = values
    assert np.isfinite(scores).all()
    np.savez_compressed(args.output / 'predictions.npz', uid=np.asarray([r['uid'] for r in test]),
        group=np.asarray([evaluation_group(r, args.dataset) for r in test]),
        y=np.asarray([int(r['is_hallucinated']) for r in test]), score=scores,
        dataset=np.asarray(args.dataset), model=np.asarray(args.model),
        input_sha256=np.asarray([feature_input_sha256(r) for r in test]),
        token_ids_sha256=np.asarray([token_hashes[r['uid']] for r in test]),
        workflow_version=VERSION, fit_id=fit_id,
        source_dataset=args.dataset, evaluation_kind=workflow['evaluation'],
        population_sha256=workflow['target']['population_sha256'],
        source_population_sha256=workflow['source']['population_sha256'],
        reader_protocol='grouped_oof_3_seed0')
    np.savez_compressed(args.output/'input_tokens.npz', uid=np.array(list(token_hashes)), token_ids_sha256=np.array(list(token_hashes.values())))
    if source_before != [hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths] or input_before != [hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.train,args.test]]:
        raise RuntimeError('Source or input changed during reader fitting')
    stages = [{'stage': 'detector_fit', 'seconds': fit_s},
              {'stage': 'test_reader', 'seconds': scoring_s}]
    for report in extraction_reports:
        stages.append({'stage': 'load_model', 'seconds': report['load_s']})
        stages.extend({'stage': split+'_feature_extraction', 'seconds': seconds}
                      for split, seconds in report['extraction_s'].items())
    (args.output / 'stages.json').write_text(json.dumps(stages, indent=2))
    (args.output / 'metadata.json').write_text(json.dumps(dict(
        predictions_sha256=hashlib.sha256((args.output/'predictions.npz').read_bytes()).hexdigest(),
        input_tokens_sha256=hashlib.sha256((args.output/'input_tokens.npz').read_bytes()).hexdigest(),
        dataset=args.dataset, model=args.model, n_train=len(train), n_test=len(test),
        workflow=workflow, fit_id=fit_id, extraction_model=extraction_model,
        workflow_source_sha256=dict(zip(workflow_sources, source_before)),
        artifact_sha256={name:file_hash(args.output/name) for name in ['detector.pkl','reader_training.npz','predictions.npz']},
        fit_details=detector.fit_runtime_, extraction=extraction_reports,
        inner_folds=args.inner_folds, inner_seed=args.seed, group_field=group_field, fold_details=detector.fold_details_, active_heads=detector.active_heads_,
        training_order='canonical train JSONL order',
        train_population_sha256=hashlib.sha256(args.train.read_bytes()).hexdigest(),
        test_population_sha256=hashlib.sha256(args.test.read_bytes()).hexdigest(),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        estimator_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/'src/headaxis/estimator.py').read_bytes()).hexdigest(),
        reader_training="source-grouped out-of-fold logits" if args.inner_folds > 1 else "in-sample reference",
        runtime_scope='extraction GPU worker times are summed; reader scoring excludes reading saved arrays'), indent=2))
    (args.output / 'metrics.json').write_text(json.dumps(dict(
        dataset=args.dataset, model=args.model, train_n=len(train), test_n=len(test),
        test_hallucinated=int(sum(int(r['is_hallucinated']) for r in test)),
        auroc=float(roc_auc_score([int(r['is_hallucinated']) for r in test], scores)),
        auprc=float(average_precision_score([int(r['is_hallucinated']) for r in test], scores)),
        train_population_sha256=workflow['source']['population_sha256'],
        test_population_sha256=workflow['target']['population_sha256']), indent=2) + '\n')


if __name__ == '__main__':
    main()
