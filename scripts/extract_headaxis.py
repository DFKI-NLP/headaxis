"""Extract HeadAxis vectors from JSONL responses, with optional independent shards."""
import argparse
import hashlib
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from headaxis.extraction import HeadAxisExtractor
from headaxis.protocol import feature_input_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, nargs='+', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    args = parser.parse_args()
    code_root = Path(__file__).resolve().parents[1]
    source_names = ['scripts/extract_headaxis.py','src/headaxis/extraction.py','src/headaxis/protocol.py']
    source_hashes = {name: hashlib.sha256((code_root/name).read_bytes()).hexdigest() for name in source_names}
    input_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.input}
    assert 0 <= args.shard_index < args.shard_count
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = [json.loads(s) for path in args.input for s in path.read_text().splitlines()]
    assert len({r['uid'] for r in rows}) == len(rows)
    rows = rows[args.shard_index::args.shard_count]
    if not rows:
        raise ValueError('Empty shard')
    args.output.mkdir(parents=True)
    torch.set_grad_enabled(False)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16,
        device_map='cuda', attn_implementation='eager')
    extractor = HeadAxisExtractor(model, tokenizer)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    timings = defaultdict(float)
    pending = []
    written = []
    def flush():
        path = args.output / f'chunk_{len(written):04d}.npz'
        with path.with_suffix('.tmp').open('wb') as handle:
            np.savez_compressed(handle,
                vectors=np.stack([v for r, v, c in pending]),
                uid=np.asarray([r['uid'] for r, v, c in pending]),
                group=np.asarray([str(r['source_id']) for r, v, c in pending]),
                split=np.asarray([r['split'] for r, v, c in pending]),
                y=np.asarray([int(r['is_hallucinated']) for r, v, c in pending]),
                input_sha256=np.asarray([feature_input_sha256(r) for r, v, c in pending]),
                token_ids_sha256=np.asarray([c['token_ids_sha256'] for r,v,c in pending]),
                prompt_tokens=np.asarray([c['prompt_tokens'] for r, v, c in pending]),
                response_tokens=np.asarray([c['response_tokens'] for r, v, c in pending]))
        path.with_suffix('.tmp').replace(path)
        written.append(path.name)
        pending.clear()
    for i, row in enumerate(rows):
        t = time.perf_counter()
        vectors, counts = extractor.extract(row)
        token_ids = tokenizer(extractor.format_prompt(row)+' '+row['response'])['input_ids']
        counts['token_ids_sha256'] = hashlib.sha256(np.asarray(token_ids, dtype='<i8').tobytes()).hexdigest()
        torch.cuda.synchronize()
        timings[row['split']] += time.perf_counter() - t
        assert np.isfinite(vectors).all()
        pending.append((row, vectors, counts))
        if len(pending) == 64:
            flush()
        if (i+1) % 25 == 0:
            print(f'{i+1}/{len(rows)} responses extracted', flush=True)
    if pending:
        flush()
    report = dict(status='completed', n=len(rows), shard_index=args.shard_index,
        shard_count=args.shard_count, model=args.model, pooling='response',
        chunks=written, load_s=load_seconds, extraction_s=dict(timings),
        dtype=str(model.dtype), attention_implementation=model.config._attn_implementation,
        wall_s=time.perf_counter()-started, gpu=torch.cuda.get_device_name(),
        torch=torch.__version__, transformers=transformers.__version__,
        sample_limit=None, input_policies=sorted({r.get('input_policy','legacy_prompt_character_limit') for r in rows}))
    if source_hashes != {name: hashlib.sha256((code_root/name).read_bytes()).hexdigest() for name in source_names}:
        raise RuntimeError('Source changed during extraction; output is not a completed verified extraction.')
    if input_hashes != {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.input}:
        raise RuntimeError('Inputs changed during extraction; output is not a completed verified extraction.')
    report['source_sha256'] = source_hashes
    report['input_files_sha256'] = input_hashes
    report['model_revision'] = getattr(model.config, '_commit_hash', None)
    report['tokenizer_revision'] = tokenizer.init_kwargs.get('_commit_hash')
    temporary = args.output / 'runtime.tmp'
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(args.output / 'runtime.json')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
