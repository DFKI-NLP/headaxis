"""Identity of feature-producing inputs, independent of evaluation labels."""
import hashlib
import json


def feature_input_sha256(row):
    # Include every content field used by the public input adapters. Labels are
    # checked separately and cannot establish which text produced cached vectors.
    content = {name: row.get(name) for name in (
        'prompt', 'response', 'rag_prompt_messages', 'input_policy', 'rag', 'query')}
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()
