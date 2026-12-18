# HeadAxis

**Does a generated answer stay faithful to its context?** HeadAxis scores a response by reading the internal activations of a language model. Higher scores indicate stronger evidence that the response contains an unsupported claim.

This repository implements the in-domain evaluation pipeline from *Detecting Contextual Hallucinations by Pooling and Probing Attention-Head Outputs*.

[Try the detector](#try-the-detector-on-cpu) · [Evaluate responses](#evaluate-responses) · [Inspect results](#inspect-results)

## How it works

Suppose a passage says the museum opens at 10 a.m. An answer that adds “and admission is free” introduces a claim the passage never supports. Even if admission really is free, the extra claim matters for contextual hallucination detection.

HeadAxis learns to recognize this kind of failure from labeled responses in three steps.

1. **Pool each head’s contribution.** Run the prompt and existing answer through the model. At response position $t$, the extractor multiplies the head’s attention to the current token by that token’s value vector, $A_{t,t}v_t$. It pools these contributions into one vector per head per layer.
2. **Fit a probe for each head.** Train a linear classifier on each head’s normalized vectors. Three grouped folds give every training response a set of scores from probes trained on other groups.
3. **Combine the scores.** A sparse logistic regression learns which heads to use from those out-of-fold scores. For held-out responses, the detector uses probes refit on the full training split.

See the [extractor](src/headaxis/extraction.py) and [estimator](src/headaxis/estimator.py) for the implementation.

## Try the detector on CPU

From the repository root, install the estimator dependencies in a Python environment. For GPU extraction, choose a CUDA-enabled PyTorch build.

```bash
python -m pip install torch numpy joblib 'scikit-learn>=1.1,<1.8'
```

This small example uses synthetic vectors with a signal in one head. It exercises fitting and scoring without downloading a language model. For real data, supply vectors shaped `(responses, layers, heads, head_dim)` and group responses that share a source.

```bash
PYTHONPATH=src python - <<'PY'
import numpy as np
from headaxis import HeadAxis

rng = np.random.default_rng(42)
x = rng.normal(size=(102, 2, 4, 8))
y = np.tile([0, 1], 51)
groups = np.repeat(np.arange(51), 2)
x[:, 0, 0, 0] += 4 * (2 * y - 1)

detector = HeadAxis().fit(x[:-2], y[:-2], groups=groups[:-2])
print(detector.decision_function(x[-2:]))
PY
```

## Evaluate responses

The full pipeline requires a CUDA GPU, access to the model weights, and two labeled JSONL files. Supply the responses you want to evaluate. The scripts do not generate answers or download benchmark splits.

```bash
python -m pip install 'transformers>=4.54,<5' accelerate sentencepiece
```

### Prepare the data

Put one JSON object per line in `data/train.jsonl` and `data/test.jsonl`. Here are two illustrative training rows from the same source.

```jsonl
{"uid":"m1","source_id":"museum","split":"train","prompt":"Passage: The museum opens at 10 a.m. When does it open?","response":"It opens at 10 a.m.","is_hallucinated":0}
{"uid":"m2","source_id":"museum","split":"train","prompt":"Passage: The museum opens at 10 a.m. When does it open?","response":"It opens at 10 a.m. and admission is free.","is_hallucinated":1}
```

- Use a unique `uid` across both files. Set `split` to `train` or `test` to match the file.
- Include both labels in each split. Use `0` for supported responses and `1` for hallucinations.
- Keep sources and prompt–response pairs separate across splits. Provide at least three training groups, with both classes in every inner training fold.
- For `--dataset ragbench`, include `query`. The [grouping logic](src/headaxis/workflow.py) uses the task type and stripped question for inner folds and permits shared source IDs across splits.

By default, the extractor takes the first 12,000 characters of a plain prompt and applies the tokenizer’s chat template when available. For structured conversations, provide `rag_prompt_messages` alongside `prompt`.

### Run extraction and fitting

Choose a new output directory for each run. The example uses Mistral with a custom dataset.

```bash
python scripts/run_headaxis.py \
  --train data/train.jsonl \
  --test data/test.jsonl \
  --dataset museum \
  --model mistralai/Mistral-7B-Instruct-v0.1 \
  --model-label mistral \
  --output runs/museum-mistral
```

`--model` accepts a Hugging Face model ID or local directory. `--model-label` identifies the model in the results. Use `--jobs` to parallelize probe fitting on CPU. The wrapper processes `--shards` sequentially and reloads the model for each shard.

## Inspect results

Start with `runs/museum-mistral/fit/metrics.json` for held-out AUROC and average precision (reported as `auprc`). To review the responses with the highest scores, join the printed IDs back to your test file.

```python
import numpy as np

with np.load("runs/museum-mistral/fit/predictions.npz") as results:
    for i in results["score"].argsort()[::-1][:10]:
        print(results["uid"][i], results["score"][i], results["y"][i])
```

The classifier returns one uncalibrated decision score per response.

| Path under the run directory | Contents |
| --- | --- |
| `extraction/` | Pooled vectors and extraction reports |
| `fit/detector.pkl` | Fitted probes and sparse classifier |
| `fit/reader_training.npz` | Training scores and fold assignments |
| `fit/metadata.json` | Model, data, and artifact identifiers |
| `command.json` | Input paths and run settings |
| `COMPLETE` or `FAILED` | Pipeline status |
