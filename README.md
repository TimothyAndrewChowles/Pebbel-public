# IT 344: T12 Account Mapping Experiment

## Project hypothesis

> You're better off just using a frontier model through API, and the setup is a lot easier and it's way more accurate.

[GPT-OSS 20B cost comparison and synthetic benchmark](docs/COA_COMPARISON.md)

## Project question

Can a compact language model learn to map non-standard T12 account labels into a standardized chart of accounts more accurately than an unchanged frontier model, while remaining practical to deploy?

## FLAN-T5 smoke test

The compact-model **base inference** demonstration now has a self-contained
synthetic test set, inference runner, scoring, and documentation. It runs an
untuned public `google/flan-t5-small` model with deterministic generation
against invented T12-style account labels.

## Requirements

- Local Python 3.10+ environment.
- PyTorch, Transformers, and SentencePiece. See [requirements-demo.txt](requirements-demo.txt).
- Public Hugging Face model [`google/flan-t5-small`](https://huggingface.co/google/flan-t5-small).
- Internet access for the initial model download. No model account, API key, or hosted inference API is required.

## Run the smoke test

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-demo.txt
python src/run_compact_baseline.py
python src/evaluate.py results/compact_baseline.csv
```

The output CSV and printed metrics record accuracy, macro F1, category F1,
invalid outputs, and mean inference latency.

## Issue solved

Unknown labels are recorded as invalid instead of silently remapped.

See the [inference runner](src/run_compact_baseline.py) and [evaluator](src/evaluate.py).

## Project files

- [Synthetic examples](data/synthetic_accounts.csv)
- [Experiment 1 instructions](docs/EXPERIMENT_1.md)
- [Experiment configuration](config/experiment.json)
