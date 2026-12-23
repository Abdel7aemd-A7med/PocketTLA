# PocketTLA

Verifiable TLA+ specification generation with a text-only Qwen3.5-4B: LoRA SFT, adapter merge, and GRPO with a deterministic SANY/TLC verifier reward.

## Overview

Base model: `principled-intelligence/Qwen3.5-4B-text-only` - a text-only Qwen3.5-4B with a 2,048-token training sequence length - post-trained for TLA+ specification generation.

`Harmony -> ChatML` -> `LoRA SFT` -> `Merge` -> `GRPO with SANY/TLC reward` -> `Evaluation`

The reward is deterministic: SANY parses the specification, TLC model-checks it, and a mutation check gates the Diamond tier - no learned reward model. Training ran on a single Tesla T4 (Kaggle); inference runs locally on CPU through `llama-server`.

## Repository Structure

| Path | Contents |
|---|---|
| `src/` | Pipeline modules: conversion, EDA, splitting, SFT, merge, GRPO, evaluation |
| `config/` | `project.yaml` - central configuration |
| `notebooks/` | `pocket_tla_pipeline.ipynb` (cleaned, no outputs) |
| `results/` | `metrics_summary.json` and `metrics_summary.csv` |
| `docs/` | Evaluation, training notes, limitations |

## Results

### SFT Training Progress

| Step | Train Loss | Val Loss |
|---|---|---|
| 50 | 0.5627 | 0.5993 |
| 100 | 0.4823 | **0.5729** |
| 150 | 0.3915 | 0.5868 |
| 200 | 0.2348 | 0.5940 |

Training stopped at 216/284 (Epoch 1.51/2); checkpoint-100 achieved the best validation loss and was merged for GRPO.

### SFT Comparison

| Model | Evaluation | SANY / Silver | TLC / Diamond |
|---|---|---|---|
| PocketTLA SFT-100 | Benchmark (n=20) | 55% (11/20) | 0% (0/20) |
| TLA-Prover SFT | 30-problem suite (n=30) | 66.7% | 13.3% (4/30) |

TLA-Prover reports Silver/Gold/Diamond tiers (SANY parse / TLC verify / mutation killed); its Gold and Diamond scores are equal. PocketTLA also emitted TLA+/CFG blocks in 90% (18/20) of cases.

### GRPO Checkpoint Sweep

**Benchmark Suite (n=20)**

| Checkpoint | SANY / Silver | TLC / Diamond | Mean Reward | Mean Tokens |
|---|---|---|---|---|
| GRPO-25 | 60% (12/20) | 0% (0/20) | 0.065 | 411.4 |
| **GRPO-50** | **80% (16/20)** | 0% (0/20) | **0.080** | 417.0 |
| GRPO-75 | 75% (15/20) | 0% (0/20) | 0.075 | 511.6 |
| GRPO-100 | 70% (14/20) | 0% (0/20) | 0.070 | 505.3 |

**Fixed-10 Validation (n=10)**

| Checkpoint | SANY / Silver | TLC / Diamond | Mean Reward |
|---|---|---|---|
| GRPO-25 | 40% (4/10) | 20% (2/10) | 0.220 |
| **GRPO-50** | 40% (4/10) | 20% (2/10) | 0.220 |
| GRPO-75 | 80% (8/10) | 10% (1/10) | 0.170 |
| GRPO-100 | 60% (6/10) | 0% (0/10) | 0.060 |

GRPO-50 is selected: it leads the n=20 sweep on SANY and mean reward, and ties GRPO-25 on the fixed-10 protocol (mean reward 0.220, TLC 20%).

### GRPO Comparison

| Model | Evaluation | SANY / Silver | TLC / Diamond | Mean Reward |
|---|---|---|---|---|
| PocketTLA GRPO-50 | Benchmark sweep (n=20) | 80% (16/20) | 0% (0/20) | 0.080 |
| PocketTLA GRPO-50 | Fixed-10 validation (n=10) | 40% (4/10) | 20% (2/10) | 0.220 |
| TLA-Prover final | 30-problem suite (n=30) | 80% | 30% (9/30) | — |

The two GRPO-50 rows come from separate evaluation protocols and are never merged. The reference model uses a different split, harness and metric setup. Full evaluation setup: [docs/EVALUATION.md](docs/EVALUATION.md).

## Quickstart

```bash
python -m pip install -r requirements.txt
export HF_TOKEN=...            # PowerShell: $env:HF_TOKEN = "..."
```

Paths are read from `config/project.yaml` and can be overridden with `--config` or `POCKETTLA_DATA_DIR` / `POCKETTLA_OUTPUT_DIR` / `TLA2TOOLS_JAR`.

```bash
# 1. Harmony -> Qwen ChatML
python src/convert_harmony_to_chatml.py --input data/raw.jsonl --output outputs/converted/qwen.jsonl

# 2. EDA and SFT split
python src/eda_chattla.py --input data/raw.jsonl
python src/split_dataset.py --input data/train.parquet --output-dir outputs/sft_data

# 3. LoRA SFT
python src/sft_train.py --train-file outputs/sft_data/train.jsonl --val-file outputs/sft_data/val.jsonl

# 4. Merge the best adapter
python src/merge_adapter.py --checkpoint checkpoint-100

# 5. GRPO data + training
python src/prepare_grpo_data.py --input data/train.parquet
python src/grpo_train.py --train-file outputs/grpo_data/train.parquet --val-file outputs/grpo_data/val.parquet

# 6. Benchmark with SANY/TLC
python src/evaluate_tla.py --results outputs/benchmark_results.jsonl
```

## Inference & External Comparison App

Quantized inference runs locally on CPU with `llama-server` serving a Q4_K_M GGUF build. The side-by-side comparison app (Side A vs Side B) is a separate component with its own repository. This repository provides code and configuration only - model weights and adapters are hosted on the Hugging Face Hub.

## Documentation

- [Evaluation](docs/EVALUATION.md)
- [Training notes](docs/TRAINING_NOTES.md)
- [Limitations](docs/LIMITATIONS.md)
- [Metrics summary (CSV)](results/metrics_summary.csv)

## License

MIT
