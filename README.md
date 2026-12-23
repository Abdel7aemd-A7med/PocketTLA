# PocketTLA

Verifiable TLA+ specification generation with `principled-intelligence/Qwen3.5-4B-text-only`: LoRA SFT, adapter merge, and GRPO with a deterministic SANY/TLC verifier reward.

## Overview

Text-only Qwen3.5-4B (2,048-token training sequence) post-trained for TLA+ specification generation.

`Harmony -> ChatML` -> `LoRA SFT` -> `Merge` -> `GRPO with SANY/TLC reward` -> `Evaluation`

The reward is deterministic - SANY parses the specification, TLC model-checks it, and a mutation check gates the Diamond tier - so no learned reward model is needed. Training ran on a single Tesla T4 (Kaggle); inference runs locally on CPU through `llama-server` serving a Q4_K_M GGUF build.

**Lineage & credit.** PocketTLA builds on the [ChatTLA project by EricSpencer00](https://huggingface.co/EricSpencer00/chattla-20b): its TLA+ conversations serialized in OpenAI Harmony format, its tiered SANY/TLC grading (Gold and Diamond), and its 20-case benchmark framing. The training, reward and evaluation code in this repository is our own implementation of that tiered-verification idea; no ChatTLA model weights are used.

## Repository Structure

| Path | Contents |
|---|---|
| `src/` | Pipeline modules: conversion, EDA, splitting, SFT, merge, GRPO, evaluation |
| `config/project.yaml` | Central configuration |
| `notebooks/pocket_tla_pipeline.ipynb` | Original Kaggle training notebook (cleaned, no outputs) |
| `requirements.txt` | Python dependencies |

## Results

### SFT Training Progress

| Step | Train Loss | Val Loss |
|---|---|---|
| 50 | 0.5627 | 0.5993 |
| 100 | 0.4823 | **0.5729** |
| 150 | 0.3915 | 0.5868 |
| 200 | 0.2348 | 0.5940 |

Training stopped at 216/284 (Epoch 1.51/2) on a Tesla T4; checkpoint-100 had the lowest validation loss and was merged for GRPO.

### SFT vs ChatTLA

| Model | Evaluation | SANY | TLC | Diamond |
|---|---|---|---|---|
| PocketTLA SFT-100 | Benchmark (n=20) | 55% (11/20) | 0% (0/20) | 0% (0/20) |
| ChatTLA v14 | Diamond SFT, single-shot (n=30) | 53% (16/30) | 17% (5/30) | 13% (4/30) |

PocketTLA also emitted TLA+ and CFG blocks in 90% (18/20) of cases.

### GRPO Checkpoint Sweep

**Benchmark Suite (n=20)**

| Checkpoint | SANY | TLC | Mean Reward | Mean Tokens |
|---|---|---|---|---|
| GRPO-25 | 60% (12/20) | 0% (0/20) | 0.065 | 411.4 |
| **GRPO-50** | **80% (16/20)** | 0% (0/20) | **0.080** | 417.0 |
| GRPO-75 | 75% (15/20) | 0% (0/20) | 0.075 | 511.6 |
| GRPO-100 | 70% (14/20) | 0% (0/20) | 0.070 | 505.3 |

**Fixed-10 Validation (n=10)**

| Checkpoint | SANY | TLC | Mean Reward |
|---|---|---|---|
| GRPO-25 | 40% (4/10) | 20% (2/10) | 0.220 |
| **GRPO-50** | 40% (4/10) | 20% (2/10) | 0.220 |
| GRPO-75 | 80% (8/10) | 10% (1/10) | 0.170 |
| GRPO-100 | 60% (6/10) | 0% (0/10) | 0.060 |

GRPO-50 was selected: it leads the n=20 sweep on SANY and mean reward, and ties GRPO-25 on the fixed-10 protocol (mean reward 0.220, TLC 20%).

### GRPO-50 vs ChatTLA

| Model | Evaluation | SANY | TLC | Mean Reward |
|---|---|---|---|---|
| PocketTLA GRPO-50 | Benchmark sweep (n=20) | 80% (16/20) | 0% (0/20) | 0.080 |
| PocketTLA GRPO-50 | Fixed-10 validation (n=10) | 40% (4/10) | 20% (2/10) | 0.220 |
| ChatTLA v22 | GRPO, best-of-5 + self-correction (20-problem suite) | 70% (14/20) | 45% (9/20) | — |

**Notes**

- The two GRPO-50 rows come from separate evaluation protocols and are never merged.
- ChatTLA numbers come from its model card on a different split, harness and decoding mode (v22 uses best-of-5 + self-correction) - not a head-to-head run on the same harness.
- Limitations: small evaluation sets (n=10 and n=20), TLC 0% on the n=20 sweep, and `src/` was extracted from the notebook and syntax-checked with `py_compile`, not re-run end-to-end.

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

## Inference

Quantized inference runs locally on CPU with `llama-server` serving a Q4_K_M GGUF build. The side-by-side comparison UI (Side A vs Side B) lives in a separate repository. This repository provides code and configuration only - model weights and adapters are hosted on the Hugging Face Hub.

## License

[MIT](LICENSE)
