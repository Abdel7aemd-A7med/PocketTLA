# PocketTLA

[![Hugging Face](https://img.shields.io/badge/Hugging_Face-abdelhamed20%2FPocketTLA-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/abdelhamed20/PocketTLA)

Verifiable TLA+ specification generation with `principled-intelligence/Qwen3.5-4B-text-only`: LoRA SFT, adapter merge, and GRPO with a deterministic SANY/TLC verifier reward.

## Overview

Text-only Qwen3.5-4B post-trained for TLA+ specification generation.

`Harmony -> ChatML` -> `LoRA SFT` -> `Merge` -> `GRPO with SANY/TLC reward` -> `Evaluation`

The reward is deterministic — SANY parses the specification, TLC model-checks it, and a mutation check gates the Diamond tier — so no learned reward model is needed. Training ran on a single Tesla T4 (Kaggle); inference runs locally on CPU through `llama-server` serving a Q4_K_M GGUF build.

**Lineage & credit.** PocketTLA builds on the [ChatTLA project by EricSpencer00](https://huggingface.co/EricSpencer00/chattla-20b): its TLA+ conversations serialized in OpenAI Harmony format, its tiered SANY/TLC grading (Gold and Diamond), and its 20-case benchmark framing. The training, reward, and evaluation code in this repository is an independent implementation of that tiered-verification idea; no ChatTLA model weights are used. Benchmark comparisons below reference published **ChatTLA** results (`20B gpt-oss`, 30-problem suite).

## Models

All released PocketTLA models and checkpoints are hosted on Hugging Face:

- **Model Repository:** [abdelhamed20/PocketTLA](https://huggingface.co/abdelhamed20/PocketTLA)
- **Base Model:** `principled-intelligence/Qwen3.5-4B-text-only`

## Build the GGUF

The published artifacts are LoRA adapters. `src/build_gguf.py` merges SFT `checkpoint-100` and GRPO `checkpoint-75` into the base model, then converts and quantizes to Q4_K_M:

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp
pip install torch safetensors huggingface_hub transformers ./llama.cpp/gguf-py
python src/build_gguf.py --llama-cpp llama.cpp
llama-server -m build/pockettla-grpo75-Q4_K_M.gguf -c 65536 --jinja
```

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

Training stopped at 216/284 (Epoch 1.51/2) on a Tesla T4; `checkpoint-100` had the lowest validation loss and was merged for GRPO.

### SFT vs ChatTLA

| Model | Suite | SANY / Silver | TLC / Diamond |
|---|---|---|---|
| PocketTLA SFT-100 (4B Qwen3.5) | Local benchmark (n=20) | 55% (11/20) | 0% (0/20) |
| ChatTLA SFT-only (20B gpt-oss) | Paper suite (n=30) | 66.7% (20/30) | 13.3% (4/30) |

PocketTLA emitted valid TLA+ modules in 90% (18/20) of cases, with 70% (14/20) passing syntax-only parsing and 55% (11/20) passing full SANY (parse + semantic) verification.

### GRPO Checkpoint Sweep

Evaluated on the local 20-case benchmark suite (`n=20`, deterministic greedy decoding, `max_new_tokens=1536`, `fp16` on Tesla T4).

| Checkpoint | Valid Module | Syntax (Parse) | Full SANY (Parse + Sem) | Strict Pass | Non-Trivial Invariants | Truncated | Mean Tokens |
|---|---|---|---|---|---|---|---|
| SFT-100 (Baseline) | 90% (18/20) | 70% (14/20) | 55% (11/20) | 55% (11/20) | 36/41 | 2 | 539.4 |
| GRPO-25 | 90% (18/20) | 75% (15/20) | 65% (13/20) | 60% (12/20) | 36/41 | 2 | 528.0 |
| GRPO-50 | 95% (19/20) | 80% (16/20) | 60% (12/20) | 55% (11/20) | 37/41 | 1 | 482.3 |
| **GRPO-75** | **100% (20/20)** | **90% (18/20)** | **75% (15/20)** | **65% (13/20)** | 39/41 | **0** | 442.7 |
| GRPO-100 | 100% (20/20) | 85% (17/20) | 65% (13/20) | 60% (12/20) | **40/41** | 0 | **439.8** |

*All checkpoints produced 0 trivial invariant stubs (`TRUE`/`FALSE`) and 0 `<think>`-tag leaks.*

**GRPO-75** was selected (available in [abdelhamed20/PocketTLA](https://huggingface.co/abdelhamed20/PocketTLA)): it achieves the highest full SANY pass rate (**75%**, +20 points over SFT), the highest syntax-only parse rate (**90%**), the highest strict pass rate (**65%**), **100%** valid TLA+ module extraction, and **0** truncated outputs, while reducing average generation length from 539.4 to 442.7 tokens.

### GRPO-75 vs ChatTLA

| Model | Suite | SANY / Silver | TLC / Diamond |
|---|---|---|---|
| PocketTLA GRPO-75 (4B Qwen3.5) | Local benchmark (n=20) | 75% (15/20) | 0% (0/20) |
| ChatTLA repair-GRPO (20B gpt-oss) | Paper suite (n=30) | 80.0% (24/30) | 30.0% (9/30) |
