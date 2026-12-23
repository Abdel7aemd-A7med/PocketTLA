# Training notes

Every number below is taken from the notebook's own outputs (the raw notebook
is not committed; the cleaned copy is `notebooks/pocket_tla_pipeline.ipynb`).

## Data

| Item | Value |
|---|---|
| ChatTLA rows | 4,119 (Gold 3,522 · Diamond 597) |
| Arms | safety 3,609 · liveness 510 |
| Families | 9 (largest: mutex_locks 1,463; smallest: replication_storage 36) |
| Text length (chars) | mean 3,581 · p50 3,324 · p95 5,536 · p99 6,377 · max 8,558 |

## SFT

| Item | Value |
|---|---|
| Input rows | 597 Diamond |
| Split (unique) | 567 train / 30 validation (5%, seed 42) |
| After duplication | 1,134 train / 60 validation (each row twice) |
| Epochs | 2 (planned 284 steps) |
| LoRA | r = 32, alpha = 64, dropout 0.0, 42,467,328 trainable params (0.9997%) |
| Batch | 2 per device x 4 accumulation = 8 effective |
| LR / schedule | 2e-4, cosine, warmup ratio 0.05 |
| Hardware | 1x Tesla T4 14.562 GB, FP32 fallback for the hybrid `qwen3_5` layers |

Logged loss:

| Step | Train | Validation |
|---|---|---|
| 50 | 0.5627 | 0.5993 |
| 100 | 0.4823 | **0.5729 (best)** |
| 150 | 0.3915 | 0.5868 |
| 200 | 0.2348 | 0.5940 |

The progress bar of the logged run ends at **216/284 (Epoch 1.51/2)** before a
`KeyboardInterrupt`; the last loss was logged at step 200. `save_steps=100`
with `eval_steps=50` means step 150 was evaluated but never saved. The code
writes `final_lora` at the end, but no SFT output is part of this repository -
the merge stage used `checkpoint-100` from the Hub, which is also the
lowest-validation-loss checkpoint.

## GRPO

| Item | Value |
|---|---|
| Prompts | 3,522 Gold rows -> 3,169 train / 353 validation (90/10) |
| Group size | G = 4 |
| LoRA | r = 16, alpha = 32, 4-bit NF4 policy |
| Beta / temperature | 0.02 / 0.7 |
| Learning rate | 5e-6, cosine, 15 warmup steps |
| Steps executed | 100 of 3,169 (3.2%, two interrupted runs) |
| Checkpoints | 25, 50, 75, 100 |

## Benchmarks (20 cases)

| Model | SANY | TLC |
|---|---|---|
| SFT checkpoint-100 | 11/20 | 0/20 |
| GRPO checkpoint-25 | 12/20 | 0/20 |
| GRPO checkpoint-50 | **16/20** | 0/20 |
| GRPO checkpoint-75 | 15/20 | 0/20 |
| GRPO checkpoint-100 | 14/20 | 0/20 |

## Hardware and deployment

Training ran on a single Kaggle T4. Quantized inference (Q4_K_M GGUF via
`llama-server`) runs locally on CPU; the comparison web app is an external
component kept in its own repository.

## Notebook vs `src/`

`src/` is a clean refactor of the notebook, which stays in the repo as the
original record (with outputs stripped). The refactor:

- reads paths and `HF_TOKEN` from `config/project.yaml` / the environment -
  no Kaggle paths, hardcoded username or `kaggle_secrets`;
- keeps the Harmony regex and the chat-template call in one shared module;
- downloads/uses `tla2tools.jar` only in evaluation and GRPO, never in SFT;
- replaces `warmup_ratio` with `warmup_steps` and awaits Hub checkpoint
  uploads instead of fire-and-forget futures;
- separates the tokenizer used for conversion (the public Qwen tokenizer)
  from the text-only checkpoint used for training, both config entries.

The deprecated `HF_HUB_ENABLE_HF_TRANSFER` flag is not set anywhere; if faster
Hub transfers are needed, use `HF_XET_HIGH_PERFORMANCE` instead.

