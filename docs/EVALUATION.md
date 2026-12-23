# Evaluation

Numbers only. The machine-readable version lives in
[`results/metrics_summary.json`](../results/metrics_summary.json) and
[`results/metrics_summary.csv`](../results/metrics_summary.csv).

Reference numbers come from the published TLA-Prover evaluation; they use a
different split, harness and metric setup.

## Evaluation setup

| Item | Value |
|---|---|
| Benchmark | TLA+ benchmark, 20 cases (BM001-BM020) |
| Decoding | Greedy, single-shot, one full specification per case |
| Grading | Extract fenced TLA+/CFG blocks -> SANY -> TLC |
| SANY timeout | 20 s |
| TLC timeout | 30 s (SFT benchmark), 35 s (GRPO reward) |
| Tools | tla2tools.jar v1.7.4 |
| Invariant check | Lexical: expected invariant names found in the text (not a semantic proof) |

## 1. SFT Training Progress

| Step | Train Loss | Val Loss |
|---|---|---|
| 50 | 0.5627 | 0.5993 |
| 100 | 0.4823 | **0.5729** |
| 150 | 0.3915 | 0.5868 |
| 200 | 0.2348 | 0.5940 |

Training stopped at 216/284 (Epoch 1.51/2); checkpoint-100 achieved the best
validation loss and was merged for GRPO.

## 2. SFT Comparison

| Model | Evaluation | SANY / Silver | TLC / Diamond |
|---|---|---|---|
| PocketTLA SFT-100 | Benchmark (n=20) | 55% (11/20) | 0% (0/20) |
| TLA-Prover SFT | 30-problem suite (n=30) | 66.7% | 13.3% (4/30) |

TLA-Prover reports Silver/Gold/Diamond tiers (SANY parse / TLC verify /
mutation killed); its Gold and Diamond scores are equal. PocketTLA also
emitted TLA+/CFG blocks in 90% (18/20) of cases.

## 3. GRPO Checkpoint Sweep

### Benchmark Suite (n=20)

| Checkpoint | SANY / Silver | TLC / Diamond | Mean Reward | Mean Tokens |
|---|---|---|---|---|
| GRPO-25 | 60% (12/20) | 0% (0/20) | 0.065 | 411.4 |
| **GRPO-50** | **80% (16/20)** | 0% (0/20) | **0.080** | 417.0 |
| GRPO-75 | 75% (15/20) | 0% (0/20) | 0.075 | 511.6 |
| GRPO-100 | 70% (14/20) | 0% (0/20) | 0.070 | 505.3 |

### Fixed-10 Validation (n=10)

| Checkpoint | SANY / Silver | TLC / Diamond | Mean Reward |
|---|---|---|---|
| GRPO-25 | 40% (4/10) | 20% (2/10) | 0.220 |
| **GRPO-50** | 40% (4/10) | 20% (2/10) | 0.220 |
| GRPO-75 | 80% (8/10) | 10% (1/10) | 0.170 |
| GRPO-100 | 60% (6/10) | 0% (0/10) | 0.060 |

GRPO-50 is selected: it leads the n=20 sweep on SANY and mean reward, and ties
GRPO-25 on the fixed-10 protocol (mean reward 0.220, TLC 20%). Fixed-10 counts
are exact from n=10 and the logged percentages.

## 4. GRPO Comparison

| Model | Evaluation | SANY / Silver | TLC / Diamond | Mean Reward |
|---|---|---|---|---|
| PocketTLA GRPO-50 | Benchmark sweep (n=20) | 80% (16/20) | 0% (0/20) | 0.080 |
| PocketTLA GRPO-50 | Fixed-10 validation (n=10) | 40% (4/10) | 20% (2/10) | 0.220 |
| TLA-Prover final | 30-problem suite (n=30) | 80% | 30% (9/30) | — |

The two GRPO-50 rows come from separate evaluation protocols and are never
merged. The reference model uses a different split, harness and metric setup.
