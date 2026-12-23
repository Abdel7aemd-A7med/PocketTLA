# Known limitations

## Model and data

- **Small verified corpus.** Only 597 unique Diamond specifications are
  available for SFT. They were duplicated (two copies) and seen for two
  epochs - four exposures per row - and validation loss started rising after
  step 100.
- **Unbalanced families.** The 4,119 rows are dominated by `mutex_locks`
  (1,463); `caches_memory` (39) and `replication_storage` (36) are too small to
  stratify reliably.
- **Truncation risk.** `MAX_SEQ_LENGTH` is 2,048 *tokens*, while the longest
  recorded row is 8,558 *characters* (p99 ~6,377). The two units are not the
  same; a naive ~4-characters-per-token estimate says most rows fit, but the
  longest rows may be truncated.
- **4B capacity.** The model must hold a protocol description, its
  invariants and a complete TLA+ module in context. No checkpoint has passed
  TLC in the 20-case benchmark.

## Training

- **RL was not completed.** 100 of 3,169 planned GRPO steps (3.2%) across two
  interrupted runs; all RL results are early-run findings.
- **Sparse, zero-variance rewards.** Most groups of four completions land in
  Bronze, which gives zero advantage.
- **Mixed precision on T4.** `bfloat16` is unsupported on the T4 and
  `float16` failed for the `qwen3_5` hybrid layers, so Unsloth ran them in
  float32 (slower, more memory).

## Evaluation

- The benchmark has 20 cases, greedy decoding, a single seed, and no
  base-model row.
- "Invariant match" is a lexical name check, not a semantic proof.
- Three validation protocols (fixed-10, inline 32-sample, comparison JSON)
  were logged with different subsets and graders; numbers are only comparable
  within a protocol.

## Repository state

- No `tla2tools.jar`, GGUF files, datasets or checkpoints are committed
  (see `.gitignore`).
- The dual-server comparison app is not part of this repository.
