"""Split ChatTLA into SFT train/validation sets (Diamond rows only).

Unique Diamond rows are split 95/5 first, then each split is concatenated
with itself, so every sample appears exactly twice - the upsampling used by
the SFT run.

Usage:
    python src/split_dataset.py --input data/train.parquet --output-dir outputs/sft_data
"""
from __future__ import annotations

import argparse
import os

from datasets import concatenate_datasets, load_dataset
from transformers import AutoTokenizer

from common import apply_chat_template, ensure_dir, load_config


def build_formatted_text(example, tokenizer):
    """Render a row to ChatML text, accepting messages or an existing text column."""
    if isinstance(example.get("messages"), list):
        msgs = [{"role": m["role"], "content": m["content"]}
                for m in example["messages"] if m.get("content")]
        return {"formatted_text": apply_chat_template(tokenizer, msgs)}
    text = example.get("text") or example.get("formatted_text") or ""
    return {"formatted_text": str(text)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--input", required=True, help="ChatTLA parquet or JSONL file")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = args.output_dir or os.path.join(cfg["paths"]["sft_output_dir"], "data")
    ensure_dir(out_dir)

    if args.input.lower().endswith(".parquet"):
        raw_ds = load_dataset("parquet", data_files=args.input, split="train")
    else:
        raw_ds = load_dataset("json", data_files=args.input, split="train")

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["tokenizer"], trust_remote_code=True
    )

    # 1) keep only Diamond rows
    tier_col = next((c for c in ("tier_name", "tier", "quality_tier", "level")
                     if c in raw_ds.column_names), None)
    if tier_col is None:
        raise ValueError(f"no tier column in {raw_ds.column_names}")
    diamond = raw_ds.filter(
        lambda row: str(row.get(tier_col, "")).strip().lower() == "diamond"
    )
    print(f"diamond rows: {len(diamond):,}")

    formatted = diamond.map(
        lambda ex: build_formatted_text(ex, tokenizer), remove_columns=diamond.column_names
    ).filter(lambda ex: len(ex["formatted_text"].strip()) > 0)

    # 2) split unique rows first, then duplicate each split once
    split = formatted.train_test_split(test_size=cfg["sft"]["val_ratio"],
                                       seed=cfg["project"]["seed"])
    train_ds = concatenate_datasets([split["train"], split["train"]])
    eval_ds = concatenate_datasets([split["test"], split["test"]])

    print(f"train: {len(train_ds):,} rows ({len(split['train']):,} unique)")
    print(f"eval : {len(eval_ds):,} rows ({len(split['test']):,} unique)")

    # 3) save JSONL + parquet for both splits
    train_ds.to_json(os.path.join(out_dir, "train.jsonl"), force_ascii=False)
    eval_ds.to_json(os.path.join(out_dir, "val.jsonl"), force_ascii=False)
    train_ds.to_parquet(os.path.join(out_dir, "train.parquet"))
    eval_ds.to_parquet(os.path.join(out_dir, "val.parquet"))
    print(f"files written to {out_dir}")


if __name__ == "__main__":
    main()
