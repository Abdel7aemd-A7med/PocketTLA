"""Prepare prompt-only GRPO data from the Gold rows of ChatTLA.

Each Gold row is reduced to its user prompt: the assistant answer is dropped
and an empty think block is appended, so the policy generates a specification
from scratch. The 90/10 split is stratified by family while seed_key groups
stay disjoint between train and validation.

Usage:
    python src/prepare_grpo_data.py --input data/train.parquet --output-dir outputs/grpo_data
"""
from __future__ import annotations

import argparse
import os
import random
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from common import ensure_dir, load_config

ASSISTANT_MARKER = "<|im_start|>assistant"
EMPTY_THINK_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def to_msg_list(msgs: Any) -> Optional[List[Dict[str, Any]]]:
    """Normalise the parquet 'messages' column (ndarray / JSON string / list)."""
    if isinstance(msgs, np.ndarray):
        return msgs.tolist()
    if isinstance(msgs, str) and msgs.strip():
        import json
        try:
            parsed = json.loads(msgs)
        except ValueError:
            return None
        return parsed if isinstance(parsed, (list, tuple)) else None
    if isinstance(msgs, (list, tuple)):
        return list(msgs)
    return None


def strip_to_grpo_prompt(row: pd.Series, drop_system: bool = False) -> str:
    """Keep everything before the assistant turn and append an empty think block."""
    msgs = to_msg_list(row.get("messages"))
    if msgs:
        parts = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip().lower()
            if role == "assistant":
                break
            if drop_system and role == "system":
                continue
            content = m.get("content")
            if content is None:
                continue
            content = str(content).strip()
            if content:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if parts:
            return "".join(parts) + EMPTY_THINK_SUFFIX

    # fallback: an already-rendered text column
    for col in ("formatted_text", "text"):
        value = row.get(col)
        if isinstance(value, str) and value.strip():
            idx = value.find(ASSISTANT_MARKER)
            if idx != -1:
                return value[:idx] + EMPTY_THINK_SUFFIX
    return ""


def stratified_group_split(df: pd.DataFrame, val_ratio: float, seed: int,
                           family_col: str = "family",
                           group_col: str = "seed_key") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by seed_key groups, stratified by family, with no key overlap."""
    rng = random.Random(seed)
    val_keys: set[str] = set()
    for _, part in df.groupby(family_col):
        keys = sorted(part[group_col].dropna().unique())
        rng.shuffle(keys)
        n_val = max(1, round(len(keys) * val_ratio)) if keys else 0
        val_keys.update(keys[:n_val])

    is_val = df[group_col].isin(val_keys)
    train_df, val_df = df[~is_val].copy(), df[is_val].copy()
    assert not set(train_df[group_col]) & set(val_df[group_col]), "seed_key overlap"
    return train_df, val_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--input", required=True, help="ChatTLA parquet file")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--drop-system", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = ensure_dir(args.output_dir or os.path.join(cfg["paths"]["grpo_output_dir"], "data"))

    df = pd.read_parquet(args.input)
    tier_col = next((c for c in ("tier_name", "tier", "grade") if c in df.columns), None)
    if tier_col is None:
        raise ValueError(f"no tier column in {list(df.columns)}")

    gold = df[df[tier_col].astype(str).str.strip().str.lower() == "gold"].copy()
    print(f"gold rows: {len(gold)}")

    gold["prompt"] = gold.apply(
        lambda row: strip_to_grpo_prompt(row, drop_system=args.drop_system), axis=1
    )
    gold = gold[gold["prompt"].str.len() > 0].reset_index(drop=True)
    before = len(gold)
    gold = gold.drop_duplicates(subset="prompt").reset_index(drop=True)
    print(f"dropped {before - len(gold)} duplicate prompts")

    train_df, val_df = stratified_group_split(
        gold, val_ratio=0.10, seed=cfg["project"]["seed"]
    )
    keep_cols = ["prompt", "seed_key", "family", "arm", "format", "tier_name"]
    keep_cols = [c for c in keep_cols if c in gold.columns]
    for name, part in (("train", train_df), ("val", val_df)):
        part[keep_cols].to_parquet(os.path.join(out_dir, f"{name}.parquet"))
        part[keep_cols].to_json(os.path.join(out_dir, f"{name}.jsonl"),
                               orient="records", lines=True, force_ascii=False)

    print(f"train: {len(train_df):,} | val: {len(val_df):,} "
          f"(seed_key overlap: 0)")
    print(f"files written to {out_dir}")


if __name__ == "__main__":
    main()
