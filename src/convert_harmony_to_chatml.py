"""Convert ChatTLA conversations from OpenAI Harmony to Qwen ChatML.

The source dataset stores each conversation with Harmony control tokens;
Qwen models are trained on ChatML, so every turn is parsed and re-rendered
with the Qwen chat template.

Usage:
    python src/convert_harmony_to_chatml.py --input data/raw.jsonl \
        --output outputs/converted/qwen.jsonl [--push-to-hub --repo-id USER/REPO]
"""
from __future__ import annotations

import argparse
from typing import Any, Dict, Optional

from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi, create_repo
from transformers import AutoTokenizer

from common import (
    apply_chat_template,
    get_hf_token,
    load_config,
    parse_harmony_to_messages,
    read_jsonl,
    write_jsonl,
)

KEEP_COLUMNS = ("seed_key", "family", "tier_name", "arm")


def convert_row(row: Dict[str, Any], tokenizer,
                enable_thinking: bool = False) -> Optional[Dict[str, Any]]:
    """Convert one Harmony row to ChatML, or return None if unusable."""
    messages = parse_harmony_to_messages(row.get("text", ""))
    roles = {m["role"] for m in messages}
    if not {"user", "assistant"} <= roles:
        return None

    converted = {col: row.get(col, "") for col in KEEP_COLUMNS}
    converted.update(
        format="qwen_chat_template",
        messages=messages,
        text=apply_chat_template(tokenizer, messages, enable_thinking),
    )
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to project.yaml")
    parser.add_argument("--input", required=True, help="Harmony JSONL file")
    parser.add_argument("--output", required=True, help="ChatML JSONL file to write")
    parser.add_argument("--push-to-hub", action="store_true",
                        help="upload the converted dataset after a successful conversion")
    parser.add_argument("--repo-id", default=None, help="dataset repo (defaults to config)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["tokenizer"], trust_remote_code=True
    )

    rows, skipped = [], 0
    for row in read_jsonl(args.input):
        converted = convert_row(row, tokenizer)
        if converted is None:
            skipped += 1
        else:
            rows.append(converted)

    print(f"converted {len(rows)} rows, skipped {skipped}")
    write_jsonl(rows, args.output)
    print(f"wrote {args.output}")

    # Upload only after the conversion succeeded.
    if args.push_to_hub:
        token = get_hf_token()
        if not token:
            raise SystemExit("HF_TOKEN is not set; cannot push to the Hub.")
        repo_id = args.repo_id or cfg["huggingface"]["sft_dataset_repo"]
        HfApi(token=token).whoami()  # fail early on a bad token
        create_repo(repo_id, repo_type="dataset", token=token, exist_ok=True)
        DatasetDict({"train": Dataset.from_list(rows)}).push_to_hub(
            repo_id=repo_id, token=token,
            commit_message="Convert ChatTLA dataset to Qwen chat format",
        )
        print(f"pushed to https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
