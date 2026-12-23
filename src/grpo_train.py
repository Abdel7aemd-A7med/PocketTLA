"""GRPO training of Qwen3.5-4B with a deterministic SANY/TLC verifier reward.

The policy starts from the merged SFT weights, samples G completions per
prompt-only Gold row, and is rewarded by the tier ladder implemented in
tla_verifier.py (Bronze 0.0 -> Silver 0.1 -> Gold 0.4 -> Diamond 1.0 for a
Bronze input).

Usage:
    python src/grpo_train.py --train-file outputs/grpo_data/train.parquet \
        [--val-file outputs/grpo_data/val.parquet]
"""
from __future__ import annotations

import argparse
import inspect
from typing import Any, List

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

from common import ensure_dir, get_hf_token, load_config
from tla_verifier import (
    TIER_BRONZE,
    compute_paper_reward,
    ensure_tla_tools,
    grade_spec_detailed,
)

JAR: str = "tla2tools.jar"  # set from config in main()


def _completion_text(completion: Any) -> str:
    """GRPO completions are strings or chat-style message lists."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "".join(str(part.get("content", "")) for part in completion
                       if isinstance(part, dict))
    return str(completion)


def verifier_reward(completions: List[Any], **kwargs) -> List[float]:
    """Reward every completion by its verifier tier."""
    rewards = []
    for completion in completions:
        grade = grade_spec_detailed(_completion_text(completion), JAR)
        rewards.append(compute_paper_reward(TIER_BRONZE, grade.tier))
    return rewards


def _build_grpo_config(cfg, out_dir) -> GRPOConfig:
    """Build GRPOConfig, passing optional arguments only if TRL supports them."""
    grpo = cfg["grpo"]
    kwargs = dict(
        output_dir=str(out_dir),
        use_vllm=False,
        learning_rate=grpo["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_steps=grpo["warmup_steps"],
        optim="adamw_8bit",
        fp16=True,
        bf16=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=grpo["num_generations"],
        temperature=grpo["temperature"],
        beta=grpo["beta"],
        logging_steps=1,
        save_steps=grpo["eval_save_steps"],
        save_total_limit=2,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to="none",
        seed=cfg["project"]["seed"],
        num_train_epochs=1,
    )
    # TRL occasionally renames these; pass them only when the installed
    # version still accepts them.
    sig_params = set(inspect.signature(GRPOConfig.__init__).parameters)
    if "max_completion_length" in sig_params:
        kwargs["max_completion_length"] = grpo["max_completion_tokens"]
    if "max_prompt_length" in sig_params:
        kwargs["max_prompt_length"] = grpo["max_prompt_tokens"]
    return GRPOConfig(**kwargs)


def main() -> None:
    global JAR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", default=None)
    parser.add_argument("--merged-model", default=None,
                        help="merged SFT model (defaults to config paths.merged_model_dir)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    grpo = cfg["grpo"]
    token = get_hf_token()
    out_dir = ensure_dir(cfg["paths"]["grpo_output_dir"])
    JAR = ensure_tla_tools(cfg["paths"]["tla_tools_jar"])

    model_dir = args.merged_model or cfg["paths"]["merged_model_dir"]
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        ),
        device_map="auto",
        token=token,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_dir, token=token)

    train_ds = load_dataset("parquet", data_files=args.train_file, split="train")
    val_ds = (load_dataset("parquet", data_files=args.val_file, split="train")
              if args.val_file else None)

    peft_config = LoraConfig(
        r=grpo["lora_r"],
        lora_alpha=grpo["lora_alpha"],
        lora_dropout=grpo["lora_dropout"],
        target_modules=cfg["sft"]["lora_targets"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = _build_grpo_config(cfg, out_dir)

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[verifier_reward],
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=peft_config,
    )
    trainer.train()

    final_dir = str(out_dir / "final_grpo_lora")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"GRPO adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
