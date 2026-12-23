"""LoRA supervised fine-tuning of Qwen3.5-4B on Diamond TLA+ specifications.

Trains on the ChatML text produced by split_dataset.py, logs train/validation
loss every eval step, saves a loss plot, and (optionally) uploads each
checkpoint to the Hugging Face Hub.

Usage:
    python src/sft_train.py --train-file outputs/sft_data/train.jsonl \
        --val-file outputs/sft_data/val.jsonl [--push-to-hub]
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from huggingface_hub import HfApi, create_repo  # noqa: E402
from transformers import TrainerCallback  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402
from unsloth import FastLanguageModel  # noqa: E402

from common import ensure_dir, get_hf_token, load_config  # noqa: E402


def render_loss_plot(history: List[Dict[str, float]], out_path: str) -> None:
    """Save a train-vs-validation loss curve for the logged points."""
    steps = [h["step"] for h in history]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(steps, [h["train_loss"] for h in history], marker="o",
            linewidth=2, label="Train loss")
    ax.plot(steps, [h["eval_loss"] for h in history], marker="s",
            linewidth=2, label="Validation loss")
    ax.set_title("Train vs Validation Loss")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.set_xticks(steps)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="best")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


class LossAndCheckpointCallback(TrainerCallback):
    """Print/plot losses on evaluation and upload saved checkpoints."""

    def __init__(self, plot_path: str, repo_id: Optional[str] = None,
                 output_dir: str = "") -> None:
        self.history: List[Dict[str, float]] = []
        self.plot_path = plot_path
        self.repo_id = repo_id
        self.output_dir = output_dir
        self._last_train_loss: Optional[float] = None
        self._api = HfApi(token=get_hf_token()) if repo_id else None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        if "loss" in logs:
            self._last_train_loss = logs["loss"]
        if "eval_loss" in logs:
            self.history.append({
                "step": state.global_step,
                "train_loss": self._last_train_loss or float("nan"),
                "eval_loss": logs["eval_loss"],
            })
            last = self.history[-1]
            print(f"[step {last['step']:4d}] train {last['train_loss']:.4f} "
                  f"| val {last['eval_loss']:.4f}")
            render_loss_plot(self.history, self.plot_path)

    def on_save(self, args, state, control, **kwargs):
        if not self._api or not self.repo_id:
            return
        ckpt = os.path.join(self.output_dir or args.output_dir,
                           f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt):
            return
        try:
            # Await the upload so a shutdown cannot cut the checkpoint off.
            future = self._api.upload_folder(
                folder_path=ckpt,
                path_in_repo=f"checkpoint-{state.global_step}",
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=f"Upload checkpoint-{state.global_step}",
                run_as_future=True,
            )
            future.result()
            print(f"uploaded checkpoint-{state.global_step} to {self.repo_id}")
        except Exception as exc:  # keep training alive if the Hub is unreachable
            print(f"checkpoint upload failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--val-file", required=True)
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    sft = cfg["sft"]
    token = get_hf_token()
    out_dir = ensure_dir(cfg["paths"]["sft_output_dir"])
    plots_dir = ensure_dir(os.path.join(out_dir, "loss_plots"))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model"]["base"],
        max_seq_length=cfg["model"]["max_seq_length"],
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        load_in_4bit=False,
        token=token,
        trust_remote_code=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=sft["lora_r"],
        lora_alpha=sft["lora_alpha"],
        lora_dropout=sft["lora_dropout"],
        target_modules=sft["lora_targets"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg["project"]["seed"],
    )
    model.print_trainable_parameters()

    train_ds = load_dataset("json", data_files=args.train_file, split="train")
    val_ds = load_dataset("json", data_files=args.val_file, split="train")
    text_field = next((c for c in ("formatted_text", "text") if c in train_ds.column_names), None)
    if text_field is None:
        raise ValueError(f"no text column in {train_ds.column_names}")

    repo_id = cfg["huggingface"]["sft_adapter_repo"] if args.push_to_hub else None
    if repo_id:
        create_repo(repo_id, repo_type="model", token=token, exist_ok=True)

    bf16 = torch.cuda.is_bf16_supported()
    training_args = SFTConfig(
        output_dir=str(out_dir),
        dataset_text_field=text_field,
        max_length=cfg["model"]["max_seq_length"],
        packing=False,
        per_device_train_batch_size=sft["per_device_batch"],
        per_device_eval_batch_size=sft["per_device_batch"],
        gradient_accumulation_steps=sft["grad_accum"],
        num_train_epochs=sft["epochs"],
        learning_rate=sft["learning_rate"],
        weight_decay=sft["weight_decay"],
        lr_scheduler_type=sft["lr_scheduler"],
        # current Transformers name; warmup_ratio is deprecated
        warmup_steps=14,
        optim=sft["optimizer"],
        bf16=bf16,
        fp16=not bf16,
        logging_strategy="steps",
        logging_steps=sft["logging_steps"],
        eval_strategy="steps",
        eval_steps=sft["eval_steps"],
        save_strategy="steps",
        save_steps=sft["save_steps"],
        save_total_limit=sft["save_total_limit"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=cfg["project"]["seed"],
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=training_args,
        callbacks=[LossAndCheckpointCallback(
            os.path.join(plots_dir, "loss_comparison.png"),
            repo_id=repo_id, output_dir=str(out_dir))],
    )
    trainer.train()

    final_dir = os.path.join(out_dir, "final_lora")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"adapter saved to {final_dir}")

    if repo_id:
        HfApi(token=token).upload_folder(
            folder_path=final_dir, repo_id=repo_id, repo_type="model",
            commit_message="Upload final LoRA adapter",
        )
        print(f"pushed to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
