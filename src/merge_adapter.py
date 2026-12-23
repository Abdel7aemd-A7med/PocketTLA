"""Merge the best SFT LoRA adapter into the base model weights.

Downloads only the adapter files of one checkpoint, checks that its LoRA keys
match the base model, merges with merge_and_unload(), verifies that the weights
actually changed, and saves a standalone HF model.

Usage:
    python src/merge_adapter.py [--checkpoint checkpoint-100] [--push-to-hub]
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import re

import torch
from huggingface_hub import HfApi, snapshot_download
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import ensure_dir, get_hf_token, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default="checkpoint-100")
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    token = get_hf_token()
    base_id = cfg["model"]["base"]
    repo_id = cfg["huggingface"]["sft_adapter_repo"]
    merged_dir = ensure_dir(cfg["paths"]["merged_model_dir"])

    local_root = snapshot_download(
        repo_id=repo_id,
        allow_patterns=[f"{args.checkpoint}/*"],
        ignore_patterns=["*optimizer*", "*scheduler*", "*rng_state*",
                         "*trainer_state.json", "*training_args.bin", "*scaler*"],
        token=token,
    )
    adapter_dir = os.path.join(local_root, args.checkpoint)
    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as fh:
        adapter_cfg = json.load(fh)
    print(f"adapter: r={adapter_cfg.get('r')} alpha={adapter_cfg.get('lora_alpha')} "
          f"base={adapter_cfg.get('base_model_name_or_path')}")

    already_merged = (
        os.path.exists(os.path.join(merged_dir, "config.json"))
        and glob.glob(os.path.join(merged_dir, "*.safetensors"))
    )
    if already_merged:
        print(f"found existing merged model in {merged_dir} - skipping merge")
        return

    print(f"loading {base_id} on CPU (fp16) ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_id, dtype=torch.float16, device_map="cpu",
        low_cpu_mem_usage=True, token=token,
    )

    # Probe: do the adapter keys line up with the base parameter names?
    base_params = dict(base_model.named_parameters())
    probe_name, probe_before = None, None
    adapter_st = os.path.join(adapter_dir, "adapter_model.safetensors")
    if os.path.exists(adapter_st):
        with safe_open(adapter_st, framework="pt", device="cpu") as sf:
            lora_keys = [k for k in sf.keys() if ".lora_A" in k]
        matched = 0
        for key in lora_keys:
            cand = key[len("base_model.model."):] if key.startswith("base_model.model.") else key
            cand = re.sub(r"\.lora_A(?:\.[^.]+)?\.weight$", ".weight", cand)
            if cand in base_params:
                matched += 1
                if probe_name is None:
                    probe_name = cand
                    probe_before = base_params[cand].detach().clone()
        print(f"LoRA key match: {matched}/{len(lora_keys)}")
        if matched == 0:
            raise RuntimeError("no LoRA key matched the base model - check the prefix")

    merged = PeftModel.from_pretrained(base_model, adapter_dir).merge_and_unload()

    if probe_name is not None:
        merged_params = dict(merged.named_parameters())
        max_diff = (merged_params[probe_name].detach().float()
                    - probe_before.float()).abs().max().item()
        print(f"merge check [{probe_name}] max |delta| = {max_diff:.6f}")
        if max_diff == 0.0:
            raise RuntimeError("weights did not change after merge_and_unload (delta=0)")

    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok_src = adapter_dir if os.path.exists(
        os.path.join(adapter_dir, "tokenizer_config.json")) else base_id
    tokenizer = AutoTokenizer.from_pretrained(tok_src, token=token)
    tokenizer.save_pretrained(merged_dir)
    print(f"merged model saved to {merged_dir}")

    del merged, base_model, base_params
    gc.collect()

    if args.push_to_hub:
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model",
                        exist_ok=True, private=args.private)
        api.upload_folder(folder_path=merged_dir, repo_id=repo_id, repo_type="model")
        print(f"pushed to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
