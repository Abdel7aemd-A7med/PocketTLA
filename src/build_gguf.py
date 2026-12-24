"""Build the Q4_K_M GGUF of PocketTLA GRPO-75 from the published adapters.

Merges SFT checkpoint-100, then GRPO checkpoint-75, into Qwen3.5-4B-text-only
(W += alpha/r * B @ A), converts to GGUF with llama.cpp and quantizes.

Usage:
    git clone --depth 1 https://github.com/ggml-org/llama.cpp
    pip install torch safetensors huggingface_hub transformers ./llama.cpp/gguf-py
    python src/build_gguf.py --llama-cpp llama.cpp     # needs llama-quantize on PATH
    llama-server -m build/pockettla-grpo75-Q4_K_M.gguf -c 65536 --jinja

Needs about 30 GB of free disk.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

BASE = "principled-intelligence/Qwen3.5-4B-text-only"
ADAPTERS = [  # merge order matters: GRPO was trained on the merged SFT model
    ("abdelhamed20/qwen35-4b-tla-sft", "checkpoint-100"),
    ("abdelhamed20/PocketTLA", "checkpoint-75"),
]
BASE_FILES = ["config.json", "generation_config.json", "tokenizer.json",
              "tokenizer_config.json", "chat_template.jinja"]


def merge(out: Path) -> None:
    weights_path = hf_hub_download(BASE, "model.safetensors")
    weights = load_file(weights_path)
    with safe_open(weights_path, framework="pt") as f:
        meta = f.metadata()

    for repo, ckpt in ADAPTERS:
        cfg = json.loads(Path(hf_hub_download(repo, f"{ckpt}/adapter_config.json")).read_text())
        if any(cfg.get(k) for k in ("use_dora", "use_rslora", "modules_to_save",
                                    "rank_pattern", "alpha_pattern")):
            sys.exit(f"{repo}: not a plain LoRA adapter")
        scale = cfg["lora_alpha"] / cfg["r"]
        lora = load_file(hf_hub_download(repo, f"{ckpt}/adapter_model.safetensors"))
        a_keys = [k for k in lora if ".lora_A" in k]
        if len(a_keys) * 2 != len(lora):
            sys.exit(f"{repo}: unexpected non-LoRA tensors")
        for ka in a_keys:
            target = re.sub(r"\.lora_A(?:\.[^.]+)?\.weight$", ".weight", ka)
            target = target.removeprefix("base_model.model.")
            if target not in weights:  # base file uses model.language_model.layers.*
                target = target.replace("model.layers.", "model.language_model.layers.", 1)
            if target not in weights:
                sys.exit(f"{repo}: no base tensor for {ka}")
            w = weights[target]
            delta = scale * (lora[ka.replace(".lora_A", ".lora_B")].float() @ lora[ka].float())
            if delta.shape != w.shape:
                sys.exit(f"{repo}: shape mismatch on {target}")
            weights[target] = (w.float() + delta).to(w.dtype)
        print(f"{repo}/{ckpt}: merged {len(a_keys)} modules (r={cfg['r']}, alpha={cfg['lora_alpha']})")

    out.mkdir(parents=True, exist_ok=True)
    save_file(weights, out / "model.safetensors", metadata=meta)
    for name in BASE_FILES:
        shutil.copy(hf_hub_download(BASE, name), out / name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--llama-cpp", type=Path, required=True, help="llama.cpp source checkout")
    ap.add_argument("--out", type=Path, default=Path("build"))
    args = ap.parse_args()
    quantize = shutil.which("llama-quantize")
    convert = args.llama_cpp / "convert_hf_to_gguf.py"
    if not quantize or not convert.exists():
        sys.exit("need llama-quantize on PATH and --llama-cpp pointing at a llama.cpp checkout")

    merged = args.out / "merged"
    f16 = args.out / "pockettla-grpo75-f16.gguf"
    q4 = args.out / "pockettla-grpo75-Q4_K_M.gguf"
    merge(merged)
    subprocess.run([sys.executable, str(convert), str(merged), "--outtype", "f16",
                    "--outfile", str(f16)], check=True)
    subprocess.run([quantize, str(f16), str(q4), "Q4_K_M"], check=True)
    print("built", q4)


if __name__ == "__main__":
    main()
