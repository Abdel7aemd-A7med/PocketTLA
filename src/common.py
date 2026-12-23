"""Shared helpers for the PocketTLA pipeline.

All scripts in src/ import from this module so that configuration loading,
token handling, the Harmony parser and the chat-template call exist once.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "project.yaml"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

# One Harmony turn: <|start|>role[<|channel|>...]<|message|>content
HARMONY_TURN_RE = re.compile(
    r"<\|start\|>(user|assistant|system)(?:<\|channel\|>[^<|]+)?<\|message\|>"
    r"(.*?)(?=(?:<\|start\|>|<\|end\|>|$))",
    re.DOTALL,
)

# Any special token such as <|end|>, <|return|> or <|channel|>.
SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")


def _expand(value: Any) -> Any:
    """Resolve ${VAR} / ${VAR:-default} entries against the environment."""
    if isinstance(value, str):
        return _ENV_PATTERN.sub(
            lambda m: os.environ.get(m.group(1), m.group(2) or ""), value
        )
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load config/project.yaml with environment-variable expansion."""
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as fh:
        return _expand(yaml.safe_load(fh))


def get_hf_token() -> Optional[str]:
    """Return the Hugging Face token from the environment (never hardcode it)."""
    return os.environ.get("HF_TOKEN") or None


def parse_harmony_to_messages(raw_text: str) -> List[Dict[str, str]]:
    """Parse an OpenAI Harmony conversation into role/content messages.

    Falls back to a plain ``<|message|>`` split when the text uses a simpler
    separator instead of the full Harmony tags.
    """
    messages: List[Dict[str, str]] = []
    for role, content in HARMONY_TURN_RE.findall(raw_text):
        cleaned = SPECIAL_TOKEN_RE.sub("", content).strip()
        if cleaned:
            messages.append({"role": role.strip(), "content": cleaned})

    if not messages and "<|message|>" in raw_text:
        parts = raw_text.split("<|message|>")
        if len(parts) >= 3:
            for role, part in (("user", parts[1]), ("assistant", parts[2])):
                cleaned = SPECIAL_TOKEN_RE.sub("", part).strip()
                if cleaned:
                    messages.append({"role": role, "content": cleaned})
    return messages


def apply_chat_template(tokenizer, messages: List[Dict[str, str]],
                        enable_thinking: bool = False) -> str:
    """Render messages with the Qwen chat template.

    Older tokenizers do not accept ``enable_thinking``; fall back politely.
    """
    kwargs = {"tokenize": False, "add_generation_prompt": False}
    try:
        return tokenizer.apply_chat_template(
            messages, enable_thinking=enable_thinking, **kwargs
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def ensure_dir(path: os.PathLike | str) -> Path:
    """Create a directory if needed and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path: os.PathLike | str) -> Iterator[Dict[str, Any]]:
    """Yield non-empty JSON lines from a file."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(rows: Iterable[Dict[str, Any]], path: os.PathLike | str) -> None:
    """Write dictionaries as JSON lines (UTF-8, no ASCII escaping)."""
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
