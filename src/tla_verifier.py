"""Deterministic SANY/TLC verifier and tiered reward for TLA+ specifications.

A completion is graded by extracting its fenced TLA+ and CFG blocks, running
SANY, then TLC, then a Diamond check that mutates a non-trivial invariant and
requires TLC to kill the mutant. Tiers map to a cumulative reward.

This is a compact reimplementation of the notebook's grade_spec_detailed();
the mutation strategies are simplified (negate a conjunct, flip a relational
operator, bump a numeric constant).

Usage:
    python src/tla_verifier.py --tla spec.tla --cfg spec.cfg
    python src/tla_verifier.py --text completion.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

TIER_BRONZE, TIER_SILVER, TIER_GOLD, TIER_DIAMOND = 0, 1, 2, 3
TIER_NAMES = {TIER_BRONZE: "bronze", TIER_SILVER: "silver",
              TIER_GOLD: "gold", TIER_DIAMOND: "diamond"}

W_BRONZE_TO_SILVER = 0.1
W_SILVER_TO_GOLD = 0.3
W_GOLD_TO_DIAMOND = 0.6

SANY_TIMEOUT_SEC = 20
TLC_TIMEOUT_SEC = 35
TLC_MAX_HEAP = "-Xmx1g"
TLC_WORKERS = "2"
MAX_MUTATIONS_PER_SPEC = 3
REQUIRE_CLOSED_FENCES = True

CFG_KEYWORDS = {"SPECIFICATION", "INVARIANTS", "INVARIANT", "PROPERTIES", "PROPERTY",
               "CONSTANTS", "CONSTANT", "SYMMETRY", "CHECK_DEADLOCK", "VIEW", "CONSTRAINT"}


# ----------------------------------------------------------------- blocks
def mask_comments_preserve_layout(text: str) -> str:
    """Blank TLA+ comments (\\* ... and (* ... *)) while keeping offsets stable."""
    def blank(match: re.Match) -> str:
        return re.sub(r"[^\n]", " ", match.group(0))

    text = re.sub(r"\(\*.*?\*\)", blank, text, flags=re.DOTALL)
    return re.sub(r"\\\*[^\n]*", blank, text)


def extract_tla_and_cfg(text: str) -> Tuple[str, str, Optional[str], Optional[str]]:
    """Return (tla_code, cfg_code, module_name, error)."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif "<think>" in text:
        return "", "", None, "unclosed_think_tag"

    for stop in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
        if stop in text:
            text = text.split(stop, 1)[0]

    flags = re.DOTALL | re.IGNORECASE
    tla_tail = r"(.*?)```" if REQUIRE_CLOSED_FENCES else r"(.*?)(?:```|$)"
    tla_matches = re.findall(r"```tla[ \t]*\r?\n" + tla_tail, text, flags)
    cfg_matches = re.findall(r"```cfg[ \t]*\r?\n" + tla_tail, text, flags)

    tla_code = tla_matches[-1].strip() if tla_matches else ""
    cfg_code = cfg_matches[-1].strip() if cfg_matches else ""
    if not tla_code or not cfg_code:
        return tla_code, cfg_code, None, "missing_tla_or_cfg"

    clean = mask_comments_preserve_layout(tla_code)
    mod = re.search(r"(?m)^[ \t]*-{4,}[ \t]*MODULE[ \t]+([A-Za-z_][A-Za-z0-9_]*)[ \t]*-{4,}", clean)
    if not mod:
        return tla_code, cfg_code, None, "missing_module_header"
    return tla_code, cfg_code, mod.group(1), None


def extract_cfg_invariants(cfg_code: str) -> List[str]:
    """Names listed after INVARIANT/INVARIANTS in a TLC configuration."""
    invs: List[str] = []
    in_section = False
    for raw in cfg_code.splitlines():
        line = raw.split("\\*", 1)[0].strip()
        if not line:
            continue
        tokens = line.split()
        head = tokens[0].upper()
        if head in ("INVARIANT", "INVARIANTS"):
            in_section = True
            tokens = tokens[1:]
        elif head in CFG_KEYWORDS:
            in_section = False
            continue
        if in_section:
            for tok in tokens:
                if tok.upper() in CFG_KEYWORDS:
                    in_section = False
                    break
                if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tok):
                    invs.append(tok)
    return list(dict.fromkeys(invs))


# ----------------------------------------------------------------- tools
def ensure_tla_tools(jar_path: str, url: str = "https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar") -> str:
    """Download tla2tools.jar once (evaluation / GRPO only - not needed for SFT)."""
    if not os.path.exists(jar_path):
        os.makedirs(os.path.dirname(jar_path) or ".", exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, jar_path)
    return jar_path


def run_sany(work_dir: str, tla_file: str, jar: str) -> Tuple[bool, str]:
    try:
        proc = subprocess.run(["java", "-cp", jar, "tla2sany.SANY", tla_file],
                              cwd=work_dir, capture_output=True, text=True,
                              timeout=SANY_TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        return False, "SANY_TIMEOUT"
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    ok = (proc.returncode == 0 and "*** Parse Error" not in out
          and "Semantic errors:" not in out)
    return ok, out


def run_tlc(work_dir: str, tla_file: str, cfg_file: str, jar: str) -> Tuple[str, str]:
    try:
        proc = subprocess.run(
            ["java", TLC_MAX_HEAP, "-XX:+UseParallelGC", "-cp", jar,
             "tlc2.TLC", "-config", cfg_file, "-workers", TLC_WORKERS,
             "-cleanup", tla_file],
            cwd=work_dir, capture_output=True, text=True, timeout=TLC_TIMEOUT_SEC)
    except subprocess.TimeoutExpired:
        return "TIMEOUT", "TLC_TIMEOUT"
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if "Model checking completed. No error has been found." in out:
        return "PASS", out
    if re.search(r"Invariant\s+\S+\s+is violated", out) or "Error: Invariant" in out:
        return "INV_VIOLATION", out
    return "FAIL", out


# ----------------------------------------------------------------- Diamond
def operator_body(tla_code: str, op_name: str) -> Optional[Tuple[int, int, str]]:
    """Find a zero-argument operator definition and return (start, end, body)."""
    clean = mask_comments_preserve_layout(tla_code)
    head = re.search(rf"(?m)^[ \t]*{re.escape(op_name)}[ \t]*==", clean)
    if not head:
        return None
    start = head.end()
    rest = clean[start:]
    nxt = re.search(r"(?m)^[ \t]*[A-Za-z_][A-Za-z0-9_]*(?:\([^)]*\))?[ \t]*==", rest)
    end = start + (nxt.start() if nxt else len(rest))
    return start, end, tla_code[start:end].strip()


def is_trivial_true(body: str) -> bool:
    compact = re.sub(r"\s+", "", body)
    if compact in ("TRUE", "True"):
        return True
    if re.fullmatch(r"(\d+)=(\d+)", compact):
        a, _, b = compact.partition("=")
        return a == b
    return False


def variables_of(tla_code: str) -> List[str]:
    clean = mask_comments_preserve_layout(tla_code)
    names: List[str] = []
    for match in re.finditer(r"(?m)^[ \t]*(VARIABLES?|VARIABLE)\b(.*)$", clean):
        tail = match.group(2)
        tail = re.split(r"[=\-]{2,}|\\\*", tail)[0]
        for tok in re.split(r"[,\s]+", tail):
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tok):
                names.append(tok)
    return names


def references_any_variable(tla_code: str, body: str) -> bool:
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", body))
    return bool(words & set(variables_of(tla_code)))


def mutate_negate_conjunct(body: str) -> List[str]:
    """Negate the first top-level conjunct, or the whole body."""
    if "/\\" in body:
        first, _, rest = body.partition("/\\")
        if first.strip():
            return [f"/\\ ~({first.strip()})\n/\\ {rest.strip()}"]
    stripped = body.strip()
    return [f"~({stripped})"] if stripped else []


def mutate_flip_relational(body: str) -> List[str]:
    """Flip the first relational operator to its negation."""
    pairs = [("\\in", "\\notin"), ("<=", ">"), (">=", "<"), ("=", "#"), ("#", "="),
             ("<", ">="), (">", "<=")]
    for old, new in pairs:
        pattern = re.escape(old) if old.startswith("\\") else rf"(?<![<>=\\#{old[0]}]){re.escape(old)}(?![=>])"
        match = re.search(pattern, body)
        if match:
            return [body[:match.start()] + new + body[match.end():]]
    return []


def mutate_bump_constant(body: str) -> List[str]:
    """Increment the first numeric literal (a stand-in for constant swapping)."""
    match = re.search(r"\b(\d+)\b", body)
    if not match:
        return []
    new_value = str(int(match.group(1)) + 1)
    return [body[:match.start(1)] + new_value + body[match.end(1):]]


def deterministic_seed(tla_code: str, cfg_code: str) -> int:
    digest = hashlib.blake2b((tla_code + "\n---\n" + cfg_code).encode("utf-8"),
                            digest_size=8).digest()
    return int.from_bytes(digest, "big")


def check_diamond(tla_code: str, cfg_code: str, mod_name: str, rng: random.Random,
                  jar: str, max_trials: int = MAX_MUTATIONS_PER_SPEC) -> Tuple[bool, str]:
    """True only if TLC rejects a mutation of a non-trivial invariant."""
    invs = extract_cfg_invariants(cfg_code)
    if not invs:
        return False, "no_invariant_in_cfg"

    spans = []
    for inv in invs:
        span = operator_body(tla_code, inv)
        if span is None:
            continue
        if is_trivial_true(span[2]):
            return False, f"tautological_invariant:{inv}"
        if not references_any_variable(tla_code, span[2]):
            return False, f"constant_only_invariant:{inv}"
        spans.append((inv, span))

    if not spans:
        return False, "invariant_defs_not_found"

    rng.shuffle(spans)
    tried = 0
    seen = set()
    survival = ""
    for inv_name, (start, end, body) in spans:
        for op_name, candidates in (
            ("negate_conjunct", mutate_negate_conjunct(body)),
            ("flip_relational", mutate_flip_relational(body)),
            ("bump_constant", mutate_bump_constant(body)),
        ):
            rng.shuffle(candidates)
            for mutated in candidates:
                if tried >= max_trials:
                    break
                mutant = tla_code[:start] + mutated + tla_code[end:]
                if mutant in seen:
                    continue
                seen.add(mutant)
                with tempfile.TemporaryDirectory() as tmp:
                    tla_file, cfg_file = f"{mod_name}.tla", f"{mod_name}.cfg"
                    with open(os.path.join(tmp, tla_file), "w", encoding="utf-8") as fh:
                        fh.write(mutant + "\n")
                    with open(os.path.join(tmp, cfg_file), "w", encoding="utf-8") as fh:
                        fh.write(cfg_code + "\n")
                    sany_ok, _ = run_sany(tmp, tla_file, jar)
                    if not sany_ok:
                        continue
                    tried += 1
                    status, _ = run_tlc(tmp, tla_file, cfg_file, jar)
                    if status == "INV_VIOLATION":
                        return True, f"killed_by:{op_name}:{inv_name}"
                    if status == "PASS":
                        survival = f"{op_name}:{inv_name}"
    return False, (f"survived:{survival}" if survival else "no_effective_mutation")


# ----------------------------------------------------------------- grading
@dataclass
class Grade:
    tier: int
    tier_name: str
    reason: str


def grade_spec_detailed(completion_text: str, jar: str,
                        seed: Optional[int] = None) -> Grade:
    """Full SANY -> TLC -> Diamond grading of one completion."""
    tla_code, cfg_code, mod_name, err = extract_tla_and_cfg(completion_text)
    if err or not mod_name:
        return Grade(TIER_BRONZE, "bronze", err or "missing_tla_cfg_or_module")

    rng = random.Random(deterministic_seed(tla_code, cfg_code) if seed is None else seed)
    with tempfile.TemporaryDirectory() as tmp:
        tla_file, cfg_file = f"{mod_name}.tla", f"{mod_name}.cfg"
        with open(os.path.join(tmp, tla_file), "w", encoding="utf-8") as fh:
            fh.write(tla_code + "\n")
        with open(os.path.join(tmp, cfg_file), "w", encoding="utf-8") as fh:
            fh.write(cfg_code + "\n")

        sany_ok, _ = run_sany(tmp, tla_file, jar)
        if not sany_ok:
            return Grade(TIER_BRONZE, "bronze", "sany_failed")

        tlc_status, _ = run_tlc(tmp, tla_file, cfg_file, jar)
        if tlc_status != "PASS":
            return Grade(TIER_SILVER, "silver", f"tlc_{tlc_status.lower()}")

        killed, why = check_diamond(tla_code, cfg_code, mod_name, rng, jar)
        if killed:
            return Grade(TIER_DIAMOND, "diamond", why)
        return Grade(TIER_GOLD, "gold", why)


def compute_paper_reward(tau_in: int, tau_out: int) -> float:
    """Cumulative reward for moving from the input tier to the output tier."""
    reward = 0.0
    for boundary, weight in ((TIER_SILVER, W_BRONZE_TO_SILVER),
                             (TIER_GOLD, W_SILVER_TO_GOLD),
                             (TIER_DIAMOND, W_GOLD_TO_DIAMOND)):
        if tau_in < boundary <= tau_out:
            reward += weight
    return round(reward, 6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="file with a model completion")
    parser.add_argument("--tla", help=".tla file")
    parser.add_argument("--cfg", help=".cfg file")
    parser.add_argument("--jar", default=os.environ.get("TLA2TOOLS_JAR", "tla2tools.jar"))
    args = parser.parse_args()

    if args.text:
        with open(args.text, encoding="utf-8") as fh:
            completion = fh.read()
    elif args.tla and args.cfg:
        with open(args.tla, encoding="utf-8") as fh:
            tla = fh.read()
        with open(args.cfg, encoding="utf-8") as fh:
            cfg = fh.read()
        completion = f"```tla\n{tla}\n```\n```cfg\n{cfg}\n```"
    else:
        parser.error("pass --text or both --tla and --cfg")

    grade = grade_spec_detailed(completion, args.jar)
    print(json.dumps({"tier": grade.tier, "tier_name": grade.tier_name,
                      "reason": grade.reason,
                      "reward_from_bronze": compute_paper_reward(TIER_BRONZE, grade.tier)},
                     indent=2))


if __name__ == "__main__":
    main()
