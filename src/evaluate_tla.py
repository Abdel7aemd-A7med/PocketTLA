"""Grade a benchmark results file with SANY/TLC and summarize it.

Each result row must provide: id, name, difficulty, has_tla, has_cfg,
expected_invariants, and the generated TLA+/CFG (paths or code). Rows are
graded exactly like the notebook's benchmark cell: SANY must parse, TLC must
report no error, and expected invariant names are matched lexically.

Usage:
    python src/evaluate_tla.py --results outputs/benchmark_results.jsonl \
        --summary outputs/benchmark_summary.csv
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, List

import pandas as pd

from common import load_config
from tla_verifier import ensure_tla_tools, run_sany, run_tlc


def grade_row(row: Dict[str, Any], jar: str) -> Dict[str, Any]:
    """Grade one benchmark row and return its summary fields."""
    expected = row.get("expected_invariants", [])
    tla_code = row.get("tla_code", "")
    found = [inv for inv in expected if re.search(rf"\b{re.escape(inv)}\b", tla_code)]

    sany_ok, tlc_status = False, "skipped"
    tla_path, cfg_path = row.get("tla_path"), row.get("cfg_path")

    if row.get("has_tla") and tla_path and os.path.exists(tla_path):
        spec_dir = os.path.dirname(tla_path)
        tla_file = os.path.basename(tla_path)
        sany_ok, _ = run_sany(spec_dir, tla_file, jar)
        if sany_ok and row.get("has_cfg") and cfg_path and os.path.exists(cfg_path):
            tlc_status, _ = run_tlc(spec_dir, tla_file, os.path.basename(cfg_path), jar)
        elif sany_ok:
            tlc_status = "NO_CFG"
        else:
            tlc_status = "SANY_FAIL"
    else:
        tlc_status = "NO_TLA"

    return {
        "id": row.get("id"),
        "name": row.get("name"),
        "diff": row.get("difficulty"),
        "has_tla": bool(row.get("has_tla")),
        "has_cfg": bool(row.get("has_cfg")),
        "sany_ok": sany_ok,
        "tlc_status": tlc_status,
        "inv_match": f"{len(found)}/{len(expected)}",
        "missing_invs": ",".join(inv for inv in expected if inv not in found),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--results", required=True, help="benchmark results JSONL")
    parser.add_argument("--summary", default="outputs/benchmark_summary.csv")
    parser.add_argument("--jar", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    jar = args.jar or ensure_tla_tools(cfg["paths"]["tla_tools_jar"])

    rows: List[Dict[str, Any]] = []
    with open(args.results, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(grade_row(json.loads(line), jar))

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.summary) or ".", exist_ok=True)
    df.to_csv(args.summary, index=False)

    print(f"Has TLA: {df['has_tla'].sum()}/{len(df)} | "
          f"Has CFG: {df['has_cfg'].sum()}/{len(df)}")
    print(f"SANY OK: {df['sany_ok'].sum()}/{len(df)} | "
          f"TLC PASS: {(df['tlc_status'] == 'PASS').sum()}/{len(df)}")
    print(df.to_string(index=False))
    print(f"\nsummary saved -> {args.summary}")


if __name__ == "__main__":
    main()
