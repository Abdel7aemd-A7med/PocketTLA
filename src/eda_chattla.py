"""Exploratory analysis of the ChatTLA dataset.

Reads a ChatML/Harmony JSONL file (or the HF parquet export) and reports the
tier, arm and family distributions plus text-length statistics, then saves a
composition chart.

Usage:
    python src/eda_chattla.py --input data/raw.jsonl --output-dir outputs/figures
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")  # headless-safe on CPU-only machines
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import read_jsonl  # noqa: E402


def load_rows(path: str) -> pd.DataFrame:
    """Build the analysis frame from a JSONL file."""
    rows = []
    for item in read_jsonl(path):
        text = item.get("text", "")
        rows.append({
            "seed_key": item.get("seed_key", ""),
            "tier_name": item.get("tier_name", "unknown"),
            "arm": item.get("arm", "unknown"),
            "family": item.get("family", "unknown"),
            "char_len": len(text),
            # rough proxy only: ~4 characters per token
            "approx_tokens": len(text) // 4,
        })
    return pd.DataFrame(rows)


def plot_composition(df: pd.DataFrame, out_path: str) -> None:
    """2x2 overview: tier, arm, family and character-length histogram."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f"Dataset Composition Overview (n = {len(df):,})",
                 fontsize=14, fontweight="bold")

    tier_counts = df["tier_name"].value_counts()
    axes[0, 0].bar(tier_counts.index, tier_counts.values)
    axes[0, 0].set_title("By Tier (tier_name)")
    axes[0, 0].set_ylabel("Rows")

    arm_counts = df["arm"].value_counts()
    axes[0, 1].bar(arm_counts.index, arm_counts.values)
    axes[0, 1].set_title("By Arm (arm)")
    axes[0, 1].set_ylabel("Rows")

    fam_counts = df["family"].value_counts().sort_values()
    axes[1, 0].barh(fam_counts.index, fam_counts.values)
    axes[1, 0].set_title("By Family (family)")
    axes[1, 0].set_xlabel("Rows")

    p95 = df["char_len"].quantile(0.95)
    axes[1, 1].hist(df["char_len"], bins=40, edgecolor="white", alpha=0.85)
    axes[1, 1].axvline(p95, color="red", linestyle="--",
                      label=f"95th pct: {int(p95):,} chars")
    axes[1, 1].set_title("Text Length Distribution (Characters)")
    axes[1, 1].set_xlabel("Characters")
    axes[1, 1].set_ylabel("Rows")
    axes[1, 1].legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="ChatTLA JSONL file")
    parser.add_argument("--output-dir", default="outputs/figures")
    args = parser.parse_args()

    df = load_rows(args.input)
    print(f"rows: {len(df):,}\n")
    print("--- tier_name ---\n", df["tier_name"].value_counts(), "\n")
    print("--- arm ---\n", df["arm"].value_counts(), "\n")
    print("--- family ---\n", df["family"].value_counts(), "\n")
    print("--- text length (characters) ---\n",
          df["char_len"].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).round(1), "\n")

    out_path = os.path.join(args.output_dir, "dataset_composition.png")
    plot_composition(df, out_path)
    print(f"chart saved to {out_path}")


if __name__ == "__main__":
    main()
