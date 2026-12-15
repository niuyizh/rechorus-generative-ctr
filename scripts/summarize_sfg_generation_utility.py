#!/usr/bin/env python3
"""Summarize SFG generation utility analysis CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def verdict(field_summary: pd.DataFrame) -> str:
    rows = field_summary[field_summary["field"] != "__full_sfg__"].copy()
    if rows.empty:
        return "Not Supported"
    grouped = rows.groupby(["dataset", "model"])
    supported_pairs = 0
    partial_pairs = 0
    for _, group in grouped:
        max_drop = group["full_minus_disabled_auc_mean"].max()
        min_drop = group["full_minus_disabled_auc_mean"].min()
        spread = max_drop - min_drop
        positive = (group["full_minus_disabled_auc_mean"] > 0.001).sum()
        if spread > 0.01 and positive >= 2:
            supported_pairs += 1
        elif spread > 0.003 and positive >= 1:
            partial_pairs += 1
    if supported_pairs >= 2:
        return "Supported"
    if supported_pairs + partial_pairs >= 2:
        return "Partially Supported"
    return "Not Supported"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis_dir", type=Path, default=Path("results/sfg_analysis"))
    args = parser.parse_args()

    ablation_path = args.analysis_dir / "field_generation_ablation.csv"
    repr_path = args.analysis_dir / "representation_metrics.csv"
    if not ablation_path.exists():
        raise FileNotFoundError(ablation_path)

    ablation = pd.read_csv(ablation_path)
    field_summary = (
        ablation.groupby(["dataset", "model", "field", "field_index"], as_index=False)
        .agg(
            runs=("seed", "nunique"),
            test_auc_mean=("test_auc", "mean"),
            test_auc_std=("test_auc", "std"),
            test_logloss_mean=("test_logloss", "mean"),
            test_logloss_std=("test_logloss", "std"),
            full_minus_disabled_auc_mean=("full_minus_disabled_auc", "mean"),
            full_minus_disabled_auc_std=("full_minus_disabled_auc", "std"),
            disabled_minus_full_logloss_mean=("disabled_minus_full_logloss", "mean"),
            disabled_minus_full_logloss_std=("disabled_minus_full_logloss", "std"),
            n_samples=("n_samples", "max"),
        )
        .sort_values(["dataset", "model", "full_minus_disabled_auc_mean"], ascending=[True, True, False])
    )
    field_summary.to_csv(args.analysis_dir / "field_generation_ablation_summary.csv", index=False)

    verdict_rows = []
    for (dataset, model), group in field_summary[field_summary["field"] != "__full_sfg__"].groupby(
        ["dataset", "model"]
    ):
        verdict_rows.append(
            {
                "dataset": dataset,
                "model": model,
                "max_auc_drop": group["full_minus_disabled_auc_mean"].max(),
                "min_auc_drop": group["full_minus_disabled_auc_mean"].min(),
                "auc_drop_spread": group["full_minus_disabled_auc_mean"].max()
                - group["full_minus_disabled_auc_mean"].min(),
                "mean_logloss_increase": group["disabled_minus_full_logloss_mean"].mean(),
                "top_utility_field": group.sort_values(
                    "full_minus_disabled_auc_mean", ascending=False
                ).iloc[0]["field"],
                "runs_per_field_min": group["runs"].min(),
            }
        )
    verdict_df = pd.DataFrame(verdict_rows)
    verdict_df["hypothesis_verdict_overall"] = verdict(field_summary)
    verdict_df.to_csv(args.analysis_dir / "generation_utility_verdict.csv", index=False)

    if repr_path.exists():
        repr_df = pd.read_csv(repr_path)
        repr_summary = (
            repr_df.groupby(["dataset", "model", "scope", "field"], as_index=False)
            .agg(
                runs=("seed", "nunique"),
                cosine_mean=("raw_generated_cosine_mean", "mean"),
                pearson_mean=("raw_generated_pearson", "mean"),
                raw_effective_rank_mean=("raw_effective_rank", "mean"),
                generated_effective_rank_mean=("generated_effective_rank", "mean"),
                backbone_effective_rank_mean=("backbone_effective_rank", "mean"),
            )
            .sort_values(["dataset", "model", "scope", "field"])
        )
        repr_summary.to_csv(args.analysis_dir / "representation_metrics_summary.csv", index=False)

    print(f"Wrote summaries under {args.analysis_dir}")
    print(f"Generation Utility hypothesis: {verdict(field_summary)}")


if __name__ == "__main__":
    main()
