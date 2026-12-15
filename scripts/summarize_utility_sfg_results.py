#!/usr/bin/env python3
"""Collect completed Utility-SFG CTR runs into CSV summaries."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


TEST_RE = re.compile(r"Test After Training:\s*\(AUC@All:([0-9.]+),LOG_LOSS@All:([0-9.]+)\)")
DEV_RE = re.compile(r"Dev\s+After Training:\s*\(AUC@All:([0-9.]+),LOG_LOSS@All:([0-9.]+)\)")
BEST_RE = re.compile(r"Best Iter\(dev\)=\s*([0-9]+)\s+dev=\(AUC@All:([0-9.]+),LOG_LOSS@All:([0-9.]+)\)\s+\[([0-9.]+) s\]")
PARAM_RE = re.compile(r"#params:\s*([0-9]+)")
BEGIN_RE = re.compile(r"^-+ BEGIN: (.*?) -+\s*$", re.MULTILINE)
END_RE = re.compile(r"^-+ END: (.*?) -+\s*$", re.MULTILINE)


def parse_log(path: Path, include_incomplete: bool = False) -> dict | None:
    text = path.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^(?:INFO:root:)?(?=-+ BEGIN: )", text)
    attempts = [block for block in blocks if BEGIN_RE.search(block) and TEST_RE.search(block)]
    if not include_incomplete:
        attempts = [block for block in attempts if END_RE.search(block)]
    if not attempts:
        return None
    # Prefer a finished training attempt over smoke or interrupted evaluations.
    full = [block for block in attempts if BEST_RE.search(block) and END_RE.search(block)
            and "Early stop manually" not in block]
    text = (full or attempts)[-1]
    test_matches = TEST_RE.findall(text)

    name = path.name
    stem = path.stem
    parts = stem.split("__")
    model = parts[0]
    dataset = parts[1].replace("_context101", "") if len(parts) > 1 else ""
    seed = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None

    test_auc, test_logloss = map(float, test_matches[-1])
    dev_matches = DEV_RE.findall(text)
    dev_auc, dev_logloss = (None, None)
    if dev_matches:
        dev_auc, dev_logloss = map(float, dev_matches[-1])

    best_epoch = best_dev_auc = best_dev_logloss = train_seconds = None
    best_matches = BEST_RE.findall(text)
    if best_matches:
        best_epoch_s, best_auc_s, best_logloss_s, seconds_s = best_matches[-1]
        best_epoch = int(best_epoch_s)
        best_dev_auc = float(best_auc_s)
        best_dev_logloss = float(best_logloss_s)
        train_seconds = float(seconds_s)

    param_matches = PARAM_RE.findall(text)
    begin_matches = BEGIN_RE.findall(text)
    end_matches = END_RE.findall(text)

    return {
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "test_auc": test_auc,
        "test_logloss": test_logloss,
        "dev_auc": dev_auc,
        "dev_logloss": dev_logloss,
        "best_epoch": best_epoch,
        "best_dev_auc": best_dev_auc,
        "best_dev_logloss": best_dev_logloss,
        "train_seconds": train_seconds,
        "params": int(param_matches[-1]) if param_matches else None,
        "begin_time": begin_matches[-1] if begin_matches else None,
        "end_time": end_matches[-1] if end_matches else None,
        "log_file": str(path),
        "completed": bool(end_matches) and "Early stop manually" not in text,
        "possibly_smoke": not best_matches,
        "raw_name": name,
    }


def paired_comparison(results: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "model", "seed"]
    metrics = ["test_auc", "test_logloss"]
    utility = results[keys + metrics].rename(columns={m: f"utility_{m}" for m in metrics})
    utility["model"] = utility["model"].str.removesuffix("CTR").str.removeprefix("UtilitySFG")
    paired = utility
    for label, is_sfg in (("baseline", False), ("sfg", True)):
        runs = reference.loc[reference["model"].str.startswith("SFG") == is_sfg, keys + metrics].copy()
        runs["model"] = runs["model"].str.removeprefix("SFG")
        runs = runs.rename(columns={m: f"{label}_{m}" for m in metrics})
        paired = paired.merge(runs, on=keys, how="left", validate="one_to_one")
        for metric in metrics:
            paired[f"delta_{metric}_utility_minus_{label}"] = paired[f"utility_{metric}"] - paired[f"{label}_{metric}"]
    return paired.sort_values(keys)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", type=Path, default=Path("log"))
    parser.add_argument("--out_dir", type=Path, default=Path("results/sfg_analysis"))
    parser.add_argument("--include_incomplete", type=int, default=0)
    parser.add_argument("--reference_runs", type=Path, default=None)
    args = parser.parse_args()

    rows = []
    for model_dir in sorted(args.log_dir.glob("UtilitySFG*CTR")):
        for log_path in sorted(model_dir.glob("*.txt")):
            row = parse_log(log_path, bool(args.include_incomplete))
            if row is None:
                continue
            if not args.include_incomplete and not row["completed"]:
                continue
            rows.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "utility_sfg_results.csv"
    aggregate_path = args.out_dir / "utility_sfg_aggregate.csv"
    paired_path = args.out_dir / "utility_sfg_paired_comparison.csv"
    reference_path = args.reference_runs or args.log_dir / "sfg_ctr_all_runs.tsv"

    results = pd.DataFrame(rows, columns=[
        "dataset", "model", "seed", "test_auc", "test_logloss", "dev_auc", "dev_logloss",
        "best_epoch", "best_dev_auc", "best_dev_logloss", "train_seconds", "params",
        "begin_time", "end_time", "log_file", "completed", "possibly_smoke", "raw_name",
    ])
    if results.empty:
        results.to_csv(results_path, index=False)
        pd.DataFrame().to_csv(aggregate_path, index=False)
        if reference_path.is_file():
            paired_comparison(results, pd.read_csv(reference_path, sep="\t")).to_csv(paired_path, index=False)
        print("No completed Utility-SFG logs found.")
        return

    results = results.sort_values(["dataset", "model", "seed"])
    results.to_csv(results_path, index=False)

    completed = results[results["completed"] & ~results["possibly_smoke"]]
    aggregate = (
        completed
        .groupby(["dataset", "model"], as_index=False)
        .agg(
            runs=("seed", "nunique"),
            test_auc_mean=("test_auc", "mean"),
            test_auc_std=("test_auc", "std"),
            test_logloss_mean=("test_logloss", "mean"),
            test_logloss_std=("test_logloss", "std"),
            dev_auc_mean=("dev_auc", "mean"),
            dev_logloss_mean=("dev_logloss", "mean"),
            train_seconds_mean=("train_seconds", "mean"),
            params_mean=("params", "mean"),
        )
        .sort_values(["dataset", "model"])
    )
    aggregate.to_csv(aggregate_path, index=False)

    print(f"Wrote {results_path} ({len(results)} rows)")
    print(f"Wrote {aggregate_path} ({len(aggregate)} rows)")
    if reference_path.is_file():
        paired = paired_comparison(completed, pd.read_csv(reference_path, sep="\t"))
        paired.to_csv(paired_path, index=False)
        print(f"Wrote {paired_path} ({len(paired)} rows)")


if __name__ == "__main__":
    main()
