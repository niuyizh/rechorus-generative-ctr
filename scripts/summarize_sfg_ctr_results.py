#!/usr/bin/env python3
"""Summarize CTR reproduction logs into per-run and aggregate TSV files."""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path


LOG_RE = re.compile(
    r"(?P<model>.+?CTR)__"
    r"(?P<dataset>.+?)_context\d+__"
    r"(?P<seed>\d+)__"
)
BEST_RE = re.compile(
    r"Best Iter\(dev\)=\s*(?P<iter>\d+)\s+"
    r"dev=\(AUC@All:(?P<dev_auc>[0-9.]+),LOG_LOSS@All:(?P<dev_logloss>[0-9.]+)\)"
)
DEV_RE = re.compile(
    r"Dev\s+After Training:\s+\(AUC@All:(?P<auc>[0-9.]+),LOG_LOSS@All:(?P<logloss>[0-9.]+)\)"
)
TEST_RE = re.compile(
    r"Test After Training:\s+\(AUC@All:(?P<auc>[0-9.]+),LOG_LOSS@All:(?P<logloss>[0-9.]+)\)"
)
BEGIN_RE = re.compile(r"(?m)^(?:INFO:root:)?-+ BEGIN: ")
END_RE = re.compile(r"(?m)^(?:INFO:root:)?-+ END: ")
MAIN_MODELS = {"FM", "DeepFM", "DCNv2", "SFGFM", "SFGDeepFM", "SFGDCNv2", "SFGPaperFM"}


def model_label(model_ctr: str) -> str:
    return model_ctr[:-3] if model_ctr.endswith("CTR") else model_ctr


def parse_log(path: Path) -> dict[str, str] | None:
    match = LOG_RE.search(path.name)
    if not match:
        return None

    blocks = BEGIN_RE.split(path.read_text(encoding="utf-8"))[1:]
    completed = [block for block in blocks if END_RE.search(block) and TEST_RE.search(block)
                 and BEST_RE.search(block) and "Early stop manually" not in block]
    if not completed:
        return None
    text = completed[-1]
    best_matches = list(BEST_RE.finditer(text))
    dev_matches = list(DEV_RE.finditer(text))
    test_matches = list(TEST_RE.finditer(text))
    if not best_matches or not dev_matches or not test_matches:
        return None

    best = best_matches[-1]
    dev = dev_matches[-1]
    test = test_matches[-1]
    return {
        "dataset": match.group("dataset"),
        "model": model_label(match.group("model")),
        "seed": match.group("seed"),
        "best_iter": best.group("iter"),
        "dev_auc": dev.group("auc"),
        "dev_logloss": dev.group("logloss"),
        "test_auc": test.group("auc"),
        "test_logloss": test.group("logloss"),
        "log_file": str(path),
    }


def metric(values: list[float]) -> tuple[str, str]:
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.4f}", f"{std:.4f}"


def write_table(path: Path, rows: list[dict[str, str]], fields: list[str], delimiter: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log-dir", type=Path, default=Path("log"))
    parser.add_argument("--out", type=Path, default=Path("log/sfg_ctr_all_runs.tsv"))
    parser.add_argument("--csv-out-dir", type=Path, default=Path("results/sfg_analysis"))
    parser.add_argument(
        "--aggregate-out",
        type=Path,
        default=Path("log/sfg_ctr_aggregate.tsv"),
    )
    args = parser.parse_args()

    rows = []
    for path in sorted(args.log_dir.glob("*CTR/*.txt")):
        row = parse_log(path)
        if row is not None and row["model"] in MAIN_MODELS:
            rows.append(row)

    rows.sort(key=lambda r: (r["dataset"], r["model"], int(r["seed"])))
    keys = {(row["dataset"], row["model"], row["seed"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("Multiple completed configurations share a dataset/model/seed; select a single configuration before summarizing.")
    fields = [
        "dataset",
        "model",
        "seed",
        "best_iter",
        "dev_auc",
        "dev_logloss",
        "test_auc",
        "test_logloss",
        "log_file",
    ]
    write_table(args.out, rows, fields, "\t")
    write_table(args.csv_out_dir / "sfg_ctr_all_runs.csv", rows, fields, ",")

    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["model"]), []).append(row)

    agg_rows = []
    for (dataset, model), group in sorted(groups.items()):
        seeds = ",".join(row["seed"] for row in group)
        dev_auc_mean, dev_auc_std = metric([float(row["dev_auc"]) for row in group])
        dev_logloss_mean, dev_logloss_std = metric(
            [float(row["dev_logloss"]) for row in group]
        )
        test_auc_mean, test_auc_std = metric([float(row["test_auc"]) for row in group])
        test_logloss_mean, test_logloss_std = metric(
            [float(row["test_logloss"]) for row in group]
        )
        agg_rows.append(
            {
                "dataset": dataset,
                "model": model,
                "seeds": seeds,
                "runs": str(len(group)),
                "dev_auc_mean": dev_auc_mean,
                "dev_auc_std": dev_auc_std,
                "dev_logloss_mean": dev_logloss_mean,
                "dev_logloss_std": dev_logloss_std,
                "test_auc_mean": test_auc_mean,
                "test_auc_std": test_auc_std,
                "test_logloss_mean": test_logloss_mean,
                "test_logloss_std": test_logloss_std,
            }
        )

    agg_fields = [
        "dataset",
        "model",
        "seeds",
        "runs",
        "dev_auc_mean",
        "dev_auc_std",
        "dev_logloss_mean",
        "dev_logloss_std",
        "test_auc_mean",
        "test_auc_std",
        "test_logloss_mean",
        "test_logloss_std",
    ]
    write_table(args.aggregate_out, agg_rows, agg_fields, "\t")
    write_table(args.csv_out_dir / "sfg_ctr_aggregate.csv", agg_rows, agg_fields, ",")
    print(f"Wrote {len(rows)} runs to {args.out}")
    print(f"Wrote {len(agg_rows)} aggregates to {args.aggregate_out}")


if __name__ == "__main__":
    main()
