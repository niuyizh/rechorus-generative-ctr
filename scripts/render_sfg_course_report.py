#!/usr/bin/env python3
"""Build the course report from Markdown, figures, and completed experiment CSVs."""

import argparse
import csv
import html
import json
import re
import shutil
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

import markdown


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("ML_1MCTR", "MINDCTR")
MODELS = ("FM", "DeepFM", "DCNv2", "SFGPaperFM", "SFGFM", "SFGDeepFM", "SFGDCNv2")
REPO_NAME = "rechorus-generative-ctr"

CSS = """
@page { size: A4; margin: 20mm 21mm; }
body { font-family: 'Noto Serif CJK SC', serif; font-size: 10.8pt; line-height: 1.56; color: #000000; }
h2, h3 { font-family: 'Noto Sans CJK SC', sans-serif; color: #000000; page-break-after: avoid; }
.report-title { font-family: 'Noto Sans CJK SC', sans-serif; color: #000000; text-align: center; font-size: 16.5pt; margin: 0 0 8pt; }
h2 { font-size: 13.5pt; margin-top: 15pt; margin-bottom: 5pt; }
h3 { font-size: 11.5pt; margin-top: 11pt; margin-bottom: 4pt; }
p { margin: 0 0 7.5pt; orphans: 2; widows: 2; }
.byline { text-align: center; margin: 0 0 24pt; color: #000000; }
table { width: 100%; border-collapse: collapse; font-size: 8.5pt; margin: 4pt 0 10pt; }
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th { background-color: #ebf0f2; color: #000000; text-align: center; }
th, td { border-bottom: 1px solid #c3ccd1; padding: 3pt 4pt; vertical-align: middle; text-align: center; }
td:first-child, th:first-child { text-align: left; }
p.figure-block { text-align: center; margin: 8pt 0 10pt; page-break-inside: avoid; }
p.figure-block img { max-width: 100%; width: 165mm; height: auto; display: block; margin: 0 auto; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 0.88em; }
a, a:link, a:visited { color: #0b4f6c; text-decoration: underline; }
"""


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def table(headings, rows):
    def line(cells):
        return "| " + " | ".join(cells) + " |"

    return "\n".join([line(headings), line(["---"] * len(headings)), *map(line, rows)])


def replace_section(source, name, replacement):
    block_pattern = re.compile(
        rf"<!--\s*{re.escape(name)}-start\s*-->.*?<!--\s*{re.escape(name)}-end\s*-->",
        flags=re.S,
    )
    if block_pattern.search(source):
        return block_pattern.sub(replacement, source, count=1)
    return source.replace(f"<!-- {name} -->", replacement)


def main_results(path):
    runs = {(r["dataset"], r["model"]): r for r in read_rows(path)}
    rows = []
    for model in MODELS:
        cells = [model]
        for dataset in DATASETS:
            run = runs.get((dataset, model))
            if run is None:
                cells.extend(["待完成", "待完成", "0/3"])
                continue
            for metric in ("auc", "logloss"):
                mean = run[f"test_{metric}_mean"]
                std = run[f"test_{metric}_std"]
                cells.append(f"{mean} ± {std}" if int(run["runs"]) > 1 else mean)
            cells.append(f'{run["runs"]}/3')
        rows.append(cells)
    return table(("模型", "ML AUC ↑", "ML LogLoss ↓", "ML", "MIND AUC ↑", "MIND LogLoss ↓", "MIND"), rows)


def paper_fm_comparison(path):
    runs = {(r["dataset"], r["model"], r["seed"]): r for r in read_rows(path)}
    paragraphs = []
    for dataset in DATASETS:
        seeds = [s for d, m, s in runs if d == dataset and m == "SFGPaperFM"]
        paired = [s for s in seeds if (dataset, "FM", s) in runs and (dataset, "SFGFM", s) in runs]
        if not paired:
            paragraphs.append(f"{dataset} 暂无可与两种 FM 完成配对的论文式解码测试结果。")
            continue
        values = []
        for ref in ("FM", "SFGFM"):
            auc, loss = (statistics.mean(float(runs[dataset, "SFGPaperFM", s][metric])
                                         - float(runs[dataset, ref, s][metric]) for s in paired)
                         for metric in ("test_auc", "test_logloss"))
            values.append(f"相较 {ref}，AUC 差 {auc:+.4f}，LogLoss 差 {loss:+.4f}")
        paragraphs.append(f"{dataset} 上，论文式解码已有 {len(paired)}/3 个成对种子：{'；'.join(values)}。")
    return "\n\n".join(paragraphs)


def utility_results(path):
    rows = read_rows(path)
    data = []
    for dataset in DATASETS:
        for model in MODELS[:3]:
            runs = [r for r in rows if r["dataset"] == dataset and r["model"] == model]
            if not runs:
                data.append([dataset, model, "0/3", "待完成", "待完成"])
                continue
            cells = [dataset, model, f"{len(runs)}/3"]
            for key in ("delta_test_auc_utility_minus_sfg", "delta_test_logloss_utility_minus_sfg"):
                cells.append(f"{statistics.mean(float(r[key]) for r in runs):+.5f}")
            data.append(cells)
    return table(("数据集", "骨干", "成对种子数", "门控 − SFG AUC ↑", "门控 − SFG LogLoss ↓"), data)


def png_size(path):
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Unsupported PNG header: {path}")
    return struct.unpack(">II", header[16:24])


def size_figure_tags(body, figures_root, max_width_px=615):
    def repl(match):
        tag = match.group(1)
        src_match = re.search(r'src="([^"]+)"', tag)
        if not src_match:
            return f'<p class="figure-block">{tag}</p>'
        img_path = figures_root / src_match.group(1)
        if img_path.is_file() and img_path.suffix.lower() == ".png":
            w, h = png_size(img_path)
            target_w = max_width_px
            target_h = max(1, round(target_w * h / w))
            tag = re.sub(r"\s*/?>$", f' width="{target_w}" height="{target_h}" />', tag)
        return f'<p class="figure-block">{tag}</p>'

    return re.sub(r"<p>(<img\b[^>]*>)</p>", repl, body)


def render(args):
    source = (ROOT / "docs/SFG_Course_Report.md").read_text(encoding="utf-8")
    results = ROOT / "results/sfg_analysis"
    details = json.loads(args.metadata.read_text(encoding="utf-8")) if args.metadata else {}
    members = details.get("members", [])
    byline = "　　".join(html.escape(f'{m["name"]}（{m["student_id"]}）') for m in members)
    credits = "\n\n".join(
        f'**{html.escape(m["name"])}（{html.escape(m["student_id"])}）：** '
        f'{html.escape(m.get("contribution") or "待组员确认实际分工。")}'
        for m in members
    )
    repo_url = details.get("repository", "")
    if repo_url and not re.fullmatch(r"https://github\.com/[\w-]+/[\w.-]+/?", repo_url):
        raise ValueError(f"Expected a GitHub repository URL, e.g. https://github.com/OWNER/{REPO_NAME}")
    repo = f"[{repo_url}]({repo_url})" if repo_url else f"待补实际链接（建议仓库名：`{REPO_NAME}`）"
    source = source.replace("<!-- submission-metadata -->", f'<p class="byline">机器学习课程大作业<br>{byline}</p>')
    source = replace_section(source, "submission-credits", f"{credits}\n\n**开源代码仓库：** {repo}")
    source = replace_section(source, "main-results", main_results(results / "sfg_ctr_aggregate.csv"))
    source = replace_section(source, "paper-fm-comparison", paper_fm_comparison(results / "sfg_ctr_all_runs.csv"))
    source = replace_section(source, "utility-results", utility_results(results / "utility_sfg_paired_comparison.csv"))
    title, rest = source.removeprefix("# ").split("\n", 1)
    title_lines = html.escape(title).split("：", 1)
    title_html = "\n".join(f'<p class="report-title"><strong>{line}</strong></p>' for line in title_lines)
    source = f"{title_html}\n{rest}"
    body = markdown.markdown(source, extensions=["tables"])
    # Wrap standalone figure paragraphs and set explicit HTML px dimensions for LibreOffice DOCX import
    body = size_figure_tags(body, ROOT / "docs")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        figures_src = ROOT / "docs" / "figures"
        if figures_src.is_dir():
            shutil.copytree(figures_src, tmp_path / "figures")
        html_path = tmp_path / "SFG_Course_Report.html"
        html_path.write_text(
            '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
            f"<title>ReChorus SFG 课程报告</title><style>{CSS}</style></head><body>{body}</body></html>",
            encoding="utf-8",
        )
        profile = f"-env:UserInstallation={(tmp_path / 'libreoffice').as_uri()}"
        for fmt, input_path in (
            ("docx:Office Open XML Text", html_path),
            ("pdf:writer_pdf_Export", args.out_dir / "SFG_Course_Report.docx"),
        ):
            subprocess.run(
                ["libreoffice", profile, "--headless", "--convert-to", fmt,
                 "--outdir", str(args.out_dir), str(input_path)],
                check=True,
            )
            if not (args.out_dir / f"SFG_Course_Report.{fmt.split(':')[0]}").is_file():
                raise RuntimeError(f"LibreOffice did not produce {fmt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, help="Private JSON with members and optional repository URL.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "submission")
    render(parser.parse_args())
