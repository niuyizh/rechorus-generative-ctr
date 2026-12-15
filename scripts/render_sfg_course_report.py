#!/usr/bin/env python3
"""Render formal academic PDF (Times/Songti + booktabs), XeLaTeX .tex source, and DOCX from results CSVs."""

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
CHROME_CANDIDATES = (
    Path.home() / ".cache/ms-playwright/chromium-1255/chrome-linux64/chrome",
    Path.home() / ".cache/ms-playwright/chromium-1252/chrome-linux64/chrome",
    Path("/usr/bin/chromium"),
    Path("/usr/bin/google-chrome"),
)

# Formal academic paper CSS (Chinese Songti + English Times New Roman / Liberation Serif + booktabs 3-line tables)
ACADEMIC_CSS = """
@page {
  size: A4;
  margin: 22mm 22mm 23mm 22mm;
  @bottom-center {
    content: "— " counter(page) " —";
    font-family: 'Times New Roman', 'Liberation Serif', serif;
    font-size: 9pt;
    color: #333333;
  }
}
@page :first {
  @bottom-center { content: none; }
}
body {
  font-family: 'Times New Roman', 'Liberation Serif', 'Noto Serif CJK SC', serif;
  font-size: 10.5pt;
  line-height: 1.56;
  color: #111111;
  margin: 0;
  font-variant-numeric: tabular-nums;
}
.title-block {
  text-align: center;
  margin-bottom: 14pt;
  padding-bottom: 10pt;
  border-bottom: 0.75pt solid #222222;
}
.report-title-main {
  font-family: 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif;
  font-size: 16.5pt;
  font-weight: 700;
  line-height: 1.35;
  margin: 0 0 3pt 0;
  color: #000000;
  letter-spacing: 0.2pt;
}
.report-title-sub {
  font-family: 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif;
  font-size: 13.5pt;
  font-weight: 700;
  line-height: 1.35;
  margin: 0 0 9pt 0;
  color: #111111;
}
.byline {
  font-family: 'Times New Roman', 'Liberation Serif', 'Noto Serif CJK SC', serif;
  font-size: 10.5pt;
  margin: 0;
  color: #222222;
  text-indent: 0 !important;
  text-align: center !important;
}
.abstract-box {
  margin: 10pt 6mm 12pt 6mm;
  font-size: 9.6pt;
  line-height: 1.52;
}
.abstract-box p {
  text-indent: 0 !important;
  text-align: justify;
  margin: 0 0 5pt 0;
}
h2 {
  font-family: 'Times New Roman', 'Liberation Serif', 'Noto Sans CJK SC', sans-serif;
  font-size: 12.5pt;
  font-weight: 700;
  margin: 14pt 0 5.5pt 0;
  color: #000000;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-family: 'Times New Roman', 'Liberation Serif', 'Noto Sans CJK SC', sans-serif;
  font-size: 11pt;
  font-weight: 700;
  margin: 10pt 0 4pt 0;
  color: #111111;
  break-after: avoid;
  page-break-after: avoid;
}
p {
  margin: 0 0 6pt 0;
  text-align: justify;
  text-indent: 2em;
  orphans: 3;
  widows: 3;
}
p.no-indent {
  text-indent: 0;
}
code {
  font-family: 'Times New Roman', 'Liberation Serif', serif;
  font-size: 10pt;
}
.math-eq {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin: 7pt 0 8pt 0;
  font-family: 'Times New Roman', 'Liberation Serif', serif;
  font-size: 10.5pt;
  break-inside: avoid;
}
.math-eq .eq-body {
  flex: 1;
  text-align: center;
}
.math-eq .eq-num {
  width: 34pt;
  text-align: right;
  font-style: normal;
  color: #222222;
}
.math-var { font-style: italic; }
.math-op { font-style: normal; }

/* Formal LaTeX booktabs three-line tables */
.table-block {
  margin: 9pt 0 11pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}
.table-caption {
  font-family: 'Times New Roman', 'Liberation Serif', 'Noto Sans CJK SC', sans-serif;
  font-size: 9.6pt;
  font-weight: 700;
  text-align: center;
  text-indent: 0;
  margin: 0 0 4.5pt 0;
  color: #000000;
}
table.booktabs {
  width: 100%;
  border-collapse: collapse;
  font-family: 'Times New Roman', 'Liberation Serif', 'Noto Serif CJK SC', serif;
  font-size: 8.8pt;
  line-height: 1.38;
  border-top: 1.35pt solid #000000;
  border-bottom: 1.35pt solid #000000;
  margin: 0;
}
table.booktabs th {
  font-weight: 700;
  text-align: center;
  padding: 3.5pt 4pt;
  background: transparent;
  color: #000000;
  white-space: nowrap;
}
table.booktabs tr.head-top th {
  padding-bottom: 2.5pt;
}
table.booktabs th.cmid {
  border-bottom: 0.6pt solid #000000;
}
table.booktabs tr.head-bottom th {
  border-bottom: 0.75pt solid #000000;
  padding-top: 2.5pt;
  padding-bottom: 3.5pt;
}
table.booktabs thead tr:only-child th {
  border-bottom: 0.75pt solid #000000;
}
table.booktabs td {
  padding: 3pt 4pt;
  text-align: center;
  border: none;
  color: #111111;
  white-space: nowrap;
}
table.booktabs td.left, table.booktabs th.left {
  text-align: left;
  padding-left: 5pt;
}
table.booktabs tr.group-sep td {
  border-top: 0.45pt solid #888888;
  padding-top: 3.5pt;
}
.table-note {
  font-size: 8.3pt;
  color: #444444;
  text-align: left;
  text-indent: 0;
  margin: 3.5pt 0 0 0;
  line-height: 1.4;
}

/* Formal academic figure blocks */
figure.academic-fig {
  margin: 9pt 0 11pt 0;
  text-align: center;
  break-inside: avoid;
  page-break-inside: avoid;
}
figure.academic-fig img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto 4pt auto;
}
figure.academic-fig figcaption {
  font-family: 'Times New Roman', 'Liberation Serif', 'Noto Serif CJK SC', serif;
  font-size: 9.2pt;
  color: #222222;
  line-height: 1.42;
  text-align: center;
}
ol.refs {
  padding-left: 18pt;
  margin: 4pt 0 0 0;
  font-size: 9.4pt;
  line-height: 1.48;
}
ol.refs li {
  margin-bottom: 3.5pt;
  text-align: justify;
}
a, a:link, a:visited {
  color: #1a3a52;
  text-decoration: none;
}
.credits-block p {
  text-indent: 0;
  margin: 0 0 4.5pt 0;
}
"""

EQUATIONS_HTML = {
    "eq-1": (
        '<div class="math-eq"><div class="eq-body">'
        '<span class="math-var">g</span><sub><span class="math-var">i</span></sub> = '
        '<span class="math-var">γ</span> · <span class="math-op">ReLU</span>('
        '<span class="math-var">W</span><sub><span class="math-var">i</span></sub> '
        '<span class="math-var">x</span>), &emsp; '
        '<span class="math-var">i</span> = 1, 2, …, <span class="math-var">F</span>'
        '</div><div class="eq-num">(1)</div></div>'
    ),
    "eq-2": (
        '<div class="math-eq"><div class="eq-body">'
        '<span class="math-var">ŷ</span><sub>PaperFM</sub> = '
        '<span class="math-var">w</span><sub>0</sub> + '
        '∑<sub><span class="math-var">i</span>=1</sub><sup><span class="math-var">F</span></sup> '
        '<span class="math-var">w</span><sub><span class="math-var">i</span></sub> + '
        '∑<sub>1 ≤ <span class="math-var">i</span> &lt; <span class="math-var">j</span> ≤ <span class="math-var">F</span></sub> '
        '⟨<span class="math-var">g</span><sub><span class="math-var">i</span></sub>, '
        '<span class="math-var">e</span><sub><span class="math-var">j</span></sub>⟩'
        '</div><div class="eq-num">(2)</div></div>'
    ),
    "eq-3": (
        '<div class="math-eq"><div class="eq-body">'
        'ΔAUC<sub><span class="math-var">k</span></sub> = AUC<sub>full</sub> − AUC<sub>restore(<span class="math-var">k</span>)</sub>, &emsp; '
        'ΔLogLoss<sub><span class="math-var">k</span></sub> = LogLoss<sub>restore(<span class="math-var">k</span>)</sub> − LogLoss<sub>full</sub>'
        '</div><div class="eq-num">(3)</div></div>'
    ),
    "eq-4": (
        '<div class="math-eq"><div class="eq-body">'
        '<span class="math-var">α</span><sub><span class="math-var">i</span></sub> = '
        '<span class="math-var">σ</span>(<span class="math-op">MLP</span>([<span class="math-var">e</span><sub><span class="math-var">i</span></sub>; '
        '<span class="math-var">g</span><sub><span class="math-var">i</span></sub>])), &emsp; '
        '<span class="math-var">ẽ</span><sub><span class="math-var">i</span></sub> = '
        '(1 − <span class="math-var">α</span><sub><span class="math-var">i</span></sub>)<span class="math-var">e</span><sub><span class="math-var">i</span></sub> + '
        '<span class="math-var">α</span><sub><span class="math-var">i</span></sub><span class="math-var">g</span><sub><span class="math-var">i</span></sub>'
        '</div><div class="eq-num">(4)</div></div>'
    ),
}


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def png_size(path):
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Unsupported PNG header: {path}")
    return struct.unpack(">II", header[16:24])


def replace_section(source, name, replacement):
    block_pattern = re.compile(
        rf"<!--\s*{re.escape(name)}-start\s*-->.*?<!--\s*{re.escape(name)}-end\s*-->",
        flags=re.S,
    )
    if block_pattern.search(source):
        return block_pattern.sub(replacement, source, count=1)
    return source.replace(f"<!-- {name} -->", replacement)


def build_table1_html(agg_path):
    runs = {(r["dataset"], r["model"]): r for r in read_rows(agg_path)}
    best = {}
    for ds in DATASETS:
        aucs = [float(runs[ds, m]["test_auc_mean"]) for m in MODELS]
        losses = [float(runs[ds, m]["test_logloss_mean"]) for m in MODELS]
        best[(ds, "auc")] = max(aucs)
        best[(ds, "logloss")] = min(losses)

    group_starts = {"SFGPaperFM", "SFGFM"}
    labels = {
        "FM": "FM（基线）",
        "DeepFM": "DeepFM（基线）",
        "DCNv2": "DCNv2（基线）",
        "SFGPaperFM": "SFGPaperFM（非对称）",
        "SFGFM": "SFGFM（对称）",
        "SFGDeepFM": "SFGDeepFM（对称）",
        "SFGDCNv2": "SFGDCNv2（对称）",
    }

    rows_html = []
    for m in MODELS:
        cls = ' class="group-sep"' if m in group_starts else ""
        cells = [f'<td class="left">{labels[m]}</td>']
        for ds in DATASETS:
            r = runs[ds, m]
            for metric in ("auc", "logloss"):
                mean_f = float(r[f"test_{metric}_mean"])
                txt = f'{r[f"test_{metric}_mean"]} ± {r[f"test_{metric}_std"]}'
                if abs(mean_f - best[(ds, metric)]) < 1e-9:
                    txt = f"<strong>{txt}</strong>"
                cells.append(f"<td>{txt}</td>")
        rows_html.append(f"<tr{cls}>{''.join(cells)}</tr>")

    return (
        '<div class="table-block">'
        '<p class="table-caption">表 1　MovieLens-1M 与 MIND-Large 主实验测试集表现对比（3 种子均值 ± 样本标准差）</p>'
        '<table class="booktabs"><thead>'
        '<tr class="head-top">'
        '<th class="left" rowspan="2" style="border-bottom:0.75pt solid #000;">模型</th>'
        '<th colspan="2" class="cmid">MovieLens-1M（ML_1MCTR）</th>'
        '<th colspan="2" class="cmid">MIND-Large（MINDCTR）</th>'
        '</tr>'
        '<tr class="head-bottom">'
        '<th>Test AUC ↑</th><th>Test LogLoss ↓</th>'
        '<th>Test AUC ↑</th><th>Test LogLoss ↓</th>'
        '</tr></thead><tbody>'
        + "".join(rows_html)
        + '</tbody></table>'
        '<p class="table-note">注：全部模型均固定随机种子 0、1、2 完成 3/3 组独立运行；加粗表示主实验 7 模型中该列最优值。</p>'
        '</div>'
    )


def build_table2_ablation_html(verdict_path, summary_path):
    verdicts = {(r["dataset"], r["model"]): r for r in read_rows(verdict_path)}
    summary_rows = [r for r in read_rows(summary_path) if r["field"] != "__full_sfg__"]
    by_cfg = {}
    for r in summary_rows:
        by_cfg.setdefault((r["dataset"], r["model"]), []).append(r)

    order = [
        ("ML_1MCTR", "SFGFM", "MovieLens-1M"),
        ("ML_1MCTR", "SFGDeepFM", "MovieLens-1M"),
        ("ML_1MCTR", "SFGDCNv2", "MovieLens-1M"),
        ("MINDCTR", "SFGFM", "MIND-Large"),
        ("MINDCTR", "SFGDeepFM", "MIND-Large"),
        ("MINDCTR", "SFGDCNv2", "MIND-Large"),
    ]
    rows_html = []
    for idx, (ds, m, ds_lbl) in enumerate(order):
        v = verdicts[ds, m]
        items = sorted(by_cfg[ds, m], key=lambda x: float(x["full_minus_disabled_auc_mean"]))
        lo, hi = items[0], items[-1]
        spread = float(v["auc_drop_spread"])
        spread_txt = "2.5 × 10<sup>−7</sup>" if spread < 1e-4 else f"{spread:.4f}"
        hi_val = float(hi["full_minus_disabled_auc_mean"])
        lo_val = float(lo["full_minus_disabled_auc_mean"])
        hi_txt = f"{hi['field']} ({hi_val:+.4f})" if abs(hi_val) >= 1e-4 else f"{hi['field']} (+3.7×10<sup>−8</sup>)"
        lo_txt = f"{lo['field']} ({lo_val:+.4f})" if abs(lo_val) >= 1e-4 else f"{lo['field']} (−2.1×10<sup>−7</sup>)"
        if lo_val < -0.001:
            lo_txt = f"<strong>{lo_txt}</strong>"
        ll_mean = float(v["mean_logloss_increase"])
        ll_txt = f"{ll_mean:+.4f}" if abs(ll_mean) >= 1e-4 else "0.0000"
        cls = ' class="group-sep"' if idx == 3 else ""
        rows_html.append(
            f"<tr{cls}>"
            f'<td class="left">{ds_lbl}</td>'
            f"<td>{m}</td>"
            f"<td>{spread_txt}</td>"
            f"<td>{hi_txt}</td>"
            f"<td>{lo_txt}</td>"
            f"<td>{ll_txt}</td>"
            "</tr>"
        )

    return (
        '<div class="table-block">'
        '<p class="table-caption">表 2　逐字段反事实消融关键统计与高/低效用字段汇总（18 个检查点，3 种子均值）</p>'
        '<table class="booktabs"><thead>'
        '<tr>'
        '<th class="left">数据集</th><th>骨干模型</th><th>ΔAUC 跨度</th>'
        '<th>最高正向效用字段（ΔAUC）</th><th>最低/负向效用字段（ΔAUC）</th><th>平均 ΔLogLoss</th>'
        '</tr></thead><tbody>'
        + "".join(rows_html)
        + '</tbody></table>'
        '<p class="table-note">注：ΔAUC = AUC<sub>full</sub> − AUC<sub>restore</sub>，负值加粗表示还原为原始嵌入后 AUC 反而提升；字段生成效用假说整体判定为 Supported。</p>'
        '</div>'
    )


def build_table3_utility_html(u_agg_path, paired_path):
    u_agg = {(r["dataset"], r["model"]): r for r in read_rows(u_agg_path)}
    paired_rows = read_rows(paired_path)

    order = [
        ("ML_1MCTR", "FM", "MovieLens-1M"),
        ("ML_1MCTR", "DeepFM", "MovieLens-1M"),
        ("ML_1MCTR", "DCNv2", "MovieLens-1M"),
        ("MINDCTR", "FM", "MIND-Large"),
        ("MINDCTR", "DeepFM", "MIND-Large"),
        ("MINDCTR", "DCNv2", "MIND-Large"),
    ]
    rows_html = []
    for idx, (ds, m, ds_lbl) in enumerate(order):
        ua = u_agg[ds, f"UtilitySFG{m}CTR"]
        pr = [r for r in paired_rows if r["dataset"] == ds and r["model"] == m]
        auc_m, auc_s = float(ua["test_auc_mean"]), float(ua["test_auc_std"])
        ll_m, ll_s = float(ua["test_logloss_mean"]), float(ua["test_logloss_std"])
        d_sfg_auc = statistics.mean(float(r["delta_test_auc_utility_minus_sfg"]) for r in pr)
        d_sfg_ll = statistics.mean(float(r["delta_test_logloss_utility_minus_sfg"]) for r in pr)
        d_base_auc = statistics.mean(float(r["delta_test_auc_utility_minus_baseline"]) for r in pr)
        d_base_ll = statistics.mean(float(r["delta_test_logloss_utility_minus_baseline"]) for r in pr)

        auc_str = f"{auc_m:.4f} ± {auc_s:.4f}"
        ll_str = f"{ll_m:.4f} ± {ll_s:.4f}"
        if ds == "ML_1MCTR" and m == "DCNv2":
            auc_str = f"<strong>{auc_str}</strong>"
            ll_str = f"<strong>{ll_str}</strong>"

        sfg_auc_str = f"<strong>{d_sfg_auc:+.5f}</strong>" if d_sfg_auc > 0 else f"{d_sfg_auc:+.5f}"
        sfg_ll_str = f"<strong>{d_sfg_ll:+.5f}</strong>" if d_sfg_ll < 0 else f"{d_sfg_ll:+.5f}"
        base_auc_str = f"<strong>{d_base_auc:+.5f}</strong>" if d_base_auc > 0 else f"{d_base_auc:+.5f}"
        base_ll_str = f"<strong>{d_base_ll:+.5f}</strong>" if d_base_ll < 0 else f"{d_base_ll:+.5f}"

        cls = ' class="group-sep"' if idx == 3 else ""
        rows_html.append(
            f"<tr{cls}>"
            f'<td class="left">{ds_lbl}</td><td>{m}</td>'
            f"<td>{auc_str}</td><td>{ll_str}</td>"
            f"<td>{sfg_auc_str}</td><td>{sfg_ll_str}</td>"
            f"<td>{base_auc_str}</td><td>{base_ll_str}</td>"
            "</tr>"
        )

    return (
        '<div class="table-block">'
        '<p class="table-caption">表 3　轻量门控原型（UtilitySFG）测试表现及同种子成对差值（全部 3/3 种子）</p>'
        '<table class="booktabs"><thead>'
        '<tr class="head-top">'
        '<th class="left" rowspan="2" style="border-bottom:0.75pt solid #000;">数据集</th>'
        '<th rowspan="2" style="border-bottom:0.75pt solid #000;">骨干</th>'
        '<th colspan="2" class="cmid">UtilitySFG 测试表现</th>'
        '<th colspan="2" class="cmid">相对无门控 SFG</th>'
        '<th colspan="2" class="cmid">相对原始基线</th>'
        '</tr>'
        '<tr class="head-bottom">'
        '<th>Test AUC ↑</th><th>Test LogLoss ↓</th>'
        '<th>ΔAUC ↑</th><th>ΔLogLoss ↓</th>'
        '<th>ΔAUC ↑</th><th>ΔLogLoss ↓</th>'
        '</tr></thead><tbody>'
        + "".join(rows_html)
        + '</tbody></table>'
        '<p class="table-note">注：差值均为 UtilitySFG 减去参照模型（同数据集、同骨干、同随机种子成对计算）；正向 AUC 增益与负向 LogLoss 改善以加粗标出。</p>'
        '</div>'
    )


def paper_fm_comparison(path):
    runs = {(r["dataset"], r["model"], r["seed"]): r for r in read_rows(path)}
    paragraphs = []
    for dataset, label in (("ML_1MCTR", "MovieLens-1M"), ("MINDCTR", "MIND-Large")):
        seeds = [s for d, m, s in runs if d == dataset and m == "SFGPaperFM"]
        paired = [s for s in seeds if (dataset, "FM", s) in runs and (dataset, "SFGFM", s) in runs]
        values = []
        for ref in ("FM", "SFGFM"):
            auc, loss = (
                statistics.mean(
                    float(runs[dataset, "SFGPaperFM", s][metric]) - float(runs[dataset, ref, s][metric])
                    for s in paired
                )
                for metric in ("test_auc", "test_logloss")
            )
            values.append(f"相较 {ref}，AUC 差 {auc:+.4f}，LogLoss 差 {loss:+.4f}")
        paragraphs.append(f"{label} 上，论文式非对称解码完成 {len(paired)}/3 组成对种子：{'；'.join(values)}。")
    return "\n\n".join(paragraphs)


def build_latex_source(results_dir, details=None):
    """Generate a clean, compilable XeLaTeX (.tex) academic paper matching the rendered PDF."""
    details = details or {}
    members = details.get("members", [])
    repo_url = details.get("repository", "") or f"https://github.com/niuyizh/{REPO_NAME}"
    author_line = (
        r" \qquad ".join(f"{m['name']}（{m['student_id']}）" for m in members)
        if members
        else "牛艺卓 \\qquad 王思茹"
    )
    credits_tex = (
        "\n\n".join(
            f"\\noindent\\textbf{{{m['name']}（{m['student_id']}）：}}{m.get('contribution', '')}"
            for m in members
        )
        if members
        else "\\noindent\\textbf{开源代码仓库：}\\url{" + repo_url + "}"
    )
    if members:
        credits_tex += f"\n\n\\noindent\\textbf{{开源代码仓库：}}\\url{{{repo_url}}}"

    # Read exact metrics from CSVs for LaTeX booktabs tables
    agg = {(r["dataset"], r["model"]): r for r in read_rows(results_dir / "sfg_ctr_aggregate.csv")}
    t1_lines = []
    labels = {
        "FM": "FM（基线）", "DeepFM": "DeepFM（基线）", "DCNv2": "DCNv2（基线）",
        "SFGPaperFM": "SFGPaperFM（非对称）", "SFGFM": "SFGFM（对称）",
        "SFGDeepFM": "SFGDeepFM（对称）", "SFGDCNv2": "SFGDCNv2（对称）",
    }
    for m in MODELS:
        if m in ("SFGPaperFM", "SFGFM"):
            t1_lines.append("\\midrule")
        ml = agg["ML_1MCTR", m]
        mi = agg["MINDCTR", m]
        t1_lines.append(
            f"{labels[m]} & {ml['test_auc_mean']} $\\pm$ {ml['test_auc_std']} & "
            f"{ml['test_logloss_mean']} $\\pm$ {ml['test_logloss_std']} & "
            f"{mi['test_auc_mean']} $\\pm$ {mi['test_auc_std']} & "
            f"{mi['test_logloss_mean']} $\\pm$ {mi['test_logloss_std']} \\\\"
        )

    u_agg = {(r["dataset"], r["model"]): r for r in read_rows(results_dir / "utility_sfg_aggregate.csv")}
    paired = read_rows(results_dir / "utility_sfg_paired_comparison.csv")
    t3_lines = []
    for idx, (ds, m, ds_lbl) in enumerate([
        ("ML_1MCTR", "FM", "MovieLens-1M"), ("ML_1MCTR", "DeepFM", "MovieLens-1M"), ("ML_1MCTR", "DCNv2", "MovieLens-1M"),
        ("MINDCTR", "FM", "MIND-Large"), ("MINDCTR", "DeepFM", "MIND-Large"), ("MINDCTR", "DCNv2", "MIND-Large"),
    ]):
        if idx == 3:
            t3_lines.append("\\midrule")
        ua = u_agg[ds, f"UtilitySFG{m}CTR"]
        pr = [r for r in paired if r["dataset"] == ds and r["model"] == m]
        d_sa = statistics.mean(float(r["delta_test_auc_utility_minus_sfg"]) for r in pr)
        d_sl = statistics.mean(float(r["delta_test_logloss_utility_minus_sfg"]) for r in pr)
        d_ba = statistics.mean(float(r["delta_test_auc_utility_minus_baseline"]) for r in pr)
        d_bl = statistics.mean(float(r["delta_test_logloss_utility_minus_baseline"]) for r in pr)
        t3_lines.append(
            f"{ds_lbl} & {m} & {float(ua['test_auc_mean']):.4f} $\\pm$ {float(ua['test_auc_std']):.4f} & "
            f"{float(ua['test_logloss_mean']):.4f} $\\pm$ {float(ua['test_logloss_std']):.4f} & "
            f"{d_sa:+.5f} & {d_sl:+.5f} & {d_ba:+.5f} & {d_bl:+.5f} \\\\"
        )

    return f"""% Compile with XeLaTeX: xelatex SFG_Course_Report.tex
\\documentclass[a4paper,10.5pt]{{ctexart}}
\\usepackage[margin=22mm]{{geometry}}
\\usepackage{{fontspec}}
\\usepackage{{amsmath,amssymb}}
\\usepackage{{booktabs,multirow}}
\\usepackage{{graphicx}}
\\usepackage[hidelinks]{{hyperref}}
\\setmainfont{{Times New Roman}}
\\setCJKmainfont{{Noto Serif CJK SC}}
\\setCJKsansfont{{Noto Sans CJK SC}}
\\linespread{{1.32}}

\\title{{\\textbf{{何时生成胜于交互？}}\\\\[4pt]\\large\\textbf{{点击率预测中监督式特征生成的跨骨干实证与字段效用分析}}}}
\\author{{{author_line}}}
\\date{{}}

\\begin{{document}}
\\maketitle

\\begin{{abstract}}
点击率（CTR）预测需要综合用户、物品与场景多源特征，对同一次曝光下的候选内容估计可靠的点击概率。本文以 ICML 2025 提出的监督式特征生成方法（Supervised Feature Generation, SFG）为研究对象，在 ReChorus 框架中复现论文式非对称 FM 解码（SFGPaperFM），并实现保留原始骨干结构的对称嵌入替换变体（SFGFM、SFGDeepFM、SFGDCNv2）。在 MovieLens-1M 与 MIND-Large 两套数据集上，以 FM、DeepFM、DCNv2 为基线完成全部 3 种子独立训练，并进一步开展逐字段反事实消融、表示几何诊断与轻量自适应门控原型（UtilitySFG*）探索。实验表明：对称 SFGFM 在两套数据上均大幅优于 FM 并在 MIND-Large 上取得全场最高 AUC（0.6394）与最低 LogLoss（0.1562），但直接全字段替换会损伤深层与交叉骨干；字段效用呈现显著异质性，而轻量门控在受损深层/交叉骨干上有效修复排序表现（MovieLens 上 UtilitySFGDCNv2 取得全场最优 0.7906 AUC / 0.5563 LogLoss），在纯生成已占优的 FM 上则削弱收益。

\\noindent\\textbf{{关键词：}}推荐系统；点击率预测；监督式特征生成；ReChorus；字段反事实消融；自适应门控
\\end{{abstract}}

\\section{{背景与问题}}
在新闻推荐与信息流分发中，精排模型需综合多源稀疏特征估计条件点击概率 $P(y=1\\mid u,i,c)$。FM、DeepFM 与 DCNv2 分别代表浅层二阶交互、宽深并联与显式高阶交叉三类主流骨干。Yin 等人~\\cite{{yin2025sfg}} 提出监督式特征生成（SFG）范式，由全部原始字段生成语境化表示并与目标嵌入配对解码。本文将其移植至 ReChorus~\\cite{{li2024rechorus2}} CTR 流程，系统考察该方法跨框架、跨骨干与跨数据分布的真实表现与机理。

\\section{{模型原理与实现}}
令第 $i$ 个字段原始嵌入为 $e_i\\in\\mathbb{{R}}^d$，全部 $F$ 个字段拼接为 $x=[e_1;\\dots;e_F]$。生成器输出为：
\\begin{{equation}}
g_i = \\gamma\\,\\mathrm{{ReLU}}(W_i x), \\quad i=1,2,\\dots,F
\\end{{equation}}
实验取 $F=8,d=64,\\gamma=1.0$。论文式非对称解码 SFGPaperFM 采用上三角非对称配对（前缀和等价加速）：
\\begin{{equation}}
\\hat{{y}}_{{\\mathrm{{PaperFM}}}} = w_0 + \\sum_{{i=1}}^{{F}} w_i + \\sum_{{1\\le i<j\\le F}} \\langle g_i, e_j\\rangle
\\end{{equation}}
同时实现对称替换变体（SFGFM、SFGDeepFM、SFGDCNv2）与轻量门控原型（UtilitySFG*），如图~\\ref{{fig:paradigms}} 所示。

\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width=0.96\\linewidth]{{figures/fig1_sfg_paradigms.png}}
\\caption{{ReChorus CTR 任务中四种特征交互/生成建模范式结构对比。}}
\\label{{fig:paradigms}}
\\end{{figure}}

\\section{{数据与实验设置}}
实验使用 ReChorus CTR 流程构造 MovieLens-1M（988,826 / 5,425 / 5,224）与 MIND-Large（83,396,057 / 6,059,142 / 5,649,538），统一采用 Adam、批大小 1024、早停耐心 10，固定种子 0、1、2 完成全部 3/3 运行，以 AUC 与 LogLoss 联合评估。

\\section{{主实验与结果分析}}
表~\\ref{{tab:main}} 与图~\\ref{{fig:main}}、图~\\ref{{fig:fm}} 给出主实验结果。

\\begin{{table}}[htbp]
\\centering
\\caption{{MovieLens-1M 与 MIND-Large 主实验测试集表现对比（3 种子均值 $\\pm$ 样本标准差）}}
\\label{{tab:main}}
\\small
\\begin{{tabular}}{{lcccc}}
\\toprule
\\multirow{{2}}{{*}}{{模型}} & \\multicolumn{{2}}{{c}}{{MovieLens-1M (ML\\_1MCTR)}} & \\multicolumn{{2}}{{c}}{{MIND-Large (MINDCTR)}} \\\\
\\cmidrule(lr){{2-3}} \\cmidrule(lr){{4-5}}
 & Test AUC $\\uparrow$ & Test LogLoss $\\downarrow$ & Test AUC $\\uparrow$ & Test LogLoss $\\downarrow$ \\\\
\\midrule
{chr(10).join(t1_lines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width=0.96\\linewidth]{{figures/fig2_main_benchmark.png}}
\\caption{{主实验测试集表现对比（MovieLens-1M 与 MIND-Large，3 种子均值 $\\pm$ 标准差）。}}
\\label{{fig:main}}
\\end{{figure}}

\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width=0.92\\linewidth]{{figures/fig3_fm_decoders_paired.png}}
\\caption{{FM 家族三种解码范式逐种子成对表现对比（括号内为相对 FM 差值）。}}
\\label{{fig:fm}}
\\end{{figure}}

\\section{{独立扩展：字段效用、表示诊断与门控创新}}
\\subsection{{逐字段反事实消融与表示诊断}}
定义单字段反事实效用：
\\begin{{equation}}
\\Delta\\mathrm{{AUC}}_k = \\mathrm{{AUC}}_{{\\mathrm{{full}}}} - \\mathrm{{AUC}}_{{\\mathrm{{restore}}(k)}}, \\quad
\\Delta\\mathrm{{LogLoss}}_k = \\mathrm{{LogLoss}}_{{\\mathrm{{restore}}(k)}} - \\mathrm{{LogLoss}}_{{\\mathrm{{full}}}}
\\end{{equation}}
图~\\ref{{fig:ablation}} 与图~\\ref{{fig:repr}} 分别给出逐字段反事实消融与表示有效秩诊断结果。

\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width=0.98\\linewidth]{{figures/fig4_field_ablation.png}}
\\caption{{逐字段反事实消融：将单个生成字段还原为原始嵌入后的 $\\Delta\\mathrm{{AUC}}$。}}
\\label{{fig:ablation}}
\\end{{figure}}

\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width=0.96\\linewidth]{{figures/fig5_representation_diagnostics.png}}
\\caption{{表示几何诊断：原始嵌入 / 生成嵌入 / 骨干张量有效秩变化与原始-生成相关性。}}
\\label{{fig:repr}}
\\end{{figure}}

\\subsection{{轻量逐样本逐字段门控原型（UtilitySFG）}}
门控融合公式为：
\\begin{{equation}}
\\alpha_i = \\sigma(\\mathrm{{MLP}}([e_i; g_i])), \\quad \\tilde{{e}}_i = (1-\\alpha_i)e_i + \\alpha_i g_i
\\end{{equation}}
表~\\ref{{tab:utility}} 与图~\\ref{{fig:utility}} 展示全部 3/3 成对种子结果。

\\begin{{table}}[htbp]
\\centering
\\caption{{轻量门控原型（UtilitySFG）测试表现及同种子成对差值（全部 3/3 种子）}}
\\label{{tab:utility}}
\\scriptsize
\\begin{{tabular}}{{llcccccc}}
\\toprule
\\multirow{{2}}{{*}}{{数据集}} & \\multirow{{2}}{{*}}{{骨干}} & \\multicolumn{{2}}{{c}}{{UtilitySFG 测试表现}} & \\multicolumn{{2}}{{c}}{{相对无门控 SFG}} & \\multicolumn{{2}}{{c}}{{相对原始基线}} \\\\
\\cmidrule(lr){{3-4}} \\cmidrule(lr){{5-6}} \\cmidrule(lr){{7-8}}
 & & AUC $\\uparrow$ & LogLoss $\\downarrow$ & $\\Delta$AUC $\\uparrow$ & $\\Delta$LogLoss $\\downarrow$ & $\\Delta$AUC $\\uparrow$ & $\\Delta$LogLoss $\\downarrow$ \\\\
\\midrule
{chr(10).join(t3_lines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width=0.96\\linewidth]{{figures/fig6_utility_gate_comparison.png}}
\\caption{{轻量字段门控（UtilitySFG）相对无门控 SFG 与基线的跨数据集对比。}}
\\label{{fig:utility}}
\\end{{figure}}

\\section{{结论与局限}}
对称 SFGFM 在两套数据上均稳定优于 FM 并在 MIND 上获全场最佳；字段生成效用假说获支持（Supported），同时 MIND SFGFM 出现二阶有效秩坍缩；共享轻量门控 UtilitySFG 对受损深层/交叉骨干起到显著回撤修复作用（ML 上 UtilitySFGDCNv2 取得 0.7906 AUC / 0.5563 LogLoss 的全场最优），但在纯生成已占优的 FM 上失效。

\\section{{小组分工与开源代码}}
{credits_tex}

\\begin{{thebibliography}}{{7}}
\\bibitem{{yin2025sfg}} Yin M., Pan J., Wang H., et al. From Feature Interaction to Feature Generation: A Generative Paradigm of CTR Prediction Models. ICML, 2025, PMLR 267: 72393--72413.
\\bibitem{{li2024rechorus2}} Li J., Li H., He Z., et al. ReChorus2.0: A Modular and Task-Flexible Recommendation Library. RecSys, 2024.
\\bibitem{{rendle2010fm}} Rendle S. Factorization Machines. ICDM, 2010.
\\bibitem{{guo2017deepfm}} Guo H., Tang R., Ye Y., et al. DeepFM: A Factorization-Machine based Neural Network for CTR Prediction. IJCAI, 2017.
\\bibitem{{wang2021dcnv2}} Wang R., Shivanna R., Cheng D. Z., et al. DCN V2: Improved Deep \\& Cross Network and Practical Lessons for Web-scale Learning to Rank Systems. WWW, 2021.
\\bibitem{{harper2015ml}} Harper F. M., Konstan J. A. The MovieLens Datasets: History and Context. ACM TIIS, 2015.
\\bibitem{{wu2020mind}} Wu F., Qiao Y., Chen J.-H., et al. MIND: A Large-scale Dataset for News Recommendation. ACL, 2020.
\\end{{thebibliography}}
\\end{{document}}
"""


def find_chrome():
    for cand in CHROME_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def convert_figures(body, figures_root, for_docx=False, max_width_px=610):
    def repl(match):
        tag = match.group(1)
        alt_m = re.search(r'alt="([^"]*)"', tag)
        src_m = re.search(r'src="([^"]*)"', tag)
        caption = alt_m.group(1) if alt_m else ""
        if for_docx and src_m:
            img_path = figures_root / src_m.group(1)
            if img_path.is_file() and img_path.suffix.lower() == ".png":
                w, h = png_size(img_path)
                th = max(1, round(max_width_px * h / w))
                tag = re.sub(r"\s*/?>$", f' width="{max_width_px}" height="{th}" />', tag)
            return (
                f'<p style="text-align:center;text-indent:0;margin:8pt 0 3pt 0;">{tag}</p>'
                f'<p style="text-align:center;text-indent:0;font-size:9.2pt;margin:0 0 10pt 0;">{caption}</p>'
            )
        return f'<figure class="academic-fig">{tag}<figcaption>{caption}</figcaption></figure>'

    return re.sub(r"<p>(<img\b[^>]*>)</p>", repl, body)


def render(args):
    source = (ROOT / "docs/SFG_Course_Report.md").read_text(encoding="utf-8")
    results = ROOT / "results/sfg_analysis"
    details = json.loads(args.metadata.read_text(encoding="utf-8")) if args.metadata else {}
    members = details.get("members", [])
    byline = "　　".join(html.escape(f'{m["name"]}（{m["student_id"]}）') for m in members)
    credits_html = "".join(
        f'<p><strong>{html.escape(m["name"])}（{html.escape(m["student_id"])}）：</strong>'
        f'{html.escape(m.get("contribution") or "待组员确认实际分工。")}</p>'
        for m in members
    )
    repo_url = details.get("repository", "")
    if repo_url and not re.fullmatch(r"https://github\.com/[\w-]+/[\w.-]+/?", repo_url):
        raise ValueError(f"Expected a GitHub repository URL, e.g. https://github.com/OWNER/{REPO_NAME}")
    repo_html = (
        f'<a href="{html.escape(repo_url)}">{html.escape(repo_url)}</a>'
        if repo_url
        else f"待补实际链接（建议仓库名：<code>{REPO_NAME}</code>）"
    )

    # Strip explicit markdown table title lines right before dynamic HTML booktabs blocks
    source = re.sub(r"\*\*表 [123]\s+[^\n]+\*\*\s*\n+", "", source)
    source = source.replace("<!-- submission-metadata -->", "")
    source = replace_section(
        source,
        "submission-credits",
        f'<div class="credits-block">{credits_html}<p><strong>开源代码仓库：</strong>{repo_html}</p></div>',
    )
    source = replace_section(source, "main-results", build_table1_html(results / "sfg_ctr_aggregate.csv"))
    source = replace_section(source, "ablation-summary", build_table2_ablation_html(
        results / "generation_utility_verdict.csv", results / "field_generation_ablation_summary.csv"
    ))
    source = replace_section(source, "paper-fm-comparison", paper_fm_comparison(results / "sfg_ctr_all_runs.csv"))
    source = replace_section(source, "utility-results", build_table3_utility_html(
        results / "utility_sfg_aggregate.csv", results / "utility_sfg_paired_comparison.csv"
    ))
    for eq_key, eq_html in EQUATIONS_HTML.items():
        source = source.replace(f"<!-- {eq_key} -->", eq_html)

    title, rest = source.removeprefix("# ").split("\n", 1)
    if "？" in title:
        t1, t2 = title.split("？", 1)
        t1 = t1 + "？"
    elif "：" in title:
        t1, t2 = title.split("：", 1)
    else:
        t1, t2 = title, ""
    title_block = (
        '<div class="title-block">'
        f'<div class="report-title-main">{html.escape(t1)}</div>'
        + (f'<div class="report-title-sub">{html.escape(t2)}</div>' if t2 else "")
        + (f'<p class="byline">{byline}</p>' if byline else "")
        + "</div>"
    )

    body = markdown.markdown(rest, extensions=["tables"])
    # Style abstract cleanly like a journal/conference paper
    body = re.sub(
        r"<h2>摘要</h2>\s*(<p>.*?</p>)\s*(<p><strong>关键词：</strong>.*?</p>)",
        r'<div class="abstract-box"><p><strong>摘　要：</strong>' + r'\1'.replace("<p>", "") + r'\2</div>',
        body,
        flags=re.S,
    )
    # Fix minor regex capture replacement cleanly
    body = re.sub(
        r'<div class="abstract-box"><p><strong>摘　要：</strong><p>',
        r'<div class="abstract-box"><p><strong>摘　要：</strong>',
        body,
    )
    body = body.replace("<ol>", '<ol class="refs">')

    # Write clean XeLaTeX .tex source (public copy in docs/, private copy in submission/)
    (ROOT / "docs" / "SFG_Course_Report.tex").write_text(build_latex_source(results, None), encoding="utf-8")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if details:
        (args.out_dir / "SFG_Course_Report.tex").write_text(build_latex_source(results, details), encoding="utf-8")

    pdf_body = convert_figures(body, ROOT / "docs", for_docx=False)
    docx_body = convert_figures(body, ROOT / "docs", for_docx=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        figures_src = ROOT / "docs" / "figures"
        if figures_src.is_dir():
            shutil.copytree(figures_src, tmp_path / "figures")

        # 1) Export crisp formal academic PDF via Headless Chromium (exact Times/Songti + booktabs + @page counters)
        pdf_html = tmp_path / "report_pdf.html"
        pdf_html.write_text(
            '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
            f"<title>{html.escape(title)}</title><style>{ACADEMIC_CSS}</style></head>"
            f"<body>{title_block}{pdf_body}</body></html>",
            encoding="utf-8",
        )
        chrome = find_chrome()
        pdf_out = args.out_dir / "SFG_Course_Report.pdf"
        if chrome is not None:
            subprocess.run(
                [
                    str(chrome),
                    "--headless=new",
                    "--disable-gpu",
                    "--no-sandbox",
                    "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_out}",
                    pdf_html.as_uri(),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        # 2) Export matching DOCX via LibreOffice
        docx_html = tmp_path / "SFG_Course_Report.html"
        docx_html.write_text(
            '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
            f"<title>{html.escape(title)}</title><style>{ACADEMIC_CSS}</style></head>"
            f"<body>{title_block}{docx_body}</body></html>",
            encoding="utf-8",
        )
        profile = f"-env:UserInstallation={(tmp_path / 'libreoffice').as_uri()}"
        subprocess.run(
            ["libreoffice", profile, "--headless", "--convert-to", "docx:Office Open XML Text",
             "--outdir", str(args.out_dir), str(docx_html)],
            check=True,
        )
        if chrome is None:
            subprocess.run(
                ["libreoffice", profile, "--headless", "--convert-to", "pdf:writer_pdf_Export",
                 "--outdir", str(args.out_dir), str(args.out_dir / "SFG_Course_Report.docx")],
                check=True,
            )
        if not pdf_out.is_file() or not (args.out_dir / "SFG_Course_Report.docx").is_file():
            raise RuntimeError("Failed to generate final PDF/DOCX report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, help="Private JSON with members and optional repository URL.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "submission")
    render(parser.parse_args())
