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
  margin: 8pt 6mm 10pt 6mm;
  font-size: 9.5pt;
  line-height: 1.5;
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
  margin: 12pt 0 4.5pt 0;
  color: #000000;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-family: 'Times New Roman', 'Liberation Serif', 'Noto Sans CJK SC', sans-serif;
  font-size: 11pt;
  font-weight: 700;
  margin: 8.5pt 0 3.5pt 0;
  color: #111111;
  break-after: avoid;
  page-break-after: avoid;
}
p {
  margin: 0 0 5pt 0;
  text-align: justify;
  text-indent: 2em;
  orphans: 3;
  widows: 3;
}
p.no-indent {
  text-indent: 0;
}
ul {
  margin: 3.5pt 0 5.5pt 0;
  padding-left: 20pt;
}
ul li {
  margin: 0 0 3pt 0;
  text-align: justify;
  line-height: 1.5;
  break-inside: avoid;
  page-break-inside: avoid;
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
  list-style: none;
  padding-left: 0;
  margin: 4pt 0 0 0;
  font-size: 9.4pt;
  line-height: 1.48;
  counter-reset: ref-item;
}
ol.refs li {
  counter-increment: ref-item;
  position: relative;
  padding-left: 24pt;
  margin-bottom: 4pt;
  text-align: justify;
}
ol.refs li::before {
  content: "[" counter(ref-item) "]";
  position: absolute;
  left: 0;
  width: 20pt;
  text-align: left;
  font-family: 'Times New Roman', 'Liberation Serif', serif;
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
        '<div id="eq-1" class="math-eq"><div class="eq-body">'
        '<span class="math-var">g</span><sub><span class="math-var">i</span></sub> = '
        '<span class="math-var">γ</span> · <span class="math-op">ReLU</span>('
        '<span class="math-var">W</span><sub><span class="math-var">i</span></sub> '
        '<span class="math-var">x</span>), &emsp; '
        '<span class="math-var">i</span> = 1, 2, …, <span class="math-var">F</span>'
        '</div><div class="eq-num">(1)</div></div>'
    ),
    "eq-2": (
        '<div id="eq-2" class="math-eq"><div class="eq-body">'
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
        '<div id="eq-3" class="math-eq"><div class="eq-body">'
        'ΔAUC<sub><span class="math-var">k</span></sub> = AUC<sub>full</sub> − AUC<sub>restore(<span class="math-var">k</span>)</sub>, &emsp; '
        'ΔLogLoss<sub><span class="math-var">k</span></sub> = LogLoss<sub>restore(<span class="math-var">k</span>)</sub> − LogLoss<sub>full</sub>'
        '</div><div class="eq-num">(3)</div></div>'
    ),
    "eq-4": (
        '<div id="eq-4" class="math-eq"><div class="eq-body">'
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
        '<div id="tab-1" class="table-block">'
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
        '<div id="tab-2" class="table-block">'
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
        '<div id="tab-3" class="table-block">'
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
        paragraphs.append(f"{label} 上，非对称解码完成 {len(paired)}/3 组成对种子：{'；'.join(values)}。")
    return "\n\n".join(paragraphs)


def build_latex_source(results_dir, details=None):
    """Generate a complete, compilable XeLaTeX (.tex) full-text academic paper with strict cross-references."""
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
        else ""
    )
    if credits_tex:
        credits_tex += f"\n\n\\noindent\\textbf{{开源代码仓库：}}\\url{{{repo_url}}}"
    else:
        credits_tex = f"\\noindent\\textbf{{开源代码仓库：}}\\url{{{repo_url}}}"

    # Table 1 rows
    agg = {(r["dataset"], r["model"]): r for r in read_rows(results_dir / "sfg_ctr_aggregate.csv")}
    best = {}
    for ds in DATASETS:
        best[(ds, "auc")] = max(float(agg[ds, m]["test_auc_mean"]) for m in MODELS)
        best[(ds, "logloss")] = min(float(agg[ds, m]["test_logloss_mean"]) for m in MODELS)
    labels = {
        "FM": "FM（基线）", "DeepFM": "DeepFM（基线）", "DCNv2": "DCNv2（基线）",
        "SFGPaperFM": "SFGPaperFM（非对称）", "SFGFM": "SFGFM（对称）",
        "SFGDeepFM": "SFGDeepFM（对称）", "SFGDCNv2": "SFGDCNv2（对称）",
    }
    t1_lines = []
    for m in MODELS:
        if m in ("SFGPaperFM", "SFGFM"):
            t1_lines.append("\\midrule")
        cells = [labels[m]]
        for ds in DATASETS:
            r = agg[ds, m]
            for metric in ("auc", "logloss"):
                txt = f"{r[f'test_{metric}_mean']} $\\pm$ {r[f'test_{metric}_std']}"
                if abs(float(r[f"test_{metric}_mean"]) - best[(ds, metric)]) < 1e-9:
                    txt = f"\\textbf{{{txt}}}"
                cells.append(txt)
        t1_lines.append(" & ".join(cells) + " \\\\")

    # Table 2 rows (Ablation summary)
    verdicts = {(r["dataset"], r["model"]): r for r in read_rows(results_dir / "generation_utility_verdict.csv")}
    ab_rows = [r for r in read_rows(results_dir / "field_generation_ablation_summary.csv") if r["field"] != "__full_sfg__"]
    by_cfg = {}
    for r in ab_rows:
        by_cfg.setdefault((r["dataset"], r["model"]), []).append(r)
    t2_lines = []
    for idx, (ds, m, ds_lbl) in enumerate([
        ("ML_1MCTR", "SFGFM", "MovieLens-1M"), ("ML_1MCTR", "SFGDeepFM", "MovieLens-1M"), ("ML_1MCTR", "SFGDCNv2", "MovieLens-1M"),
        ("MINDCTR", "SFGFM", "MIND-Large"), ("MINDCTR", "SFGDeepFM", "MIND-Large"), ("MINDCTR", "SFGDCNv2", "MIND-Large"),
    ]):
        if idx == 3:
            t2_lines.append("\\midrule")
        v = verdicts[ds, m]
        items = sorted(by_cfg[ds, m], key=lambda x: float(x["full_minus_disabled_auc_mean"]))
        lo, hi = items[0], items[-1]
        spread = float(v["auc_drop_spread"])
        spread_tex = "$2.5\\times 10^{-7}$" if spread < 1e-4 else f"{spread:.4f}"
        hi_f = hi["field"].replace("_", "\\_")
        lo_f = lo["field"].replace("_", "\\_")
        hi_v = float(hi["full_minus_disabled_auc_mean"])
        lo_v = float(lo["full_minus_disabled_auc_mean"])
        hi_tex = f"\\texttt{{{hi_f}}} ({hi_v:+.4f})" if abs(hi_v) >= 1e-4 else f"\\texttt{{{hi_f}}} ($+3.7\\times 10^{{-8}}$)"
        lo_tex = f"\\texttt{{{lo_f}}} ({lo_v:+.4f})" if abs(lo_v) >= 1e-4 else f"\\texttt{{{lo_f}}} ($-2.1\\times 10^{{-7}}$)"
        if lo_v < -0.001:
            lo_tex = f"\\textbf{{{lo_tex}}}"
        ll_v = float(v["mean_logloss_increase"])
        ll_tex = f"{ll_v:+.4f}" if abs(ll_v) >= 1e-4 else "0.0000"
        t2_lines.append(f"{ds_lbl} & {m} & {spread_tex} & {hi_tex} & {lo_tex} & {ll_tex} \\\\")

    # Table 3 rows (UtilitySFG paired comparison)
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
        auc_s = f"{float(ua['test_auc_mean']):.4f} $\\pm$ {float(ua['test_auc_std']):.4f}"
        ll_s = f"{float(ua['test_logloss_mean']):.4f} $\\pm$ {float(ua['test_logloss_std']):.4f}"
        if ds == "ML_1MCTR" and m == "DCNv2":
            auc_s, ll_s = f"\\textbf{{{auc_s}}}", f"\\textbf{{{ll_s}}}"
        sa_s = f"\\textbf{{{d_sa:+.5f}}}" if d_sa > 0 else f"{d_sa:+.5f}"
        sl_s = f"\\textbf{{{d_sl:+.5f}}}" if d_sl < 0 else f"{d_sl:+.5f}"
        ba_s = f"\\textbf{{{d_ba:+.5f}}}" if d_ba > 0 else f"{d_ba:+.5f}"
        bl_s = f"\\textbf{{{d_bl:+.5f}}}" if d_bl < 0 else f"{d_bl:+.5f}"
        t3_lines.append(f"{ds_lbl} & {m} & {auc_s} & {ll_s} & {sa_s} & {sl_s} & {ba_s} & {bl_s} \\\\")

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
点击率（CTR）预测需要综合用户、物品与场景多源特征，对同一次曝光下的候选内容估计可靠的点击概率。本文以 ICML 2025 提出的监督式特征生成方法（Supervised Feature Generation, SFG）为研究对象，在 ReChorus 框架中复现非对称 FM 解码（SFGPaperFM），并实现保留原始骨干结构的对称嵌入替换变体（SFGFM、SFGDeepFM、SFGDCNv2）。在 MovieLens-1M 与 MIND-Large 两套框架 CTR 数据集上，以 FM、DeepFM、DCNv2 为同任务基线，全部模型均完成 3 个随机种子（0、1、2）独立训练，以 AUC 与 LogLoss 综合评估排序及概率校准质量。在此基础上，我们进一步开展逐字段反事实消融、表示有效秩与相关性诊断，并提出按样本与字段动态融合原始与生成表示的轻量门控原型（UtilitySFG*）。完整实验表明：特征生成的收益高度依赖骨干结构、解码方式与数据集——对称 SFGFM 在两套数据上均大幅超越 FM 并在 MIND-Large 上取得全场最高 AUC（0.6394）与最低 LogLoss（0.1562），但直接全字段替换会损伤深层与交叉骨干；低相关性或高有效秩不必然带来更好的预测；字段间生成效用存在显著异质性，而仅靠点击损失驱动的共享轻量门控主要对受损深层/交叉骨干起回撤修复作用（在 MovieLens 上 UtilitySFGDCNv2 取得全场最优 0.7906 AUC / 0.5563 LogLoss），在纯生成已占优的 FM 上反而削弱收益。

\\noindent\\textbf{{关键词：}}推荐系统；点击率预测；监督式特征生成；ReChorus；字段反事实消融；自适应门控
\\end{{abstract}}

\\section{{背景与问题}}
在新闻推荐与信息流分发中，系统受算力与时延限制，通常先从海量物品库召回候选，再由精排模型综合多源特征估计条件点击概率 $P(y=1\\mid u,i,c)$。仅依赖物品热度或平均评分无法区分个体偏好，仅依赖用户和物品 ID 又容易过拟合高频共现；只有把身份、内容属性与上下文时间等稀疏多字段联合建模，才可能让相同物品在不同用户和场景下获得区分度更高的预测。

传统 CTR 模型为各字段学习独立嵌入，再以显式或隐式交互网络组合它们。FM~\\cite{{rendle2010fm}} 将稀疏类别投影为稠密向量，以字段对内积高效建模二阶交互；DeepFM~\\cite{{guo2017deepfm}} 在 FM 旁并联共享嵌入的深层分支，兼顾低阶与非线性高阶关系；DCNv2~\\cite{{wang2021dcnv2}} 通过显式交叉层与深层分支协同建模有界高阶关系。三者在 ReChorus CTR 任务中代表浅层二阶、宽深并联与显式高阶交叉三类主流骨干，适合用于系统检验生成式范式的跨骨干稳健性。

Yin 等人~\\cite{{yin2025sfg}} 指出，静态原始嵌入反复直接参与交互，可能出现维度退化或交互两侧信息冗余。他们提出监督式特征生成范式：基于全部原始字段构造样本相关的生成表示，再与目标嵌入配对解码，全程由点击标签端到端监督，既不采样新物品 ID，也不引入独立重建损失。然而，现有研究仍存在三方面明显局限：其一，原工作主要依托 FuxiCTR 与广告数据集验证，缺乏向 ReChorus~\\cite{{li2024rechorus2}} 生态及不同点击先验分布的跨框架实证，且未将“特征生成器本身”与“非对称/对称解码方式”解耦对照；其二，全字段无差别替换为生成向量忽视了不同字段对原始语义的保留需求，在深层与显式交叉骨干上反而容易引发排序退化；其三，已有工作将提分笼统归因于“降低表示冗余”或“提升有效秩”，缺乏针对单个字段的反事实因果检验。针对上述不足，本文的主要工作与创新点总结如下：
\\begin{{itemize}}
\\item \\textbf{{跨框架解耦复现与解码边界刻画}}：在 ReChorus 中并行实现非对称上三角解码（SFGPaperFM，前缀和线性加速）与控制骨干结构的对称嵌入替换变体（SFGFM、SFGDeepFM、SFGDCNv2），在两套数据集与三类同任务基线上揭示生成式范式对骨干容量、解码路径与数据稀疏度的强依赖规律。
\\item \\textbf{{提出并验证“字段生成效用假说”与几何归因纠偏}}：设计冻结权重的逐字段反事实消融与 SVD 有效秩/相关性诊断，定量识别负效用字段并发现 MIND SFGFM 的二阶交互坍缩机理，以实证反例驳斥“低相关或高有效秩必然提分”的简单归因。
\\item \\textbf{{提出轻量逐样本逐字段门控（UtilitySFG）}}：针对全字段生成在深层与交叉骨干上的排序回退，仅引入 4,161 个跨字段共享参数动态融合原始与生成表示，在全部三组受损深层/交叉骨干上有效拉回排序性能，并在 MovieLens-1M 上以 UtilitySFGDCNv2 取得全场最优（0.7906 AUC / 0.5563 LogLoss）。
\\end{{itemize}}

\\section{{技术原理与具体实现方法}}
\\subsection{{监督式特征生成器与矩阵化实现}}
令一条曝光记录包含 $F$ 个输入字段，其原始嵌入矩阵为 $E=[e_1,e_2,\\dots,e_F]^\\top\\in\\mathbb{{R}}^{{F\\times d}}$（单字段维度 $d$）。工程实现中，用户/物品 ID 及离散类别字段通过独立嵌入表查表获得，连续时间特征（如归一化日期 \\texttt{{c\\_day\\_f}}）经线性层映射至相同维度 $d$；随后将全部 $F$ 个字段按固定顺序展平拼接为样本级上下文向量 $x=[e_1;e_2;\\dots;e_F]\\in\\mathbb{{R}}^{{Fd}}$。生成器为每个字段 $i$ 分配独立投影矩阵 $W_i\\in\\mathbb{{R}}^{{d\\times Fd}}$，按式~\\eqref{{eq:gen}} 生成语境化特征向量：
\\begin{{equation}}
\\label{{eq:gen}}
g_i = \\gamma\\,\\mathrm{{ReLU}}(W_i x), \\quad i=1,2,\\dots,F
\\end{{equation}}
若按字段循环计算，需执行 $F$ 次小矩阵乘法，在 GPU 上并行利用率低。我们的 \\texttt{{SFGGenerator}} 将全部 $W_i$ 纵向拼接为单个无偏置全连接层 \\texttt{{Linear(Fd, Fd, bias=False)}}，单次矩阵乘法后再重排为 $F\\times d$ 并施加 ReLU 激活与缩放因子 $\\gamma$，在数值上与逐字段投影严格等价。实验中固定 $F=8$、$d=64$、$\\gamma=1.0$，生成层共 $512\\times 512=262,144$ 个可训练参数。由于源输入 $x$ 汇集了当前样本的全部用户、物品与场景上下文，同一物品或类别在不同用户与曝光时段下可动态生成差异化表征。

\\subsection{{四类对照解码架构与前缀和加速}}
为严格区分生成器本身、解码方式与字段融合策略的作用，我们在 ReChorus 中并行实现四类结构，整体框架如图~\\ref{{fig:paradigms}} 所示。

\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width=0.98\\linewidth]{{figures/fig1_sfg_paradigms.png}}
\\caption{{监督式特征生成框架、双路解码设计及字段消融与轻量门控结构示意图。}}
\\label{{fig:paradigms}}
\\end{{figure}}

第一类为框架原生基线 FM、DeepFM、DCNv2，直接以原始嵌入 $E$ 作为骨干输入。第二类为非对称上三角解码 SFGPaperFM：对所有字段对 $i<j$ 累加生成源向量 $g_i$ 与原始目标嵌入 $e_j$ 的内积（见图~\\ref{{fig:paradigms}}(a) 右下非对称交互矩阵），并保留原始一阶线性项与全局偏置，按式~\\eqref{{eq:paperfm}} 计算预测 logit：
\\begin{{equation}}
\\label{{eq:paperfm}}
\\hat{{y}}_{{\\mathrm{{PaperFM}}}} = w_0 + \\sum_{{i=1}}^{{F}} w_i + \\sum_{{1\\le i<j\\le F}} \\langle g_i, e_j\\rangle
\\end{{equation}}
字段顺序沿用 ReChorus 输入顺序，与官方 GE4Rec 的上三角配对一致。若直接枚举全部 $F(F-1)/2$ 个字段对，计算复杂度为 $O(F^2 d)$；实现中我们对生成矩阵 $G$ 沿字段维做前缀和 $S_j=\\sum_{{i=1}}^{{j-1}} g_i$（\\texttt{{cumsum}}），再与目标嵌入 $e_2$ 至 $e_F$ 逐元素相乘求和，将复杂度降至 $O(Fd)$ 且数值与逐对求和严格等价。

第三类为对称嵌入替换变体：SFGFM 将生成向量送入 FM 二阶池化项 $\\frac{{1}}{{2}}[(\\sum_i g_i)^2-\\sum_i g_i^2]$ 并保留原始一阶项；SFGDeepFM 将生成向量同步送入 FM 二阶分支与并联深层 MLP（保留原始一阶项）；SFGDCNv2 将展平后的生成向量送入显式交叉层与深层网络。相较于改写特定骨干内部的逐层交互算子，该组变体保持原有骨干网络结构与超参数完全不变，仅在嵌入输入端统一替换为生成表示，以便在受控条件下剥离特征生成模块的跨骨干迁移效应，并作为后续逐字段消融的直接对象。第四类为轻量自适应门控变体 UtilitySFGFM、UtilitySFGDeepFM、UtilitySFGDCNv2（结构见图~\\ref{{fig:paradigms}}(b)），针对全字段替换在部分字段与深层骨干上的性能回退，在生成器与骨干之间插入动态字段融合门控，具体公式见第~2.3 节。

\\subsection{{字段效用评估、表示诊断与轻量门控（UtilitySFG）}}
针对全字段生成在不同骨干与字段上可能表现分化的问题，我们提出\\textbf{{字段生成效用假说（Generation Utility Hypothesis）}}：已训练生成式 CTR 模型中，不同字段从特征生成获得的边际效用存在显著异质性，部分字段保留原始嵌入可能更优。围绕该假说构建三项配套方法：

\\textbf{{逐字段反事实消融。}}在已收敛的对称替换检查点上冻结全部参数（不重新训练，流程见图~\\ref{{fig:paradigms}}(b) 上半），保持生成器的原始输入 $x$ 与其余 $F-1$ 个生成字段不变，单次仅将送入骨干的第 $k$ 个字段由 $g_k$ 反事实地换回原始嵌入 $e_k$，按式~\\eqref{{eq:ablation}} 度量该字段的边际生成效用：
\\begin{{equation}}
\\label{{eq:ablation}}
\\Delta\\mathrm{{AUC}}_k = \\mathrm{{AUC}}_{{\\mathrm{{full}}}} - \\mathrm{{AUC}}_{{\\mathrm{{restore}}(k)}}, \\quad
\\Delta\\mathrm{{LogLoss}}_k = \\mathrm{{LogLoss}}_{{\\mathrm{{restore}}(k)}} - \\mathrm{{LogLoss}}_{{\\mathrm{{full}}}}
\\end{{equation}}
两者为正均表明保留该字段的生成向量有利，为负则说明还原为原始嵌入反而更优。该评测完全隔离了重训随机性，能够直接定位高贡献字段与受损字段。

\\textbf{{表示几何与有效秩诊断。}}为检验“降冗余/高有效秩驱动提分”的既有解释，我们在测试批次采集原始嵌入、生成嵌入及骨干中间张量（至多 65,536 条样本，取至多 4,096 条中心化样本做奇异值分解 SVD），以归一化奇异值分布 $p_r=\\sigma_r/\\sum_m\\sigma_m$ 的香农熵指数 $\\exp(-\\sum_r p_r\\log p_r)$ 定义表示有效秩，同时计算同一样本下原始与生成表示的平均余弦相似度与展平 Pearson 相关系数。

\\textbf{{轻量逐样本逐字段门控（UtilitySFG）。}}为在端到端训练中允许模型按需保留原始嵌入，我们设计 \\texttt{{UtilitySFGGenerator}}（结构见图~\\ref{{fig:paradigms}}(b) 下半）：对每个样本的第 $i$ 个字段，将原始嵌入 $e_i$ 与生成嵌入 $g_i$ 沿向量维拼接为 $2d=128$ 维输入，经跨字段共享的两层轻量 MLP（\\texttt{{Linear(128, 32) -> ReLU -> Linear(32, 1) -> Sigmoid}}）输出连续门控系数 $\\alpha_i\\in(0,1)$，再按式~\\eqref{{eq:gate}} 凸组合融合后送入原骨干：
\\begin{{equation}}
\\label{{eq:gate}}
\\alpha_i = \\sigma(\\mathrm{{MLP}}([e_i; g_i])), \\quad \\tilde{{e}}_i = (1-\\alpha_i)e_i + \\alpha_i g_i
\\end{{equation}}
全部字段共享同一套门控参数，仅增加 $128\\times 32+32+32\\times 1+1=4,161$ 个可训练参数（不足生成层参数的 1.6\\%），却能依据当前样本语境逐字段动态权衡“采用生成表征”与“回退原始嵌入”。

\\subsection{{ReChorus 框架集成与端到端训练}}
在代码架构上，我们以模块化混入类 \\texttt{{SFGBase}} 与 \\texttt{{UtilitySFGBase}} 复用 ReChorus 原生 \\texttt{{FMBase}}、\\texttt{{WideDeepBase}} 与 \\texttt{{DCNv2Base}} 的骨干定义，并统一继承 \\texttt{{ContextCTRModel}}，无缝接入框架的 \\texttt{{ContextReader}} 数据流与 \\texttt{{CTRRunner}} 训练评估管线。前向传播遵循“原始查表/线性投影 $\\to$ 生成器 $\\to$（可选）门控融合 $\\to$ CTR 骨干 $\\to$ Sigmoid 概率输出”的统一接口；损失函数采用逐样本二元交叉熵 $-[y\\log p+(1-y)\\log(1-p)]$ 的批次均值，端到端联合更新原始嵌入、生成层、门控层与骨干参数。生成层全程不接收标签输入且不使用测试样本训练，训练结束统一按验证集 AUC 选择最优检查点并在固定权重上评估测试集。

\\section{{实验设计与结果分析}}
\\subsection{{数据集与实验设置}}
两套数据均来自 ReChorus 随附 CTR 预处理流程，并脚本化以保证可复现。MovieLens-1M~\\cite{{harper2015ml}} 原始为 1--5 分显式评分，按框架约定将 $\\ge 4$ 分记为正例、其余为负例，不从未评分电影补采负样本；过滤频次小于 5 的实体后，按日期跨度的 80\\% 与 90\\% 切分 train、dev、test，并过滤测试中训练未见的实体，得训练 988,826、验证 5,425、测试 5,224 条。输入含用户与电影 ID、类型、标题编码及日期（连续浮点）、小时、星期和时段 8 个字段，反映评分二值化任务的迁移特性。

MIND-Large~\\cite{{wu2020mind}} 读取官方有标签训练和验证档案，将新闻曝光列表拆成候选级记录并保留原始点击标签。迭代过滤低频实体后，以日序号 $\\le 5$（前六天）为训练集，后续曝光按时间与会话划分为验证与测试集，同样过滤训练未见实体，得训练 83,396,057、验证 6,059,142、测试 5,649,538 条。新闻主类别与子类别替代电影类型与标题，其余字段同上。两组均考察已见实体条件下的时间外推，不涵盖冷启动评估。

所有对照保持骨干配置与训练超参数一致，不因加入生成器单独调参。优化器为 Adam，训练与评估批大小 1024，上限 200 轮，早停耐心值 10。MovieLens 学习率 0.001、权重衰减 0.0001；MIND 上 FM/DeepFM 学习率 0.0005、DCNv2 为 0.002，权重衰减 0。DeepFM 深层宽度分别为 $[512,128]$ 与 $[512,64]$（dropout 0.2）；DCNv2 深层均为三层 256、三层交叉，两套数据分别用并联全秩与堆叠混合交叉。全部主实验与扩展门控实验均固定随机种子 0、1、2，完成 3/3 独立运行并报告均值与样本标准差。

评估指标选用 AUC 与 LogLoss。在 CTR 精排场景中，AUC 对模型输出 logit 的任意严格单调缩放保持不变，仅刻画全局正负样本对的相对排序区分度；而实际排序出价与点击率预估同样依赖预测概率的准确校准，LogLoss 直接度量概率分布偏差并对高置信度误判施加更重惩罚。同时，LogLoss 的绝对量级取决于数据集正例先验比例，评分二值化后的 MovieLens-1M 与低点击率的 MIND-Large 天然处于不同区间。

\\subsection{{主实验与解码范式对比}}
表~\\ref{{tab:main}} 汇总了 7 个主实验模型在两套数据集上全部 3 个随机种子的测试表现（均值 $\\pm$ 样本标准差），图~\\ref{{fig:main}} 展示跨骨干与跨数据集的指标分布。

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

综合表~\\ref{{tab:main}} 与图~\\ref{{fig:main}} 可见，对称替换组呈现清晰的骨干分化。MovieLens 上，SFGFM 相对 FM 的 AUC 提高 $+0.0249$、LogLoss 降低 $-0.3105$；SFGDeepFM 相对 DeepFM 的 AUC 提高 $+0.0137$、LogLoss 降低 $-0.0452$；而 SFGDCNv2 虽将 LogLoss 降至主实验最低（0.5578），AUC 却下滑 $-0.0050$。MIND 上这种分化进一步放大：SFGFM 在两项指标上均全面领先，AUC 提升 $+0.0124$ 达全表最高（0.6394）、LogLoss 降至 0.1562 且跨种子方差极小（std 仅 0.0009 / 0.0002）；然而 SFGDeepFM 与 SFGDCNv2 的 AUC 分别下降 $-0.0078$ 与 $-0.0115$，仅 LogLoss 同步改善。可见当前协议下，对称生成替换对浅层 FM 增益最稳定，但不适合对所有深层/交叉骨干一概替换。

进一步比较同一生成器下的非对称与对称 FM 解码。图~\\ref{{fig:fm}} 给出 FM、SFGPaperFM 与 SFGFM 在两套数据上的逐种子成对轨迹。MovieLens-1M 上，非对称解码完成 3/3 组成对种子：相较 FM，AUC 差 $+0.0143$，LogLoss 差 $-0.2559$；相较 SFGFM，AUC 差 $-0.0106$，LogLoss 差 $+0.0546$。MIND-Large 上，相较 FM，AUC 差 $-0.0143$，LogLoss 差 $-0.0052$；相较 SFGFM，AUC 差 $-0.0267$，LogLoss 差 $+0.0267$。二者共享相同的 $512\\times 512$ 生成器与训练设置，在 MIND 上却表现相反，原因在于解码路径与尺度耦合差异：非对称解码仅将上三角左侧换为非负 ReLU 向量、右侧保留无符号约束的原始目标，交互幅值受字段顺序与原始尺度影响更大；在 MIND 单轮即达最佳验证 AUC 的高稀疏快收敛体制下，单侧替换更易发生梯度失配，而对称替换使乘积两侧共享一致尺度，更易被隐式正则化。

\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width=0.92\\linewidth]{{figures/fig3_fm_decoders_paired.png}}
\\caption{{FM 家族三种解码范式逐种子成对表现对比（括号内为相对 FM 差值）。}}
\\label{{fig:fm}}
\\end{{figure}}

\\subsection{{逐字段反事实消融分析}}
依据第~2.3 节式~\\eqref{{eq:ablation}}，我们在全部 18 个已训练对称替换检查点（2 数据集 $\\times$ 3 骨干 $\\times$ 3 种子）上执行冻结权重的逐字段反事实消融。表~\\ref{{tab:ablation}} 汇总 6 组配置的极值与跨度统计，图~\\ref{{fig:ablation}} 展示全部字段的 $\\Delta\\mathrm{{AUC}}$ 分布。

\\begin{{table}}[htbp]
\\centering
\\caption{{逐字段反事实消融关键统计与高/低效用字段汇总（18 个检查点，3 种子均值）}}
\\label{{tab:ablation}}
\\scriptsize
\\begin{{tabular}}{{llcccc}}
\\toprule
数据集 & 骨干模型 & $\\Delta$AUC 跨度 & 最高正向效用字段（$\\Delta$AUC） & 最低/负向效用字段（$\\Delta$AUC） & 平均 $\\Delta$LogLoss \\\\
\\midrule
{chr(10).join(t2_lines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}

\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width=0.98\\linewidth]{{figures/fig4_field_ablation.png}}
\\caption{{逐字段反事实消融：将单个生成字段还原为原始嵌入后的 $\\Delta\\mathrm{{AUC}}$（3 种子均值 $\\pm$ 标准差）。}}
\\label{{fig:ablation}}
\\end{{figure}}

从表~\\ref{{tab:ablation}} 与图~\\ref{{fig:ablation}} 可以看到明显的字段异质性。MIND 上，SFGDeepFM 字段平均 $\\Delta\\mathrm{{AUC}}$ 跨度达 0.0310，\\texttt{{user\\_id}} 效用最高（$+0.0290$），而还原 \\texttt{{c\\_hour\\_c}} 时两项均值均略改善（跨种子方差大于均值）；SFGDCNv2 跨度为 0.0175，还原 \\texttt{{item\\_id}} 使 AUC 降 0.0109，但将新闻子类别 \\texttt{{i\\_subcategory\\_c}} 还原为原始嵌入后，三组种子一致提升 AUC（平均 $+0.0066$）并降低 LogLoss（$-0.0027$）。MovieLens 上连续日期字段 \\texttt{{c\\_day\\_f}} 扰动最大（SFGFM 下 $\\Delta\\mathrm{{AUC}}=+0.1541$），因连续投影与生成向量存在幅值差异，该跌幅混杂了尺度失配与语境损失。相反，MIND SFGFM 字段跨度仅约 $2.5\\times 10^{{-7}}$，单字段还原几乎无影响。

\\subsection{{表示几何与有效秩诊断}}
为解释 MIND SFGFM 的近零消融现象并检验“降冗余”假设，按第~2.3 节协议统计各模型的有效秩与原始-生成相关性，结果如图~\\ref{{fig:repr}} 所示。

\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width=0.96\\linewidth]{{figures/fig5_representation_diagnostics.png}}
\\caption{{表示几何诊断：原始嵌入 / 生成嵌入 / 骨干张量有效秩变化与原始-生成相关性。}}
\\label{{fig:repr}}
\\end{{figure}}

图~\\ref{{fig:repr}}(a) 揭示了 MIND SFGFM 的机理：生成嵌入整体有效秩从 159.59 骤降至 2.18，FM 二阶池化张量有效秩为 0.0。这说明该模型实质上压缩并静默了高噪声二阶交互，主要依靠稳健的原始一阶项取得最高 AUC 与最低 LogLoss；其余生成向量近零，单独还原一个字段无法恢复有效乘积，与近零消融完全一致。结合图~\\ref{{fig:repr}}(b)，全部 6 组原始-生成相关性均接近零（绝对值小于 0.04），但 $\\Delta\\mathrm{{AUC}}$ 有正有负；MIND SFGDCNv2 有效秩甚至由 91.46 升至 98.97，AUC 却降 $-0.0115$。这些反例证明，低相关性或高有效秩不能直接当作提升预测的因果证据。

\\subsection{{轻量门控原型（UtilitySFG）验证}}
依据第~2.3 节式~\\eqref{{eq:gate}} 训练全部 6 个场景（全部 3/3 成对种子）的轻量门控模型，表~\\ref{{tab:utility}} 与图~\\ref{{fig:utility}} 展示 UtilitySFG 相对无门控 SFG 与原始基线的完整对比。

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
\\caption{{轻量字段门控（UtilitySFG）相对无门控 SFG 与基线的跨数据集对比（全部 3/3 种子）。}}
\\label{{fig:utility}}
\\end{{figure}}

结合表~\\ref{{tab:utility}} 与图~\\ref{{fig:utility}}(a)--(d) 可见，完整的 3/3 跨数据集结果呈现规律的双向分化。一方面，在无门控 SFG 造成排序退化的深层/交叉骨干上，门控实现了显著修复：MIND 上 UtilitySFGDCNv2 相对 SFGDCNv2 提升 $+0.01007$ AUC（$0.6174\\to 0.6275$，三组全正，逼近基线 0.6289），UtilitySFGDeepFM 提升 $+0.00613$ AUC（$0.6203\\to 0.6265$，三组全正，同时 LogLoss 0.1785 显著优于基线 0.1976）；MovieLens 上 UtilitySFGDCNv2 双指标改善（$+0.00523$ AUC、$-0.00150$ LogLoss），以 \\textbf{{0.7906 AUC 和 0.5563 LogLoss}} 超越原始 DCNv2 基线（0.7904 / 0.5676）并取得 MovieLens 全场最优。另一方面，在纯生成已占优的 FM 与 ML DeepFM 上，门控反而拖累性能：两套数据上的 UtilitySFGFM 分别下降 $-0.02137$ 与 $-0.01320$ AUC 且 LogLoss 恶化，未能保住 SFGFM 的主要收益。这表明仅靠点击损失端到端训练跨字段共享小网络，难以兼顾不同量纲字段并自动对齐反事实效用，其作用更接近高复杂度骨干中的回撤安全阀。

\\section{{结论与局限}}
本文在 ReChorus 中完成了监督式特征生成范式的完整移植、三类同任务基线对照（42 次主实验）、逐字段反事实消融、表示几何诊断及轻量门控探索（18 次扩展实验）。核心结论如下：（1）特征生成的效果强依赖骨干与解码方式，对称 SFGFM 跨数据集稳定优于 FM 并在 MIND 上获全场最佳，非对称 SFGPaperFM 在 MovieLens 获益但在 MIND 退化，直接全字段替换会损伤 MIND 上的深层与交叉骨干；（2）\\textbf{{字段生成效用假说获得支持（Supported）}}，多组模型下字段边际效用差异显著，且表示诊断发现 MIND SFGFM 的二阶坍缩现象，驳斥了“低相关或高有效秩必然提分”的简单归因；（3）共享轻量门控 UtilitySFG 在三组受损深层/交叉骨干上有效拉回 AUC（UtilitySFGDCNv2 取得 MovieLens 全场最优），但在纯生成已占优的 FM 上失效。

主要局限在于 MovieLens 评分代理标签与真实点击的语义差距、两套数据均过滤未见实体而无法评估冷启动、三组种子对高方差项估计有限，以及单字段还原未做等范数控制。后续可在验证集上结合字段专属门控或范数归一化先验实现选择性生成，并补做等范数替换、联合消融与冷启动分桶评测。

\\section{{小组分工与开源代码}}
{credits_tex}

\\begin{{thebibliography}}{{7}}
\\bibitem{{rendle2010fm}} Rendle S. Factorization Machines. ICDM, 2010.
\\bibitem{{guo2017deepfm}} Guo H., Tang R., Ye Y., et al. DeepFM: A Factorization-Machine based Neural Network for CTR Prediction. IJCAI, 2017.
\\bibitem{{wang2021dcnv2}} Wang R., Shivanna R., Cheng D. Z., et al. DCN V2: Improved Deep \\& Cross Network and Practical Lessons for Web-scale Learning to Rank Systems. WWW, 2021.
\\bibitem{{yin2025sfg}} Yin M., Pan J., Wang H., et al. From Feature Interaction to Feature Generation: A Generative Paradigm of CTR Prediction Models. ICML, 2025, PMLR 267: 72393--72413.
\\bibitem{{li2024rechorus2}} Li J., Li H., He Z., et al. ReChorus2.0: A Modular and Task-Flexible Recommendation Library. RecSys, 2024.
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
        fig_num_m = re.search(r"图\s*(\d+)", caption)
        fig_id = f' id="fig-{fig_num_m.group(1)}"' if fig_num_m else ""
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
        return f'<figure{fig_id} class="academic-fig">{tag}<figcaption>{caption}</figcaption></figure>'

    return re.sub(r"<p>(<img\b[^>]*>)</p>", repl, body)


def link_cross_references(html_body):
    """Turn body-text references (图 N, 表 N, 式 (N), [N]) into clickable internal PDF anchors."""
    # Add anchors to each reference item inside <ol class="refs">
    ref_counter = [0]

    def add_ref_id(match):
        ref_counter[0] += 1
        return f'<li id="ref-{ref_counter[0]}">'

    html_body = re.sub(
        r'(<ol class="refs">)(.*?)(</ol>)',
        lambda m: m.group(1) + re.sub(r"<li>", add_ref_id, m.group(2)) + m.group(3),
        html_body,
        flags=re.S,
    )

    def link_paragraph(m):
        p_open, inner, p_close = m.group(1), m.group(2), m.group(3)
        if 'class="table-caption"' in p_open or 'class="table-note"' in p_open:
            return m.group(0)
        inner = re.sub(r"(?<!>)(图\s*([1-6]))", r'<a href="#fig-\2" style="color:inherit;text-decoration:none;">\1</a>', inner)
        inner = re.sub(r"(?<!>)(表\s*([1-3]))", r'<a href="#tab-\2" style="color:inherit;text-decoration:none;">\1</a>', inner)
        inner = re.sub(r"(?<!>)(式\s*\(([1-4])\))", r'<a href="#eq-\2" style="color:inherit;text-decoration:none;">\1</a>', inner)
        inner = re.sub(r"(?<!>)\[([1-7])\]", r'<a href="#ref-\1" style="color:inherit;text-decoration:none;">[\1]</a>', inner)
        return f"{p_open}{inner}{p_close}"

    return re.sub(r"(<p\b[^>]*>)(.*?)(</p>)", link_paragraph, html_body, flags=re.S)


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

    # Write complete XeLaTeX .tex source (sync to both docs/ and submission/)
    tex_source = build_latex_source(results, details if details else None)
    (ROOT / "docs" / "SFG_Course_Report.tex").write_text(tex_source, encoding="utf-8")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "SFG_Course_Report.tex").write_text(tex_source, encoding="utf-8")

    pdf_body = link_cross_references(convert_figures(body, ROOT / "docs", for_docx=False))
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
        # Sync final PDF into docs/ for repository publishing
        shutil.copy2(pdf_out, ROOT / "docs" / "SFG_Course_Report.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, help="Private JSON with members and optional repository URL.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "submission")
    render(parser.parse_args())
