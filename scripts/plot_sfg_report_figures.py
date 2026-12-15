#!/usr/bin/env python3
"""Generate Morandi-toned, formal academic figures with true Simplified Chinese & serif typography."""

from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "sfg_analysis"
OUT_DIR = ROOT / "docs" / "figures"

# Refined Morandi academic palette (low saturation, restrained, publication-grade)
M_BASE = "#8C9AA6"      # Morandi slate gray-blue (Baseline)
M_PAPER = "#C69C72"     # Morandi warm sand / ochre (SFGPaperFM)
M_SFG = "#5E8185"       # Morandi muted sage-teal (Symmetric SFG)
M_GATE = "#8D7B91"      # Morandi dusty mauve (UtilitySFG)
M_POS = "#63878B"       # Positive utility (sage-teal)
M_NEG = "#B87A72"       # Negative utility / drop (dusty rose-clay)
M_COS = "#7B93A4"       # Morandi dusty blue
M_PEA = "#8EA38B"       # Morandi olive sage
M_LINE = "#A8645B"      # Deep terracotta accent for overlay trend
M_INK = "#2B2D2F"       # Soft charcoal ink (less harsh than pure black)
M_MUTED = "#6B7075"     # Secondary muted ink
M_GRID = "#E7E5E1"      # Warm subtle gridline
M_PANEL = "#F8F7F4"     # Warm paper fill for diagram containers
M_BORDER = "#CFCBC4"    # Subtle warm border

SC_FONT_CACHE = Path(tempfile.gettempdir()) / "rechorus_cjk_sc_fonts"


def ensure_simplified_chinese_fonts():
    """Extract genuine Simplified Chinese (SC) faces from Noto TTC collections for matplotlib."""
    SC_FONT_CACHE.mkdir(parents=True, exist_ok=True)
    ttc_sources = [
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "Noto Sans CJK SC", "NotoSansCJKsc-Regular.otf"),
        ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "Noto Sans CJK SC", "NotoSansCJKsc-Bold.otf"),
        ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", "Noto Serif CJK SC", "NotoSerifCJKsc-Regular.otf"),
        ("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc", "Noto Serif CJK SC", "NotoSerifCJKsc-Bold.otf"),
    ]
    extracted = []
    try:
        from fontTools.ttLib import TTCollection
        for ttc_path, target_name, out_name in ttc_sources:
            src = Path(ttc_path)
            dst = SC_FONT_CACHE / out_name
            if not src.is_file():
                continue
            if not dst.is_file():
                ttc = TTCollection(str(src))
                for font in ttc.fonts:
                    fam = font["name"].getDebugName(1) or font["name"].getDebugName(4)
                    if fam == target_name:
                        font.save(str(dst))
                        break
            if dst.is_file():
                font_manager.fontManager.addfont(str(dst))
                extracted.append(str(dst))
    except Exception as exc:
        print(f"Warning: could not extract SC fonts via fontTools: {exc}")
    return extracted


def setup_style():
    ensure_simplified_chinese_fonts()
    # Liberation Serif is metrically identical to Times New Roman; Noto Sans CJK SC provides true SC glyphs
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Noto Sans CJK SC", "Microsoft YaHei", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Noto Sans CJK SC",
        "mathtext.it": "Liberation Serif:italic",
        "mathtext.bf": "Noto Sans CJK SC:bold",
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.edgecolor": "#55585C",
        "axes.linewidth": 0.75,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.fontsize": 8.5,
        "text.color": M_INK,
        "axes.labelcolor": M_INK,
        "xtick.color": M_INK,
        "ytick.color": M_INK,
        "grid.color": M_GRID,
        "grid.linewidth": 0.65,
    })


def draw_box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#6B7075", lw=1.0,
             fontsize=8.4, textcolor=M_INK, bold=False):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        color=textcolor, weight="bold" if bold else "normal",
        linespacing=1.28, zorder=4
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#5A5F66", lw=1.1):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        color=color, linewidth=lw, zorder=2
    )
    ax.add_patch(arr)


def plot_fig1_architecture():
    """Fig 1: Four modeling paradigms compared in this work (restrained academic diagram)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.2), dpi=300)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0, 0], "(a) 传统特征交互基线（FM / DeepFM / DCNv2）", "#586875"),
        (axes[0, 1], "(b) 论文式非对称解码（SFGPaperFM）", "#966D48"),
        (axes[1, 0], "(c) 对称生成嵌入替换（SFGFM / SFGDeepFM / SFGDCNv2）", "#416165"),
        (axes[1, 1], "(d) 样本-字段自适应门控原型（UtilitySFG*）", "#68566C"),
    ]

    for ax, title, accent in panels:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        bg = FancyBboxPatch(
            (0.012, 0.02), 0.976, 0.94,
            boxstyle="round,pad=0.008,rounding_size=0.02",
            facecolor=M_PANEL, edgecolor=M_BORDER, linewidth=0.85, zorder=0
        )
        ax.add_patch(bg)
        ax.text(0.038, 0.90, title, fontsize=9.8, weight="bold", color=accent, va="center")

    # (a) Baseline
    ax = axes[0, 0]
    draw_box(ax, 0.05, 0.36, 0.22, 0.28, "原始多字段嵌入\n($F=8,\\,d=64$)\n$e_1, e_2, \\dots, e_F$",
             fc="#ECEFF1", ec=M_BASE, bold=False)
    draw_box(ax, 0.37, 0.31, 0.31, 0.38, "原始 CTR 骨干网络\nFM: 二阶内积\nDeepFM: FM + MLP\nDCNv2: Cross + MLP",
             fc="#FFFFFF", ec="#6B7985", lw=1.15)
    draw_box(ax, 0.77, 0.38, 0.17, 0.24, "Sigmoid\n点击概率 $\\hat{y}$\n(BCE Loss)",
             fc="#F3F2EF", ec=M_BASE)
    draw_arrow(ax, 0.275, 0.50, 0.365, 0.50, "#6B7985")
    draw_arrow(ax, 0.685, 0.50, 0.765, 0.50, "#6B7985")
    ax.text(0.50, 0.13, "静态原始嵌入直接参与二阶内积或高阶特征交叉", ha="center", fontsize=8.3, color=M_MUTED)

    # (b) SFGPaperFM
    ax = axes[0, 1]
    draw_box(ax, 0.04, 0.36, 0.19, 0.28, "原始嵌入\n$e_1, \\dots, e_F$\n拼接为 $x$",
             fc="#ECEFF1", ec=M_BASE)
    draw_box(ax, 0.29, 0.54, 0.24, 0.24, "SFG 生成器\n$g_i = \\gamma\\,\\mathrm{ReLU}(W_i x)$\n($512\\times 512$ 无偏置)",
             fc="#F9F2EA", ec=M_PAPER, lw=1.15)
    draw_box(ax, 0.29, 0.20, 0.24, 0.20, "保留原始目标嵌入\n$e_j$ 与原始一阶项",
             fc="#FFFFFF", ec=M_BASE)
    draw_box(ax, 0.59, 0.31, 0.23, 0.40, "非对称 FM 解码\n$\\sum_{i<j}\\langle g_i, e_j\\rangle$\n(前缀和等价加速)\n+ 一阶线性项",
             fc="#F5EBDF", ec="#A87E56", lw=1.15)
    draw_box(ax, 0.86, 0.40, 0.10, 0.22, "$\\hat{y}$\nBCE", fc="#F3F2EF", ec=M_PAPER)
    draw_arrow(ax, 0.235, 0.56, 0.285, 0.64, "#A87E56")
    draw_arrow(ax, 0.235, 0.42, 0.285, 0.31, M_BASE)
    draw_arrow(ax, 0.535, 0.64, 0.585, 0.56, "#A87E56")
    draw_arrow(ax, 0.535, 0.30, 0.585, 0.42, M_BASE)
    draw_arrow(ax, 0.825, 0.51, 0.855, 0.51, "#A87E56")
    ax.text(0.50, 0.09, "生成侧与目标侧分工：仅将上三角左侧替换为生成向量", ha="center", fontsize=8.3, color=M_MUTED)

    # (c) Symmetric SFG
    ax = axes[1, 0]
    draw_box(ax, 0.04, 0.36, 0.19, 0.28, "原始嵌入\n$e_1, \\dots, e_F$\n拼接为 $x$",
             fc="#ECEFF1", ec=M_BASE)
    draw_box(ax, 0.29, 0.34, 0.24, 0.32, "SFG 生成器\n$g_i = \\gamma\\,\\mathrm{ReLU}(W_i x)$\n输出完整生成表示\n$g_1, \\dots, g_F$",
             fc="#EAF0F0", ec=M_SFG, lw=1.15)
    draw_box(ax, 0.59, 0.32, 0.21, 0.36, "原骨干对称输入\nFM / DeepFM / DCNv2\n(FM/DeepFM 保留\n原始一阶线性项)",
             fc="#FFFFFF", ec=M_SFG, lw=1.15)
    draw_box(ax, 0.85, 0.40, 0.11, 0.22, "$\\hat{y}$\nBCE", fc="#F3F2EF", ec=M_SFG)
    draw_arrow(ax, 0.235, 0.50, 0.285, 0.50, M_SFG)
    draw_arrow(ax, 0.535, 0.50, 0.585, 0.50, M_SFG)
    draw_arrow(ax, 0.805, 0.50, 0.845, 0.50, M_SFG)
    ax.text(0.50, 0.13, "统一替换各骨干输入嵌入，便于可控消融与跨骨干比较", ha="center", fontsize=8.3, color=M_MUTED)

    # (d) UtilitySFG
    ax = axes[1, 1]
    draw_box(ax, 0.04, 0.36, 0.15, 0.28, "原始嵌入\n$e_i$",
             fc="#ECEFF1", ec=M_BASE)
    draw_box(ax, 0.23, 0.56, 0.21, 0.22, "SFG 生成器\n生成 $g_i$",
             fc="#EAF0F0", ec=M_SFG, lw=1.05)
    draw_box(ax, 0.23, 0.20, 0.23, 0.27, "共享轻量门控 MLP\n$[e_i; g_i] \\to 32 \\to 1$\n$\\alpha_i = \\sigma(\\cdot)$ (+4,161参)",
             fc="#F2EEF3", ec=M_GATE, lw=1.15)
    draw_box(ax, 0.52, 0.35, 0.21, 0.32, "逐样本逐字段融合\n$\\tilde{e}_i = (1-\\alpha_i)e_i$\n$+\\,\\alpha_i g_i$",
             fc="#F7F4F8", ec=M_GATE, lw=1.15)
    draw_box(ax, 0.78, 0.36, 0.17, 0.30, "原 CTR 骨干\nSigmoid\n$\\hat{y}$ (BCE)",
             fc="#FFFFFF", ec=M_GATE, lw=1.05)
    draw_arrow(ax, 0.195, 0.56, 0.225, 0.65, M_SFG)
    draw_arrow(ax, 0.195, 0.42, 0.225, 0.34, M_GATE)
    draw_arrow(ax, 0.335, 0.555, 0.335, 0.475, M_GATE)
    draw_arrow(ax, 0.445, 0.65, 0.515, 0.56, M_SFG)
    draw_arrow(ax, 0.465, 0.34, 0.515, 0.44, M_GATE)
    draw_arrow(ax, 0.735, 0.51, 0.775, 0.51, M_GATE)
    ax.text(0.50, 0.09, "端到端学习各字段的生成混合权重，检验自适应利用字段效用的边界", ha="center", fontsize=8.2, color=M_MUTED)

    plt.tight_layout(pad=0.6)
    fig.savefig(OUT_DIR / "fig1_sfg_paradigms.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig2_main_benchmark():
    """Fig 2: Main benchmark across 7 models on ML_1MCTR and MINDCTR."""
    df = pd.read_csv(RESULTS_DIR / "sfg_ctr_aggregate.csv")
    models = ["FM", "SFGPaperFM", "SFGFM", "DeepFM", "SFGDeepFM", "DCNv2", "SFGDCNv2"]
    colors = [M_BASE, M_PAPER, M_SFG, M_BASE, M_SFG, M_BASE, M_SFG]
    short_labels = ["FM", "SFG\nPaperFM", "SFG\nFM", "DeepFM", "SFG\nDeepFM", "DCNv2", "SFG\nDCNv2"]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.6), dpi=300)
    fig.patch.set_facecolor("white")

    specs = [
        (axes[0, 0], "ML_1MCTR", "test_auc", "(a) MovieLens-1M — Test AUC ↑", (0.745, 0.808)),
        (axes[0, 1], "ML_1MCTR", "test_logloss", "(b) MovieLens-1M — Test LogLoss ↓", (0.50, 0.97)),
        (axes[1, 0], "MINDCTR", "test_auc", "(c) MIND-Large — Test AUC ↑", (0.595, 0.652)),
        (axes[1, 1], "MINDCTR", "test_logloss", "(d) MIND-Large — Test LogLoss ↓", (0.140, 0.228)),
    ]

    x = np.arange(len(models))
    for ax, ds, metric, title, ylim in specs:
        sub = df[df["dataset"] == ds].set_index("model").loc[models]
        means = sub[f"{metric}_mean"].values
        stds = sub[f"{metric}_std"].values

        bars = ax.bar(
            x, means, yerr=stds, width=0.58, color=colors,
            edgecolor="#4B5054", linewidth=0.55,
            error_kw=dict(ecolor="#3E4246", elinewidth=0.95, capsize=3.0, capthick=0.85),
            zorder=3
        )
        ax.axvline(2.5, color="#D5D2CC", linestyle="--", linewidth=0.85, zorder=1)
        ax.axvline(4.5, color="#D5D2CC", linestyle="--", linewidth=0.85, zorder=1)

        ax.set_title(title, pad=7)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8.6)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        span = ylim[1] - ylim[0]
        for bar, m, s in zip(bars, means, stds):
            y_pos = m + s + span * 0.022
            ax.text(
                bar.get_x() + bar.get_width() / 2, y_pos,
                f"{m:.4f}", ha="center", va="bottom",
                fontsize=8.1, color=M_INK
            )

    handles = [
        Patch(facecolor=M_BASE, edgecolor="#4B5054", lw=0.55, label="原始基线（FM / DeepFM / DCNv2）"),
        Patch(facecolor=M_PAPER, edgecolor="#4B5054", lw=0.55, label="论文式非对称解码（SFGPaperFM）"),
        Patch(facecolor=M_SFG, edgecolor="#4B5054", lw=0.55, label="对称生成替换（SFGFM / SFGDeepFM / SFGDCNv2）"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0, 0.05, 1, 1.0])
    fig.savefig(OUT_DIR / "fig2_main_benchmark.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig3_fm_decoders():
    """Fig 3: Paired seed-by-seed comparison of FM vs SFGPaperFM vs SFGFM."""
    df = pd.read_csv(RESULTS_DIR / "sfg_ctr_all_runs.csv")
    models = ["FM", "SFGPaperFM", "SFGFM"]
    labels = ["FM\n(原始二阶)", "SFGPaperFM\n(非对称解码)", "SFGFM\n(对称替换)"]
    colors = [M_BASE, M_PAPER, M_SFG]
    seed_styles = {
        0: ("#9BA3AA", "o", "Seed 0"),
        1: ("#B4ADA4", "s", "Seed 1"),
        2: ("#7D848B", "^", "Seed 2"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), dpi=300)
    fig.patch.set_facecolor("white")

    specs = [
        (axes[0, 0], "ML_1MCTR", "test_auc", "(a) MovieLens-1M — Test AUC ↑", (0.752, 0.812)),
        (axes[0, 1], "ML_1MCTR", "test_logloss", "(b) MovieLens-1M — Test LogLoss ↓", (0.53, 0.99)),
        (axes[1, 0], "MINDCTR", "test_auc", "(c) MIND-Large — Test AUC ↑", (0.586, 0.654)),
        (axes[1, 1], "MINDCTR", "test_logloss", "(d) MIND-Large — Test LogLoss ↓", (0.140, 0.232)),
    ]

    x = np.arange(3)
    for ax, ds, metric, title, ylim in specs:
        sub = df[(df["dataset"] == ds) & (df["model"].isin(models))]
        for seed, (scol, mk, slabel) in seed_styles.items():
            vals = [sub[(sub["model"] == m) & (sub["seed"] == seed)][metric].values[0] for m in models]
            ax.plot(x, vals, color=scol, linestyle="--", linewidth=1.0, alpha=0.72,
                    marker=mk, markersize=5.0, label=slabel, zorder=2)

        means = [sub[sub["model"] == m][metric].mean() for m in models]
        ax.plot(x, means, color=M_INK, linewidth=1.9, zorder=3)
        span = ylim[1] - ylim[0]
        for xi, m_val, col in zip(x, means, colors):
            ax.scatter([xi], [m_val], s=95, color=col, edgecolor=M_INK, linewidth=0.9, zorder=4)
            seed_vals = sub[sub["model"] == models[xi]][metric].values
            top_v = max(float(np.max(seed_vals)), m_val)
            bot_v = min(float(np.min(seed_vals)), m_val)
            delta_str = f"\n({m_val - means[0]:+.4f})" if xi > 0 else ""
            if (xi == 1 and ds == "MINDCTR" and metric == "test_auc") or (xi == 0 and ds == "MINDCTR" and metric == "test_logloss"):
                y_txt, va = bot_v - span * 0.048, "top"
            else:
                y_txt, va = top_v + span * 0.048, "bottom"
            text_col = M_INK if xi == 0 else ("#8D623C" if xi == 1 else "#3D5E62")
            ax.text(
                xi, y_txt, f"{m_val:.4f}{delta_str}",
                ha="center", va=va, fontsize=8.2, weight="bold", color=text_col,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.84),
                zorder=6
            )

        ax.set_title(title, pad=7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.set_xlim(-0.4, 2.4)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=M_INK, lw=1.9, marker="o", markersize=6.5,
                          markerfacecolor=M_SFG, markeredgecolor=M_INK, label="3 种子均值（括号内为相对 FM 差值）"))
    leg_labels.append("3 种子均值（括号内为相对 FM 差值）")
    fig.legend(handles, leg_labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0, 0.055, 1, 1.0])
    fig.savefig(OUT_DIR / "fig3_fm_decoders_paired.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig4_field_ablation():
    """Fig 4: Per-field counterfactual ablation ΔAUC across 6 dataset x backbone configs."""
    df = pd.read_csv(RESULTS_DIR / "field_generation_ablation_summary.csv")
    df = df[df["field"] != "__full_sfg__"].copy()

    field_pretty = {
        "c_day_f": "c_day_f (日期)",
        "c_hour_c": "c_hour_c (小时)",
        "c_period_c": "c_period_c (时段)",
        "c_weekday_c": "c_weekday_c (星期)",
        "user_id": "user_id (用户)",
        "item_id": "item_id (物品)",
        "i_genre_c": "i_genre_c (类型)",
        "i_title_c": "i_title_c (标题)",
        "i_category_c": "i_category_c (主类)",
        "i_subcategory_c": "i_subcategory_c (子类)",
    }

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.0), dpi=300)
    fig.patch.set_facecolor("white")

    configs = [
        (0, 0, "ML_1MCTR", "SFGFM", "(a) ML-1M — SFGFM"),
        (0, 1, "ML_1MCTR", "SFGDeepFM", "(b) ML-1M — SFGDeepFM"),
        (0, 2, "ML_1MCTR", "SFGDCNv2", "(c) ML-1M — SFGDCNv2"),
        (1, 0, "MINDCTR", "SFGFM", r"(d) MIND — SFGFM（近零，$\times 10^{-7}$）"),
        (1, 1, "MINDCTR", "SFGDeepFM", "(e) MIND — SFGDeepFM"),
        (1, 2, "MINDCTR", "SFGDCNv2", "(f) MIND — SFGDCNv2"),
    ]

    for r, c, ds, model, title in configs:
        ax = axes[r, c]
        sub = df[(df["dataset"] == ds) & (df["model"] == model)].copy()
        sub = sub.sort_values("full_minus_disabled_auc_mean", ascending=True)

        vals = sub["full_minus_disabled_auc_mean"].values
        stds = sub["full_minus_disabled_auc_std"].values
        ylabels = [field_pretty.get(f, f) for f in sub["field"].values]

        scale = 1e7 if (ds == "MINDCTR" and model == "SFGFM") else 1.0
        plot_vals = vals * scale
        plot_stds = stds * scale
        bar_colors = [M_POS if v >= 0 else M_NEG for v in plot_vals]

        y = np.arange(len(ylabels))
        ax.barh(
            y, plot_vals, xerr=plot_stds, height=0.60, color=bar_colors,
            edgecolor="#4B5054", linewidth=0.45,
            error_kw=dict(ecolor="#4A4E54", elinewidth=0.8, capsize=2.2),
            zorder=3
        )
        ax.axvline(0, color="#3E4246", linewidth=0.9, zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels(ylabels, fontsize=8.2)
        ax.set_title(title, pad=6, fontsize=9.8)
        ax.grid(axis="x", linestyle=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.set_xlabel(r"ΔAUC ($\times 10^{-7}$)" if scale > 1.0 else "ΔAUC（完整 SFG − 还原单字段）")

        xmin, xmax = ax.get_xlim()
        span = max(xmax - xmin, 1e-9)
        left_pad = 0.28 if np.min(plot_vals) < 0 else 0.08
        right_pad = 0.24
        ax.set_xlim(xmin - span * left_pad, xmax + span * right_pad)
        for yi, pv, ps in zip(y, plot_vals, plot_stds):
            txt = f"{pv:+.2f}" if scale > 1.0 else f"{pv:+.4f}"
            if pv >= 0:
                ax.text(pv + ps + span * 0.025, yi, txt, va="center", ha="left", fontsize=7.6, color=M_INK)
            else:
                ax.text(pv - ps - span * 0.025, yi, txt, va="center", ha="right", fontsize=7.6, color="#8D4E47")

    handles = [
        Patch(facecolor=M_POS, edgecolor="#4B5054", lw=0.45, label="ΔAUC > 0（保留该字段生成表示有益）"),
        Patch(facecolor=M_NEG, edgecolor="#4B5054", lw=0.45, label="ΔAUC < 0（还原该字段原始嵌入后 AUC 反而上升）"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0, 0.045, 1, 1.0])
    fig.savefig(OUT_DIR / "fig4_field_ablation.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig5_representation_diagnostics():
    """Fig 5: Effective rank comparison & raw-vs-generated similarity diagnostics."""
    df = pd.read_csv(RESULTS_DIR / "representation_metrics_summary.csv")
    all_df = df[df["scope"] == "all_fields"].copy()

    order = [
        ("ML_1MCTR", "SFGFM", "ML\nSFGFM"),
        ("ML_1MCTR", "SFGDeepFM", "ML\nSFGDeepFM"),
        ("ML_1MCTR", "SFGDCNv2", "ML\nSFGDCNv2"),
        ("MINDCTR", "SFGFM", "MIND\nSFGFM"),
        ("MINDCTR", "SFGDeepFM", "MIND\nSFGDeepFM"),
        ("MINDCTR", "SFGDCNv2", "MIND\nSFGDCNv2"),
    ]

    raw_ranks, gen_ranks, bb_ranks, cosines, pearsons, xlabels = [], [], [], [], [], []
    for ds, m, lbl in order:
        row = all_df[(all_df["dataset"] == ds) & (all_df["model"] == m)].iloc[0]
        raw_ranks.append(row["raw_effective_rank_mean"])
        gen_ranks.append(row["generated_effective_rank_mean"])
        bb_ranks.append(row["backbone_effective_rank_mean"])
        cosines.append(row["cosine_mean"])
        pearsons.append(row["pearson_mean"])
        xlabels.append(lbl)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), dpi=300,
                                   gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor("white")

    x = np.arange(len(order))
    w = 0.25
    b1 = ax1.bar(x - w, raw_ranks, width=w, color=M_BASE, edgecolor="#4B5054", lw=0.5, label="原始嵌入有效秩 (Raw)", zorder=3)
    b2 = ax1.bar(x, gen_ranks, width=w, color=M_SFG, edgecolor="#4B5054", lw=0.5, label="生成嵌入有效秩 (Generated)", zorder=3)
    b3 = ax1.bar(x + w, bb_ranks, width=w, color=M_PAPER, edgecolor="#4B5054", lw=0.5, label="骨干中间表示有效秩 (Backbone)", zorder=3)

    ax1.axvline(2.5, color="#D5D2CC", linestyle="--", linewidth=0.85, zorder=1)
    ax1.set_title("(a) 整体表示有效秩对比（高有效秩不必然提升 AUC）", pad=7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.6)
    ax1.set_ylabel("有效秩（Effective Rank）")
    ax1.set_ylim(0, 182)
    ax1.grid(axis="y", linestyle=":", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=M_BORDER, fontsize=8.0)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.4, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.2, color=M_INK)

    ax1.annotate(
        "二阶池化秩 = 0.0\n交互支路坍缩",
        xy=(3 + w, 9.5), xytext=(3.12, 76),
        arrowprops=dict(arrowstyle="->", color=M_LINE, lw=1.0),
        fontsize=7.9, color=M_LINE,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FAF4F2", ec=M_NEG, lw=0.75)
    )

    agg = pd.read_csv(RESULTS_DIR / "sfg_ctr_aggregate.csv").set_index(["dataset", "model"])
    auc_deltas = [agg.loc[(ds, m), "test_auc_mean"] - agg.loc[(ds, m.replace("SFG", "")), "test_auc_mean"]
                  for ds, m, _ in order]

    w2 = 0.27
    ax2.bar(x - w2 / 2, cosines, width=w2, color=M_COS, edgecolor="#4B5054", lw=0.45, label="Raw–Gen 余弦相似度", zorder=3)
    ax2.bar(x + w2 / 2, pearsons, width=w2, color=M_PEA, edgecolor="#4B5054", lw=0.45, label="Raw–Gen Pearson 相关", zorder=3)
    ax2.axhline(0, color="#4B5054", linewidth=0.85, zorder=4)
    ax2.axvline(2.5, color="#D5D2CC", linestyle="--", linewidth=0.85, zorder=1)
    ax2.set_title("(b) 原始-生成相关性与主实验 ΔAUC 对比", pad=7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.6)
    ax2.set_ylabel("余弦 / Pearson 相关系数")
    ax2.set_ylim(-0.022, 0.068)
    ax2.grid(axis="y", linestyle=":", zorder=0)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, auc_deltas, color=M_LINE, marker="D", markersize=5.8, linewidth=1.6,
               markeredgecolor="white", markeredgewidth=0.7, label="相对基线 ΔAUC（右轴）", zorder=5)
    ax2_r.axhline(0, color=M_LINE, linestyle=":", linewidth=0.75, alpha=0.55)
    ax2_r.set_ylabel("相对基线 ΔAUC", color=M_LINE)
    ax2_r.tick_params(axis="y", colors=M_LINE)
    ax2_r.set_ylim(-0.022, 0.044)
    ax2_r.spines["top"].set_visible(False)

    for xi, d in zip(x, auc_deltas):
        off = 0.0028 if d >= 0 else -0.0042
        ax2_r.text(xi, d + off, f"{d:+.4f}", ha="center", va="bottom" if d >= 0 else "top",
                   fontsize=7.6, weight="bold", color=M_LINE,
                   bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.78))

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor=M_BORDER, fontsize=7.6)

    plt.tight_layout(pad=0.7)
    fig.savefig(OUT_DIR / "fig5_representation_diagnostics.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig6_utility_gate():
    """Fig 6: UtilitySFG gated prototype vs SFG and Baseline across both datasets."""
    paired = pd.read_csv(RESULTS_DIR / "utility_sfg_paired_comparison.csv")
    agg = pd.read_csv(RESULTS_DIR / "sfg_ctr_aggregate.csv").set_index(["dataset", "model"])
    u_agg = pd.read_csv(RESULTS_DIR / "utility_sfg_aggregate.csv").set_index(["dataset", "model"])

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.6), dpi=300)
    fig.patch.set_facecolor("white")

    backbones = ["FM", "DeepFM", "DCNv2"]
    x = np.arange(len(backbones))
    w = 0.24

    for col_idx, (ds, ds_label, ylim) in enumerate([
        ("ML_1MCTR", "(a) MovieLens-1M — 三阶段 Test AUC ↑", (0.752, 0.810)),
        ("MINDCTR", "(b) MIND-Large — 三阶段 Test AUC ↑", (0.608, 0.650)),
    ]):
        ax = axes[0, col_idx]
        b_m = [agg.loc[(ds, m), "test_auc_mean"] for m in backbones]
        b_s = [agg.loc[(ds, m), "test_auc_std"] for m in backbones]
        s_m = [agg.loc[(ds, f"SFG{m}"), "test_auc_mean"] for m in backbones]
        s_s = [agg.loc[(ds, f"SFG{m}"), "test_auc_std"] for m in backbones]
        u_m = [u_agg.loc[(ds, f"UtilitySFG{m}CTR"), "test_auc_mean"] for m in backbones]
        u_s = [u_agg.loc[(ds, f"UtilitySFG{m}CTR"), "test_auc_std"] for m in backbones]

        bars_b = ax.bar(x - w, b_m, yerr=b_s, width=w, color=M_BASE, edgecolor="#4B5054", lw=0.5, label="原始基线",
                        error_kw=dict(ecolor="#3E4246", elinewidth=0.9, capsize=2.8), zorder=3)
        bars_s = ax.bar(x, s_m, yerr=s_s, width=w, color=M_SFG, edgecolor="#4B5054", lw=0.5, label="无门控 SFG",
                        error_kw=dict(ecolor="#3E4246", elinewidth=0.9, capsize=2.8), zorder=3)
        bars_u = ax.bar(x + w, u_m, yerr=u_s, width=w, color=M_GATE, edgecolor="#4B5054", lw=0.5, label="门控 UtilitySFG",
                        error_kw=dict(ecolor="#3E4246", elinewidth=0.9, capsize=2.8), zorder=3)

        span = ylim[1] - ylim[0]
        for bars, means, stds in ((bars_b, b_m, b_s), (bars_s, s_m, s_s), (bars_u, u_m, u_s)):
            for bar, m_val, s_val in zip(bars, means, stds):
                ax.text(bar.get_x() + bar.get_width() / 2, m_val + s_val + span * 0.018,
                        f"{m_val:.4f}", ha="center", va="bottom", fontsize=7.6, color=M_INK)

        ax.set_title(ds_label, pad=7)
        ax.set_xticks(x)
        ax.set_xticklabels(backbones, fontsize=9.2)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if col_idx == 0:
            ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", edgecolor=M_BORDER, fontsize=7.8)

    combos = [
        ("ML_1MCTR", "FM", "ML\nFM"),
        ("ML_1MCTR", "DeepFM", "ML\nDeepFM"),
        ("ML_1MCTR", "DCNv2", "ML\nDCNv2"),
        ("MINDCTR", "FM", "MIND\nFM"),
        ("MINDCTR", "DeepFM", "MIND\nDeepFM"),
        ("MINDCTR", "DCNv2", "MIND\nDCNv2"),
    ]
    xc = np.arange(len(combos))

    for col_idx, (key, title, good_pos, ylim) in enumerate([
        ("delta_test_auc_utility_minus_sfg", "(c) 门控 − 无门控 SFG：成对 ΔAUC（正值更优 ↑）", True, (-0.028, 0.020)),
        ("delta_test_logloss_utility_minus_sfg", "(d) 门控 − 无门控 SFG：成对 ΔLogLoss（负值更优 ↓）", False, (-0.075, 0.195)),
    ]):
        ax = axes[1, col_idx]
        means, bar_cols = [], []
        for idx, (ds, m, _) in enumerate(combos):
            sub = paired[(paired["dataset"] == ds) & (paired["model"] == m)]
            vals = sub[key].values
            mean_v = float(np.mean(vals))
            means.append(mean_v)
            is_good = (mean_v > 0) if good_pos else (mean_v < 0)
            bar_cols.append(M_POS if is_good else M_NEG)
            jitter = np.array([-0.11, 0.0, 0.11])
            ax.scatter(idx + jitter, vals, color=M_INK, s=20, alpha=0.78, zorder=5,
                       label="单一种子成对差值" if idx == 0 else None)

        ax.bar(xc, means, width=0.52, color=bar_cols, edgecolor="#4B5054", lw=0.5, alpha=0.9, zorder=3)
        ax.axhline(0, color="#3E4246", linewidth=0.9, zorder=4)
        ax.axvline(2.5, color="#D5D2CC", linestyle="--", linewidth=0.85, zorder=1)

        span = ylim[1] - ylim[0]
        for idx, mv in enumerate(means):
            pos_col = "#3D5E62" if good_pos else "#8D4E47"
            neg_col = "#8D4E47" if good_pos else "#3D5E62"
            if not good_pos and idx in (1, 2):
                y_pos = -0.056 if idx == 1 else -0.029
                ax.text(idx, y_pos, f"{mv:+.5f}", ha="center", va="top",
                        fontsize=7.6, weight="bold", color="#3D5E62",
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
            elif mv >= 0:
                ax.text(idx, mv + span * 0.055, f"{mv:+.5f}", ha="center", va="bottom",
                        fontsize=7.6, weight="bold", color=pos_col,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
            else:
                ax.text(idx, mv - span * 0.055, f"{mv:+.5f}", ha="center", va="top",
                        fontsize=7.6, weight="bold", color=neg_col,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))

        ax.set_title(title, pad=7)
        ax.set_xticks(xc)
        ax.set_xticklabels([c[2] for c in combos], fontsize=8.6)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if col_idx == 0:
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=M_BORDER, fontsize=7.8)

    plt.tight_layout(pad=0.7)
    fig.savefig(OUT_DIR / "fig6_utility_gate_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig1_architecture()
    plot_fig2_main_benchmark()
    plot_fig3_fm_decoders()
    plot_fig4_field_ablation()
    plot_fig5_representation_diagnostics()
    plot_fig6_utility_gate()
    print("Generated 6 Morandi academic figures under:", OUT_DIR)


if __name__ == "__main__":
    main()
