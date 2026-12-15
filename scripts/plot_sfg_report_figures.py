#!/usr/bin/env python3
"""Generate publication-quality figures for the ReChorus SFG CTR course report."""

from pathlib import Path
import csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "sfg_analysis"
OUT_DIR = ROOT / "docs" / "figures"

# Consistent modern academic palette (colorblind-friendly)
C_BASE = "#5C768D"       # Slate blue-gray for Baseline
C_PAPER = "#D97724"      # Warm amber for SFGPaperFM
C_SFG = "#1F7A8C"        # Deep teal for Symmetric SFG
C_GATE = "#7B4B94"       # Muted purple for UtilitySFG
C_POS = "#1F7A8C"        # Positive utility (teal)
C_NEG = "#C84B31"        # Negative utility / drop (terracotta red)
C_LIGHT_BG = "#F6F8FA"
C_BORDER = "#CBD5E1"
C_TEXT = "#1E293B"
C_MUTED = "#64748B"


def setup_style():
    plt.rcParams.update({
        "font.sans-serif": ["Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.edgecolor": "#94A3B8",
        "axes.linewidth": 0.8,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.8,
        "text.color": C_TEXT,
        "axes.labelcolor": C_TEXT,
        "xtick.color": C_TEXT,
        "ytick.color": C_TEXT,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
    })


def draw_box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#64748B", lw=1.2,
             fontsize=8.5, textcolor=C_TEXT, bold=False):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        color=textcolor, weight="bold" if bold else "normal",
        linespacing=1.28, zorder=4
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.3, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=2
    )
    ax.add_patch(arr)


def plot_fig1_architecture():
    """Fig 1: Four modeling paradigms compared in this work."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 1  ReChorus CTR 任务中四种特征交互/生成建模范式结构对比",
        fontsize=13, weight="bold", y=0.975
    )

    panels = [
        (axes[0, 0], "(a) 传统特征交互基线（FM / DeepFM / DCNv2）", C_BASE),
        (axes[0, 1], "(b) 论文式非对称解码（SFGPaperFM）", C_PAPER),
        (axes[1, 0], "(c) 对称生成嵌入替换（SFGFM / SFGDeepFM / SFGDCNv2）", C_SFG),
        (axes[1, 1], "(d) 样本-字段自适应门控创新（UtilitySFG*）", C_GATE),
    ]

    for ax, title, accent in panels:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        bg = FancyBboxPatch(
            (0.015, 0.02), 0.97, 0.94,
            boxstyle="round,pad=0.01,rounding_size=0.03",
            facecolor=C_LIGHT_BG, edgecolor=C_BORDER, linewidth=1.0, zorder=0
        )
        ax.add_patch(bg)
        ax.text(0.04, 0.90, title, fontsize=10.2, weight="bold", color=accent, va="center")

    # (a) Baseline
    ax = axes[0, 0]
    draw_box(ax, 0.05, 0.36, 0.22, 0.28, "原始多字段输入\n(F = 8, d = 64)\n$e_1, e_2, \\dots, e_F$",
             fc="#E2E8F0", ec=C_BASE, bold=True)
    draw_box(ax, 0.38, 0.32, 0.30, 0.36, "原始 CTR 骨干\n• FM: 二阶内积\n• DeepFM: FM + MLP\n• DCNv2: Cross + MLP",
             fc="#FFFFFF", ec=C_BASE, lw=1.4)
    draw_box(ax, 0.77, 0.38, 0.17, 0.24, "Sigmoid\n点击概率 $\\hat{y}$\n(BCE Loss)",
             fc="#F1F5F9", ec=C_BASE)
    draw_arrow(ax, 0.275, 0.50, 0.375, 0.50, C_BASE)
    draw_arrow(ax, 0.685, 0.50, 0.765, 0.50, C_BASE)
    ax.text(0.50, 0.14, "原始嵌入直接参与字段两两交互与高层特征交叉", ha="center", fontsize=8.5, color=C_MUTED)

    # (b) SFGPaperFM
    ax = axes[0, 1]
    draw_box(ax, 0.04, 0.36, 0.19, 0.28, "原始嵌入\n$e_1, \\dots, e_F$\n拼接为 $x$",
             fc="#E2E8F0", ec=C_BASE, bold=True)
    draw_box(ax, 0.29, 0.54, 0.24, 0.24, "SFG 生成器\n$g_i = \\gamma\\,\\mathrm{ReLU}(W_i x)$\n(512×512 无偏置)",
             fc="#FFF7ED", ec=C_PAPER, lw=1.4, bold=True)
    draw_box(ax, 0.29, 0.20, 0.24, 0.20, "保留原始目标嵌入\n$e_j$ 与原始一阶项",
             fc="#FFFFFF", ec=C_BASE)
    draw_box(ax, 0.60, 0.32, 0.22, 0.38, "非对称 FM 解码\n$\\sum_{i<j}\\langle g_i, e_j\\rangle$\n(前缀和加速)\n+ 一阶线性项",
             fc="#FFEDD5", ec=C_PAPER, lw=1.4)
    draw_box(ax, 0.86, 0.40, 0.10, 0.22, "$\\hat{y}$\nBCE", fc="#F1F5F9", ec=C_PAPER)
    draw_arrow(ax, 0.235, 0.56, 0.285, 0.64, C_PAPER)
    draw_arrow(ax, 0.235, 0.42, 0.285, 0.32, C_BASE)
    draw_arrow(ax, 0.535, 0.64, 0.595, 0.56, C_PAPER)
    draw_arrow(ax, 0.535, 0.30, 0.595, 0.42, C_BASE)
    draw_arrow(ax, 0.825, 0.51, 0.855, 0.51, C_PAPER)
    ax.text(0.50, 0.09, "生成侧与目标侧分工：仅将上三角左侧替换为生成向量", ha="center", fontsize=8.5, color=C_MUTED)

    # (c) Symmetric SFG
    ax = axes[1, 0]
    draw_box(ax, 0.04, 0.36, 0.19, 0.28, "原始嵌入\n$e_1, \\dots, e_F$\n拼接为 $x$",
             fc="#E2E8F0", ec=C_BASE, bold=True)
    draw_box(ax, 0.29, 0.34, 0.24, 0.32, "SFG 生成器\n$g_i = \\gamma\\,\\mathrm{ReLU}(W_i x)$\n输出完整生成嵌入\n$g_1, \\dots, g_F$",
             fc="#E6F4F6", ec=C_SFG, lw=1.4, bold=True)
    draw_box(ax, 0.59, 0.32, 0.21, 0.36, "原骨干对称输入\nFM / DeepFM / DCNv2\n(FM/DeepFM 保留\n原始一阶项)",
             fc="#FFFFFF", ec=C_SFG, lw=1.4)
    draw_box(ax, 0.85, 0.40, 0.11, 0.22, "$\\hat{y}$\nBCE", fc="#F1F5F9", ec=C_SFG)
    draw_arrow(ax, 0.235, 0.50, 0.285, 0.50, C_SFG)
    draw_arrow(ax, 0.535, 0.50, 0.585, 0.50, C_SFG)
    draw_arrow(ax, 0.805, 0.50, 0.845, 0.50, C_SFG)
    ax.text(0.50, 0.13, "统一替换各骨干输入嵌入，便于可控消融与跨骨干比较", ha="center", fontsize=8.5, color=C_MUTED)

    # (d) UtilitySFG
    ax = axes[1, 1]
    draw_box(ax, 0.04, 0.36, 0.16, 0.28, "原始嵌入\n$e_i$",
             fc="#E2E8F0", ec=C_BASE, bold=True)
    draw_box(ax, 0.24, 0.56, 0.20, 0.22, "SFG 生成器\n生成 $g_i$",
             fc="#E6F4F6", ec=C_SFG, lw=1.3)
    draw_box(ax, 0.24, 0.21, 0.22, 0.26, "共享轻量门控 MLP\n$[e_i; g_i] \\to 32 \\to 1$\n$\\alpha_i = \\sigma(\\cdot)$ (+4,161参)",
             fc="#F3E8FF", ec=C_GATE, lw=1.4, bold=True)
    draw_box(ax, 0.52, 0.35, 0.21, 0.32, "逐样本逐字段融合\n$\\tilde{e}_i = (1-\\alpha_i)e_i$\n$+\\,\\alpha_i g_i$",
             fc="#FAF5FF", ec=C_GATE, lw=1.4, bold=True)
    draw_box(ax, 0.78, 0.36, 0.17, 0.30, "原 CTR 骨干\n→ Sigmoid\n$\\hat{y}$ (BCE)",
             fc="#FFFFFF", ec=C_GATE, lw=1.3)
    draw_arrow(ax, 0.205, 0.56, 0.235, 0.65, C_SFG)
    draw_arrow(ax, 0.205, 0.42, 0.235, 0.34, C_GATE)
    draw_arrow(ax, 0.34, 0.555, 0.34, 0.475, C_GATE)
    draw_arrow(ax, 0.445, 0.65, 0.515, 0.56, C_SFG)
    draw_arrow(ax, 0.465, 0.34, 0.515, 0.44, C_GATE)
    draw_arrow(ax, 0.735, 0.51, 0.775, 0.51, C_GATE)
    ax.text(0.50, 0.09, "端到端学习每个字段的生成混合权重，检验是否可自适应利用字段效用差异", ha="center", fontsize=8.3, color=C_MUTED)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "fig1_sfg_paradigms.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig2_main_benchmark():
    """Fig 2: Main benchmark across 7 models on ML_1MCTR and MINDCTR."""
    df = pd.read_csv(RESULTS_DIR / "sfg_ctr_aggregate.csv")
    models = ["FM", "SFGPaperFM", "SFGFM", "DeepFM", "SFGDeepFM", "DCNv2", "SFGDCNv2"]
    colors = [C_BASE, C_PAPER, C_SFG, C_BASE, C_SFG, C_BASE, C_SFG]
    short_labels = ["FM", "SFG\nPaperFM", "SFG\nFM", "DeepFM", "SFG\nDeepFM", "DCNv2", "SFG\nDCNv2"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 2  主实验测试集对比：基线、非对称论文式与对称生成变体（3 种子均值 ± 标准差）",
        fontsize=12.5, weight="bold", y=0.98
    )

    specs = [
        (axes[0, 0], "ML_1MCTR", "test_auc", "MovieLens-1M — Test AUC ↑", (0.745, 0.808), "{:.4f}"),
        (axes[0, 1], "ML_1MCTR", "test_logloss", "MovieLens-1M — Test LogLoss ↓", (0.50, 0.97), "{:.4f}"),
        (axes[1, 0], "MINDCTR", "test_auc", "MIND-Large — Test AUC ↑", (0.595, 0.652), "{:.4f}"),
        (axes[1, 1], "MINDCTR", "test_logloss", "MIND-Large — Test LogLoss ↓", (0.140, 0.228), "{:.4f}"),
    ]

    x = np.arange(len(models))
    for ax, ds, metric, title, ylim, fmt in specs:
        sub = df[df["dataset"] == ds].set_index("model").loc[models]
        means = sub[f"{metric}_mean"].values
        stds = sub[f"{metric}_std"].values

        bars = ax.bar(
            x, means, yerr=stds, width=0.62, color=colors,
            edgecolor="white", linewidth=0.8,
            error_kw=dict(ecolor="#334155", elinewidth=1.1, capsize=3.5, capthick=1.0),
            zorder=3
        )
        # Subtle group separators between FM / DeepFM / DCNv2 families
        ax.axvline(2.5, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)
        ax.axvline(4.5, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)

        ax.set_title(title, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=8.8)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        span = ylim[1] - ylim[0]
        for bar, m, s in zip(bars, means, stds):
            y_pos = m + s + span * 0.022
            ax.text(
                bar.get_x() + bar.get_width() / 2, y_pos,
                fmt.format(m), ha="center", va="bottom",
                fontsize=8.2, weight="bold", color=C_TEXT
            )

    # Unified legend
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=C_BASE, label="原始基线（FM / DeepFM / DCNv2）"),
        Patch(facecolor=C_PAPER, label="论文式非对称解码（SFGPaperFM）"),
        Patch(facecolor=C_SFG, label="对称生成替换（SFGFM / SFGDeepFM / SFGDCNv2）"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0, 0.045, 1, 0.945])
    fig.savefig(OUT_DIR / "fig2_main_benchmark.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig3_fm_decoders():
    """Fig 3: Paired seed-by-seed comparison of FM vs SFGPaperFM vs SFGFM."""
    df = pd.read_csv(RESULTS_DIR / "sfg_ctr_all_runs.csv")
    models = ["FM", "SFGPaperFM", "SFGFM"]
    labels = ["FM\n(原始二阶)", "SFGPaperFM\n(非对称解码)", "SFGFM\n(对称替换)"]
    colors = [C_BASE, C_PAPER, C_SFG]
    seed_styles = {
        0: ("#64748B", "o", "Seed 0"),
        1: ("#94A3B8", "s", "Seed 1"),
        2: ("#475569", "^", "Seed 2"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 3  FM 家族三种解码范式逐种子成对对比（同一生成器下的解码方式分化）",
        fontsize=12.5, weight="bold", y=0.98
    )

    specs = [
        (axes[0, 0], "ML_1MCTR", "test_auc", "MovieLens-1M — Test AUC ↑", (0.752, 0.812)),
        (axes[0, 1], "ML_1MCTR", "test_logloss", "MovieLens-1M — Test LogLoss ↓", (0.53, 0.99)),
        (axes[1, 0], "MINDCTR", "test_auc", "MIND-Large — Test AUC ↑", (0.586, 0.654)),
        (axes[1, 1], "MINDCTR", "test_logloss", "MIND-Large — Test LogLoss ↓", (0.140, 0.232)),
    ]

    x = np.arange(3)
    for ax, ds, metric, title, ylim in specs:
        sub = df[(df["dataset"] == ds) & (df["model"].isin(models))]
        # Plot per-seed trajectories
        for seed, (scol, mk, slabel) in seed_styles.items():
            vals = [sub[(sub["model"] == m) & (sub["seed"] == seed)][metric].values[0] for m in models]
            ax.plot(x, vals, color=scol, linestyle="--", linewidth=1.1, alpha=0.65,
                    marker=mk, markersize=5.5, label=slabel, zorder=2)

        # Plot means with bold markers
        means = [sub[sub["model"] == m][metric].mean() for m in models]
        ax.plot(x, means, color="#0F172A", linewidth=2.2, zorder=3)
        span = ylim[1] - ylim[0]
        for xi, m_val, col in zip(x, means, colors):
            ax.scatter([xi], [m_val], s=110, color=col, edgecolor="white", linewidth=1.5, zorder=4)
            # Place annotation safely clear of per-seed points
            seed_vals = sub[sub["model"] == models[xi]][metric].values
            top_v = max(float(np.max(seed_vals)), m_val)
            bot_v = min(float(np.min(seed_vals)), m_val)
            delta_str = ""
            if xi > 0:
                diff = m_val - means[0]
                delta_str = f"\n({diff:+.4f})"
            if xi == 1 and ds == "MINDCTR" and metric == "test_auc":
                y_txt, va = bot_v - span * 0.045, "top"
            elif xi == 0 and ds == "MINDCTR" and metric == "test_logloss":
                y_txt, va = bot_v - span * 0.045, "top"
            else:
                y_txt, va = top_v + span * 0.045, "bottom"
            ax.text(
                xi, y_txt, f"{m_val:.4f}{delta_str}",
                ha="center", va=va, fontsize=8.3, weight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
                zorder=6
            )

        ax.set_title(title, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_xlim(-0.4, 2.4)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([0], [0], color="#0F172A", lw=2.2, marker="o", markersize=7,
                          markerfacecolor="#1F7A8C", markeredgecolor="white", label="3 种子均值（括号内为相对 FM 差值）"))
    leg_labels.append("3 种子均值（括号内为相对 FM 差值）")
    fig.legend(handles, leg_labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0, 0.05, 1, 0.945])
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

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.6), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 4  逐字段反事实消融：将单个生成字段还原为原始嵌入后的 ΔAUC（正值表示保留生成有益）",
        fontsize=12.5, weight="bold", y=0.98
    )

    configs = [
        (0, 0, "ML_1MCTR", "SFGFM", "ML-1M — SFGFM"),
        (0, 1, "ML_1MCTR", "SFGDeepFM", "ML-1M — SFGDeepFM"),
        (0, 2, "ML_1MCTR", "SFGDCNv2", "ML-1M — SFGDCNv2"),
        (1, 0, "MINDCTR", "SFGFM", r"MIND — SFGFM（近零效应，$\times 10^{-7}$）"),
        (1, 1, "MINDCTR", "SFGDeepFM", "MIND — SFGDeepFM"),
        (1, 2, "MINDCTR", "SFGDCNv2", "MIND — SFGDCNv2"),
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
        bar_colors = [C_POS if v >= 0 else C_NEG for v in plot_vals]

        y = np.arange(len(ylabels))
        ax.barh(
            y, plot_vals, xerr=plot_stds, height=0.64, color=bar_colors,
            edgecolor="white", linewidth=0.6,
            error_kw=dict(ecolor="#475569", elinewidth=0.9, capsize=2.5),
            zorder=3
        )
        ax.axvline(0, color="#334155", linewidth=1.0, zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels(ylabels, fontsize=8.3)
        ax.set_title(title, pad=6, fontsize=10.2)
        ax.grid(axis="x", linestyle=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if scale > 1.0:
            ax.set_xlabel(r"ΔAUC ($\times 10^{-7}$)")
        else:
            ax.set_xlabel("ΔAUC (完整 SFG − 还原单字段)")

        # Annotate extreme values cleanly with generous horizontal room
        xmin, xmax = ax.get_xlim()
        span = max(xmax - xmin, 1e-9)
        left_pad = 0.28 if np.min(plot_vals) < 0 else 0.08
        right_pad = 0.24
        ax.set_xlim(xmin - span * left_pad, xmax + span * right_pad)
        for yi, pv, ps in zip(y, plot_vals, plot_stds):
            if scale > 1.0:
                txt = f"{pv:+.2f}"
            else:
                txt = f"{pv:+.4f}"
            if pv >= 0:
                ax.text(pv + ps + span * 0.025, yi, txt, va="center", ha="left", fontsize=7.6, color=C_TEXT)
            else:
                ax.text(pv - ps - span * 0.025, yi, txt, va="center", ha="right", fontsize=7.6, color=C_NEG)

    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=C_POS, label="ΔAUC > 0（保留该字段生成向量有益）"),
        Patch(facecolor=C_NEG, label="ΔAUC < 0（还原该字段原始嵌入后 AUC 反而上升）"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0, 0.04, 1, 0.945])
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300,
                                   gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 5  表示几何诊断：原始嵌入 / 生成嵌入 / 骨干张量有效秩变化与原始-生成相关性",
        fontsize=12.2, weight="bold", y=0.99
    )

    x = np.arange(len(order))
    w = 0.26
    b1 = ax1.bar(x - w, raw_ranks, width=w, color=C_BASE, label="原始嵌入有效秩 (Raw)", zorder=3)
    b2 = ax1.bar(x, gen_ranks, width=w, color=C_SFG, label="生成嵌入有效秩 (Generated)", zorder=3)
    b3 = ax1.bar(x + w, bb_ranks, width=w, color=C_PAPER, label="骨干中间表示有效秩 (Backbone)", zorder=3)

    ax1.axvline(2.5, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)
    ax1.set_title("(a) 整体表示有效秩对比（高有效秩 ≠ 必然提升 AUC）", pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.8)
    ax1.set_ylabel("有效秩（Effective Rank）")
    ax1.set_ylim(0, 182)
    ax1.grid(axis="y", linestyle=":", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=C_BORDER, fontsize=8.2)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.2, color=C_TEXT)

    # Callout for MIND SFGFM collapse
    ax1.annotate(
        "二阶池化秩=0\n交互支路近似坍缩",
        xy=(3 + w, 9.5), xytext=(3.15, 76),
        arrowprops=dict(arrowstyle="->", color=C_NEG, lw=1.1),
        fontsize=8.0, color=C_NEG, weight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C_NEG, lw=0.8)
    )

    # Panel (b): Cosine & Pearson similarity + AUC delta comparison
    agg = pd.read_csv(RESULTS_DIR / "sfg_ctr_aggregate.csv").set_index(["dataset", "model"])
    auc_deltas = []
    for ds, m, _ in order:
        base_m = m.replace("SFG", "")
        auc_deltas.append(agg.loc[(ds, m), "test_auc_mean"] - agg.loc[(ds, base_m), "test_auc_mean"])

    w2 = 0.28
    ax2.bar(x - w2 / 2, cosines, width=w2, color="#3B82F6", label="Raw vs Gen 余弦相似度", zorder=3)
    ax2.bar(x + w2 / 2, pearsons, width=w2, color="#10B981", label="Raw vs Gen Pearson 相关", zorder=3)
    ax2.axhline(0, color="#334155", linewidth=0.9, zorder=4)
    ax2.axvline(2.5, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)
    ax2.set_title("(b) 原始与生成嵌入相关性 vs 主实验 ΔAUC", pad=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.8)
    ax2.set_ylabel("余弦 / Pearson 相关系数")
    ax2.set_ylim(-0.022, 0.068)
    ax2.grid(axis="y", linestyle=":", zorder=0)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, auc_deltas, color=C_NEG, marker="D", markersize=6.5, linewidth=1.8,
               label="相对基线 ΔAUC (右轴)", zorder=5)
    ax2_r.axhline(0, color=C_NEG, linestyle=":", linewidth=0.8, alpha=0.6)
    ax2_r.set_ylabel("相对基线 ΔAUC", color=C_NEG)
    ax2_r.tick_params(axis="y", colors=C_NEG)
    ax2_r.set_ylim(-0.022, 0.044)
    ax2_r.spines["top"].set_visible(False)

    for xi, d in zip(x, auc_deltas):
        off = 0.0028 if d >= 0 else -0.0042
        ax2_r.text(xi, d + off, f"{d:+.4f}", ha="center", va="bottom" if d >= 0 else "top",
                   fontsize=7.6, weight="bold", color=C_NEG,
                   bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", edgecolor=C_BORDER, fontsize=7.8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "fig5_representation_diagnostics.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig6_utility_gate():
    """Fig 6: UtilitySFG gated prototype vs SFG and Baseline across both datasets."""
    paired = pd.read_csv(RESULTS_DIR / "utility_sfg_paired_comparison.csv")
    agg = pd.read_csv(RESULTS_DIR / "sfg_ctr_aggregate.csv").set_index(["dataset", "model"])
    u_agg = pd.read_csv(RESULTS_DIR / "utility_sfg_aggregate.csv").set_index(["dataset", "model"])

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "图 6  轻量字段门控（UtilitySFG）相对无门控 SFG 与基线的跨数据集对比（全部 3/3 成对种子）",
        fontsize=12.2, weight="bold", y=0.98
    )

    backbones = ["FM", "DeepFM", "DCNv2"]
    x = np.arange(len(backbones))
    w = 0.25

    # Top row: Absolute Test AUC comparison (Baseline vs SFG vs UtilitySFG)
    for col_idx, (ds, ds_label, ylim) in enumerate([
        ("ML_1MCTR", "MovieLens-1M — 三阶段 Test AUC ↑", (0.752, 0.810)),
        ("MINDCTR", "MIND-Large — 三阶段 Test AUC ↑", (0.608, 0.650)),
    ]):
        ax = axes[0, col_idx]
        b_m = [agg.loc[(ds, m), "test_auc_mean"] for m in backbones]
        b_s = [agg.loc[(ds, m), "test_auc_std"] for m in backbones]
        s_m = [agg.loc[(ds, f"SFG{m}"), "test_auc_mean"] for m in backbones]
        s_s = [agg.loc[(ds, f"SFG{m}"), "test_auc_std"] for m in backbones]
        u_m = [u_agg.loc[(ds, f"UtilitySFG{m}CTR"), "test_auc_mean"] for m in backbones]
        u_s = [u_agg.loc[(ds, f"UtilitySFG{m}CTR"), "test_auc_std"] for m in backbones]

        bars_b = ax.bar(x - w, b_m, yerr=b_s, width=w, color=C_BASE, label="原始基线",
                        error_kw=dict(ecolor="#334155", elinewidth=1.0, capsize=3), zorder=3)
        bars_s = ax.bar(x, s_m, yerr=s_s, width=w, color=C_SFG, label="无门控 SFG",
                        error_kw=dict(ecolor="#334155", elinewidth=1.0, capsize=3), zorder=3)
        bars_u = ax.bar(x + w, u_m, yerr=u_s, width=w, color=C_GATE, label="门控 UtilitySFG",
                        error_kw=dict(ecolor="#334155", elinewidth=1.0, capsize=3), zorder=3)

        span = ylim[1] - ylim[0]
        for bars, means, stds in ((bars_b, b_m, b_s), (bars_s, s_m, s_s), (bars_u, u_m, u_s)):
            for bar, m_val, s_val in zip(bars, means, stds):
                ax.text(bar.get_x() + bar.get_width() / 2, m_val + s_val + span * 0.018,
                        f"{m_val:.4f}", ha="center", va="bottom", fontsize=7.6, weight="bold")

        ax.set_title(ds_label, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(backbones, fontsize=9.5)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if col_idx == 0:
            ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", edgecolor=C_BORDER, fontsize=8.0)

    # Bottom row: Paired delta (UtilitySFG - SFG) for AUC and LogLoss with per-seed dots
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
        ("delta_test_auc_utility_minus_sfg", "门控 − 无门控 SFG：成对 ΔAUC（正值更优 ↑）", True, (-0.028, 0.020)),
        ("delta_test_logloss_utility_minus_sfg", "门控 − 无门控 SFG：成对 ΔLogLoss（负值更优 ↓）", False, (-0.075, 0.195)),
    ]):
        ax = axes[1, col_idx]
        means = []
        bar_cols = []
        for idx, (ds, m, _) in enumerate(combos):
            sub = paired[(paired["dataset"] == ds) & (paired["model"] == m)]
            vals = sub[key].values
            mean_v = float(np.mean(vals))
            means.append(mean_v)
            is_good = (mean_v > 0) if good_pos else (mean_v < 0)
            bar_cols.append(C_POS if is_good else C_NEG)
            # Individual seed points
            jitter = np.array([-0.12, 0.0, 0.12])
            ax.scatter(idx + jitter, vals, color="#0F172A", s=24, alpha=0.8, zorder=5,
                       label="单一种子成对差值" if idx == 0 else None)

        ax.bar(xc, means, width=0.55, color=bar_cols, alpha=0.85, edgecolor="white", zorder=3)
        ax.axhline(0, color="#334155", linewidth=1.0, zorder=4)
        ax.axvline(2.5, color="#CBD5E1", linestyle="--", linewidth=0.9, zorder=1)

        span = ylim[1] - ylim[0]
        for idx, mv in enumerate(means):
            if not good_pos and idx in (1, 2):
                # Place near-zero ML DeepFM/DCNv2 LogLoss delta labels cleanly above/below seed dots
                y_pos = -0.055 if idx == 1 else -0.029
                ax.text(idx, y_pos, f"{mv:+.5f}", ha="center", va="top",
                        fontsize=7.8, weight="bold", color=C_POS,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))
            elif mv >= 0:
                ax.text(idx, mv + span * 0.055, f"{mv:+.5f}", ha="center", va="bottom",
                        fontsize=7.8, weight="bold", color=C_POS if good_pos else C_NEG,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))
            else:
                ax.text(idx, mv - span * 0.055, f"{mv:+.5f}", ha="center", va="top",
                        fontsize=7.8, weight="bold", color=C_NEG if good_pos else C_POS,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))

        ax.set_title(title, pad=8)
        ax.set_xticks(xc)
        ax.set_xticklabels([c[2] for c in combos], fontsize=8.8)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if col_idx == 0:
            ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_BORDER, fontsize=8.2)

    plt.tight_layout(rect=[0, 0, 1, 0.945])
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
    print("Generated 6 figures under:", OUT_DIR)


if __name__ == "__main__":
    main()
