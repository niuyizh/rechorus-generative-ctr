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


def draw_snowflake(ax, cx, cy, rx=0.0085, aspect=1.74, color="#5B9BD5", lw=1.05):
    """Draw a crisp 6-spoke vector snowflake icon (Frozen weights)."""
    ry = rx * aspect
    for deg in range(0, 180, 30):
        if deg % 60 != 0:
            continue
        ang = np.deg2rad(deg)
        dx, dy = np.cos(ang) * rx, np.sin(ang) * ry
        ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=lw, solid_capstyle="round", zorder=6)
        # Small crystal ticks near both tips
        for sign in (-1, 1):
            bx, by = cx + sign * 0.62 * dx, cy + sign * 0.62 * dy
            for delta in (-48, 48):
                a2 = ang + np.deg2rad(delta)
                tx = bx + sign * 0.34 * rx * np.cos(a2)
                ty = by + sign * 0.34 * ry * np.sin(a2)
                ax.plot([bx, tx], [by, ty], color=color, lw=lw * 0.85, solid_capstyle="round", zorder=6)
    ax.scatter([cx], [cy], s=7, color=color, zorder=7)


def draw_flame(ax, cx, cy, rx=0.0075, aspect=1.74):
    """Draw a crisp layered vector flame icon (Trainable parameters)."""
    ry = rx * aspect
    t = np.linspace(0, 2 * np.pi, 48)
    # Outer terracotta-orange flame tear-shape
    ox = cx + rx * np.sin(t) * (0.85 - 0.28 * np.cos(t))
    oy = cy + ry * (-0.75 * np.cos(t) + 0.30 * np.cos(2 * t) * 0.25)
    # Better parametric teardrop pointing up
    u = np.linspace(0, 1, 25)
    right_x = rx * np.sin(u * np.pi) * (1.0 - 0.35 * u)
    y_pts = cy - ry * 0.85 + (ry * 1.90) * u
    xs_out = np.concatenate([cx + right_x, cx - right_x[::-1]])
    ys_out = np.concatenate([y_pts, y_pts[::-1]])
    ax.fill(xs_out, ys_out, facecolor="#DF6D41", edgecolor="#B84B24", linewidth=0.55, zorder=6)
    # Inner golden core
    rx_in, ry_in = rx * 0.50, ry * 0.54
    right_xi = rx_in * np.sin(u * np.pi) * (1.0 - 0.30 * u)
    y_ptsi = cy - ry * 0.65 + (ry_in * 1.85) * u
    xs_in = np.concatenate([cx + right_xi, cx - right_xi[::-1]])
    ys_in = np.concatenate([y_ptsi, y_ptsi[::-1]])
    ax.fill(xs_in, ys_in, facecolor="#F7C96B", edgecolor="none", zorder=7)


def draw_token_row(ax, cx, y, colors, size_x=0.020, size_y=0.036, gap=0.006, hatch=None, ec="#3A3F45",
                   box_pad_x=0.010, box_pad_y=0.010, show_container=True, label_below=None,
                   restore_idx=None):
    """Draw a row of true-square colored field embedding tokens inside a subtle dashed tray."""
    n = len(colors)
    total_w = n * size_x + (n - 1) * gap
    x0 = cx - total_w / 2
    if show_container:
        tray = FancyBboxPatch(
            (x0 - box_pad_x, y - box_pad_y),
            total_w + 2 * box_pad_x, size_y + 2 * box_pad_y,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor="white", edgecolor="#94A3B8", linestyle="--", linewidth=0.75, zorder=2
        )
        ax.add_patch(tray)
    for i, col in enumerate(colors):
        xi = x0 + i * (size_x + gap)
        h_style = None if (restore_idx is not None and i == restore_idx) else hatch
        face = col if h_style is None else "white"
        edge = "#2B2D2F" if (restore_idx is not None and i == restore_idx) else (col if h_style else ec)
        lw = 1.35 if (restore_idx is not None and i == restore_idx) else (1.0 if h_style else 0.75)
        tok = FancyBboxPatch(
            (xi, y), size_x, size_y,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=face, edgecolor=edge, linewidth=lw, hatch=h_style, zorder=4
        )
        ax.add_patch(tok)
        if restore_idx is not None and i == restore_idx:
            ring = FancyBboxPatch(
                (xi - 0.0025, y - 0.0045), size_x + 0.005, size_y + 0.009,
                boxstyle="round,pad=0.0,rounding_size=0.005",
                facecolor="none", edgecolor="#C0564B", linewidth=1.25, zorder=5
            )
            ax.add_patch(ring)
    if label_below:
        ax.text(cx, y - box_pad_y - 0.018, label_below, ha="center", va="top",
                fontsize=7.4, color=M_MUTED, zorder=5)
    return x0, y, total_w, size_y


def plot_fig1_architecture():
    """Fig 1: Publication-grade architecture diagram with full 8-field color & token-state legend."""
    fig_w, fig_h = 12.2, 7.0
    aspect = fig_w / fig_h
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    BG_BLUE = "#F2F7FD"
    BD_BLUE = "#7FA8D4"
    BG_ORANGE = "#FFF7EE"
    BD_ORANGE = "#DFAF7C"
    BG_GREEN = "#F1F8EE"
    BD_GREEN = "#8AB884"
    FILL_ENC = "#DCEAF7"
    FILL_GEN = "#E3F0DF"
    FILL_BACK = "#EFEAF5"
    FILL_GATE = "#FCEAD7"
    FILL_OUT = "#D4E4F2"
    ACTIVE_CELL = "#85B869"

    FIELD_SPECS = [
        ("#8E9AA6", "user_id"),
        ("#78A5CC", "item_id"),
        ("#9BC48C", "genre / cat"),
        ("#A38BB8", "title / subcat"),
        ("#D88A82", "c_day_f"),
        ("#DDB37C", "c_hour_c"),
        ("#7FB5B5", "c_weekday_c"),
        ("#C79CA8", "c_period_c"),
    ]
    TOK_COLS = [c for c, _ in FIELD_SPECS]

    # ===================== Outer Dashed Containers (leave y=0.008..0.090 for full legend strip) =====================
    left_panel = FancyBboxPatch(
        (0.008, 0.098), 0.680, 0.884,
        boxstyle="round,pad=0.004,rounding_size=0.020",
        facecolor=BG_BLUE, edgecolor=BD_BLUE, linestyle="--", linewidth=1.25, zorder=0
    )
    right_panel = FancyBboxPatch(
        (0.702, 0.098), 0.290, 0.884,
        boxstyle="round,pad=0.004,rounding_size=0.020",
        facecolor=BG_ORANGE, edgecolor=BD_ORANGE, linestyle="--", linewidth=1.25, zorder=0
    )
    ax.add_patch(left_panel)
    ax.add_patch(right_panel)

    ax.text(0.348, 0.956, "(a) 监督式特征生成框架与双路解码设计（ReChorus CTR）",
            ha="center", va="center", fontsize=13.6, weight="bold", color="#243B53")
    ax.text(0.847, 0.956, "(b) 字段消融与轻量门控",
            ha="center", va="center", fontsize=13.6, weight="bold", color="#7A4B1E")

    # ===================== Panel (a): Top Input Groups =====================
    input_specs = [
        (0.026, 0.836, 0.172, 0.082, "身份字段 (ID)\nuser_id, item_id"),
        (0.232, 0.836, 0.204, 0.082, "内容属性字段\ngenre/title 或 cat/subcat"),
        (0.470, 0.836, 0.200, 0.082, "曝光上下文时间\nday, hour, weekday, period"),
    ]
    for x, y, w, h, txt in input_specs:
        draw_box(ax, x, y, w, h, txt, fc="white", ec="#64748B", lw=0.95, fontsize=11.3, bold=False)

    draw_box(ax, 0.026, 0.742, 0.410, 0.056, "类别嵌入表查表  Embedding Lookup (d = 64)",
             fc=FILL_ENC, ec="#486581", lw=1.0, fontsize=12.0, bold=True)
    draw_box(ax, 0.470, 0.742, 0.200, 0.056, "线性投影 + 时间嵌入",
             fc=FILL_ENC, ec="#486581", lw=1.0, fontsize=12.0, bold=True)

    draw_arrow(ax, 0.112, 0.824, 0.112, 0.808, "#475569", lw=1.15)
    draw_arrow(ax, 0.334, 0.824, 0.334, 0.808, "#475569", lw=1.15)
    draw_arrow(ax, 0.570, 0.824, 0.570, 0.808, "#475569", lw=1.15)

    # Raw field embedding token row (F = 8, crisp 1:1 physical squares)
    t_sx = 0.020
    t_sy = t_sx * aspect
    draw_token_row(ax, 0.312, 0.654, TOK_COLS, size_x=t_sx, size_y=t_sy, gap=0.008, hatch=None)
    ax.text(0.452, 0.672, "原始嵌入 $e_1,\\dots,e_8$\n拼接为 $x\\in\\mathbb{R}^{512}$",
            ha="left", va="center", fontsize=11.2, color="#334155")
    draw_arrow(ax, 0.232, 0.732, 0.274, 0.701, "#475569", lw=1.15)
    draw_arrow(ax, 0.569, 0.732, 0.398, 0.701, "#475569", lw=1.15)

    # ===================== SFG Feature Generator Bar =====================
    draw_box(ax, 0.026, 0.548, 0.644, 0.062,
             "SFG 特征生成器  $g_i = \\gamma\\,\\mathrm{ReLU}(W_i x)$  （无偏置 $512\\times 512$ 线性投影）",
             fc=FILL_GEN, ec="#4A7745", lw=1.15, fontsize=12.2, bold=True)
    draw_flame(ax, 0.654, 0.579, rx=0.0074, aspect=aspect)
    draw_arrow(ax, 0.312, 0.644, 0.312, 0.620, "#4A7745", lw=1.2)

    # Generated field embedding token row (hatched 1:1 physical squares)
    draw_token_row(ax, 0.312, 0.466, TOK_COLS, size_x=t_sx, size_y=t_sy, gap=0.008, hatch="////")
    ax.text(0.452, 0.484, "语境化生成嵌入\n$g_1,\\dots,g_8$",
            ha="left", va="center", fontsize=11.2, color="#2E5930")
    draw_arrow(ax, 0.312, 0.538, 0.312, 0.514, "#4A7745", lw=1.2)

    # ===================== Left Branch: Symmetric Replacement Backbones =====================
    draw_box(ax, 0.022, 0.334, 0.274, 0.074,
             "对称替换骨干 (SFGFM/DeepFM/DCNv2)\n全部生成向量 $g_{1..8}$ 送入原骨干",
             fc=FILL_BACK, ec="#6D5A82", lw=1.05, fontsize=10.2, bold=True)
    draw_box(ax, 0.022, 0.236, 0.274, 0.056,
             "原始一阶项 + 偏置（FM / DeepFM）",
             fc="white", ec="#7A8A99", lw=0.95, fontsize=10.6)
    draw_box(ax, 0.022, 0.130, 0.120, 0.062,
             "Sigmoid → $\\hat{y}$",
             fc=FILL_OUT, ec="#3B6998", lw=1.05, fontsize=11.2, bold=True)
    draw_box(ax, 0.178, 0.130, 0.118, 0.062,
             "BCE Loss\n端到端反传",
             fc="#F7E4E1", ec="#B0665E", lw=1.05, fontsize=10.8, bold=True)

    draw_arrow(ax, 0.232, 0.456, 0.159, 0.418, "#6D5A82", lw=1.15)
    draw_arrow(ax, 0.159, 0.326, 0.159, 0.302, "#6D5A82", lw=1.15)
    draw_arrow(ax, 0.082, 0.228, 0.082, 0.202, "#3B6998", lw=1.15)
    draw_arrow(ax, 0.153, 0.161, 0.168, 0.161, "#B0665E", lw=1.15)

    # ===================== Right Inset inside (a): True-Square Asymmetric Interaction Matrix =====================
    mat_box = FancyBboxPatch(
        (0.310, 0.114), 0.366, 0.328,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=BG_GREEN, edgecolor=BD_GREEN, linestyle="--", linewidth=1.15, zorder=1
    )
    ax.add_patch(mat_box)
    ax.text(0.493, 0.422, "非对称交互矩阵（SFGPaperFM，$i < j$）",
            ha="center", va="center", fontsize=10.8, weight="bold", color="#2B5228", zorder=3)

    n_f = 8
    cx_cell = 0.0138
    cy_cell = cx_cell * aspect
    mx0 = 0.388
    my_top = 0.358
    ax.text(mx0 + n_f * cx_cell / 2, my_top + 0.039, "原始目标嵌入 $e_j$（列）",
            ha="center", va="center", fontsize=10.0, color="#334155")
    for j in range(n_f):
        tok = FancyBboxPatch(
            (mx0 + j * cx_cell + 0.0018, my_top + 0.005), cx_cell - 0.0036, cy_cell - 0.0062,
            boxstyle="round,pad=0.0,rounding_size=0.0025",
            facecolor=TOK_COLS[j], edgecolor="#334155", linewidth=0.55, zorder=4
        )
        ax.add_patch(tok)
    ax.text(mx0 - 0.038, my_top - n_f * cy_cell / 2, "生成源 $g_i$（行）",
            ha="center", va="center", fontsize=10.0, color="#2E5930", rotation=90)
    for i in range(n_f):
        yi = my_top - (i + 1) * cy_cell
        tok = FancyBboxPatch(
            (mx0 - cx_cell - 0.003, yi + 0.0031), cx_cell - 0.0036, cy_cell - 0.0062,
            boxstyle="round,pad=0.0,rounding_size=0.0025",
            facecolor="white", edgecolor=TOK_COLS[i], linewidth=0.8, hatch="////", zorder=4
        )
        ax.add_patch(tok)
        for j in range(n_f):
            fc = ACTIVE_CELL if i < j else "white"
            rect = plt.Rectangle(
                (mx0 + j * cx_cell, yi), cx_cell, cy_cell,
                facecolor=fc, edgecolor="#5F7064", linewidth=0.5, zorder=3
            )
            ax.add_patch(rect)

    # Mini matrix legend on right side of inset
    lx = 0.526
    sq_w = 0.015
    sq_h = sq_w * aspect
    for idx_l, (fc, ec, ht, ltxt) in enumerate([
        (TOK_COLS[1], "#334155", None, "原始 $e_j$"),
        ("white", TOK_COLS[1], "////", "生成 $g_i$"),
        (ACTIVE_CELL, "#4A6648", None, "活跃内积\n$\\langle g_i, e_j\\rangle$"),
    ]):
        ly = 0.312 - idx_l * 0.068
        sq = FancyBboxPatch(
            (lx, ly), sq_w, sq_h,
            boxstyle="round,pad=0.0,rounding_size=0.0025",
            facecolor=fc, edgecolor=ec, linewidth=0.75, hatch=ht, zorder=4
        )
        ax.add_patch(sq)
        ax.text(lx + sq_w + 0.007, ly + sq_h / 2, ltxt, ha="left", va="center", fontsize=10.0, color="#2B2D2F")

    ax.text(0.493, 0.133, "前缀和等价实现 $\\sum_{i<j}\\langle g_i,e_j\\rangle$，复杂度 $O(Fd)$",
            ha="center", va="center", fontsize=10.2, color="#3A5938")

    draw_arrow(ax, 0.415, 0.456, 0.452, 0.443, "#4A7745", lw=1.15)

    # ===================== Panel (b) Top: Per-Field Restoration Ablation =====================
    ab_box = FancyBboxPatch(
        (0.715, 0.598), 0.264, 0.324,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor="white", edgecolor="#D4B48C", linewidth=1.0, zorder=1
    )
    ax.add_patch(ab_box)
    ax.text(0.836, 0.899, "1. 逐字段还原消融",
            ha="center", va="center", fontsize=11.6, weight="bold", color="#7A4B1E")
    draw_snowflake(ax, 0.952, 0.899, rx=0.0095, aspect=aspect, color="#4E8CC7", lw=1.2)
    ax.text(0.847, 0.858, "单次仅将第 $k$ 字段还原为原始 $e_k$",
            ha="center", va="center", fontsize=10.2, color=M_MUTED)

    b_sx = 0.0185
    b_sy = b_sx * aspect
    draw_token_row(ax, 0.847, 0.786, TOK_COLS, size_x=b_sx, size_y=b_sy, gap=0.006, hatch="////",
                   box_pad_x=0.008, box_pad_y=0.008, restore_idx=3)
    ax.annotate(
        "还原 $e_k$", xy=(0.834, 0.776), xytext=(0.768, 0.730),
        arrowprops=dict(arrowstyle="->", color="#C0564B", lw=1.1),
        fontsize=10.4, weight="bold", color="#C0564B", ha="center"
    )
    draw_box(ax, 0.730, 0.612, 0.234, 0.092,
             "单字段生成收益评估\n$\\Delta\\mathrm{AUC}_k = \\mathrm{AUC}_{\\mathrm{full}} - \\mathrm{AUC}_{\\mathrm{restore}(k)}$\n正：生成有益 | 负：原始更优",
             fc="#FDF6EE", ec="#CFA06E", lw=0.95, fontsize=9.8)
    draw_arrow(ax, 0.847, 0.774, 0.847, 0.714, "#8C6239", lw=1.1)

    # ===================== Panel (b) Bottom: Lightweight Adaptive Field Gate (UtilitySFG) =====================
    gt_box = FancyBboxPatch(
        (0.715, 0.114), 0.264, 0.462,
        boxstyle="round,pad=0.004,rounding_size=0.015",
        facecolor="white", edgecolor="#B8A3C4", linewidth=1.0, zorder=1
    )
    ax.add_patch(gt_box)
    ax.text(0.847, 0.553, "2. 轻量自适应字段门控（UtilitySFG）",
            ha="center", va="center", fontsize=10.8, weight="bold", color="#5B4469")

    draw_box(ax, 0.732, 0.472, 0.098, 0.050, "原始嵌入 $e_i$",
             fc="#ECEFF1", ec="#64748B", lw=0.95, fontsize=10.6, bold=True)
    draw_box(ax, 0.864, 0.472, 0.098, 0.050, "生成嵌入 $g_i$",
             fc=FILL_GEN, ec="#4A7745", lw=0.95, fontsize=10.6, bold=True)

    draw_box(ax, 0.732, 0.358, 0.230, 0.072,
             "跨字段共享门控 MLP\n$[e_i; g_i]\\to 32\\to 1$，仅 +4,161 参\n$\\alpha_i = \\sigma(\\cdot) \\in (0, 1)$",
             fc=FILL_GATE, ec="#C48B54", lw=1.0, fontsize=10.1, bold=True)
    draw_flame(ax, 0.953, 0.416, rx=0.0068, aspect=aspect)

    draw_box(ax, 0.732, 0.258, 0.230, 0.062,
             "逐样本逐字段融合\n$\\tilde{e}_i = (1 - \\alpha_i)e_i + \\alpha_i g_i$",
             fc=FILL_BACK, ec="#7D6491", lw=1.0, fontsize=10.8, bold=True)

    draw_token_row(ax, 0.847, 0.184, TOK_COLS, size_x=b_sx, size_y=b_sy, gap=0.006, hatch="..",
                   box_pad_x=0.008, box_pad_y=0.007)
    ax.text(0.847, 0.141, "融合向量 $\\tilde{e}_{1..8}$ 送入原 CTR 骨干\n由点击 BCE 损失联合训练",
            ha="center", va="center", fontsize=10.0, color="#4A3B56")

    draw_arrow(ax, 0.783, 0.462, 0.815, 0.439, "#64748B", lw=1.05)
    draw_arrow(ax, 0.911, 0.462, 0.879, 0.439, "#4A7745", lw=1.05)
    draw_arrow(ax, 0.847, 0.348, 0.847, 0.327, "#9A6B3F", lw=1.15)
    draw_arrow(ax, 0.847, 0.246, 0.847, 0.223, "#7D6491", lw=1.15)

    draw_arrow(ax, 0.684, 0.486, 0.713, 0.486, "#6B7985", lw=1.3)

    # ===================== Full-Width Bottom Legend Bar (Clean Icon + Label Only) =====================
    legend_bar = FancyBboxPatch(
        (0.008, 0.008), 0.984, 0.074,
        boxstyle="round,pad=0.002,rounding_size=0.012",
        facecolor="#F8F9FA", edgecolor="#CBD5E1", linestyle="-", linewidth=0.9, zorder=1
    )
    ax.add_patch(legend_bar)

    # Row 1: 8 Field Color Tokens (evenly distributed, no redundant header)
    lsq_w = 0.0145
    lsq_h = lsq_w * aspect
    xs_fields = [0.022, 0.134, 0.246, 0.382, 0.530, 0.640, 0.754, 0.884]
    for (col, fname), xf in zip(FIELD_SPECS, xs_fields):
        sq = FancyBboxPatch(
            (xf, 0.062 - lsq_h / 2), lsq_w, lsq_h,
            boxstyle="round,pad=0.0,rounding_size=0.002",
            facecolor=col, edgecolor="#334155", linewidth=0.65, zorder=3
        )
        ax.add_patch(sq)
        ax.text(xf + lsq_w + 0.005, 0.062, fname, ha="left", va="center", fontsize=10.0, color="#2B2D2F")

    # Row 2: Representation Pattern Tokens + Frozen/Trainable Icons (icon directly followed by meaning)
    state_specs = [
        (0.022, "#78A5CC", "#334155", None, "原始嵌入 $e_i$"),
        (0.172, "white", "#4A7745", "////", "SFG 生成嵌入 $g_i$"),
        (0.362, "white", "#7D6491", "..", "门控融合嵌入 $\\tilde{e}_i$"),
        (0.548, ACTIVE_CELL, "#4A6648", None, "非对称活跃内积 $\\langle g_i, e_j\\rangle$"),
    ]
    for xs, fc, ec, ht, stxt in state_specs:
        sq = FancyBboxPatch(
            (xs, 0.026 - lsq_h / 2), lsq_w, lsq_h,
            boxstyle="round,pad=0.0,rounding_size=0.002",
            facecolor=fc, edgecolor=ec, linewidth=0.8, hatch=ht, zorder=3
        )
        ax.add_patch(sq)
        ax.text(xs + lsq_w + 0.005, 0.026, stxt, ha="left", va="center", fontsize=10.1, color="#2B2D2F")

    # Frozen snowflake & Trainable flame icons in legend Row 2
    draw_snowflake(ax, 0.778, 0.026, rx=0.0082, aspect=aspect, color="#4E8CC7", lw=1.1)
    ax.text(0.793, 0.026, "冻结权重", ha="left", va="center", fontsize=10.1, color="#2B2D2F")
    draw_flame(ax, 0.885, 0.026, rx=0.0072, aspect=aspect)
    ax.text(0.899, 0.026, "可训练模块", ha="left", va="center", fontsize=10.1, color="#2B2D2F")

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
        Patch(facecolor=M_PAPER, edgecolor="#4B5054", lw=0.55, label="非对称解码（SFGPaperFM）"),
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
