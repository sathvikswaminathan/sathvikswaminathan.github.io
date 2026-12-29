"""block-tile-bounds.png

Top: the feasible window for a square block tile on the T4 at 0.90 GHz. The
floor comes from DRAM bandwidth (21 FLOPs/byte = 4.608 TFLOP/s over the
220 GB/s the card actually sustains), the ceiling from the register file
(65,536 registers per SM).

Bottom: the ladder of candidate CTA tiles, scored against that target.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from _style import (
    BG,
    BLUE,
    GREEN_F,
    GREY,
    GREY_L,
    INK,
    INK_SOFT,
    ORANGE,
    RED,
    RED_F,
    RED_M,
    TEAL_D,
    TEAL_M,
    despine,
    use_style,
)

use_style()

OUT = Path(__file__).resolve().parents[2] / "src/content/posts/block-tile-bounds.png"

B_MAX = 290
B_CEIL = 181
TARGET = 21
FLOOR = 84

# (tile, exact AI, label shown, bar colour, verdict) — the exact AI is what the
# vs-target ratios are computed from, so they match the table in the post.
LADDER = [
    ("32 × 32", 8.0, "8.0", RED_M, "DRAM-bound"),
    ("64 × 64", 16.0, "16.0", RED_M, "DRAM-bound without L2 help"),
    ("64 × 128", 64 * 128 / (2 * (64 + 128)), "21.3", ORANGE, "clears it on paper, with no margin at all"),
    ("96 × 128", 96 * 128 / (2 * (96 + 128)), "27.4", TEAL_M, "clears the target; awkward warp decomposition"),
    ("128 × 128", 32.0, "32.0", TEAL_D, "clears it, with headroom"),
    ("256 × 128", 256 * 128 / (2 * (256 + 128)), "42.7", TEAL_M, "more margin, at a price (only 1 CTA per SM)"),
    ("256 × 256", 64.0, "64.0", "#e5e5e5", "cannot launch (exceeds the register file)"),
]

fig = plt.figure(figsize=(17.6, 12.6), dpi=150)

fig.text(
    0.5,
    0.973,
    "Two budgets squeeze the block tile from both sides",
    ha="center",
    va="center",
    fontsize=27,
    fontweight="bold",
)
fig.text(
    0.5,
    0.944,
    "DRAM bandwidth sets a floor on B and the register file sets a ceiling — 128 is the only power of two left inside the window",
    ha="center",
    va="center",
    fontsize=14.5,
    color=GREY,
)

# ================================================================= window
ax = fig.add_axes([0.195, 0.455, 0.620, 0.400])
despine(ax)

ax.add_patch(Rectangle((0, 0), FLOOR, 80, facecolor=RED_F, edgecolor="none", zorder=0))
ax.add_patch(Rectangle((FLOOR, 0), B_CEIL - FLOOR, 80, facecolor=GREEN_F, edgecolor="none", zorder=0))
ax.add_patch(Rectangle((B_CEIL, 0), B_MAX - B_CEIL, 80, facecolor=RED_F, edgecolor="none", zorder=0))

b = np.linspace(0, B_MAX, 400)
ax.plot(b, b / 4, color=BLUE, lw=3.0, zorder=4)
ax.text(243, 57, "AI = B / 4", fontsize=15.5, fontweight="bold", color=BLUE, ha="center")

ax.axhline(TARGET, color=ORANGE, ls=(0, (7, 4)), lw=2.4, zorder=3)
ax.text(2, TARGET + 4.6, f"{TARGET} FLOPs per byte", fontsize=13, fontweight="bold", color=ORANGE, va="bottom")
ax.text(2, TARGET + 1.5, "4.608 TFLOP/s  ÷  0.22 TB/s", fontsize=11.5, color=ORANGE, va="bottom")

# the pin-rate alternative, for contrast
ax.axhline(14.4, color=GREY, ls=(0, (2, 3)), lw=1.6, zorder=2)
ax.text(
    2,
    14.4 - 1.4,
    "14.4 if sized against the 320 GB/s pin rate  (B ≥ 58)",
    fontsize=11,
    color=GREY,
    ha="left",
    va="top",
    style="italic",
)

for xb, lab, side in [(FLOOR, f"B = {FLOOR}", -1), (B_CEIL, "B ≈ 181", 1)]:
    ax.plot([xb, xb], [0, 80], color=RED, ls=(0, (4, 3)), lw=1.8, zorder=3)
    ax.text(
        xb + side * 3.5,
        76.5,
        lab,
        fontsize=14,
        fontweight="bold",
        color=RED,
        ha="right" if side < 0 else "left",
        va="bottom",
    )

ax.text(
    FLOOR / 2,
    66,
    f"DRAM-bound\n\nAI < {TARGET}, so the\ncores wait on\nglobal memory",
    fontsize=11.5,
    color=RED,
    ha="center",
    va="top",
    linespacing=1.35,
)
ax.text(
    (B_CEIL + B_MAX) / 2,
    17,
    "will not fit\n\n2B² > 65,536 registers,\nthe CTA cannot be resident",
    fontsize=11.5,
    color=RED,
    ha="center",
    va="top",
    linespacing=1.35,
)

ax.plot([128], [32], marker="o", ms=16, mfc=GREEN_F, mec=TEAL_D, mew=2.6, zorder=6)
ax.annotate(
    "B = 128\nAI = 32 FLOPs per byte",
    xy=(128, 33.8),
    xytext=(146, 62),
    fontsize=12.5,
    fontweight="bold",
    color=TEAL_D,
    ha="center",
    linespacing=1.35,
    arrowprops=dict(arrowstyle="->", color=TEAL_D, lw=1.6),
)
ax.text((FLOOR + B_CEIL) / 2, 4.0, "feasible", fontsize=15, fontweight="bold", color=TEAL_D, ha="center")

ax.set_xlim(0, B_MAX)
ax.set_ylim(0, 80)
ax.set_xticks([0, 64, FLOOR, 128, B_CEIL, 256])
ax.set_xticklabels(["0", "64", str(FLOOR), "128", "181", "256"], fontsize=12)
ax.set_xlabel("square block tile side  B   (CTA computes B × B of C)", fontsize=13, labelpad=8)
ax.set_ylabel("arithmetic intensity  (FLOPs per byte of DRAM traffic)", fontsize=12.5)
ax.set_title(
    "Tesla T4 at 0.90 GHz  —  4.608 TFLOP/s against 220 GB/s of GDDR6,  target 21 FLOPs/byte",
    fontsize=17,
    fontweight="bold",
    pad=14,
)

# ================================================================= ladder
ax = fig.add_axes([0.055, 0.065, 0.845, 0.300])
ax.axis("off")
ax.set_xlim(0, 128)
ax.set_ylim(-1.9, len(LADDER) + 1.9)

X_BAR = 14.0
SCALE = 0.72  # AI units -> axis units for the bar region

ax.text(0, len(LADDER) + 1.3, "the ladder of CTA tiles", fontsize=18, fontweight="bold", ha="left", va="bottom")

ax.text(
    70.0, len(LADDER) - 0.30, "vs 21", fontsize=12.5, fontweight="bold", color=ORANGE, ha="center", va="bottom"
)
ax.text(
    82.0, len(LADDER) - 0.30, "verdict", fontsize=12.5, fontweight="bold", color=GREY, ha="left", va="bottom"
)

for j, (name, ai, ai_lab, colr, verdict) in enumerate(LADDER):
    y = len(LADDER) - 1 - j
    launches = ai < 64.0
    ax.text(
        X_BAR - 1.5,
        y,
        name,
        fontsize=14.5,
        fontweight="bold",
        ha="right",
        va="center",
        color=INK if launches else GREY,
    )
    ax.add_patch(Rectangle((X_BAR, y - 0.30), ai * SCALE, 0.60, facecolor=colr, edgecolor="none"))
    ax.text(
        X_BAR + ai * SCALE + 1.2,
        y,
        ai_lab,
        fontsize=13.5,
        ha="left",
        va="center",
        fontweight="bold" if name == "128 × 128" else "normal",
        color=INK if launches else GREY,
        zorder=7,
        bbox=dict(facecolor=BG, edgecolor="none", pad=1.6),
    )

    if launches:
        ratio = ai / TARGET
        ok = ratio >= 1.0
        ax.text(
            67.0,
            y,
            "✓" if ok else "✗",
            fontsize=13,
            ha="center",
            va="center",
            color=ORANGE if ok else RED,
            fontfamily="DejaVu Sans",
        )
        ax.text(
            71.4,
            y,
            f"{ratio:.2f}×",
            fontsize=13,
            ha="center",
            va="center",
            color=ORANGE if ok else RED,
            fontweight="bold" if ok else "normal",
        )
    else:
        ax.text(70.0, y, "—", fontsize=13, ha="center", va="center", color=GREY)

    ax.text(82.0, y, verdict, fontsize=12.5, ha="left", va="center", color=GREY)

# target line over the bar region only
xx = X_BAR + TARGET * SCALE
ax.plot([xx, xx], [-0.55, len(LADDER) - 0.26], color=ORANGE, ls=(0, (6, 4)), lw=2.2, zorder=5)
ax.text(xx, len(LADDER) - 0.18, "21", fontsize=12.5, fontweight="bold", color=ORANGE, ha="center", va="bottom")

ax.annotate(
    "",
    xy=(X_BAR + 64 * SCALE, -0.75),
    xytext=(X_BAR, -0.75),
    arrowprops=dict(arrowstyle="-", color=GREY_L, lw=1.4),
)
for tick in (0, 20, 40, 60):
    xx = X_BAR + tick * SCALE
    ax.plot([xx, xx], [-0.75, -0.88], color=GREY_L, lw=1.4)
    ax.text(xx, -1.02, str(tick), fontsize=11.5, color=INK_SOFT, ha="center", va="top")
ax.text(
    X_BAR + 32 * SCALE,
    -1.52,
    "arithmetic intensity  (FLOPs per byte)",
    fontsize=13,
    color=INK_SOFT,
    ha="center",
    va="top",
)

fig.text(
    0.5,
    0.013,
    "Every byte is assumed to come from DRAM. In practice CTAs that share rows of A or columns of B get some of their data from L2 — "
    "but the T4 has only 4 MB of it, so there is not much to lean on.",
    ha="center",
    va="center",
    fontsize=12.5,
    color=GREY,
    style="italic",
)

fig.savefig(OUT, dpi=150, bbox_inches="tight", pad_inches=0.30, facecolor=BG)
print("wrote", OUT)
