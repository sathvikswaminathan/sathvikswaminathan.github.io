"""lane-layouts.png

Lane assignment inside a single warp (32 lanes), standard warp tiling versus
the MAXAS pairs layout. Rows are A operand indices, columns are B operand
indices, each cell is one lane. Lanes 0-3 are outlined in both panels: under
row-major assignment they need 1 unique A and 4 unique B, under the pairs
layout they fall into a compact 2x2 region and need 2 of each.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from _style import BG, GREY, GREY_L, INK, INK_SOFT, use_style

OUT = Path(__file__).resolve().parents[2] / "src/content/posts/lane-layouts.png"

use_style()

# --- the two lane assignments, exactly as specified -------------------------
STANDARD = [
    [0, 1, 2, 3, 4, 5, 6, 7],
    [8, 9, 10, 11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20, 21, 22, 23],
    [24, 25, 26, 27, 28, 29, 30, 31],
]
PAIRS = [
    [0, 2, 4, 6, 8, 10, 12, 14],
    [1, 3, 5, 7, 9, 11, 13, 15],
    [16, 18, 20, 22, 24, 26, 28, 30],
    [17, 19, 21, 23, 25, 27, 29, 31],
]

ROWS = ["A0", "A1", "A2", "A3"]
COLS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7"]

# one pastel per B column, shared by both panels
COL_FILL = [
    "#cfe2f1",  # B0
    "#dcefe9",  # B1
    "#fbe3cd",  # B2
    "#f2dad6",  # B3
    "#e4dcf0",  # B4
    "#fdf0c9",  # B5
    "#d7e9d2",  # B6
    "#e7e1d8",  # B7
]

HIGHLIGHT = {0, 1, 2, 3}

# --- geometry ---------------------------------------------------------------
CW, CH = 1.0, 0.92          # cell size
NX, NY = len(COLS), len(ROWS)
PANEL_W = NX * CW
GAP = 2.4                    # space between the two panels
LEFT = 1.1                   # room for the A row labels
TOP = 12.6                   # y of the top edge of row A0

XLIM = (0, LEFT + 2 * PANEL_W + GAP + 0.6)
YLIM = (3.05, 14.4)

FIG_W, FIG_H = 15.0, 7.5
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(*XLIM)
ax.set_ylim(*YLIM)
ax.axis("off")

PANEL_X = [LEFT, LEFT + PANEL_W + GAP]
TITLES = ["Standard warp tiling", "MAXAS pairs layout"]


def draw_panel(x0, lanes, title):
    ax.text(x0 + PANEL_W / 2, TOP + 1.30, title, fontsize=16, fontweight="bold",
            color=INK, ha="center", va="center")

    # column labels
    for j, name in enumerate(COLS):
        ax.text(x0 + (j + 0.5) * CW, TOP + 0.42, name, fontsize=13,
                fontweight="bold", color=INK_SOFT, ha="center", va="center")

    for i, row in enumerate(lanes):
        # row label
        ax.text(x0 - 0.42, TOP - (i + 0.5) * CH, ROWS[i], fontsize=13,
                fontweight="bold", color=INK_SOFT, ha="center", va="center")

        for j, lane in enumerate(row):
            x = x0 + j * CW
            y = TOP - (i + 1) * CH
            ax.add_patch(Rectangle((x, y), CW, CH, facecolor=COL_FILL[j],
                                   edgecolor="#ffffff", lw=1.6, zorder=2))
            ax.text(x + CW / 2, y + CH / 2, str(lane), fontsize=15,
                    fontweight="bold", color="#000000", ha="center",
                    va="center", zorder=4)

    # dark outline around lanes 0-3
    for i, row in enumerate(lanes):
        for j, lane in enumerate(row):
            if lane in HIGHLIGHT:
                ax.add_patch(Rectangle((x0 + j * CW, TOP - (i + 1) * CH), CW, CH,
                                       facecolor="none", edgecolor=INK, lw=2.6,
                                       zorder=5))


for x0, lanes, title in zip(PANEL_X, [STANDARD, PAIRS], TITLES):
    draw_panel(x0, lanes, title)

# --- legend -----------------------------------------------------------------
LEG_Y = TOP - NY * CH - 0.95
ax.add_patch(Rectangle((LEFT, LEG_Y - 1.42), 2 * PANEL_W + GAP, 1.62,
                       facecolor="#f6f6f6", edgecolor=GREY_L, lw=1.0, zorder=1))
ax.text(LEFT + 0.35, LEG_Y - 0.10,
        "Each cell is one CUDA lane, and the number inside it is the lane ID (0-31), not a matrix value.",
        fontsize=12.5, color=INK_SOFT, ha="left", va="center", zorder=3)
ax.text(LEFT + 0.35, LEG_Y - 0.56,
        "Rows are A operand indices, columns are B operand indices, and the column colours are the same in both panels.",
        fontsize=12.5, color=INK_SOFT, ha="left", va="center", zorder=3)
ax.text(LEFT + 0.35, LEG_Y - 1.02,
        "Outlined cells are lanes 0-3, the first group of four contiguous lanes.",
        fontsize=12.5, color=INK_SOFT, ha="left", va="center", zorder=3)

# --- per-panel comparison ---------------------------------------------------
CMP_Y = LEG_Y - 2.10
STATS = [
    ("Standard warp tiling (lanes 0-3)", "Unique A operands: 1", "Unique B operands: 4"),
    ("MAXAS pairs layout (lanes 0-3)", "Unique A operands: 2", "Unique B operands: 2"),
]
for x0, (head, a_line, b_line) in zip(PANEL_X, STATS):
    ax.text(x0 + PANEL_W / 2, CMP_Y, head, fontsize=13.5, fontweight="bold",
            color=INK, ha="center", va="center")
    ax.text(x0 + PANEL_W / 2, CMP_Y - 0.56, a_line, fontsize=13, color=INK_SOFT,
            ha="center", va="center")
    ax.text(x0 + PANEL_W / 2, CMP_Y - 1.06, b_line, fontsize=13, color=INK_SOFT,
            ha="center", va="center")

# --- takeaway ---------------------------------------------------------------
ax.text(XLIM[1] / 2, CMP_Y - 2.05,
        "MAXAS pairs layout balances operand reuse across A and B by assigning neighbouring lanes\n"
        "to a compact 2x2 region, rather than a single row.",
        fontsize=13.5, color=GREY, style="italic", ha="center", va="center",
        linespacing=1.5)

fig.savefig(OUT, dpi=150, bbox_inches="tight", pad_inches=0.30, facecolor=BG)
fig.savefig(OUT.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.30,
            facecolor=BG)
print("wrote", OUT, "and", OUT.with_suffix(".svg"))
