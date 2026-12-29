"""smem-layout.png

The same BK x BM slice of As drawn three times — unpadded, padded by 4, and
swizzled — coloured by the bank each entry lands in, with the 32 lanes of one
warp's first transposed STS marked on top.

Lane tid writes As[a_col][a_row] with a_row = tid / 2 and a_col = (tid % 2) * 4,
so the warp covers 16 rows of the A slice, two lanes per row.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from _style import (
    BG,
    BLUE,
    BLUE_F,
    GREY,
    GREY_L,
    INK,
    INK_SOFT,
    ORANGE,
    RED,
    RED_F,
    TEAL_D,
    GREEN_F,
    use_style,
)

use_style()

OUT = Path(__file__).resolve().parents[2] / "src/content/posts/smem-layout.png"

BM, BK, APAD = 128, 8, 4
N_BANKS = 32


def addr_plain(k, m):
    return k * BM + m


def addr_padded(k, m):
    return k * (BM + APAD) + m


def addr_swizzled(k, m):
    return k * BM + (m ^ (((k >> 2) & 1) << 4))


LAYOUTS = [
    dict(
        name="stride 128  —  as written",
        decl="__shared__ float As[BK][BM];",
        fn=addr_plain,
        cost="no extra memory",
        math="no extra index math",
        verdict="2-way conflict  ·  2 wavefronts",
        ok=False,
    ),
    dict(
        name="stride 132  —  padded by 4",
        decl="__shared__ float As[BK][BM + 4];",
        fn=addr_padded,
        cost="+128 B per buffer",
        math="buffer stride is no longer a power of two",
        verdict="conflict-free  ·  1 wavefront",
        ok=True,
    ),
    dict(
        name="stride 128  —  swizzled",
        decl="As[k][m ^ (((k >> 2) & 1) << 4)]",
        fn=addr_swizzled,
        cost="no extra memory",
        math="a shift, a mask and an XOR per access",
        verdict="conflict-free  ·  1 wavefront",
        ok=True,
    ),
]

# the 32 lanes of one warp, on the first of the four transposed stores
LANES = [(tid, (tid % 2) * 4, tid // 2) for tid in range(32)]  # (tid, a_col=k, a_row=m)

fig = plt.figure(figsize=(16.6, 11.0), dpi=150)

fig.text(
    0.5,
    0.972,
    "Two ways to stop the transposed stores from crowding into half the banks",
    ha="center",
    va="center",
    fontsize=26,
    fontweight="bold",
)
fig.text(
    0.5,
    0.942,
    "where the 32 lanes of one warp land on the 32 shared-memory banks, writing As[k][m] for k = 0 and 4, m = 0 … 15",
    ha="center",
    va="center",
    fontsize=14,
    color=GREY,
)

ROW_Y = [0.645, 0.372, 0.099]
PH = 0.205

for r, lay in enumerate(LAYOUTS):
    ax = fig.add_axes([0.055, ROW_Y[r], 0.900, PH])
    ax.set_xlim(-0.6, N_BANKS + 0.6)
    ax.set_ylim(-1.55, 3.05)
    ax.axis("off")

    # which lanes hit which bank
    hits = {b: [] for b in range(N_BANKS)}
    for tid, k, m in LANES:
        hits[lay["fn"](k, m) % N_BANKS].append((tid, k))

    worst = max(len(v) for v in hits.values())

    # ---- heading ------------------------------------------------------
    ax.text(0, 2.84, lay["name"], fontsize=18, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(
        N_BANKS,
        2.86,
        lay["decl"],
        fontsize=12.5,
        color=INK_SOFT,
        ha="right",
        va="bottom",
        family="DejaVu Sans Mono",
    )

    # ---- the bank strip ------------------------------------------------
    for b in range(N_BANKS):
        n = len(hits[b])
        if n == 0:
            fc, ec = "#f4f4f4", GREY_L
        elif n == 1:
            fc, ec = GREEN_F, TEAL_D
        else:
            fc, ec = RED_F, RED
        ax.add_patch(Rectangle((b + 0.08, 1.12), 0.84, 0.74, facecolor=fc, edgecolor=ec, lw=1.2))
        ax.text(b + 0.5, 0.86, str(b), fontsize=8.6, color=GREY, ha="center", va="top")

        # the lanes stacked above the bank they hit
        for j, (tid, k) in enumerate(sorted(hits[b])):
            yy = 1.98 + j * 0.46
            ax.add_patch(
                Rectangle(
                    (b + 0.08, yy),
                    0.84,
                    0.38,
                    facecolor=BLUE if k == 0 else BLUE_F,
                    edgecolor=BLUE,
                    lw=1.0,
                )
            )
            ax.text(
                b + 0.5,
                yy + 0.19,
                str(tid),
                fontsize=8.4,
                color="#ffffff" if k == 0 else BLUE,
                ha="center",
                va="center",
                fontweight="bold",
            )

    ax.text(-0.3, 1.49, "banks", fontsize=12, color=INK_SOFT, ha="right", va="center")

    # ---- verdict -------------------------------------------------------
    col = TEAL_D if lay["ok"] else RED
    ax.text(
        0,
        0.10,
        lay["verdict"],
        fontsize=15,
        fontweight="bold",
        color=col,
        ha="left",
        va="center",
    )
    ax.text(
        0,
        -0.62,
        f"{lay['cost']}   ·   {lay['math']}",
        fontsize=12.5,
        color=GREY,
        ha="left",
        va="center",
    )

    if not lay["ok"]:
        ax.text(
            N_BANKS,
            0.10,
            "banks 16–31 are never touched; every bank 0–15 is asked for two different words",
            fontsize=12.5,
            color=RED,
            ha="right",
            va="center",
        )
    else:
        ax.text(
            N_BANKS,
            0.10,
            "one lane per bank — the store is served in a single wavefront",
            fontsize=12.5,
            color=TEAL_D,
            ha="right",
            va="center",
        )

    if r < 2:
        fig.patches.append(
            Rectangle(
                (0.055, ROW_Y[r] - 0.028),
                0.900,
                0.0009,
                transform=fig.transFigure,
                facecolor="#e8e8e8",
                edgecolor="none",
            )
        )

handles = [
    Rectangle((0, 0), 1, 1, facecolor=BLUE, edgecolor=BLUE, lw=1.0),
    Rectangle((0, 0), 1, 1, facecolor=BLUE_F, edgecolor=BLUE, lw=1.0),
    Rectangle((0, 0), 1, 1, facecolor=GREEN_F, edgecolor=TEAL_D, lw=1.2),
    Rectangle((0, 0), 1, 1, facecolor=RED_F, edgecolor=RED, lw=1.2),
]
fig.legend(
    handles,
    ["lane writing row k = 0", "lane writing row k = 4", "bank serving one word", "bank asked for two words"],
    loc="lower center",
    bbox_to_anchor=(0.5, 0.012),
    ncol=4,
    fontsize=12.5,
    handlelength=1.5,
    handleheight=1.0,
    columnspacing=3.0,
    labelcolor=INK_SOFT,
)

fig.savefig(OUT, dpi=150, bbox_inches="tight", pad_inches=0.30, facecolor=BG)
print("wrote", OUT)
