"""split-k-waves.png

Two SM-slot timelines for the 4096^3 GEMM at a 128x128 CTA tile:

  before  1,024 CTAs over 80 slots = 12.8 waves, which the machine runs as 13
          rounds; the last one fills 64 of 80 slots and still takes a full T.
  after   the 960 tiles that tile the machine exactly are left alone, and the
          64 leftovers are cut 5 ways along K: 320 short CTAs, exactly 4 full
          rounds of 80, each a fifth as long.

Below, the arithmetic that forces the split factor to be 5.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from _style import (
    BG,
    GREY,
    GREY_L,
    INK,
    INK_SOFT,
    ORANGE,
    RED,
    RED_F,
    TEAL,
    TEAL_D,
    GREEN_F,
    use_style,
)

use_style()

OUT = Path(__file__).resolve().parents[2] / "src/content/posts/split-k-waves.png"

SLOTS = 80
TILES = 1024
FULL = TILES // SLOTS          # 12 whole rounds
LEFT = TILES - FULL * SLOTS    # 64 leftover tiles
SPLIT = 5
T_MAX = 16.4

fig = plt.figure(figsize=(16.8, 11.4), dpi=150)

fig.text(
    0.5,
    0.973,
    "The machine runs whole waves, so 12.8 of them cost 13",
    ha="center",
    va="center",
    fontsize=27,
    fontweight="bold",
)
fig.text(
    0.5,
    0.943,
    "1,024 CTAs over 80 slots (40 SMs × 2 CTAs).  Every CTA walks the full K, so they all take the same time T and finish together.",
    ha="center",
    va="center",
    fontsize=14,
    color=GREY,
)


def setup(ax, title, sub):
    ax.set_xlim(-0.05, T_MAX)
    ax.set_ylim(-20, SLOTS + 8)
    ax.axis("off")
    ax.text(-0.05, SLOTS + 26, title, fontsize=19, fontweight="bold", color=INK, ha="left", va="bottom")
    ax.text(-0.05, SLOTS + 12, sub, fontsize=12.5, color=GREY, ha="left", va="bottom")
    # slot axis
    ax.plot([-0.05, -0.05], [0, SLOTS], color=GREY_L, lw=1.4)
    for v, lab in [(0, "0"), (64, "64"), (SLOTS, "80")]:
        ax.plot([-0.18, -0.05], [v, v], color=GREY_L, lw=1.4)
        ax.text(-0.26, v, lab, fontsize=10.5, color=INK_SOFT, ha="right", va="center")
    ax.text(-0.95, SLOTS / 2, "SM slots", fontsize=12.5, color=INK_SOFT, ha="center",
            va="center", rotation=90)


def round_box(ax, x, w, filled, label=None, hatch_idle=True):
    ax.add_patch(Rectangle((x, 0), w, filled, facecolor=TEAL, edgecolor=TEAL_D, lw=1.1, zorder=3))
    if filled < SLOTS and hatch_idle:
        ax.add_patch(
            Rectangle(
                (x, filled),
                w,
                SLOTS - filled,
                facecolor=RED_F,
                edgecolor=RED,
                lw=1.1,
                hatch="//",
                zorder=3,
            )
        )
    if label:
        ax.text(x + w / 2, -7, label, fontsize=11, color=INK_SOFT, ha="center", va="center")


# ============================================================ before
ax = fig.add_axes([0.075, 0.620, 0.890, 0.250])
setup(
    ax,
    "as launched  —  1,024 CTAs",
    "12 rounds of 80, then a thirteenth round of 64 that still takes a full T",
)

for r in range(FULL):
    round_box(ax, r, 0.94, SLOTS)
round_box(ax, FULL, 0.94, LEFT)

ax.annotate(
    "16 of the 80 slots\nsit idle for the whole round",
    xy=(FULL + 0.94, (LEFT + SLOTS) / 2),
    xytext=(FULL + 1.12, (LEFT + SLOTS) / 2 + 4),
    fontsize=12,
    fontweight="bold",
    color=RED,
    ha="left",
    va="center",
    linespacing=1.4,
    arrowprops=dict(arrowstyle="->", color=RED, lw=1.4),
)
ax.text(FULL / 2, -7, "rounds 1 – 12   ·   80 CTAs each   ·   960 tiles", fontsize=12,
        color=INK_SOFT, ha="center", va="center")
ax.text(FULL + 0.47, -7, "round 13\n64 tiles", fontsize=11, color=RED, ha="center",
        va="center", linespacing=1.3)

ax.plot([0, FULL + 0.94], [-15, -15], color=INK_SOFT, lw=1.4)
for xx in (0, FULL + 0.94):
    ax.plot([xx, xx], [-17.5, -12.5], color=INK_SOFT, lw=1.4)
ax.text((FULL + 0.94) / 2, -19.5, "elapsed  13.0 × T   for  12.8 × T  of work   →   1.54% of the run wasted",
        fontsize=13.5, fontweight="bold", color=RED, ha="center", va="top")

# ============================================================ after
ax = fig.add_axes([0.075, 0.262, 0.890, 0.250])
setup(
    ax,
    "with split-K  —  960 whole CTAs + 320 short ones",
    "the 64 leftover tiles are each cut 5 ways along K, so their CTAs run a fifth as long",
)

for r in range(FULL):
    round_box(ax, r, 0.94, SLOTS)

sw = 0.94 / SPLIT
for j in range(4):
    x = FULL + j * (sw + 0.035)
    ax.add_patch(Rectangle((x, 0), sw, SLOTS, facecolor=TEAL, edgecolor=TEAL_D, lw=1.1, zorder=3))
    ax.add_patch(Rectangle((x, 0), sw, SLOTS, facecolor="none", edgecolor=ORANGE, lw=1.6,
                           ls=(0, (2.5, 1.8)), zorder=4))

ax.text(FULL / 2, -7, "rounds 1 – 12   ·   unchanged", fontsize=12, color=INK_SOFT,
        ha="center", va="center")
ax.annotate(
    "4 full rounds of 80,\neach T / 5 long  —  no slot idle",
    xy=(FULL + 0.42, 40),
    xytext=(FULL + 1.35, 52),
    fontsize=12.5,
    fontweight="bold",
    color=TEAL_D,
    ha="left",
    va="center",
    linespacing=1.4,
    arrowprops=dict(arrowstyle="->", color=TEAL_D, lw=1.5),
)
ax.annotate(
    "and every one of these ends in an\natomicAdd into C instead of a vector store",
    xy=(FULL + 0.42, 8),
    xytext=(FULL + 1.35, 14),
    fontsize=12,
    color=ORANGE,
    ha="left",
    va="center",
    linespacing=1.4,
    arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4),
)

ax.plot([0, FULL + 0.94], [-15, -15], color=INK_SOFT, lw=1.4)
for xx in (0, FULL + 0.94):
    ax.plot([xx, xx], [-17.5, -12.5], color=INK_SOFT, lw=1.4)
ax.text((FULL + 0.94) / 2, -19.5, "elapsed  12.8 × T   for  12.8 × T  of work   →   the quantization is gone",
        fontsize=13.5, fontweight="bold", color=TEAL_D, ha="center", va="top")

# ============================================= why the split factor is 5
axS = fig.add_axes([0.075, 0.035, 0.890, 0.135])
axS.axis("off")
axS.set_xlim(0, 100)
axS.set_ylim(0, 10)

axS.text(0, 9.4, "why the split factor is 5, and not 4 or 6", fontsize=17,
         fontweight="bold", color=INK, ha="left", va="top")
axS.text(0, 6.6,
         "the split CTAs have to fill whole waves, so left × S must be a multiple of slots",
         fontsize=12.5, color=GREY, ha="left", va="top")

for i, s in enumerate([2, 3, 4, 5]):
    n = LEFT * s
    ok = n % SLOTS == 0
    x = 0.5 + i * 13.6
    axS.add_patch(Rectangle((x, 1.0), 12.6, 3.4,
                            facecolor=GREEN_F if ok else "#f4f4f4",
                            edgecolor=TEAL_D if ok else GREY_L, lw=1.6 if ok else 1.0))
    axS.text(x + 6.3, 3.42, f"S = {s}", fontsize=13.5, fontweight="bold",
             color=TEAL_D if ok else INK_SOFT, ha="center", va="center")
    axS.text(x + 6.3, 1.95, f"{LEFT}×{s} = {n}   →   {n / SLOTS:g} waves",
             fontsize=11.5, color=TEAL_D if ok else GREY, ha="center", va="center")

axS.text(57.5, 5.2, "S  =  slots / gcd(slots, left)  =  80 / gcd(80, 64)  =  80 / 16  =  5",
         fontsize=15, fontweight="bold", color=INK, ha="left", va="center")
axS.text(57.5, 2.5,
         "grid  =  960 + 64 × 5  =  1,280 CTAs  =  exactly 16 × 80",
         fontsize=13, color=GREY, ha="left", va="center")

fig.savefig(OUT, dpi=150, bbox_inches="tight", pad_inches=0.30, facecolor=BG)
print("wrote", OUT)
