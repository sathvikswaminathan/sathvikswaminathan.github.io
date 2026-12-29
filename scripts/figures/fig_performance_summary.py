"""performance-summary.png

The final scoreboard: throughput of every kernel in the post, in the order
they were built, against the cuBLAS baseline. Clock locked at 900 MHz.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt

from _style import (
    BG,
    GREY,
    GREY_L,
    INK,
    INK_SOFT,
    ORANGE,
    RED_M,
    TEAL_D,
    TEAL_M,
    despine,
    use_style,
)

use_style()

OUT = Path(__file__).resolve().parents[2] / "src/content/posts/performance-summary.png"

CUBLAS = 4.44

# (label, TFLOP/s, bar colour) — same order and numbers as the summary table.
KERNELS = [
    ("inner\nproduct", 0.45, RED_M),
    ("register &\nblock tiling", 3.01, ORANGE),
    ("A\ntranspose", 2.99, ORANGE),
    ("+ padding", 3.05, ORANGE),
    ("+ conflict-\nfree B", 3.85, TEAL_M),
    ("warp\ntiling", 3.69, TEAL_M),
    ("+ SMEM double\nbuffering", 4.27, TEAL_M),
    ("+ pairs\nlayout", 4.39, TEAL_M),
    ("+ pointer\narithmetic", 4.43, TEAL_M),
    ("+ split-K", 4.45, TEAL_D),
    ("cuBLAS", CUBLAS, GREY_L),
]

fig, ax = plt.subplots(figsize=(15.0, 7.6), dpi=150)
fig.subplots_adjust(left=0.062, right=0.985, top=0.878, bottom=0.205)

fig.text(
    0.5,
    0.935,
    "Tesla T4 at 0.90 GHz, 4096³ FP32 GEMM — from 10% of cuBLAS to just past it",
    ha="center",
    va="center",
    fontsize=14,
    color=GREY,
)

xs = range(len(KERNELS))
bars = ax.bar(
    xs,
    [k[1] for k in KERNELS],
    width=0.68,
    color=[k[2] for k in KERNELS],
    edgecolor="none",
    zorder=3,
)

# cuBLAS reference line, drawn under the bars' labels
ax.axhline(CUBLAS, color=GREY, ls=(0, (6, 4)), lw=1.8, zorder=2)
ax.text(
    -0.60,
    CUBLAS + 0.09,
    "cuBLAS",
    fontsize=12,
    fontweight="bold",
    color=GREY,
    ha="left",
    va="bottom",
)

for x, (name, tf, _) in zip(xs, KERNELS):
    final = name == "+ split-K"
    ax.text(
        x,
        tf + 0.08,
        f"{tf:.2f}",
        ha="center",
        va="bottom",
        fontsize=13.5 if final else 12.5,
        fontweight="bold" if final else "normal",
        color=TEAL_D if final else INK,
        zorder=4,
    )
    ax.text(
        x,
        -0.72,
        # One decimal, not zero: at .0f both the pointer kernel (99.77%) and
        # split-K (100.22%) print as "100%", which hides the only thing that
        # separates them — split-K is the one that actually passes cuBLAS.
        f"{tf / CUBLAS * 100:.1f}%",
        ha="center",
        va="top",
        fontsize=11,
        color=TEAL_D if final else INK_SOFT,
        fontweight="bold" if final else "normal",
        clip_on=False,
    )

despine(ax)
ax.set_xticks(list(xs))
ax.set_xticklabels([k[0] for k in KERNELS], fontsize=12, linespacing=1.3)
ax.tick_params(axis="x", length=0, pad=10)
ax.set_xlim(-0.72, len(KERNELS) - 0.28)
ax.set_ylim(0, 5.0)
ax.set_yticks([0, 1, 2, 3, 4, 5])
ax.set_ylabel("throughput  (TFLOP/s)", fontsize=13.5)
ax.grid(axis="y", color=GREY_L, lw=0.7, alpha=0.45, zorder=0)
ax.set_axisbelow(True)

fig.text(
    0.5,
    0.026,
    "Percentages are of cuBLAS. With free-running clocks the final kernel reaches 6.74 TFLOP/s at a sustained 1370 MHz, "
    "against cuBLAS at 6.05 TFLOP/s and 1230 MHz.",
    ha="center",
    va="center",
    fontsize=12,
    color=GREY,
    style="italic",
)

fig.savefig(OUT, dpi=150, bbox_inches="tight", pad_inches=0.28, facecolor=BG)
print("wrote", OUT)
