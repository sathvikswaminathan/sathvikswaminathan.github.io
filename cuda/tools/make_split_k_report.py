#!/usr/bin/env python3
"""Render the split-K / wave-quantization walkthrough to PDF.

    pip install reportlab
    python3 tools/make_split_k_report.py

Covers kernels/09_double_buffer_ptr.cu, kernels/10_double_buffer_balanced.cu and
kernels/99_cublas.cu, backed by the Nsight Compute tables in reports/.
Writes split_k_explained.pdf next to the other walkthroughs.
"""
import html
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table,
                                TableStyle, XPreformatted)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "split_k_explained.pdf")

INK = colors.HexColor("#1a1a1a")
ACCENT = colors.HexColor("#8a2a12")
RULE = colors.HexColor("#c9c2b6")
CODEBG = colors.HexColor("#f4f2ed")
NOTEBG = colors.HexColor("#f0f4f6")
WARNBG = colors.HexColor("#f7f0e8")

ss = getSampleStyleSheet()

H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="Helvetica-Bold",
                    fontSize=15, leading=19, spaceBefore=20, spaceAfter=7,
                    textColor=ACCENT)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold",
                    fontSize=10.8, leading=14, spaceBefore=14, spaceAfter=5,
                    textColor=INK)
BODY = ParagraphStyle("BODY", parent=ss["BodyText"], fontName="Times-Roman",
                      fontSize=10.3, leading=14.6, spaceAfter=7,
                      alignment=TA_JUSTIFY, textColor=INK)
BULLET = ParagraphStyle("BULLET", parent=BODY, leftIndent=16, bulletIndent=5,
                        spaceAfter=4)
CODE = ParagraphStyle("CODE", parent=ss["Code"], fontName="Courier",
                      fontSize=7.4, leading=9.3, textColor=INK)
SMALL = ParagraphStyle("SMALL", parent=BODY, fontSize=9.1, leading=12.6)
TITLE = ParagraphStyle("TITLE", parent=ss["Title"], fontName="Helvetica-Bold",
                       fontSize=22, leading=26, textColor=INK, spaceAfter=4)
SUB = ParagraphStyle("SUB", parent=ss["Title"], fontName="Helvetica",
                     fontSize=11.5, leading=15, textColor=ACCENT, spaceAfter=18)

story = []


def h1(t):
    story.append(Paragraph(t, H1))


def h2(t):
    story.append(Paragraph(t, H2))


def p(t):
    story.append(Paragraph(t, BODY))


def small(t):
    story.append(Paragraph(t, SMALL))


def bullets(items):
    for it in items:
        story.append(Paragraph(it, BULLET, bulletText="•"))
    story.append(Spacer(1, 5))


def code(text):
    txt = html.escape(text.strip("\n").rstrip())
    block = Table([[XPreformatted(txt, CODE)]], colWidths=[6.9 * inch])
    block.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CODEBG),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(block)
    story.append(Spacer(1, 7))


def note(text, bg=NOTEBG):
    inner = Paragraph(text, SMALL)
    block = Table([[inner]], colWidths=[6.9 * inch])
    block.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 2.2, ACCENT),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(block)
    story.append(Spacer(1, 8))


def caveat(text):
    note(text, bg=WARNBG)


def table(rows, widths, align_right=()):
    t = Table([[Paragraph(c, SMALL) for c in r] for r in rows],
              colWidths=[w * inch for w in widths], repeatRows=1)
    st = [
        ("BACKGROUND", (0, 0), (-1, 0), CODEBG),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]
    for c in align_right:
        st.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 9))


C = "<font face='Courier'>%s</font>"


def c_(s):
    return C % html.escape(s)


# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
story.append(Spacer(1, 0.55 * inch))
story.append(Paragraph("The Last Wave", TITLE))
story.append(Paragraph(
    "Wave quantization, split-K, and a line-by-line reading of "
    "<font face='Courier'>kernels/10_double_buffer_balanced.cu</font>",
    SUB))

p("Three kernels compute the same 4096&#179; SGEMM and issue the <i>same "
  "68,719,476,736 FFMA instructions</i> &mdash; the profiler confirms that "
  "number to the digit for all three. They finish within <b>0.54% of each "
  "other</b>. At that margin the arithmetic is no longer the story; what "
  "separates them is how completely they keep 40 streaming multiprocessors "
  "busy from the first cycle to the last.")

table([
    ["kernel", "blocks", "threads<br/>/block", "waves",
     "tail<br/>waste", "cycles", "TFLOP/s"],
    ["<font face='Courier'>09_double_buffer_ptr</font>",
     "1,024", "256", "12.80", "1.54%", "27,905,802", "4.43"],
    ["<font face='Courier'>10_double_buffer_balanced</font>",
     "1,280", "256", "<b>16.00</b>", "<b>0.00%</b>",
     "<b>27,757,279</b>", "<b>4.45</b>"],
    ["<font face='Courier'>99_cublas</font><br/>"
     "(<font face='Courier'>volta_sgemm_128x64_nn</font>)",
     "2,048", "128", "12.80", "1.54%", "27,849,700", "4.44"],
], [2.0, 0.7, 0.62, 0.6, 0.62, 1.15, 0.65], align_right=(1, 2, 3, 4, 5, 6))

p("The middle row is the subject of this document. It does the same work as "
  "the first, in 1,280 blocks instead of 1,024, and comes out <b>148,523 "
  "cycles</b> ahead &mdash; 0.53%. That is the entire payoff of <b>split-K</b>, "
  "and the number is small for a reason this document will make precise: the "
  "technique recovers 1.54% of lost time and spends about 1.01% of it paying "
  "for itself.")

table([
    ["§", "Part", "Contents"],
    ["1–2", "<b>The problem</b>",
     "What a wave is; the occupancy arithmetic that produces 12.8 of them; why "
     "a fractional wave costs a whole one"],
    ["3–4", "<b>The idea</b>",
     "Splitting the leftover tiles along <i>K</i>; why the split factor is "
     "exactly 5 and not 4 or 6"],
    ["<b>5</b>", "<b>The code</b>",
     "<b>Nine subsections following "
     "<font face='Courier'>10_double_buffer_balanced.cu</font> in source "
     "order, from <font face='Courier'>make_plan</font> to the "
     "<font face='Courier'>cudaMemset</font> in "
     "<font face='Courier'>launch</font>. This is the main body.</b>"],
    ["6–7", "<b>What it costs</b>",
     "Every counter that moved, and the cycle budget that explains why 1.54% "
     "of theory becomes 0.53% of practice"],
    ["8–9", "<b>Reference</b>",
     "How cuBLAS handles the same tail; what this analysis does and does not "
     "establish; how to reproduce every number"],
], [0.45, 1.35, 5.1])

note("<b>Scope.</b> Every number is from the Nsight Compute tables in "
     "<font face='Courier'>reports/</font> "
     "(<font face='Courier'>double_buffer_ptr</font>, "
     "<font face='Courier'>double_buffer_balanced</font>, "
     "<font face='Courier'>cublas</font>). Hardware is the Turing T4 "
     "(<font face='Courier'>sm_75</font>): 40 SMs, 64 FP32 lanes each, 64 KB "
     "shared memory per SM, 65,536 registers per SM. All three were profiled "
     "at the same <b>0.90 GHz</b> SM clock "
     "(<font face='Courier'>gpc__cycles_elapsed.avg.per_second</font> reads "
     "899,998 kHz for each), so cycle counts are directly comparable.")

caveat("<b>Two caveats up front.</b> (1) The profile of "
       "<font face='Courier'>09_double_buffer_ptr</font> in "
       "<font face='Courier'>reports/</font> is of "
       "<font face='Courier'>kernel&lt;2, 4096&gt;</font> &mdash; a variant "
       "templated on <i>N</i> &mdash; which is <b>not what the current source "
       "tree compiles</b>. Its FMA-pipe count, 2,147,508,224, sits at the "
       "pure-FFMA floor; the in-tree version does not. This matters for "
       "§7 but not for the wave arithmetic, which depends only on the "
       "grid shape. (2) Durations come from a single profiled launch each. A "
       "0.5% spread is at the edge of what that resolves, which is why this "
       "document leans on "
       "<font face='Courier'>sm__cycles_elapsed.avg</font> and on structural "
       "counters (grid size, waves) rather than on wall-clock.")

# ---------------------------------------------------------------------------
story.append(PageBreak())
h1("Part I — The problem")
h1("1. What a wave is")

p("A CUDA kernel launch is a bag of thread blocks. The GPU does not run them "
  "all at once; it runs as many as fit, and starts a new one each time a slot "
  "frees. So the first question for any launch is <b>how many blocks fit on "
  "the machine simultaneously</b>, and the answer comes from four budgets, of "
  "which the smallest binds.")

p("For <font face='Courier'>09_double_buffer_ptr</font> the profiler reports "
  "all four:")

code("""
launch__occupancy_limit_registers     2     <-- the binding constraint
launch__occupancy_limit_shared_mem    3
launch__occupancy_limit_warps         4
launch__occupancy_limit_blocks       16
                                      -
blocks resident per SM                2
""")

p("Registers bind. The kernel asks for 124 per thread &times; 256 threads = "
  "31,744 per block, and an SM has 65,536 &mdash; room for two. Shared memory "
  "would have allowed three (16,640 B each against 64 KB), and the warp "
  "budget four, but the smallest number wins.")

note("<b>A wave is one full set of resident blocks: 40 SMs &times; 2 blocks "
     "= 80 blocks.</b> That is the unit the machine actually executes in. "
     "Everything in this document is arithmetic about how many waves a launch "
     "decomposes into, and whether the last one is full.")

h2("1.1  Why blocks behave like waves even though nothing synchronises them")

p("Nothing in the hardware enforces lockstep. Blocks are dispatched "
  "independently and a finished block is replaced immediately. But when every "
  "block does <i>the same amount of work</i> &mdash; as it does here, 512 "
  "<i>k</i>-steps each &mdash; they all take the same time <i>T</i>, so they "
  "finish together and the next 80 start together. Equal-length blocks "
  "<i>produce</i> wave behaviour even though the scheduler never imposes it.")

p("That is the detail split-K exploits. The waves are an emergent property of "
  "blocks being the same length &mdash; so making some blocks <i>shorter</i> "
  "is a lever on the schedule, not a violation of it.")

# ---------------------------------------------------------------------------
h1("2. The quantization: 12.8 waves on a machine that only runs whole ones")

p("The tiling fixes the block count. A 128&times;128 CTA tile over a "
  "4096&times;4096 output is a 32&times;32 grid:")

code("""
  tiles  = (M / BM) x (N / BN)  =  (4096 / 128) x (4096 / 128)  =  32 x 32  =  1024
  slots  = SMs x blocks per SM  =  40 x 2                                   =   80

  waves  = 1024 / 80  =  12.8
""")

p("The profiler agrees: "
  "<font face='Courier'>launch__waves_per_multiprocessor = 12.80</font> and "
  "<font face='Courier'>launch__grid_size = 1024</font>. Twelve point eight "
  "waves. The machine runs whole ones.")

code("""
  round  1 .. 12   80 blocks each   =  960 tiles     all 80 slots busy
  round     13     64 blocks        =   64 tiles     64 slots busy, 16 IDLE
                                      ----
                                      1024

  elapsed time = 13 x T        work done = 12.8 x 80 x T / 80
  -------------------------------------------------------------------
  waste = (13 - 12.8) / 13 = 0.2 / 13 = 1.54%
""")

p("The thirteenth round takes just as long as the first twelve. It has to: "
  "the 64 blocks in it each do the full <i>K</i> reduction, so the round ends "
  "when the slowest of them ends, and sixteen of the machine's eighty slots "
  "sit idle for the whole duration. The profiler computes exactly this and "
  "calls it <font face='Courier'>tail-wave waste = 1.54%</font>.")

note("<b>This is <i>quantization</i>, not inefficiency.</b> No instruction is "
     "wasted, no memory is re-read, every FFMA is necessary. The loss is "
     "purely that 1024 does not divide by 80. Change the matrix to 5120&#179; "
     "(1,600 tiles = exactly 20 waves) and the problem vanishes without "
     "touching a line of code &mdash; which is also why benchmarking at one "
     "size can flatter or punish a kernel for reasons that have nothing to do "
     "with the kernel.")

h2("2.1  Why the usual fixes do not apply")

bullets([
    "<b>Smaller tiles</b> would give more, smaller blocks and a finer "
    "quantum. A 64&times;128 tile gives 2,048 blocks, 25.6 waves &mdash; the "
    "same 0.6 fractional part, and each block now does half the arithmetic "
    "per byte loaded. The autotune sweep in "
    "<font face='Courier'>reports/autotune.4096.log</font> is what settled on "
    "128&times;128 in the first place.",

    "<b>More blocks per SM</b> would widen the wave. Registers bind at 2, and "
    "the kernel already runs "
    "<font face='Courier'>__launch_bounds__(256, 2)</font> to hold the "
    "allocator at 128 registers; forcing 3 blocks/SM means 85 registers per "
    "thread, and the 64 accumulators alone need more than that.",

    "<b>Persistent blocks</b> &mdash; launch exactly 80 and loop over tiles "
    "inside the kernel &mdash; removes the quantum entirely, but turns every "
    "tile transition into a software loop with its own prologue and makes the "
    "<i>k</i>-loop bounds runtime values. It is the heavier rewrite; split-K "
    "is the targeted one.",
])

p("Split-K attacks the one degree of freedom the others leave alone: it does "
  "not change how many tiles there are, or how big they are, or how many fit. "
  "It changes <b>how long the leftover blocks take</b>.")

# ---------------------------------------------------------------------------
story.append(PageBreak())
h1("Part II — The idea")
h1("3. Split-K: cut the leftovers along the reduction")

p("Every output tile of <i>C</i> is a sum over <i>K</i>:")

code("""
  C[tile] = sum over k = 0 .. 4095  of  A[tile_row][k] * B[k][tile_col]
""")

p("A sum can be computed in pieces and added up. Cut the range of <i>k</i> "
  "into five, give each piece to its own block, and have the five blocks "
  "<i>add</i> their partial sums into the same tile of <i>C</i>:")

code("""
  block P0 :  k =    0 ..  101      \\
  block P1 :  k =  102 ..  203       |
  block P2 :  k =  204 ..  306       >--  all five atomicAdd into C[tile]
  block P3 :  k =  307 ..  408       |
  block P4 :  k =  409 ..  511      /
             (in units of k-steps; one step is BK = 8 columns of k)
""")

p("Each of those blocks does one fifth of the work, so it takes one fifth of "
  "the time. The same total arithmetic happens &mdash; the FFMA count is "
  "unchanged, and the profiler confirms it: 68,719,476,736 for both kernels "
  "&mdash; but it is now spread over five short blocks instead of one long "
  "one.")

h2("3.1  Why that fixes the tail")

p("Apply it only to the 64 leftover tiles. The 960 tiles that already form "
  "twelve whole waves are left exactly as they were.")

code("""
  BEFORE                                  AFTER

  960 whole tiles  -> 12 rounds x T       960 whole tiles  -> 12 rounds x T
   64 whole tiles  ->  1 round  x T        64 tiles x 5    -> 320 blocks
                       (16 slots idle)                      -> 4 rounds x T/5
                                                              (0 slots idle)

  total: 13.0 T                           total: 12 + 4/5 = 12.8 T
""")

p("Four full rounds of eighty blocks, each round one fifth as long as a "
  "normal one. <b>12.8 T of time for 12.8 T of work.</b> No slot is ever "
  "idle, and the quantization loss is gone &mdash; the profiler now reports "
  "<font face='Courier'>tail-wave waste = 0.00%</font>.")

note("<b>Read the “16.00 waves” in the table correctly.</b> The "
     "profiler counts <i>blocks</i>, not time: 1,280 blocks / 80 slots = 16.0 "
     "waves, and it reports zero waste because 1,280 divides by 80 exactly. "
     "Twelve of those waves are full-length and four are one-fifth length, so "
     "the <i>duration</i> is still 12.8 wave-equivalents. The metric going "
     "from 12.80 to 16.00 looks like a regression and is the opposite: it is "
     "the statement that every wave is now complete.")

# ---------------------------------------------------------------------------
h1("4. Why the split factor is exactly 5")

p("Five is not a tuning constant. It is forced, and "
  "<font face='Courier'>make_plan</font> derives it.")

p("The requirement is that the split blocks fill whole waves. With "
  "<font face='Courier'>left</font> = 64 leftover tiles and "
  "<font face='Courier'>split</font> pieces each, the block count is "
  "<font face='Courier'>left &times; split</font>, and that must be a "
  "multiple of <font face='Courier'>slots</font> = 80:")

code("""
  find the smallest split >= 2  such that  (left x split) mod slots == 0

      64 x 2 = 128    128 / 80 = 1.6     no
      64 x 3 = 192    192 / 80 = 2.4     no
      64 x 4 = 256    256 / 80 = 3.2     no
      64 x 5 = 320    320 / 80 = 4.0     YES
""")

p("The closed form is a gcd. Writing <i>g</i> = gcd(slots, left), the "
  "smallest such multiplier is <font face='Courier'>slots / g</font>:")

code("""
  g      = gcd(80, 64) = 16
  split  = slots / g   = 80 / 16 = 5
  blocks = left x split = 64 x 5 = 320 = 4 x 80     exactly four waves
""")

p("Smaller would not fill whole waves and would leave a tail again; larger "
  "would fill them too, but at the cost of more blocks, more prologues and "
  "more atomics for no further gain. Five is the cheapest value that works.")

h2("4.1  The guard: pieces that are too short")

p("There is a floor on how finely the reduction may be cut, because every "
  "split block pays fixed costs no matter how little work it does &mdash; a "
  "prologue load that nothing hides, and a 64-element atomic epilogue. "
  "<font face='Courier'>make_plan</font> caps the split so no piece is shorter "
  "than 32 <i>k</i>-steps:")

code("""
  constexpr int MIN_STEPS = 32;
  ...
  if (split > steps / MIN_STEPS) split = steps / MIN_STEPS;
  if (split < 2) return {n_tiles, 1, n_tiles};      // not worth it; no split-K

  at 4096^3:   steps = K / BK = 512,  512 / 32 = 16   ->  cap is 16
               derived split  = 5     ->  5 <= 16, the cap does not bind
""")

p("At this size the cap is slack. It exists for small-<i>K</i> cases: at "
  "<i>K</i> = 256 the cap is 1, <font face='Courier'>split</font> falls below "
  "2, and the function returns the unsplit plan &mdash; the kernel degrades "
  "to <font face='Courier'>09</font>'s behaviour rather than splitting into "
  "pieces too short to be worth their own overhead.")

# ---------------------------------------------------------------------------
story.append(PageBreak())
h1("Part III — The code, top to bottom")

p("What follows walks "
  "<font face='Courier'>10_double_buffer_balanced.cu</font> in source order. "
  "Everything inside the main loop &mdash; the lane layout, the "
  "<font face='Courier'>Tile</font> struct, the pointer bumps, "
  "<font face='Courier'>load_tile</font>, "
  "<font face='Courier'>store_tile</font>, "
  "<font face='Courier'>compute_tile</font> &mdash; is identical to "
  "<font face='Courier'>09</font> and is not repeated here. Split-K touches "
  "only the four things below: <b>which work a block gets, where its pointers "
  "start, how many iterations it runs, and how it writes its answer.</b>")

h1("5.1  <font face='Courier'>make_plan</font> — the host-side decision")

code("""
struct Plan {
  int n_full;  // tiles computed whole
  int split;   // blocks per leftover tile
  int blocks;  // total blocks to launch
};

inline Plan make_plan(int n_tiles, int slots, int steps) {
  constexpr int MIN_STEPS = 32;
  const int n_full = n_tiles / slots * slots;
  const int left = n_tiles - n_full;
  if (left == 0) return {n_tiles, 1, n_tiles};
  int a = slots, g = left;  // gcd
  while (a % g) { const int t = a % g; a = g; g = t; }
  int split = slots / g;
  if (split > steps / MIN_STEPS) split = steps / MIN_STEPS;
  if (split < 2) return {n_tiles, 1, n_tiles};
  return {n_full, split, n_full + left * split};
}
""")

p("Line by line, at 4096&#179;:")

table([
    ["expression", "value", "meaning"],
    ["<font face='Courier'>n_tiles / slots * slots</font>",
     "1024 / 80 * 80 = <b>960</b>",
     "Integer division truncates, so this rounds the tile count <i>down</i> to "
     "a whole number of waves. These tiles need no help."],
    ["<font face='Courier'>left = n_tiles - n_full</font>", "<b>64</b>",
     "The remainder &mdash; the tiles that would form the partial thirteenth "
     "wave."],
    ["<font face='Courier'>if (left == 0)</font>", "not taken",
     "Early out when the grid already tiles the machine exactly. Returns "
     "<font face='Courier'>split = 1</font>, which makes every block a whole "
     "block and the kernel byte-for-byte equivalent to 09."],
    ["<font face='Courier'>while (a % g)</font>",
     "gcd(80, 64) = <b>16</b>",
     "Euclid. Three iterations: (80,64) &rarr; (64,16) &rarr; remainder 0."],
    ["<font face='Courier'>split = slots / g</font>", "80 / 16 = <b>5</b>",
     "The smallest multiplier that makes <font face='Courier'>left &times; "
     "split</font> a multiple of <font face='Courier'>slots</font> (&sect;4)."],
    ["<font face='Courier'>steps / MIN_STEPS</font>", "512 / 32 = 16",
     "The cap. 5 &le; 16, so it does not bind here."],
    ["<font face='Courier'>n_full + left * split</font>",
     "960 + 320 = <b>1280</b>",
     "The grid. Matches <font face='Courier'>launch__grid_size = 1,280</font> "
     "in the profile."],
], [1.9, 1.5, 3.5])

note("<b>The plan is computed on the host, once per launch.</b> None of this "
     "arithmetic &mdash; the gcd loop included &mdash; costs the GPU anything. "
     "What the GPU pays for is only the <i>consequence</i>: a block now has to "
     "work out which tile and which slice of <i>K</i> it owns, and that is "
     "&sect;5.3.")

h1("5.2  <font face='Courier'>launch</font> — asking the driver how big "
   "the machine is")

code("""
void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  int dev = 0, sms = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);

  const int gn = N / BN;
  const int n_tiles = (M / BM) * gn;
  const Plan p = make_plan(n_tiles, 2 * sms, K / BK);
""")

p("<font face='Courier'>cudaDevAttrMultiProcessorCount</font> returns 40 on "
  "the T4, and <font face='Courier'>2 * sms</font> is the slot count &mdash; "
  "the <font face='Courier'>2</font> being the "
  "<font face='Courier'>__launch_bounds__(256, 2)</font> occupancy the kernel "
  "is built for. The plan is therefore <b>recomputed for whatever GPU it runs "
  "on</b>: on a 108-SM A100 the slot count is 216, gcd(216, 1024 mod 216) "
  "changes, and the split factor comes out different. Hard-coding 5 would "
  "have tied the kernel to one card.")

caveat("<b>The <font face='Courier'>2</font> is a duplicated assumption.</b> "
       "It appears in <font face='Courier'>__launch_bounds__(256, 2)</font> "
       "and again here as <font face='Courier'>2 * sms</font>, with nothing "
       "tying them together. If the register allocator ever delivered 1 or 3 "
       "blocks per SM &mdash; which "
       "<font face='Courier'>launch__occupancy_limit_registers</font> is the "
       "counter to watch &mdash; the plan would be built on a slot count the "
       "hardware is not providing, and the split blocks would stop filling "
       "whole waves. The profile confirms 2 today "
       "(<font face='Courier'>128 registers/thread, 2 blocks/SM</font>).")

h1("5.3  Which tile, and which slice of <i>K</i>")

code("""
  const int tid = threadIdx.x;
  const int block = blockIdx.x;
  const bool whole = block < n_full;
  const int tile  = whole ? block : n_full + (block - n_full) / split;
  const int part  = whole ? 0 : (block - n_full) % split;
  const int parts = whole ? 1 : split;
""")

p("This is the whole dispatch, and it is branchless in the sense that "
  "matters: <font face='Courier'>whole</font> is uniform across a block, so "
  "there is no divergence within a warp.")

code("""
  blocks     0 ..  959   whole = true    tile = block          part = 0   parts = 1
  blocks   960 .. 1279   whole = false   tile = 960 + (b-960)/5
                                         part = (b-960) % 5    parts = 5

  e.g. block 1000:   (1000-960) = 40     tile = 960 + 40/5 = 968
                                         part = 40 % 5     = 0
       block 1003:   (1003-960) = 43     tile = 960 + 43/5 = 968
                                         part = 43 % 5     = 3
""")

p("So the 320 split blocks come in consecutive runs of five, and each run of "
  "five shares one tile and covers the five slices of <i>K</i>. A whole block "
  "sets <font face='Courier'>part = 0, parts = 1</font>, which makes every "
  "formula below collapse to “all of <i>K</i>” &mdash; one code path "
  "serves both cases.")

code("""
  const int steps_total = K / BK;
  const int first = (int)((long long)part       * steps_total / parts);
  const int last  = (int)((long long)(part + 1) * steps_total / parts);
""")

p("The <i>k</i>-range, in units of <i>k</i>-steps rather than elements. "
  "Multiplying before dividing is what keeps the pieces balanced and the "
  "coverage exact:")

code("""
  part 0:  first =   0 * 512 / 5 =   0    last = 1 * 512 / 5 = 102   (102 steps)
  part 1:  first =   1 * 512 / 5 = 102    last = 2 * 512 / 5 = 204   (102 steps)
  part 2:  first = 204                    last = 307                 (103 steps)
  part 3:  first = 307                    last = 409                 (102 steps)
  part 4:  first = 409                    last = 512                 (103 steps)
                                                 ---
                                     every step in 0..511 covered exactly once
""")

p("512 does not divide by 5, so two pieces get 103 steps and three get 102. "
  "The construction guarantees that <font face='Courier'>last</font> of one "
  "part equals <font face='Courier'>first</font> of the next, so no "
  "<i>k</i>-step is dropped or double-counted &mdash; and the imbalance is one "
  "step in a hundred, under 1%.")

note("<b>The <font face='Courier'>long long</font> cast is load-bearing.</b> "
     "<font face='Courier'>part * steps_total</font> is fine at this size, but "
     "the idiom protects the general case; a 32-bit overflow here would "
     "silently corrupt the <i>k</i>-range and produce a wrong answer rather "
     "than a crash. For a whole block, "
     "<font face='Courier'>parts = 1</font> gives "
     "<font face='Courier'>first = 0</font>, "
     "<font face='Courier'>last = 512</font> &mdash; the full reduction, as "
     "required.")

h1("5.4  Where the pointers start")

code("""
  const int bx = tile % (N / BN);
  const int by = tile / (N / BN);
  ...
  A += (long long)by * BM * K + first * BK;
  B += (long long)first * BK * N + bx * BN;
  C += (long long)by * BM * N + bx * BN;
""")

p("Two changes from 09, both small and both consequences of the split.")

bullets([
    "<b>The tile index is unpacked by hand.</b> 09 is launched with a 2-D "
    "grid and reads <font face='Courier'>blockIdx.x</font> / "
    "<font face='Courier'>blockIdx.y</font> directly. Here the grid is 1-D "
    "&mdash; it has to be, because the mapping from block to work is no longer "
    "a rectangle &mdash; so the row and column are recovered with a divide and "
    "a modulo by <font face='Courier'>N / BN</font> = 32.",

    "<b>Both <i>A</i> and <i>B</i> are advanced to this block's slice of "
    "<i>K</i>.</b> <font face='Courier'>first * BK</font> moves "
    "<i>A</i> along its rows and <font face='Courier'>first * BK * N</font> "
    "moves <i>B</i> down its columns. A whole block has "
    "<font face='Courier'>first = 0</font> and both terms vanish.",
])

caveat("<b><font face='Courier'>N / BN</font> is a runtime integer "
       "division</b>, and so is <font face='Courier'>(block - n_full) / "
       "split</font> in &sect;5.3. The GPU has no integer-divide instruction; "
       "the compiler expands these into a reciprocal sequence on the "
       "<b>XU pipe</b>. This is directly visible in the profile: "
       "<font face='Courier'>smsp__inst_executed_pipe_xu.sum</font> is "
       "<b>0</b> for 09 and <b>99,840</b> for 10 &mdash; a pipe that was "
       "entirely unused now has traffic. Against 1,280 blocks &times; 8 warps "
       "that is 9.75 XU instructions per warp, all in the prologue, amortised "
       "over 102 or 512 iterations. Real, measurable, and negligible.")

h1("5.5  The main loop — counting down instead of up")

code("""
  // 09_double_buffer_ptr.cu                  // 10_double_buffer_balanced.cu
  int off = 0;                                int off = 0;
  for (int k0 = BK; k0 < K; k0 += BK) {       for (int left = last-first-1;
                                                   left > 0; left--) {
    load_tile(a4, b4);                          load_tile(a4, b4);
    compute_tile(off);                          compute_tile(off);
    store_tile(FLIP - off, a4, b4);             store_tile(FLIP - off, a4, b4);
    __syncthreads();                            __syncthreads();
    off = FLIP - off;                           off = FLIP - off;
  }                                           }
  compute_tile(off);                          compute_tile(off);
""")

p("Identical bodies. The only difference is the trip count: 09 walks "
  "<font face='Courier'>k0</font> from <font face='Courier'>BK</font> to "
  "<font face='Courier'>K</font> and runs 511 iterations; 10 counts down from "
  "<font face='Courier'>last - first - 1</font>, which is 511 for a whole "
  "block and 101 or 102 for a split one.")

p("The <font face='Courier'>- 1</font> is the prologue. Before the loop, one "
  "tile has already been loaded and stored, so the loop body handles the "
  "remaining <font face='Courier'>last - first - 1</font>, and the trailing "
  "<font face='Courier'>compute_tile(off)</font> finishes the last one "
  "&mdash; <font face='Courier'>last - first</font> tiles in total, exactly "
  "this block's slice.")

note("<b>Why count down.</b> <font face='Courier'>left &gt; 0</font> compares "
     "against zero, which on this hardware is a flag the decrement already "
     "sets; counting up would need the loop bound live in a register and "
     "compared each trip. It is one instruction per iteration either way "
     "&mdash; the profile shows 10's ALU-pipe count is "
     "<i>higher</i> than 09's for other reasons &mdash; but it is the idiom, "
     "and it makes the <i>k</i>-range the only thing that varies between a "
     "whole and a split block.")

h1("5.6  The epilogue — where split-K actually costs something")

code("""
  if (whole) {
    for (int m = 0; m < TM; m++) {
      const int row = m < TM/2 ? m0 + m : m1 + m - TM/2;
      *(float4*)(&C[row * N + n0]) = make_float4(acc[m][0], .., acc[m][3]);
      *(float4*)(&C[row * N + n1]) = make_float4(acc[m][4], .., acc[m][7]);
    }                             //  16 vector stores per thread, 16 B each
  } else {
    for (int m = 0; m < TM; m++) {
      const int row = m < TM/2 ? m0 + m : m1 + m - TM/2;
      for (int n = 0; n < TN; n++)
        atomicAdd(&C[row * N + (n < TN/2 ? n0 + n : n1 + n - TN/2)],
                  acc[m][n]);     //  64 scalar atomics per thread, 4 B each
    }
  }
""")

p("A whole block <b>overwrites</b> its tile of <i>C</i> and can do it with "
  "16-byte vector stores, four accumulators at a time. A split block has to "
  "<b>add</b> into a tile four other blocks are also adding into, and there "
  "is no vector atomic &mdash; so 16 wide stores become 64 narrow ones, each "
  "a read-modify-write.")

table([
    ["counter", "09", "10", "what it says"],
    ["<font face='Courier'>launch__grid_size</font>", "1,024", "1,280",
     "960 whole + 320 split."],
    ["<font face='Courier'>..._mem_global_op_st.sum</font> (requests)",
     "131,072", "<b>491,520</b>",
     "3.75&times;. Vector stores became scalar atomics."],
    ["<font face='Courier'>..._mem_global_op_st.sum</font> (sectors)",
     "2,097,152", "<b>7,864,320</b>", "3.75&times;, the same story in sectors."],
    ["global sector efficiency (st)", "100.00%", "<b>25.00%</b>",
     "Three quarters of every sector moved for the atomics is bytes nobody "
     "asked for &mdash; the signature of a 4-byte access to a 32-byte sector."],
    ["<font face='Courier'>sass_data_bytes_mem_global_op_st</font>",
     "67,108,864", "62,914,560",
     "<i>Fewer</i> plain-store bytes: 62,914,560 = 960 &times; 128 &times; 128 "
     "&times; 4 exactly, i.e. only the whole tiles. The atomics are counted as "
     "reductions, not stores."],
    ["<font face='Courier'>L1 hit rate</font>", "0.01%", "<b>4.23%</b>",
     "Five blocks hammering the same tile of <i>C</i>; some of that traffic "
     "now hits in L1 instead of going out."],
    ["<font face='Courier'>lg_throttle</font> stall", "0.08%", "<b>0.96%</b>",
     "Twelvefold. Warps waiting on the local/global queue &mdash; the atomic "
     "storm backing up."],
], [2.15, 0.85, 0.85, 3.05], align_right=(1, 2))

note("<b>The atomics are the price of the technique, not a flaw in the "
     "implementation.</b> 64 leftover tiles &times; 16,384 elements &times; 5 "
     "parts = <b>5,242,880</b> atomic adds, and there is no way to split a "
     "reduction across blocks without either atomics or a second pass. The "
     "alternative &mdash; write five separate partial buffers and reduce them "
     "in a follow-up kernel &mdash; trades 5.2 M atomics for 20 MB of extra "
     "traffic and a launch, which at this scale is worse.")

h1("5.7  Zeroing <i>C</i> — the step that is easy to miss")

p("<font face='Courier'>atomicAdd</font> accumulates into whatever is already "
  "there. The split tiles of <i>C</i> must therefore be zero before the "
  "kernel starts, and nothing else in the program guarantees that.")

code("""
  if (p.n_full < n_tiles) {
    const size_t pitch = (size_t)N * sizeof(float);
    int by = p.n_full / gn;          //  960 / 32 = 30   -> block-row 30
    const int bx = p.n_full % gn;    //  960 % 32 =  0
    if (bx) {                        //  not taken here
      cudaMemset2DAsync(C + (size_t)by*BM*N + bx*BN, pitch, 0,
                        (size_t)(gn - bx)*BN*sizeof(float), BM);
      by++;
    }
    if (by * BM < M)                 //  30*128 = 3840 < 4096
      cudaMemsetAsync(C + (size_t)by*BM*N, 0, (M - by*BM) * pitch);
  }
""")

p("The leftover tiles are the <i>last</i> 64 in row-major tile order, which "
  "in general is “the tail of one block-row, then every block-row below "
  "it.” Hence two memsets: a strided 2-D one for the partial row, and a "
  "flat one for the full rows. At 4096&#179; the tile count divides the row "
  "width evenly (960 = 30 &times; 32), so "
  "<font face='Courier'>bx = 0</font>, the 2-D branch is skipped, and a single "
  "flat memset clears rows 3840–4095 &mdash; <b>4 MiB</b>.")

caveat("<b>This memset is real work that Nsight Compute does not time.</b> "
       "<font face='Courier'>ncu</font> profiles the GEMM kernel; the "
       "<font face='Courier'>cudaMemsetAsync</font> is a separate operation "
       "before it. 4 MiB at the T4's achieved bandwidth is roughly "
       "<b>17 &micro;s</b> against a 30.9 ms kernel — about <b>0.06%</b>, "
       "plus launch overhead. So the 0.53% cycle win measured below is "
       "approximately 0.47% end to end. The source says so directly in its "
       "header: <i>“ncu times the kernel alone, so compare end-to-end "
       "time with cuBLAS as well.”</i>")

# ---------------------------------------------------------------------------
story.append(PageBreak())
h1("Part IV — What it cost and what it bought")
h1("6. Every counter that moved")

p("Only the rows that differ meaningfully. Everything omitted &mdash; FFMA "
  "count, shared-memory wavefronts, divergence, spills, occupancy limiter, "
  "achieved clock &mdash; is identical or within noise.")

table([
    ["counter", "09_ptr", "10_balanced", "Δ", "reading"],
    ["<b>sm__cycles_elapsed.avg</b>", "27,905,802", "<b>27,757,279</b>",
     "<b>−148,523</b>", "<b>−0.53%. The result.</b>"],
    ["<font face='Courier'>gpu__time_duration.sum</font> (ns)",
     "31,045,952", "30,860,480", "−185,472", "−0.60%, same sign."],
    ["<font face='Courier'>launch__grid_size</font>", "1,024", "1,280",
     "+256", "960 whole + 320 split."],
    ["<font face='Courier'>launch__waves_per_multiprocessor</font>",
     "12.80", "16.00", "", "Fractional → integral."],
    ["tail-wave waste", "1.54%", "<b>0.00%</b>", "", "The quantization is gone."],
    ["<font face='Courier'>smsp__inst_executed.sum</font>",
     "2,349,621,248", "2,368,715,776", "+19,094,528",
     "+0.81% more instructions for 0.53% less time."],
    ["<font face='Courier'>..._pipe_alu.sum</font>",
     "25,542,656", "43,427,840", "+17,885,184",
     "94% of the extra instructions. Index math and the atomic addresses."],
    ["<font face='Courier'>..._pipe_xu.sum</font>", "0", "99,840", "+99,840",
     "The integer divisions (&sect;5.4). A pipe 09 never touches."],
    ["<font face='Courier'>..._pipe_fma.sum</font>",
     "2,147,508,224", "2,147,931,648", "+423,424",
     "+0.02%. The arithmetic itself is untouched."],
    ["<font face='Courier'>sm__pipe_fma_cycles_active</font>",
     "97.62%", "96.80%", "−0.82", "The bottleneck pipe is slightly "
     "<i>less</i> busy — diluted by the extra non-FMA work."],
    ["FMA share of issued inst", "91.40%", "90.68%", "−0.72", "Same."],
    ["<font face='Courier'>dram__bytes_read.sum</font>",
     "2,244,124,032", "2,309,223,136", "+65,099,104",
     "+2.9%. The read side of the atomics, and <i>C</i> re-read."],
    ["<font face='Courier'>launch__registers_per_thread</font>",
     "124", "128", "+4", "The index math. Still 2 blocks/SM — it fits."],
    ["<font face='Courier'>barrier</font> stall", "4.37%", "4.58%", "+0.21",
     "Short blocks spend proportionally more time in their prologue barrier."],
], [1.85, 1.0, 1.0, 0.85, 2.2], align_right=(1, 2, 3))

h1("7. The budget: why 1.54% of theory is 0.53% of practice")

p("The wave model from &sect;2 gives a wave time directly, and it is worth "
  "doing the arithmetic because it closes:")

code("""
  09 runs 13 rounds in 27,905,802 cycles      ->  T_wave = 2,146,600 cycles

  10 should run 12.8 wave-equivalents:
       12 full rounds              12 x 2,146,600  =  25,759,200
        4 one-fifth rounds        0.8 x 2,146,600  =   1,717,280
                                                     ----------
       predicted                                     27,476,482 cycles

  measured                                           27,757,279 cycles
                                                     ----------
  split-K's own overhead                                280,797 cycles  = 1.01%
""")

table([
    ["", "cycles", "% of 09"],
    ["Tail-wave waste removed (the gain)", "−429,320", "−1.54%"],
    ["Atomics, extra prologues, index math (the cost)",
     "+280,797", "+1.01%"],
    ["<b>Net</b>", "<b>−148,523</b>", "<b>−0.53%</b>"],
], [3.9, 1.5, 1.5], align_right=(1, 2))

p("Two thirds of the theoretical gain is eaten by the mechanism that "
  "delivers it. That is the honest summary of split-K at this problem size, "
  "and it is worth stating plainly because the technique is often described "
  "as if the tail waste were simply recovered.")

h2("7.1  Where the 280,797 cycles go")

bullets([
    "<b>320 prologues instead of 64.</b> Every block begins with a global "
    "load that no computation hides &mdash; the one tile that cannot be "
    "prefetched. Split-K multiplies that fixed cost by five for the leftover "
    "tiles.",

    "<b>5.2 million atomic adds</b> at 25% sector efficiency, with "
    "<font face='Courier'>lg_throttle</font> rising twelvefold and DRAM reads "
    "up 65 MB.",

    "<b>17.9 M extra ALU instructions and 99,840 XU instructions</b> for the "
    "block&rarr;work mapping, plus four more registers per thread.",

    "<b>The imbalance.</b> Pieces are 102 or 103 steps, so a four-wave round "
    "ends when its slowest member ends &mdash; about 1% of a short round, on "
    "0.8 rounds.",
])

note("<b>When split-K pays much better.</b> The gain scales with the "
     "fractional part of the wave count and the cost scales with the number "
     "of output elements touched by atomics. Both are mild here. A tall-skinny "
     "GEMM &mdash; small <i>M</i> and <i>N</i>, huge <i>K</i> &mdash; inverts "
     "the ratio: few tiles means the machine may not fill even one wave "
     "without splitting, and few output elements means few atomics. That is "
     "the regime split-K was invented for; 4096&#179; is close to its worst "
     "case, and it still wins.")

# ---------------------------------------------------------------------------
story.append(PageBreak())
h1("Part V — Reference")
h1("8. What cuBLAS does with the same tail")

p("cuBLAS dispatches <font face='Courier'>volta_sgemm_128x64_nn</font> for "
  "this problem &mdash; a <b>128&times;64</b> tile, half the width of ours, in "
  "128-thread blocks. A completely different configuration, and it lands on "
  "<i>the identical fraction</i>, which it then <b>declines to fix</b>:")

table([
    ["", "09_ptr", "10_balanced", "cuBLAS"],
    ["<font face='Courier'>launch__grid_size</font>", "1,024", "1,280", "2,048"],
    ["<font face='Courier'>launch__block_size</font>", "256", "256", "<b>128</b>"],
    ["<font face='Courier'>launch__registers_per_thread</font>",
     "124", "128", "122"],
    ["<font face='Courier'>launch__shared_mem_per_block_static</font>",
     "16,640", "16,640", "12,544"],
    ["<font face='Courier'>launch__occupancy_limit_registers</font>",
     "2", "2", "<b>4</b>"],
    ["waves", "12.80", "<b>16.00</b>", "12.80"],
    ["tail-wave waste", "1.54%", "<b>0.00%</b>", "1.54%"],
], [2.4, 1.1, 1.3, 1.1], align_right=(1, 2, 3))

p("Run the &sect;2 arithmetic on cuBLAS's shape. A 128&times;64 tile over "
  "4096&times;4096 gives (4096/128) &times; (4096/64) = 32 &times; 64 = "
  "<b>2,048</b> tiles, matching "
  "<font face='Courier'>launch__grid_size</font>. Its blocks are half the "
  "size, so twice as many fit &mdash; "
  "<font face='Courier'>launch__occupancy_limit_registers = 4</font> &mdash; "
  "giving 40 &times; 4 = <b>160</b> slots. And:")

code("""
  ours     1024 tiles /  80 slots  =  12.8 waves
  cuBLAS   2048 tiles / 160 slots  =  12.8 waves
""")

p("Both the tile count and the slot count doubled, so the ratio is unchanged. "
  "cuBLAS halved its tile width and doubled its occupancy and arrived at "
  "<i>exactly</i> the same quantization &mdash; which is &sect;2.1 made "
  "concrete: the fractional wave is a property of how the output divides by "
  "the machine, and the obvious knobs move numerator and denominator "
  "together.")

p("That cuBLAS leaves 1.54% on the table here is worth sitting with. It is "
  "not an oversight; split-K is in cuBLAS's repertoire and it chose not to "
  "use it. On the evidence of &sect;7 the choice is defensible &mdash; the "
  "technique nets half a percent at this shape and costs 5.2 M atomics to "
  "get it.")

h2("8.1  Where each kernel actually wins")

table([
    ["counter", "09/10", "cuBLAS", "who wins"],
    ["<font face='Courier'>smsp__inst_executed.sum</font>",
     "2.35 / 2.37 G", "2.49 G", "<b>ours</b> &mdash; 5% fewer instructions "
     "for the same FFMAs."],
    ["FMA share of issued inst", "91.4 / 90.7%", "86.3%",
     "<b>ours</b> &mdash; a cleaner instruction mix."],
    ["ALU share", "1.1 / 1.8%", "3.9%", "<b>ours</b>."],
    ["<font face='Courier'>lts__t_sector_hit_rate</font> (L2)",
     "59.1 / 59.8%", "<b>88.1%</b>",
     "<b>cuBLAS</b>, decisively. Consistent with the narrower 128&times;64 "
     "tile: twice as many concurrent blocks share each row-slab of <i>A</i>, "
     "so more of it is still resident when the next one asks."],
    ["global sectors / request (ld)", "15.32 / 15.33", "<b>3.91</b>",
     "<b>cuBLAS</b> &mdash; but it issues 6&times; more requests "
     "(50.3 M vs 8.4 M), so this is a different access shape rather than "
     "strictly better coalescing. Total sectors: 196.8 M vs our 128.5 M."],
    ["<font face='Courier'>dram__bytes_read.sum</font>",
     "2.24 / 2.31 GB", "<b>2.13 GB</b>", "<b>cuBLAS</b>, by 5–8%."],
    ["SMEM store bank conflicts",
     "27,594 / 41,764", "<b>3,387,426</b>",
     "<b>ours</b>, by two orders of magnitude — and it costs cuBLAS "
     "almost nothing, which is itself the lesson."],
    ["<font face='Courier'>barrier</font> stall", "4.37 / 4.58%", "7.57%",
     "<b>ours</b>."],
    ["<b>sm__cycles_elapsed.avg</b>", "27.91 / <b>27.76</b> M", "27.85 M",
     "<b>10 by 0.33%</b> over cuBLAS; 09 loses by 0.20%."],
], [1.85, 1.2, 1.1, 2.75], align_right=(1, 2))

note("<b>The interesting result is how little any of it matters.</b> cuBLAS "
     "carries 3.4 million shared-store bank conflicts &mdash; 123&times; what "
     "kernel 10 has &mdash; and 5% more instructions, and still finishes "
     "within 0.33% of it, because it claws all of that back on L2 hit rate "
     "and coalescing. Three kernels with visibly different profiles land "
     "within half a percent, all of them pinned at ~97% FMA-pipe utilisation. "
     "<b>That number is the wall.</b> Once the multiply-add unit is saturated, "
     "the remaining differences are about which cycles you waste, not how many "
     "operations you perform.")

h1("9. What this establishes, and what it does not")

bullets([
    "<b>Established firmly.</b> The structural facts: grid sizes, wave counts, "
    "the occupancy limiter, instruction counts by pipe, and the fact that all "
    "three kernels execute exactly 68,719,476,736 FFMAs. These are "
    "deterministic counters, and the split-K arithmetic "
    "(960 + 64&times;5 = 1,280 = 16&times;80) is exact.",

    "<b>Established with a model.</b> The 1.54% − 1.01% = 0.53% "
    "decomposition in &sect;7 rests on the assumption that 09's 13 rounds are "
    "equal-length, which follows from every block doing identical work but is "
    "not directly measured. The predicted 27,476,482 cycles and the measured "
    "27,757,279 differ by exactly the overhead the counters independently "
    "show, so the model is consistent — not proven.",

    "<b>Weakest claim.</b> The 0.53% and 0.33% margins themselves. Each comes "
    "from a single profiled launch. "
    "<font face='Courier'>sm__cycles_elapsed.avg</font> is far steadier than "
    "wall-clock and all three ran at the same locked 0.90 GHz, but to bank "
    "these numbers, time them through the harness with repeats.",

    "<b>Not accounted for in the cycle counts.</b> The 4 MiB "
    "<font face='Courier'>cudaMemsetAsync</font> (&sect;5.7), worth roughly "
    "0.06%, which <font face='Courier'>ncu</font> does not see. The honest "
    "end-to-end figure for 10 over 09 is nearer 0.47% than 0.53%.",

    "<b>Contradicted by the data.</b> Any claim that split-K helped by "
    "improving memory behaviour. It made memory <i>worse</i> on every axis "
    "&mdash; DRAM reads up 2.9%, store sector efficiency down to 25%, "
    "<font face='Courier'>lg_throttle</font> up twelvefold. The win is "
    "scheduling and nothing else.",
])

h1("10. Reproducing every number")

code("""
# the three profiles this document is built from
./colab.sh ncu double_buffer_ptr       4096     # -> reports/double_buffer_ptr.*.csv
./colab.sh ncu double_buffer_balanced  4096     # -> reports/double_buffer_balanced.*.csv
./colab.sh ncu cublas                  4096     # -> reports/cublas.*.csv

# one column per kernel, metric per row
./colab.sh ncu-table double_buffer_ptr double_buffer_balanced cublas

# timings with repeats, which ncu's single launch cannot give you
COLAB_LOCK_SM=900 ./colab.sh bench

# the structural counters quoted in Part I
#   launch__grid_size, launch__waves_per_multiprocessor,
#   launch__occupancy_limit_{registers,shared_mem,warps,blocks}
#   sm__cycles_elapsed.avg, smsp__inst_executed_pipe_{alu,fma,xu}.sum
#   l1tex__t_{requests,sectors}_pipe_lsu_mem_global_op_st.sum

# line-correlated SASS, if you want to see the epilogue branch
./colab.sh lsass 10_double_buffer_balanced
""")

small("The wave arithmetic can be checked without a GPU: "
      "<font face='Courier'>tiles = (M/BM)*(N/BN)</font>, "
      "<font face='Courier'>slots = 2 * SMs</font>, "
      "<font face='Courier'>split = slots / gcd(slots, tiles % slots)</font>. "
      "At 4096&#179; on 40 SMs that is 1024, 80 and 5.")


# ---------------------------------------------------------------------------
def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#8a8a8a"))
    canvas.drawCentredString(LETTER[0] / 2.0, 0.55 * inch, str(doc.page))
    canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=LETTER,
                      leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                      topMargin=0.8 * inch, bottomMargin=0.85 * inch,
                      title="The Last Wave",
                      author="cuda/kernels")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=footer)])
doc.build(story)
print("wrote", OUT)
