#!/usr/bin/env python3
"""Render the buffer-flip comparison (radom.cu vs 09_double_buffer_ptr.cu) to PDF.

    pip install reportlab
    python3 tools/make_buffer_flip_report.py

Writes buffer_flip_explained.pdf next to the other walkthroughs.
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
OUT = os.path.join(ROOT, "buffer_flip_explained.pdf")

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


# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
story.append(Spacer(1, 0.55 * inch))
story.append(Paragraph("The Buffer Flip", TITLE))
story.append(Paragraph(
    "A line-by-line reading of "
    "<font face='Courier'>kernels/09_double_buffer_ptr.cu</font>, and why "
    "every line is the way it is",
    SUB))

p("Three kernels in this directory compute the same thing with the same tile "
  "shape, the same lane layout, the same number of memory instructions and "
  "the exact same number of floating-point multiply-adds. Side by side, 90% "
  "of the source is identical line for line. They differ only in <b>how they "
  "compute addresses</b> — and that alone separates them by up to 58.7 "
  "million instructions.")

table([
    ["kernel", "how it addresses memory", "int mul<br/>/iter",
     "ALU<br/>/iter", "cycles"],
    ["<font face='Courier'>08_double_buffer_pairs</font>",
     "indexes shared memory as <font face='Courier'>As[buf][k][m]</font> with "
     "a runtime <font face='Courier'>buf</font>; rebuilds global addresses "
     "from <font face='Courier'>k0</font> every iteration",
     "<b>3.03</b>", "19.12", "28,148,351"],
    ["<font face='Courier'>radom</font>",
     "keeps four live pointers into shared memory and swaps them each "
     "iteration; increments global pointers",
     "1.03", "14.13", "28,183,164"],
    ["<font face='Courier'>09_double_buffer_ptr</font>",
     "four frozen <font face='Courier'>const</font> bases plus one "
     "<font face='Courier'>constexpr</font> byte offset; increments global "
     "pointers",
     "1.03", "<b>6.11</b>", "<b>28,053,931</b>"],
], [1.5, 2.75, 0.75, 0.6, 1.3], align_right=(2, 3, 4))

p("Two distinct wins are visible there, and they are <i>not</i> the same kind "
  "of win. Going from 08 to 09 removes <b>two integer multiplies per warp per "
  "iteration</b> — and integer multiply executes on the same pipe as FFMA, so "
  "each one was directly displacing real arithmetic. Going from "
  "<font face='Courier'>radom</font> to 09 removes <b>eight register moves "
  "per warp per iteration</b> from the ALU pipe, which is a cheaper kind of "
  "waste. <font face='Courier'>radom</font> is the instructive middle case: "
  "it fixed the expensive problem and then spent the gain re-creating a "
  "cheaper one.")

p("This document follows <font face='Courier'>09_double_buffer_ptr.cu</font> "
  "<b>from the top of the file to the bottom</b>, in source order, explaining "
  "why each construct is written the way it is. Where a line differs from 08 "
  "or <font face='Courier'>radom</font>, the comparison is made right there, "
  "at the point in the code where it matters.")

table([
    ["§", "Part", "Contents"],
    ["1–3", "<b>Background</b>",
     "What the kernel does; what an address costs; the two execution pipes; "
     "the measured instruction budget for all three kernels"],
    ["<b>4</b>", "<b>The code, top to bottom</b>",
     "<b>Nineteen subsections following the source in order, from the header "
     "comment to <font face='Courier'>REGISTER_KERNEL</font>. This is the "
     "main body.</b>"],
    ["5–6", "<b>What it bought</b>",
     "Every difference in one table; what the change is actually worth, and "
     "what this analysis does and does not establish"],
    ["7–9", "<b>Reference</b>",
     "The C++ syntax explained from the ground up; the transferable lessons; "
     "how to reproduce every number here"],
], [0.45, 1.75, 4.7])

note("<b>Scope.</b> Everything here is derived from the three source files "
     "and their Nsight Compute reports in "
     "<font face='Courier'>reports/</font>. Hardware target is the Turing T4 "
     "(<font face='Courier'>sm_75</font>): 40 SMs, 64 FP32 lanes per SM, "
     "32 shared-memory banks of 4 bytes, 32 threads per warp. The benchmark "
     "is a 4096³ SGEMM: 1024 blocks × 256 threads = 8,192 warps, 511 "
     "main-loop iterations, so <b>4,186,112 warp-iterations</b> — the "
     "denominator used throughout. All three kernels were profiled at the "
     "same 0.90 GHz SM clock, so cycle counts are directly comparable.")

caveat("<b>Two honest caveats up front.</b> (1) The instruction-count "
       "analysis is solid: it comes from hardware counters and every "
       "difference decomposes to an exact integer per warp-iteration with no "
       "remainder. (2) The runtime difference is ~0.3–0.5%, measured from a "
       "single profiled launch of each kernel, which is at the edge of what "
       "that measurement resolves. Section 6 is explicit about which claims "
       "rest on which evidence. No SASS dump was available when this was "
       "written (no <font face='Courier'>nvcc</font> on the host), so where a "
       "claim needs the disassembly to settle, that is said rather than "
       "glossed over.")

# ---------------------------------------------------------------------------
story.append(PageBreak())
h1("Part I — Background")
h1("1. What the kernel is doing")

p("Strip away the detail and the main loop is four steps, repeated 511 times:")

code("""
for each k-step:
    1. LOAD    one tile of A and B from global memory into registers
    2. COMPUTE the *previous* tile, reading it out of shared memory
    3. STORE   the registers from step 1 into shared memory
    4. SYNC    and swap the roles of the two shared buffers
""")

p("The ordering is the point. Step 1 issues a global load but does not wait "
  "for it. Step 2 then runs 512 multiply-adds, which takes long enough that "
  "by the time step 3 needs the loaded data, it has arrived. Global memory "
  "latency disappears behind arithmetic that was going to happen anyway. This "
  "is <b>double buffering</b>, and it is why there must be two shared-memory "
  "buffers: one is being read by step 2 while the other is being written by "
  "step 3.")

code("""
iteration 0:   compute FROM buffer 0        store INTO buffer 1
iteration 1:   compute FROM buffer 1        store INTO buffer 0
iteration 2:   compute FROM buffer 0        store INTO buffer 1
                      ^                            ^
                      these alternate every single iteration
""")

note("<b>That alternation is the subject of this document.</b> Every memory "
     "instruction in the loop body has to know which of the two buffers it is "
     "touching, and that fact flips every iteration. <i>How you encode a fact "
     "that flips</i> is the only real difference between the three kernels — "
     "and getting it wrong costs between 8 and 14 instructions per warp per "
     "iteration.")

# ---------------------------------------------------------------------------
h1("2. First principles: what an address costs")

p("To see why the encoding matters, you need to know what a shared-memory "
  "instruction actually looks like on the machine. Here is the shape of a "
  "shared load in SASS, the GPU's assembly language:")

code("""
LDS.128   R16, [R8 + 0x210]
          ^     ^      ^
          |     |      +---- immediate offset: a constant, baked into the
          |     |            instruction word at compile time
          |     +----------- base address: a value sitting in a register
          +----------------- destination registers
""")

p("Two halves, and they cost completely different amounts.")

bullets([
    "<b>The immediate offset is free.</b> It is part of the instruction "
    "encoding. The hardware adds it during address generation, in dedicated "
    "logic, at no instruction cost. An offset of 0 and an offset of 0x2080 "
    "cost exactly the same: nothing.",

    "<b>The base register is free too — if it never changes.</b> Computed "
    "once before the loop and never touched again, that is one instruction "
    "amortised over 511 iterations. But if it has to be <i>recomputed or "
    "moved every iteration</i>, you pay an instruction every iteration, "
    "forever.",
])

note("<b>The design rule for an inner loop.</b> Push everything that is known "
     "at compile time into the immediate, and everything that is merely "
     "loop-invariant into a register you set up once. Any per-iteration value "
     "that must live in a register and be updated is a recurring tax — and "
     "the rest of this document is a tour of three kernels paying different "
     "amounts of that tax.")

h2("2.1  Why a non-arithmetic instruction still costs you")

p("It is tempting to think a <font face='Courier'>MOV</font> is harmless — it "
  "does not touch the floating-point units, so surely it runs \"on the "
  "side\"? It does not. A warp scheduler issues <b>one instruction per "
  "cycle</b> from the warps it owns. Every cycle it spends issuing a "
  "<font face='Courier'>MOV</font> is a cycle it did not spend issuing an "
  "<font face='Courier'>FFMA</font> from that warp.")

p("So the right unit of measurement for a compute-bound kernel is not \"how "
  "many floating-point operations\" — all three kernels do exactly "
  "68,719,476,736 of them — but <b>what fraction of issued instructions are "
  "the useful ones</b>. The reports call this "
  "<font face='Courier'>FMA share of issued inst</font>: 89.54% for 08, "
  "89.34% for <font face='Courier'>radom</font>, <b>91.41%</b> for 09.")

h2("2.2  The two pipes — why an IMAD is worse than a MOV")

p("Not all wasted instructions are equally wasted, and this is the single "
  "most important idea in the document. Address arithmetic lands on one of "
  "two execution units, with very different consequences:")

table([
    ["Pipe", "Instructions", "Why it costs you"],
    ["<b>ALU pipe</b>",
     "<font face='Courier'>MOV</font> (register copy), "
     "<font face='Courier'>IADD3</font> (add), "
     "<font face='Courier'>ISETP</font> (compare), "
     "<font face='Courier'>SHF</font> (shift)",
     "<b>Indirect cost.</b> Separate hardware from the FP32 units, so it "
     "cannot stop an FFMA from <i>executing</i>. It only consumes an "
     "<i>issue slot</i> — and with 8 warps resident, another warp can often "
     "use that slot instead. Largely hideable."],
    ["<b>FMA pipe</b>",
     "<font face='Courier'>FFMA</font> (the actual work) and "
     "<font face='Courier'>IMAD</font> / "
     "<font face='Courier'>IMAD.WIDE</font> (integer multiply)",
     "<b>Direct cost.</b> Integer multiply runs on the <i>same hardware</i> "
     "as floating-point multiply-add. Every "
     "<font face='Courier'>IMAD</font> literally occupies a cycle of the unit "
     "that would otherwise have done an FFMA. <b>Not hideable by any amount "
     "of warp parallelism</b> — the resource itself is consumed."],
], [0.95, 2.05, 3.9])

note("<b>The consequence.</b> When a kernel is FMA-pipe bound at 97% — all "
     "three of these are — removing an <font face='Courier'>IMAD</font> "
     "returns a cycle to real arithmetic, while removing a "
     "<font face='Courier'>MOV</font> only returns an issue slot that may "
     "well have been idle. A <font face='Courier'>MOV</font> is a tax on "
     "issue bandwidth; an <font face='Courier'>IMAD</font> is a tax on the "
     "bottleneck itself.")

p("This also gives a clean way to measure address overhead directly. The "
  "counter <font face='Courier'>smsp__inst_executed_pipe_fma.sum</font> is "
  "FFMA <i>plus</i> all integer multiplies, so subtracting the known FFMA "
  "count leaves exactly the arithmetic capacity that was spent on addresses:")

code("""
  pure FFMA work, fixed by the problem (M^3 / 32 threads)     2,147,483,648
  -----------------------------------------------------------------------------
  09_double_buffer_ptr      2,151,792,640   =  FFMA + 4,308,992   -> 1.03 /iter
  radom                     2,151,792,640   =  FFMA + 4,308,992   -> 1.03 /iter
  08_double_buffer_pairs    2,160,173,056   =  FFMA + 12,689,408  -> 3.03 /iter
                                                                        ^^^^
                             exactly 3x the address multiplies, per warp per tile
""")

p("Three integer multiplies per warp per iteration in 08, one in the other "
  "two. The header comment of 09 predicted precisely this and named the "
  "counter to check it; Section 4.11 and 4.12 show where each of the two "
  "removed multiplies came from.")

# ---------------------------------------------------------------------------
story.append(PageBreak())
h1("3. The instruction budget, measured")

p("Here is the ground truth before we look at any source. Dividing the raw "
  "counters by 4,186,112 warp-iterations gives what one warp executes per "
  "trip through the main loop:")

table([
    ["Instruction class", "08", "radom", "09", "Where it comes from"],
    ["<b>FFMA</b> — the actual work", "512", "512", "512",
     "8 k-steps × (8×8) accumulator updates"],
    ["<font face='Courier'>LDS</font> shared loads", "32", "32", "32",
     "8 k-steps × 4 <font face='Courier'>float4</font> (2 of A, 2 of B)"],
    ["<font face='Courier'>STS</font> shared stores", "5", "5", "5",
     "4 scalar stores of transposed A + 1 "
     "<font face='Courier'>float4</font> of B"],
    ["<font face='Courier'>LDG</font> global loads", "2", "2", "2",
     "one <font face='Courier'>float4</font> of A, one of B"],
    ["<b>integer multiply (FMA pipe)</b>", "<b>3.03</b>", "1.03", "1.03",
     "<b>address scaling — the expensive waste</b>"],
    ["<b>ALU</b> (<font face='Courier'>MOV</font>, add, compare)",
     "19.12", "14.13", "<b>6.11</b>",
     "<b>address bookkeeping — the cheap waste</b>"],
    ["other (barrier, branch, uniform)", "~3.1", "~9.1", "~4.1",
     "loop control and warp-uniform register traffic"],
    ["<b>total per warp-iteration</b>", "<b>576.3</b>", "<b>575.4</b>",
     "<b>562.3</b>", ""],
    ["<b>useful fraction</b>", "89.5%", "89.3%", "<b>91.4%</b>", ""],
    ["<b>total cycles</b>", "28,148,351", "28,183,164", "<b>28,053,931</b>",
     "all at the same 0.90 GHz clock"],
], [1.75, 0.72, 0.72, 0.72, 2.99], align_right=(1, 2, 3))

p("The first four rows are identical across all three kernels. They load the "
  "same bytes, store the same bytes and do the same maths. Every difference "
  "is in the two bookkeeping rows.")

h2("3.1  The differences are exact, not approximate")

p("Each delta decomposes into a whole number per warp-iteration plus a whole "
  "number per warp, with <b>no remainder</b>. That is strong evidence each is "
  "one specific construct rather than diffuse compiler noise:")

code("""
08 -> 09   FMA pipe:   2,160,173,056 - 2,151,792,640  =  8,380,416
                     =  2 x 4,186,112  +  1 x 8,192          <- 2 int muls per iteration

08 -> 09   ALU pipe:      80,044,032 -    25,575,424  = 54,468,608
                     = 13 x 4,186,112  +  6 x 8,192          <- 13 ALU ops per iteration

radom -> 09  ALU pipe:    59,138,048 -    25,575,424  = 33,562,624
                     =  8 x 4,186,112  +  9 x 8,192          <- 8 ALU ops per iteration
                                              ^
                            the one-off prologue swap at radom.cu:122

                       4,186,112 = 1024 blocks x 8 warps x 511 iterations
                           8,192 = 1024 blocks x 8 warps
""")

p("Eight is exactly the number of 32-bit registers needed to hold four 64-bit "
  "pointers — the fingerprint of "
  "<font face='Courier'>radom.cu</font>'s "
  "<font face='Courier'>swap_buffers()</font>. Two is the number of address "
  "multiplies that strength reduction removes from 08. Both are chased down "
  "in Part II.")

# ---------------------------------------------------------------------------
story.append(PageBreak())
h1("Part II — The code, top to bottom")

p("What follows walks <font face='Courier'>09_double_buffer_ptr.cu</font> in "
  "source order. Each subsection quotes the lines, explains what they do, and "
  "— where relevant — says what 08 or <font face='Courier'>radom</font> wrote "
  "instead and what that cost.")

h1("4.0  Every variable in the kernel")

p("A reference for the walkthrough. The last column flags what is <b>new in "
  "09</b> relative to <font face='Courier'>08_double_buffer_pairs.cu</font> — "
  "those eleven entries are the entire optimisation.")

h2("Compile-time constants and types")

table([
    ["Name", "Value", "What it means", "New"],
    ["<font face='Courier'>BM</font>", "128",
     "Rows of <i>C</i> (and of <i>A</i>) one <b>block</b> covers.", ""],
    ["<font face='Courier'>BN</font>", "128",
     "Columns of <i>C</i> (and of <i>B</i>) one block covers.", ""],
    ["<font face='Courier'>BK</font>", "8",
     "Depth of one <i>k</i>-step — how much of the reduction is staged in "
     "shared memory at a time. Chosen so BM×BK = 1024 floats = exactly 256 "
     "threads × one <font face='Courier'>float4</font>.", ""],
    ["<font face='Courier'>TM</font>", "8",
     "Rows of <i>C</i> one <b>thread</b> accumulates.", ""],
    ["<font face='Courier'>TN</font>", "8",
     "Columns of <i>C</i> one thread accumulates. TM×TN = 64 accumulators "
     "per thread; (BM/TM)×(BN/TN) = 16×16 = 256 threads covers the tile "
     "exactly.", ""],
    ["<font face='Courier'>APAD</font>", "4",
     "Floats of padding added to each row of <i>A</i> in shared memory, so "
     "the transposed stores land on stride 132 instead of 128 and do not all "
     "hit one bank. <b>This is what makes A's buffer a different size from "
     "B's</b> (§4.2).", ""],
    ["<font face='Courier'>MIN_CTAS</font>", "2 (template arg)",
     "Second <font face='Courier'>__launch_bounds__</font> argument: minimum "
     "blocks resident per SM. 2 caps "
     "<font face='Courier'>ptxas</font> at 128 registers/thread.", ""],
    ["<font face='Courier'>Tile</font>", "a struct, 8320 B",
     "One double-buffer slot, holding <i>both</i> its A sub-tile "
     "(<font face='Courier'>float[8][132]</font>, 4224 B) and its B sub-tile "
     "(<font face='Courier'>float[8][128]</font>, 4096 B).",
     "<b>yes</b>"],
    ["<font face='Courier'>FLIP</font>", "<font face='Courier'>sizeof(Tile)"
     "</font> = 8320",
     "Byte distance from any field of one buffer to the same field of the "
     "other. <b>The single number the whole kernel is built around.</b>",
     "<b>yes</b>"],
], [1.0, 1.15, 4.1, 0.65])

h2("Kernel parameters")

table([
    ["Name", "Value", "What it means", "New"],
    ["<font face='Courier'>M, N, K</font>", "4096 each",
     "Matrix dimensions: <i>C</i> is M×N, the reduction is over K. "
     "<font face='Courier'>N</font> and <font face='Courier'>K</font> are "
     "<b>runtime</b> values — the compiler cannot turn a multiply by them "
     "into a shift, which is the root of 08's cost (§4.11).", ""],
    ["<font face='Courier'>A, B, C</font>",
     "<font face='Courier'>float*</font>",
     "Global-memory matrices. Advanced to this block's tile at line 52–54, "
     "once, so every later use is relative.", ""],
], [1.0, 1.15, 4.1, 0.65])

h2("Thread identity and the lane layout")

table([
    ["Name", "Range", "What it means", "New"],
    ["<font face='Courier'>tid</font>", "0…255",
     "<font face='Courier'>threadIdx.x</font> — this thread's index within "
     "its block.", ""],
    ["<font face='Courier'>tx</font>", "0…15",
     "This thread's <b>column</b> position in the logical 16×16 grid of "
     "threads. Built from bits 1–3 and 7 of "
     "<font face='Courier'>tid</font> (the maxas mapping), not from "
     "<font face='Courier'>tid % 16</font>.", ""],
    ["<font face='Courier'>ty</font>", "0…15",
     "This thread's <b>row</b> position. Built from bit 0 and bits 4–6. "
     "Putting bit 0 here is what makes <i>adjacent lanes share a column of "
     "B</i>, which halves the shared-load wavefronts.", ""],
], [1.0, 1.15, 4.1, 0.65])

h2("Which part of C this thread owns")

table([
    ["Name", "Value", "What it means", "New"],
    ["<font face='Courier'>m0</font>", "<font face='Courier'>ty*4</font>, "
     "0…60", "First of this thread's two row groups in the CTA tile. Covers "
     "rows <font face='Courier'>m0 … m0+3</font>.", ""],
    ["<font face='Courier'>m1</font>", "<font face='Courier'>m0 + 64</font>",
     "Second row group — deliberately 64 rows away, not adjacent, so a warp's "
     "accesses spread across banks.", ""],
    ["<font face='Courier'>n0</font>", "<font face='Courier'>tx*4</font>, "
     "0…60", "First column group. Covers columns "
     "<font face='Courier'>n0 … n0+3</font>.", ""],
    ["<font face='Courier'>n1</font>", "<font face='Courier'>n0 + 64</font>",
     "Second column group. So the thread's 8×8 sub-tile is really four 4×4 "
     "corners at (m0,n0), (m0,n1), (m1,n0), (m1,n1).", ""],
], [1.0, 1.15, 4.1, 0.65])

h2("Which float4 this thread stages from global memory")

table([
    ["Name", "Value", "What it means", "New"],
    ["<font face='Courier'>a_row</font>",
     "<font face='Courier'>tid/2</font>, 0…127",
     "Row of the 128×8 <i>A</i> slab this thread loads from. Two threads "
     "cover each row (8 floats = two "
     "<font face='Courier'>float4</font>s).", ""],
    ["<font face='Courier'>a_col</font>",
     "<font face='Courier'>(tid%2)*4</font>, 0 or 4",
     "Which half of that row — i.e. the offset along <i>k</i>.", ""],
    ["<font face='Courier'>b_row</font>",
     "<font face='Courier'>tid/32</font>, 0…7",
     "Which of the 8 <i>k</i>-rows of the 8×128 <i>B</i> slab this thread "
     "loads from.", ""],
    ["<font face='Courier'>b_col</font>",
     "<font face='Courier'>(tid%32)*4</font>, 0…124",
     "Offset along <i>n</i> within that row. 32 threads × 4 floats = 128 "
     "columns, so one warp covers a whole row.", ""],
], [1.0, 1.15, 4.1, 0.65])

h2("Storage")

table([
    ["Name", "Type", "What it means", "New"],
    ["<font face='Courier'>tiles[2]</font>",
     "<font face='Courier'>__shared__ Tile</font>",
     "The two double-buffer slots, 16,640 B total. Contiguous, which is what "
     "makes <font face='Courier'>FLIP</font> the stride between them.",
     "<b>yes</b>"],
    ["<font face='Courier'>acc[8][8]</font>", "registers, zeroed",
     "This thread's 64 running sums — its piece of <i>C</i>. Never leaves "
     "registers; the profiler confirms zero spills.", ""],
    ["<font face='Courier'>a[8], b[8]</font>", "registers, "
     "<font face='Courier'>alignas(16)</font>",
     "The 8+8 operands for one <i>k</i>-step, loaded from shared memory. 16 "
     "values feed 64 FFMAs — that ratio is why register tiling exists.", ""],
    ["<font face='Courier'>a4, b4</font>",
     "<font face='Courier'>float4</font> registers",
     "The <i>in-flight</i> tile: data loaded from global memory at the top of "
     "an iteration and not stored to shared until the bottom. Holding these "
     "live across <font face='Courier'>compute_tile</font> is what hides "
     "global latency.", ""],
], [1.0, 1.15, 4.1, 0.65])

h2("The pointers — this is where 09 differs")

table([
    ["Name", "Type", "What it means", "New"],
    ["<font face='Courier'>pA</font>",
     "<font face='Courier'>const float*</font>",
     "Running global pointer to <i>this thread's</i> "
     "<font face='Courier'>float4</font> of A. Formed once, then only ever "
     "<font face='Courier'>+= BK</font>. Replaces 08's "
     "<font face='Courier'>&amp;A[a_row*K + k0 + a_col]</font>.",
     "<b>yes</b>"],
    ["<font face='Courier'>pB</font>",
     "<font face='Courier'>const float*</font>",
     "Same for B. Replaces 08's "
     "<font face='Courier'>&amp;B[(k0+b_row)*N + b_col]</font> — <b>the "
     "multiply by the runtime value N</b>.", "<b>yes</b>"],
    ["<font face='Courier'>stepB</font>",
     "<font face='Courier'>const long long</font>",
     "<font face='Courier'>BK * N</font> — how far "
     "<font face='Courier'>pB</font> advances per <i>k</i>-step, in floats. "
     "Computed <b>once per thread</b> instead of once per iteration.",
     "<b>yes</b>"],
    ["<font face='Courier'>wrA</font>",
     "<font face='Courier'>float* const</font>",
     "Shared-memory <b>write</b> base for A, in buffer 0, with "
     "<font face='Courier'>a_col</font> and "
     "<font face='Courier'>a_row</font> already folded in. Frozen.",
     "<b>yes</b>"],
    ["<font face='Courier'>wrB</font>",
     "<font face='Courier'>float* const</font>",
     "Write base for B in buffer 0, with "
     "<font face='Courier'>b_row</font>/<font face='Courier'>b_col</font> "
     "folded in. Frozen.", "<b>yes</b>"],
    ["<font face='Courier'>rdA</font>",
     "<font face='Courier'>const float* const</font>",
     "Shared-memory <b>read</b> base for A in buffer 0, with "
     "<font face='Courier'>m0</font> folded in. Frozen — which is exactly "
     "why <font face='Courier'>m0</font> <i>can</i> be folded in (§4.15).",
     "<b>yes</b>"],
    ["<font face='Courier'>rdB</font>",
     "<font face='Courier'>const float* const</font>",
     "Read base for B in buffer 0, with "
     "<font face='Courier'>n0</font> folded in. Frozen.", "<b>yes</b>"],
    ["<font face='Courier'>off</font>",
     "<font face='Courier'>int</font>, 0 or FLIP",
     "<b>The only mutable loop-carried state in the kernel.</b> Byte offset "
     "of the buffer currently being <i>read</i>; "
     "<font face='Courier'>FLIP - off</font> is the one being written.",
     "<b>yes</b>"],
    ["<font face='Courier'>p</font>",
     "<font face='Courier'>float* const</font>",
     "Local to <font face='Courier'>store_tile</font>: "
     "<font face='Courier'>at(wrA, off)</font>, the write base adjusted for "
     "the current buffer.", "<b>yes</b>"],
    ["<font face='Courier'>pa, pb</font>",
     "<font face='Courier'>const float* const</font>",
     "Local to <font face='Courier'>compute_tile</font>: "
     "<font face='Courier'>at(rdA, off)</font> and "
     "<font face='Courier'>at(rdB, off)</font>. Computed <b>once</b> at the "
     "top, so the 8 unrolled <i>k</i>-steps address off them with pure "
     "immediates.", "<b>yes</b>"],
], [1.0, 1.15, 4.1, 0.65])

h2("Loop variables")

table([
    ["Name", "Range", "What it means", "New"],
    ["<font face='Courier'>k0</font>", "<font face='Courier'>BK … K</font> "
     "step <font face='Courier'>BK</font>",
     "Main-loop induction variable — which <i>k</i>-tile is being "
     "<b>prefetched</b>. Starts at BK, not 0, because the prologue already "
     "loaded tile 0. 511 iterations. In 09 it is <i>only</i> a loop counter; "
     "in 08 it also feeds the address arithmetic.", ""],
    ["<font face='Courier'>k</font>", "0…7",
     "Inner <i>k</i>-step within a tile. Fully unrolled, so it is a "
     "compile-time constant in the generated code — which is what makes "
     "<font face='Courier'>k * (BM+APAD)</font> a free immediate.", ""],
    ["<font face='Courier'>m, n</font>", "0…7",
     "Indices into the 8×8 accumulator block. Both fully unrolled, so "
     "<font face='Courier'>acc[m][n]</font> resolves to a named register.",
     ""],
    ["<font face='Courier'>row</font>", "epilogue only",
     "Un-splits the row halves: accumulator rows 0–3 belong at "
     "<font face='Courier'>m0</font>, rows 4–7 at "
     "<font face='Courier'>m1</font>.", ""],
], [1.0, 1.15, 4.1, 0.65])

h2("Functions and lambdas")

table([
    ["Name", "Kind", "What it does", "New"],
    ["<font face='Courier'>at(p, bytes)</font>", "template function",
     "Moves pointer <font face='Courier'>p</font> forward by a literal "
     "<i>byte</i> count (not an element count) by routing through "
     "<font face='Courier'>char*</font>. Compiles to a single add.",
     "<b>yes</b>"],
    ["<font face='Courier'>load_tile</font>", "lambda",
     "Global → registers. Issues both "
     "<font face='Courier'>LDG</font>s and bumps "
     "<font face='Courier'>pA</font>/<font face='Courier'>pB</font>. Does "
     "<b>not</b> wait for the data.", ""],
    ["<font face='Courier'>store_tile(off,…)</font>", "lambda",
     "Registers → shared, transposing A on the way in. "
     "<font face='Courier'>off</font> selects the buffer.", ""],
    ["<font face='Courier'>compute_tile(off)</font>", "lambda",
     "Shared → registers → 512 FFMAs. "
     "<font face='Courier'>off</font> selects the buffer.", ""],
], [1.0, 1.15, 4.1, 0.65])

note("<b>Read the \"New\" column as the diff.</b> Eleven names, and every one "
     "of them exists to replace a runtime multiply or a mutable register with "
     "a compile-time constant or a frozen pointer. There is no new "
     "<i>work</i> in 09 — only new <i>names for addresses that stopped "
     "moving</i>.")

# ---------------------------------------------------------------------------
story.append(PageBreak())
h1("4.1  The header comment: the hypothesis being tested")

code("""
// double_buffer_pairs with the per-tile address multiplies removed. Same lane
// layout, loads, stores and FFMAs.
//
// double_buffer_pairs runs 3 IMADs per warp per tile. They use the FMA pipe, so
// each one takes a slot an FFMA could have had: 2,160 M FMA-pipe instructions
// against cuBLAS's 2,148 M.
// CHECK: smsp__inst_executed_pipe_fma.sum should fall to about 2,152 M (one
// IMAD.WIDE survives: ptxas uses it to advance pB).
""")

p("Every kernel in this ladder opens with a hypothesis and the counter that "
  "will falsify it. This one is unusually specific, and it is worth noting "
  "that it was <b>correct to three significant figures</b>: the measured "
  "value is 2,151,792,640 — \"about 2,152 M\" — and 08's is 2,160,173,056, "
  "\"2,160 M\". It even predicts that exactly one integer multiply survives, "
  "and the measurement agrees: 1.03 per warp-iteration.")

note("<b>Why this matters for reading the rest of the file.</b> The file has "
     "exactly one goal: remove integer multiplies from the address path "
     "without changing a single load, store or FFMA. Every construct below is "
     "in service of that, and nothing else. If a line looks gratuitously "
     "clever, the question to ask is \"which multiply does this remove?\"")

h1("4.2  The tile constants, and why APAD exists")

code("""
constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8, TN = 8;
constexpr int APAD = 4;  // keeps the transposed A stores off one bank
""")

p("Five tile parameters fix the shape: a block owns a 128×128 tile of C, "
  "staged 8 k-steps at a time; a thread owns an 8×8 sub-tile of that in "
  "registers. 256 threads × 64 accumulators = 16,384 = 128×128, so the cover "
  "is exact with no thread idle.")

p("<font face='Courier'>APAD</font> is the one that matters here, for a "
  "reason that only shows up three sections later. A is stored "
  "<b>transposed</b> in shared memory, so a warp's stores to it land in a "
  "column — stride <font face='Courier'>BM</font> = 128 floats apart. Shared "
  "memory has 32 banks of 4 bytes, so a stride of 128 floats puts every "
  "thread on bank <font face='Courier'>(128 × i) mod 32 = 0</font>: all 32 "
  "lanes hitting one bank, serialised 32 ways. Padding each row by 4 floats "
  "makes the stride 132, and <font face='Courier'>132 mod 32 = 4</font>, "
  "which spreads them.")

note("<b>The side effect to remember.</b> Padding A and not B makes their "
     "buffers <i>different sizes</i>: A is 8 × 132 × 4 = <b>4224</b> bytes, B "
     "is 8 × 128 × 4 = <b>4096</b>. A bank-conflict fix, made for a totally "
     "unrelated reason, has just introduced an asymmetry into the address "
     "arithmetic. Section 4.3 is about containing it, and Section 4.11 is "
     "about what it costs 08 when it is not contained — 4224 is not a power "
     "of two, so scaling by it needs a real multiply rather than a shift.")

h1("4.3  <font face='Courier'>struct Tile</font> — the layout decision")

code("""
struct alignas(16) Tile {
  float A[BK][BM + APAD];  // transposed and padded: A[k][m]
  float B[BK][BN];         // B[k][n]
};
""")

p("This is the first real divergence from the other two kernels, and it is "
  "the <b>enabling change</b> for everything that follows. Both 08 and "
  "<font face='Courier'>radom</font> declare the two buffers as separate "
  "arrays:")

code("""
// 08_double_buffer_pairs.cu:24-25 and radom.cu:24-25
__shared__ float As[2][BK][BM + APAD];
__shared__ float Bs[2][BK][BN];
""")

p("Same 16,640 bytes either way — the profiler confirms "
  "<font face='Courier'>launch__shared_mem_per_block_static = 16,640</font> "
  "for all three. But the <i>ordering</i> is different, and the ordering "
  "decides whether one number can describe the flip:")

code("""
   08 and radom                        09_double_buffer_ptr

   +------------+ 0                    +------------+ 0
   |   As[0]    | 4224 B               |  t[0].A    | 4224 B
   +------------+ 4224  <-- +4224      +------------+ 4224
   |   As[1]    | 4224 B               |  t[0].B    | 4096 B
   +------------+ 8448                 +------------+ 8320  <-- +8320
   |   Bs[0]    | 4096 B               |  t[1].A    | 4224 B
   +------------+ 12544 <-- +4096      +------------+ 12544
   |   Bs[1]    | 4096 B               |  t[1].B    | 4096 B
   +------------+ 16640                +------------+ 16640

   "next buffer" for A  = +4224        "next buffer" for A  = +8320
   "next buffer" for B  = +4096        "next buffer" for B  = +8320

   TWO different numbers                ONE number, for both
""")

p("C++ guarantees that struct fields are laid out in declaration order and "
  "contiguously, and that an array of structs is contiguous too. So "
  "<font face='Courier'>&amp;tiles[1].A</font> is "
  "<font face='Courier'>sizeof(Tile)</font> bytes past "
  "<font face='Courier'>&amp;tiles[0].A</font>, and "
  "<font face='Courier'>&amp;tiles[1].B</font> is "
  "<font face='Courier'>sizeof(Tile)</font> bytes past "
  "<font face='Courier'>&amp;tiles[0].B</font> — the <i>same</i> number for "
  "both fields, despite their different sizes. That is a language guarantee, "
  "not a hopeful assumption.")

p("The source says so directly at line 36: <i>\"A and B sit in one struct so "
  "both flip with the same offset.\"</i> Interleaving them makes the "
  "<font face='Courier'>APAD</font> asymmetry invisible to the address path. "
  "\"Advance to the next buffer\" becomes one quantity, "
  "<font face='Courier'>sizeof(Tile) = 8320</font>, valid for a pointer into "
  "A and a pointer into B alike.")

h2("<font face='Courier'>alignas(16)</font>")

p("The kernel reads 16-byte <font face='Courier'>float4</font> values out of "
  "these arrays, and a misaligned 128-bit access is illegal on this hardware. "
  "<font face='Courier'>alignas(16)</font> states the requirement in the "
  "source rather than relying on the compiler's default placement — which is "
  "what 08 and <font face='Courier'>radom</font> do. All three work today "
  "(<font face='Courier'>BM + APAD = 132</font> floats = 528 bytes is a "
  "multiple of 16, and every per-thread offset is a multiple of 4 floats), "
  "but only 09 says so.")

h1("4.4  <font face='Courier'>at()</font> — moving a pointer by bytes")

code("""
// p moved by a byte offset. An add, where tiles[buf].A[k][m] needs a multiply.
template <typename T>
__device__ __forceinline__ T* at(T* p, int bytes) {
  return reinterpret_cast<T*>(reinterpret_cast<char*>(p) + bytes);
}
""")

p("The comment is the whole justification, and it names the enemy: "
  "<font face='Courier'>tiles[buf].A[k][m]</font> <b>needs a multiply</b>.")

p("Why the detour through <font face='Courier'>char*</font>? Because in C++, "
  "adding an integer to a pointer does not add that many bytes — it adds that "
  "many <i>elements</i>:")

code("""
  float* p;   p + 1   advances 4 bytes   (sizeof(float) == 4)
  char*  q;   q + 1   advances 1 byte    (sizeof(char)  == 1)
""")

p("So <font face='Courier'>somefloatptr + 8320</font> would move "
  "4 × 8320 = 33,280 bytes — twice past the end of the entire shared "
  "allocation. Casting to <font face='Courier'>char*</font> makes "
  "<font face='Courier'>+ bytes</font> mean literally \"plus that many "
  "bytes\", and casting back restores the type. The template lets the same "
  "helper serve both <font face='Courier'>float*</font> (write pointers) and "
  "<font face='Courier'>const float*</font> (read pointers), which are "
  "distinct types. <font face='Courier'>__forceinline__</font> ensures there "
  "is no function in the generated code — just an add.")

note("<b>What this buys, concretely.</b> "
     "<font face='Courier'>As[buf][k][m]</font> with a runtime "
     "<font face='Courier'>buf</font> compiles to "
     "<font face='Courier'>base + buf × 4224 + k × 528 + m × 4</font>. That "
     "<font face='Courier'>buf × 4224</font> is a genuine multiply — 4224 is "
     "128 × 33, not a power of two, so it cannot be a shift. "
     "<font face='Courier'>at(p, off)</font> compiles to "
     "<font face='Courier'>p + off</font>: one add, on the ALU pipe, with the "
     "multiply gone entirely.")

h1("4.5  The launch configuration")

code("""
template <int MIN_CTAS>
__global__ void __launch_bounds__(256, MIN_CTAS)
kernel(int M, int N, int K, const float* __restrict__ A,
       const float* __restrict__ B, float* __restrict__ C) {
""")

bullets([
    "<b><font face='Courier'>__global__</font></b> — a GPU entry point, "
    "launched from the host with "
    "<font face='Courier'>&lt;&lt;&lt;grid, block&gt;&gt;&gt;</font>.",

    "<b><font face='Courier'>__launch_bounds__(256, MIN_CTAS)</font></b> — a "
    "promise of 256 threads per block and a request for at least "
    "<font face='Courier'>MIN_CTAS</font> blocks resident per SM. The kernel "
    "is registered with <font face='Courier'>MIN_CTAS = 2</font>, which caps "
    "<font face='Courier'>ptxas</font> at 128 registers per thread. Without "
    "the cap the allocator would take more registers and drop to one block "
    "per SM, halving occupancy — the \"register cliff\" the comment refers "
    "to. Measured: 126 registers, 2 blocks/SM, 50% theoretical occupancy.",

    "<b><font face='Courier'>__restrict__</font></b> — a promise that no two "
    "of these pointers alias. Without it the compiler must assume a write "
    "through <font face='Courier'>C</font> could change "
    "<font face='Courier'>A</font> or <font face='Courier'>B</font>, and "
    "cannot keep the 64 accumulators in registers across stores. This is "
    "load-bearing, not decorative.",

    "<b><font face='Courier'>template &lt;int MIN_CTAS&gt;</font></b> — an "
    "integer template parameter, so one source file compiles into several "
    "kernels differing only by that constant, for autotuning.",
])

h1("4.6  The shared allocation")

code("""
// 2 x (8 x 132 + 8 x 128) floats = 16,640 B per CTA. Shared memory allows 3
// CTAs per SM at that size, so it is still not the occupancy limiter.
__shared__ Tile tiles[2];
""")

p("Two <font face='Courier'>Tile</font>s — the two buffers of Section 1 — as "
  "a single contiguous array, which is what makes "
  "<font face='Courier'>sizeof(Tile)</font> the stride between them. The "
  "comment is checking that shared memory is <i>not</i> the thing limiting "
  "occupancy, and the profiler confirms it: "
  "<font face='Courier'>launch__occupancy_limit_shared_mem = 3</font> blocks "
  "versus <font face='Courier'>launch__occupancy_limit_registers = 2</font>. "
  "Registers are the binding constraint, so there is no point shrinking the "
  "tiles.")

h1("4.7  The lane layout")

code("""
const int tid = threadIdx.x;
// Lane layout from maxas (Scott Gray's hand-written SGEMM). Neighbouring lanes
// pair up on the same float4 of B and alternate between two float4s of A.
// Per 16 lanes: 8 distinct float4s of B (128 B) and 2 of A.
const int tx = ((tid >> 1) & 7) | ((tid >> 7) << 3);  // 0..15
const int ty = (tid & 1) | (((tid >> 4) & 7) << 1);   // 0..15
""")

p("This is bit-for-bit identical in all three kernels and is <i>not</i> part "
  "of the difference being studied — it is inherited from 08, whose own "
  "hypothesis was about this layout. It is worth understanding anyway, "
  "because it explains the "
  "<font face='Courier'>SMEM wavefronts / inst (ld) = 2.00</font> line that "
  "all three reports share.")

p("A warp's 32 lanes must collectively read their A- and B-slices from shared "
  "memory. The hardware services a 128-bit load in <b>wavefronts</b>: it can "
  "deliver 128 bytes per wavefront, so 32 lanes × 16 bytes = 512 bytes needs "
  "<i>at least</i> 4 — unless lanes share data, in which case broadcast "
  "applies. The maxas layout pairs neighbouring lanes onto the same "
  "<font face='Courier'>float4</font> of B, so each pair costs what one lane "
  "would, and the measured cost is <b>2.00 wavefronts per instruction — the "
  "minimum</b>, against 3.0 for the naive 16×2 arrangement.")

p("The bit-twiddling is just an unusual mapping of a linear thread id onto a "
  "16×16 grid: <font face='Courier'>tx</font> takes bits 1–3 and bit 7, "
  "<font face='Courier'>ty</font> takes bit 0 and bits 4–6. Bit 0 landing in "
  "<font face='Courier'>ty</font> rather than "
  "<font face='Courier'>tx</font> is what makes adjacent lanes share a column "
  "of B.")

h1("4.8  Splitting the register tile in half")

code("""
// Split columns AND split rows: two 4-wide groups 64 apart in each direction.
const int n0 = tx * 4;
const int n1 = tx * 4 + BN / 2;
const int m0 = ty * 4;
const int m1 = ty * 4 + BM / 2;
""")

p("A thread's 8×8 sub-tile is not a contiguous 8×8 square. It is four 4×4 "
  "corners: rows <font face='Courier'>m0..m0+3</font> and "
  "<font face='Courier'>m1..m1+3</font>, columns "
  "<font face='Courier'>n0..n0+3</font> and "
  "<font face='Courier'>n1..n1+3</font>, with the halves 64 apart.")

p("The reason is vector width. A thread needs 8 values of A and 8 of B per "
  "k-step. Fetching 8 contiguous floats would be two "
  "<font face='Courier'>float4</font> loads anyway, so splitting them 64 "
  "apart costs nothing in instruction count — and it spreads the warp's "
  "accesses across the banks instead of concentrating 16 lanes on one "
  "128-byte region. Four loads per k-step, 32 per iteration, exactly as the "
  "budget table shows.")

p("These four values are per-thread but <b>fixed for the whole kernel</b> — a "
  "thread's slice never moves. Section 4.12 exploits that.")

h1("4.9  Block and staging offsets")

code("""
A += blockIdx.y * BM * K;
B += blockIdx.x * BN;
C += blockIdx.y * BM * N + blockIdx.x * BN;

const int a_row = tid / 2;        const int b_row = tid / 32;
const int a_col = (tid % 2) * 4;  const int b_col = (tid % 32) * 4;
""")

p("The first three lines advance the global pointers to this block's tile, "
  "once, outside any loop. The next four decide which "
  "<font face='Courier'>float4</font> of the staging tile each thread is "
  "responsible for.")

p("The arithmetic is forced: a BM×BK slab of A is 128 × 8 = 1024 floats = "
  "exactly 256 threads × one <font face='Courier'>float4</font>. So the whole "
  "staging load is <b>one vector instruction per thread</b> — no loop, no "
  "predicate, no leftovers. For A, 2 threads cover a row of 8 "
  "(<font face='Courier'>a_row = tid/2</font>, "
  "<font face='Courier'>a_col ∈ {0,4}</font>); for B, 32 threads cover a row "
  "of 128. That is the <font face='Courier'>LDG = 2</font> row of the budget "
  "table, and the "
  "<font face='Courier'>global sector efficiency = 104.6%</font> line "
  "confirming the loads are fully coalesced.")

h1("4.10  The register tile")

code("""
float acc[TM][TN] = {};
alignas(16) float a[TM], b[TN];
""")

p("<font face='Courier'>acc</font> is 64 floats, zero-initialised — the "
  "thread's running sum. It lives in <b>registers</b>, not memory, because "
  "after <font face='Courier'>#pragma unroll</font> every index into it is a "
  "compile-time constant. That is most of the 126-register budget, and it is "
  "why the kernel is register-bound. The profiler confirms nothing escaped: "
  "<font face='Courier'>local (spill) sectors ld+st = 0</font>.")

p("<font face='Courier'>a</font> and <font face='Courier'>b</font> are the "
  "8+8 operands for one k-step. "
  "<font face='Courier'>alignas(16)</font> is required because Section 4.15 "
  "writes them through a <font face='Courier'>float4*</font> cast. 08 omits "
  "it — <font face='Courier'>float a[TM], b[TN];</font> — and gets away with "
  "it, but 09 states the requirement.")

h1("4.11  Global pointers that only ever increment "
   "<font color='#8a2a12'>[removes 2 IMADs]</font>")

code("""
// Every address is formed once here and only moved by adds in the loop.
const float* pA = &A[a_row * K + a_col];
const float* pB = &B[b_row * N + b_col];
const long long stepB = static_cast<long long>(BK) * N;

auto load_tile = [&](float4& a4, float4& b4) {
  a4 = *reinterpret_cast<const float4*>(pA);
  b4 = *reinterpret_cast<const float4*>(pB);
  pA += BK;
  pB += stepB;
};
""")

p("This is the first of the two places where 09 beats 08, and it is a "
  "textbook application of <b>strength reduction</b>: replacing a multiply "
  "inside a loop with an add. Here is what 08 writes instead:")

code("""
// 08_double_buffer_pairs.cu:54-57
auto load_tile = [&](int k0, float4& a4, float4& b4) {
  a4 = *reinterpret_cast<const float4*>(&A[a_row * K + k0 + a_col]);
  b4 = *reinterpret_cast<const float4*>(&B[(k0 + b_row) * N + b_col]);
};                                        ^^^^^^^^^^^^^^^^^
                                          a multiply by N, every iteration
""")

p("08 rebuilds both addresses from scratch on every iteration, out of the "
  "loop variable <font face='Courier'>k0</font>. The A address is tolerable: "
  "<font face='Courier'>a_row * K</font> is loop-invariant and hoists out, "
  "leaving an add. The B address is not: "
  "<font face='Courier'>(k0 + b_row) * N</font> multiplies by "
  "<font face='Courier'>N</font>, which is a <b>runtime function "
  "argument</b>. The compiler cannot know it, cannot turn it into a shift, "
  "and cannot hoist it because <font face='Courier'>k0</font> changes. It "
  "must emit a real <font face='Courier'>IMAD</font> — and because the result "
  "feeds a 64-bit address, an <font face='Courier'>IMAD.WIDE</font>, on the "
  "FMA pipe.")

p("09 observes that consecutive iterations differ by a <i>constant</i>: "
  "advancing one k-step moves <font face='Courier'>pA</font> by "
  "<font face='Courier'>BK</font> floats and "
  "<font face='Courier'>pB</font> by "
  "<font face='Courier'>BK × N</font> floats. So compute each address once "
  "before the loop, then only ever add. The multiply by "
  "<font face='Courier'>N</font> happens <b>once per thread</b> instead of "
  "once per iteration — 511× less often.")

code("""
  08:   addr = base + (k0 + b_row) * N + b_col     every iteration: IMAD.WIDE
  09:   addr = pB;  pB += stepB                    every iteration: an add
        (stepB = BK * N computed ONCE, before the loop)
""")

note("<b>Why <font face='Courier'>stepB</font> is "
     "<font face='Courier'>long long</font>.</b> Adding a 32-bit "
     "<font face='Courier'>int</font> to a 64-bit pointer requires a sign "
     "extension, which <font face='Courier'>ptxas</font> typically folds into "
     "an <font face='Courier'>IMAD.WIDE</font> — back on the FMA pipe. "
     "Widening it to <font face='Courier'>long long</font> was meant to make "
     "the add a plain 64-bit add. "
     "<font face='Courier'>radom.cu:55</font> keeps "
     "<font face='Courier'>const int strideB</font>. <b>It made no measurable "
     "difference</b>: both land on exactly "
     "<font face='Courier'>pipe_fma = 2,151,792,640</font>, 1.03 per "
     "warp-iteration. One integer multiply survives in both, exactly as the "
     "header comment predicted.")

caveat("Whether that one survivor is the predicted "
       "<font face='Courier'>IMAD.WIDE</font> on "
       "<font face='Courier'>pB</font>, or an "
       "<font face='Courier'>IMAD.MOV.U32</font> — which "
       "<font face='Courier'>ptxas</font> routinely emits as a "
       "<font face='Courier'>MOV</font> substitute specifically to offload "
       "the ALU pipe — cannot be decided from counters. They are "
       "indistinguishable at this level. "
       "<font face='Courier'>./colab.sh sass 09_double_buffer_ptr</font> "
       "would answer it in one line.")

h1("4.12  The frozen bases and FLIP "
   "<font color='#8a2a12'>[removes 1 IMAD and 8 MOVs]</font>")

code("""
float* const wrA = &tiles[0].A[a_col][a_row];
float* const wrB = &tiles[0].B[b_row][b_col];
const float* const rdA = &tiles[0].A[0][m0];
const float* const rdB = &tiles[0].B[0][n0];
constexpr int FLIP = sizeof(Tile);
""")

p("Five lines, and they are the heart of the file. Three things are happening "
  "at once.")

h2("(a) Every per-thread offset is folded in once, here")

p("<font face='Courier'>a_col</font>, "
  "<font face='Courier'>a_row</font>, "
  "<font face='Courier'>m0</font>, <font face='Courier'>n0</font> — all the "
  "per-thread values from Sections 4.8 and 4.9 — are baked into these four "
  "pointers <b>before the loop starts</b>. Inside the loop, every shared "
  "access is <font face='Courier'>base + a compile-time constant</font>, "
  "which is exactly the free-immediate shape from Section 2.")

h2("(b) The pointers are <font face='Courier'>const</font>, and that is the "
   "optimisation")

p("Read a pointer declaration <b>right to left</b>: "
  "<font face='Courier'>float* const wrA</font> is \"<font face='Courier'>wrA"
  "</font> is a <font face='Courier'>const</font> pointer to "
  "<font face='Courier'>float</font>\" — the <i>pointer</i> is frozen, not "
  "the data. It must be initialised at its declaration and can never be "
  "reassigned. Compare:")

code("""
  const float*  p;    the DATA is frozen;    p = q;   is still legal
  float* const  p;    the POINTER is frozen; *p = 1;  is still legal

  // 09_double_buffer_ptr.cu:69-72     // radom.cu:69-72
  float* const wrA = ...;              float* readAs  = &As[1][0][0];
  float* const wrB = ...;              float* writeAs = &As[0][0][0];
  const float* const rdA = ...;        float* readBs  = &Bs[1][0][0];
  const float* const rdB = ...;        float* writeBs = &Bs[0][0][0];
         ^^^^^                                ^
         frozen: nothing to maintain          plain: must be shuffled every
         across the loop's back edge          iteration -- the 8 MOVs
""")

note("<b>The <font face='Courier'>const</font> is not documentation — it is "
     "the optimisation, written in the type system.</b> "
     "<font face='Courier'>radom.cu</font> <i>cannot</i> write "
     "<font face='Courier'>float* const</font>, because "
     "<font face='Courier'>swap_buffers()</font> reassigns these pointers and "
     "the code would not compile. The missing keyword is the syntactic tell "
     "for the entire 33.6-million-instruction difference: if a pointer cannot "
     "be declared <font face='Courier'>const</font>, it is loop-carried "
     "state, and loop-carried state costs instructions.")

h2("(c) Why swapping pointers in a loop is expensive")

p("This is the genuinely non-obvious part. Surely a compiler can implement a "
  "swap for free, just by <i>relabelling</i> which register it calls "
  "<font face='Courier'>readAs</font>? In straight-line code, yes. In a loop, "
  "no — and the reason is the back edge:")

code("""
          +---------------------------------------------------+
          |  top of loop:                                     |
          |     the compiled code here is ONE fixed sequence  |
   +----->|     of instructions. It was emitted assuming      |
   |      |     readAs lives in R8, writeAs lives in R12.     |
   |      |     It cannot "assume differently" on alternate   |
   |      |     trips -- there is only one copy of the code.  |
   |      +---------------------------------------------------+
   |                           |
   |                   ...loop body...
   |                           |
   |      +---------------------------------------------------+
   |      |  bottom: swap_buffers()                           |
   |      |     the value that must be readAs next time is    |
   |      |     currently sitting in R12, not R8.             |
   |      |     So it must be PHYSICALLY MOVED into R8.       |
   +------+---------------------------------------------------+
             the back edge: registers must be restored to the
             exact layout the top of the loop expects
""")

p("Renaming only works if you can emit a different instruction. Here you "
  "cannot, because the same instruction executes on both the even and the odd "
  "trip. So the values must be physically shuffled back into the registers "
  "the loop header expects. Four 64-bit pointers = 8 32-bit registers of "
  "mutable loop-carried state, and the counters say that costs exactly 8 ALU "
  "operations per trip.")

note("<b>The escape hatch the compiler did not take.</b> There is a standard "
     "fix: unroll the loop by two. Then there are two copies of the body — "
     "the first using R8 as read and R12 as write, the second the other way "
     "round — and the swap becomes pure relabelling, costing nothing. "
     "<font face='Courier'>ptxas</font> did not do this for "
     "<font face='Courier'>radom.cu</font>. 09 gets the same effect by "
     "construction rather than by hoping the compiler notices.")

h2("(d) And why FLIP can be a single constant")

p("The only loop-carried state left in 09 is the integer "
  "<font face='Courier'>off</font>, which alternates between "
  "<font face='Courier'>0</font> and "
  "<font face='Courier'>FLIP</font> — both known at compile time, because "
  "<font face='Courier'>constexpr</font> means \"evaluated by the compiler\" "
  "and <font face='Courier'>sizeof</font> is a compile-time operator. And "
  "<font face='Courier'>FLIP</font> can be a <i>single</i> constant only "
  "because of the <font face='Courier'>struct</font> in Section 4.3.")

p("This is also where 08's third integer multiply dies. 08 writes "
  "<font face='Courier'>As[buf][k][m]</font> with "
  "<font face='Courier'>buf</font> a runtime variable, which compiles to "
  "<font face='Courier'>base + buf × 4224 + …</font>. As Section 4.2 noted, "
  "4224 = 128 × 33 is not a power of two, so that scaling is a real "
  "<font face='Courier'>IMAD</font>, not a shift. (B's stride, 4096, "
  "<i>is</i> a power of two and could be a shift — which is consistent with "
  "the padding on A being what makes the difference.) In 09 the same "
  "selection is <font face='Courier'>at(wrA, off)</font>: an add.")

h1("4.13  <font face='Courier'>load_tile</font> and 4.14  "
   "<font face='Courier'>store_tile</font>")

code("""
// Registers -> shared, A transposed on the way in. off is 0 or FLIP.
auto store_tile = [&](int off, float4 a4, float4 b4) {
  float* const p = at(wrA, off);
  p[0 * (BM + APAD)] = a4.x;
  p[1 * (BM + APAD)] = a4.y;
  p[2 * (BM + APAD)] = a4.z;
  p[3 * (BM + APAD)] = a4.w;
  *reinterpret_cast<float4*>(at(wrB, off)) = b4;
};
""")

p("The transpose is the four scalar stores. A arrives from global memory as a "
  "<font face='Courier'>float4</font> of four consecutive elements along "
  "<i>k</i>, but shared memory holds A as "
  "<font face='Courier'>A[k][m]</font> — so those four values belong in four "
  "different rows, <font face='Courier'>BM + APAD</font> floats apart. They "
  "cannot be one vector store. That is the "
  "<font face='Courier'>STS = 5</font> row of the budget table: 4 scalar for "
  "A, 1 vector for B.")

p("Why transpose at all? Because the inner loop needs 8 values of A down a "
  "column of the tile. Storing A transposed turns that into a contiguous "
  "read, which is what lets Section 4.15 use "
  "<font face='Courier'>float4</font> loads. The cost is paid once per tile "
  "on the store side; the benefit is collected eight times per tile on the "
  "load side.")

p("<font face='Courier'>at(wrA, off)</font> and "
  "<font face='Courier'>at(wrB, off)</font> are the buffer selection — the "
  "<i>same</i> <font face='Courier'>off</font> for both, which is the entire "
  "payoff of the struct. The four row offsets "
  "<font face='Courier'>0, 1, 2, 3 × (BM + APAD)</font> are compile-time "
  "constants and land in the free immediate field.")

h1("4.15  <font face='Courier'>compute_tile</font> — where the work happens")

code("""
auto compute_tile = [&](int off) {
  const float* const pa = at(rdA, off);
  const float* const pb = at(rdB, off);
#pragma unroll
  for (int k = 0; k < BK; k++) {
    *reinterpret_cast<float4*>(&a[0]) =
        *reinterpret_cast<const float4*>(&pa[k * (BM + APAD)]);
    *reinterpret_cast<float4*>(&a[4]) =
        *reinterpret_cast<const float4*>(&pa[k * (BM + APAD) + BM / 2]);
    ... same for b from pb ...
#pragma unroll
    for (int m = 0; m < TM; m++)
#pragma unroll
      for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
  }
};
""")

p("Note the structure: the buffer selection happens <b>once</b>, at the top, "
  "into two more <font face='Courier'>const</font> pointers. The eight "
  "k-steps then address off those, with nothing but immediates. Compare "
  "<font face='Courier'>radom.cu</font>, which recomputes "
  "<font face='Courier'>readAs + k * 132</font> and then "
  "<font face='Courier'>+ m0</font> inside the loop — because its base keeps "
  "moving, the per-thread offset cannot be pre-folded and must be re-added. "
  "<b>Mutable state is contagious</b>: once the base became a per-iteration "
  "variable, every constant that would have been folded into it became a "
  "per-iteration addition too.")

h2("Why <font face='Courier'>#pragma unroll</font> matters here")

p("It instructs the compiler to replicate the body 8 times with "
  "<font face='Courier'>k</font> = 0…7 substituted in, instead of emitting a "
  "real loop. Once <font face='Courier'>k</font> is a literal, "
  "<font face='Courier'>k * (BM + APAD)</font> is a literal too, so it lands "
  "in the free immediate field. With a real loop it would be a runtime "
  "multiply on every access — 32 more of them per iteration.")

h2("Why the <font face='Courier'>float4</font> casts")

p("<font face='Courier'>float4</font> is a built-in 16-byte type. The cast "
  "says \"treat these four consecutive floats as one 128-bit object\", which "
  "lets the compiler emit a single <font face='Courier'>LDS.128</font> "
  "instead of four <font face='Courier'>LDS.32</font>. This is why the budget "
  "shows 32 shared loads per iteration rather than 128 — and it is only legal "
  "because of the alignment work in Sections 4.3 and 4.10.")

h2("The inner 8×8")

p("64 FFMAs per k-step, 512 per iteration, from 16 loaded values. That ratio "
  "— 8 operand loads feeding 64 multiply-adds — is the whole reason register "
  "tiling exists, and it is identical in all three kernels. It is also why "
  "the kernel is FMA-pipe bound at 97%, which Section 6 returns to.")

h1("4.16  Prologue and 4.17  the main loop")

code("""
// Prologue: tile 0 into buffer 0.
float4 a4, b4;
load_tile(a4, b4);
store_tile(0, a4, b4);
__syncthreads();

int off = 0;
for (int k0 = BK; k0 < K; k0 += BK) {
  load_tile(a4, b4);          // prefetch the next tile
  compute_tile(off);          // use the current one
  store_tile(FLIP - off, a4, b4);   // always the OTHER buffer
  __syncthreads();
  off = FLIP - off;
}
compute_tile(off);  // last tile
""")

p("<font face='Courier'>off</font> is 0 or "
  "<font face='Courier'>FLIP</font>; <font face='Courier'>FLIP - off</font> "
  "is therefore the other one. Reading from "
  "<font face='Courier'>off</font> and writing to "
  "<font face='Courier'>FLIP - off</font> guarantees the two never collide, "
  "and the single assignment at the bottom flips both roles at once.")

p("Compare how the other two express the same thing:")

code("""
  08:     int buf = 0;  ...  store_tile(buf ^ 1, ...);  buf ^= 1;
          -> buf is a runtime 0/1, so As[buf][k][m] needs buf * 4224  = IMAD

  radom:  swap_buffers();   // four pointers exchanged
          -> 8 registers of mutable state across the back edge        = 8 MOVs

  09:     off = FLIP - off; // one int, two compile-time values
          -> addresses are const base + constant offset               = free
""")

note("<b>A nice side effect of 09's form.</b> "
     "<font face='Courier'>radom.cu</font> needs a crossed initialisation "
     "(<font face='Courier'>read</font> → buffer 1, "
     "<font face='Courier'>write</font> → buffer 0) plus an extra "
     "<font face='Courier'>swap_buffers()</font> in the prologue at line 122 "
     "to get buffer 0 into the read slot. That prologue swap is the "
     "\"+ 9 × 8,192\" term in the exact decomposition of Section 3.1. 09 just "
     "sets <font face='Courier'>off = 0</font>.")

p("The loop runs from <font face='Courier'>k0 = BK</font>, not 0, and there "
  "is a trailing <font face='Courier'>compute_tile(off)</font> after it. That "
  "is the structural consequence of prefetching: at every point inside the "
  "loop the data being computed is one tile <i>behind</i> the data being "
  "loaded, so the first tile must be loaded before the loop and the last must "
  "be computed after it. 511 iterations for 512 tiles.")

h1("4.18  Epilogue")

code("""
#pragma unroll
for (int m = 0; m < TM; m++) {
  const int row = m < TM / 2 ? m0 + m : m1 + m - TM / 2;
  *reinterpret_cast<float4*>(&C[row * N + n0]) =
      make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
  *reinterpret_cast<float4*>(&C[row * N + n1]) =
      make_float4(acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
}
""")

p("The <font face='Courier'>?:</font> undoes the row split from Section 4.8: "
  "accumulator rows 0–3 belong at <font face='Courier'>m0</font>, rows 4–7 at "
  "<font face='Courier'>m1</font>. Two "
  "<font face='Courier'>float4</font> stores per row, 16 per thread, 131,072 "
  "store instructions for the whole launch — which is "
  "<font face='Courier'>l1tex__t_requests...op_st.sum = 131,072</font> in the "
  "report, at 100% sector efficiency.")

p("This runs once per thread, not once per iteration, so none of it is on the "
  "critical path and it is identical in all three kernels.")

h1("4.19  Registration")

code("""
template <int MIN_CTAS>
void launch(int M, int N, int K, const float* A, const float* B, float* C) {
  dim3 block(256);
  dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  kernel<MIN_CTAS><<<grid, block>>>(M, N, K, A, B, C);
}

REGISTER_KERNEL(90, "double_buffer_ptr", "Double Buffering, paired lanes, no index multiplies",
                "128x128x8 CTA, 2 SMEM buffers, 2 CTA/SM, paired lanes, pointer bumps", 128,
                double_buffer_ptr::launch<2>);
""")

p("<font face='Courier'>grid</font> is "
  "(4096/128)² = 32 × 32 = 1024 blocks, matching "
  "<font face='Courier'>launch__grid_size</font>. The leading "
  "<font face='Courier'>90</font> is the rung on the ladder — 08 registers at "
  "80, <font face='Courier'>radom</font> at 120 — and "
  "<font face='Courier'>launch&lt;2&gt;</font> picks "
  "<font face='Courier'>MIN_CTAS = 2</font>, the register cap from Section "
  "4.5. The <font face='Courier'>namespace</font> around the whole file lets "
  "every kernel in the ladder reuse the names "
  "<font face='Courier'>BM</font>, <font face='Courier'>kernel</font> and "
  "<font face='Courier'>launch</font> without colliding.")

# ---------------------------------------------------------------------------
story.append(PageBreak())
h1("Part III — What it bought")
h1("5. Every difference, in one table")

table([
    ["Where", "09 writes", "08 / radom write", "Why", "Cost removed"],
    ["4.3", "<font face='Courier'>struct Tile</font> with A and B "
     "interleaved",
     "separate <font face='Courier'>As[2]</font>, "
     "<font face='Courier'>Bs[2]</font> (both)",
     "Makes both buffers flip by the <b>same</b> byte count, so one constant "
     "suffices. <b>The enabling change</b> — the next two rows are only "
     "possible because of it.",
     "none on its own"],
    ["4.11", "<font face='Courier'>pA += BK</font>, "
     "<font face='Courier'>pB += stepB</font>",
     "<font face='Courier'>&amp;B[(k0+b_row)*N + b_col]</font> (08 only)",
     "Strength reduction: a multiply by the runtime value "
     "<font face='Courier'>N</font> becomes an add.",
     "<b>2 int muls/iter</b><br/>(FMA pipe)"],
    ["4.12", "<font face='Courier'>float* const</font> bases + "
     "<font face='Courier'>constexpr FLIP</font>",
     "<font face='Courier'>As[buf][k][m]</font> (08); four swapped pointers "
     "(radom)",
     "No mutable loop-carried pointer state, so nothing must be restored "
     "across the back edge; and no runtime "
     "<font face='Courier'>buf ×</font> scaling.",
     "<b>1 int mul/iter</b> vs 08<br/><b>8 MOVs/iter</b> vs radom"],
    ["4.15", "<font face='Courier'>m0</font>/<font face='Courier'>n0</font> "
     "pre-folded into the bases",
     "re-added inside the loop (radom)",
     "Only possible once the base stopped moving. A constant folded into a "
     "fixed pointer is free.",
     "included above"],
    ["4.11", "<font face='Courier'>long long stepB</font>",
     "<font face='Courier'>int strideB</font> (radom)",
     "Intended to drop a sign-extending "
     "<font face='Courier'>IMAD.WIDE</font>.",
     "<b>none measurable</b>"],
    ["4.3", "<font face='Courier'>alignas(16)</font>",
     "compiler default (both)",
     "States the alignment the "
     "<font face='Courier'>float4</font> accesses require.",
     "none — robustness"],
    ["—", "lane layout, tile shape, loads, FFMA loop, epilogue",
     "<b>identical, line for line</b>", "—", "identical counters"],
], [0.42, 1.55, 1.6, 2.1, 1.23])

h1("6. What the change is actually worth")

p("All three kernels were profiled at the same 0.90 GHz clock, so cycles and "
  "wall-clock tell the same story:")

table([
    ["", "08 pairs", "radom", "09 ptr"],
    ["cycles", "28,148,351", "28,183,164", "<b>28,053,931</b>"],
    ["duration", "31.306 ms", "31.332 ms", "<b>31.183 ms</b>"],
    ["instructions issued", "2,412.6 M", "2,408.6 M", "<b>2,354.0 M</b>"],
    ["FMA share of issued", "89.54%", "89.34%", "<b>91.41%</b>"],
    ["<b>FMA pipe utilisation</b>", "97.41%", "96.92%", "97.35%"],
    ["registers / thread", "123", "120", "126"],
    ["<b>vs 09, in cycles</b>", "+0.34%", "+0.46%", "—"],
], [1.85, 1.6, 1.6, 1.85], align_right=(1, 2, 3))

p("09 is the fastest of the three, by 0.34% over 08 and 0.46% over "
  "<font face='Courier'>radom</font>. Those are real but small, and the "
  "interesting question is why removing 58.7 million instructions bought so "
  "little.")

note("<b>The reason: the pipe was already nearly full.</b> At ~97% FMA-pipe "
     "utilisation there is only ~3% of headroom in the entire kernel. With 8 "
     "warps resident per SM there is enough warp-level parallelism that most "
     "of the bookkeeping was issuing in slots the FMA pipe could not have "
     "used anyway. You cannot win much by freeing a resource that is not the "
     "bottleneck. The stall profile agrees: all three report "
     "<font face='Courier'>math_pipe_throttle</font> ≈ 32% and "
     "<font face='Courier'>not_selected</font> ≈ 33% — warps waiting on the "
     "FMA pipe, or waiting behind another warp that is. None of them is "
     "waiting on addresses.")

p("Note the row that looks backwards: 08 has the <i>highest</i> FMA pipe "
  "utilisation (97.41%) and is still slower than 09. That is exactly the "
  "Section 2.2 point made visible. 08's pipe is busier because 12.7 M of "
  "those pipe-cycles are <font face='Courier'>IMAD</font>s computing "
  "addresses rather than FFMAs computing C. A busy pipe is only good if it is "
  "busy doing the work you wanted.")

h2("Why radom — which removed the same two IMADs — is the slowest")

p("<font face='Courier'>radom</font> is the most instructive of the three. It "
  "applied the strength reduction of Section 4.11 and reached the same "
  "<font face='Courier'>pipe_fma = 2,151,792,640</font> as 09, removing both "
  "expensive multiplies. But its pointer-swap mechanism then added back 8 ALU "
  "operations and ~6 further instructions per iteration, leaving it with a "
  "net saving over 08 of <b>one instruction per warp-iteration</b> — and, "
  "once measurement noise is allowed for, no speedup at all.")

p("It traded an expensive waste for a cheap one and roughly broke even. 09 "
  "removes both.")

h2("What this analysis does and does not establish")

bullets([
    "<b>Established, firmly.</b> Every instruction-count difference, and its "
    "exact decomposition into whole numbers per warp-iteration. These come "
    "from hardware counters, are deterministic, and close to the digit with "
    "no remainder.",

    "<b>Established, with a named gap.</b> That the removed instructions are "
    "the specific constructs identified in 4.11 and 4.12. The magnitudes, the "
    "clean decompositions and the source all point the same way, but "
    "instruction-level attribution needs "
    "<font face='Courier'>./colab.sh sass</font> on each kernel to confirm. "
    "One supporting data point: 09 uses <i>more</i> registers (126 vs 120) "
    "while executing <i>fewer</i> instructions, the signature of a compiler "
    "trading registers for unrolling.",

    "<b>Weakest claim in the document.</b> The 0.34–0.46% speedups. Each "
    "report derives its duration from "
    "<font face='Courier'>gpu__time_duration.sum</font> of a <b>single "
    "profiled launch</b> (<font face='Courier'>ncu_table.py:229</font>). A "
    "sub-0.5% delta from one sample each is at the edge of that measurement's "
    "resolution. The ordering is supported by the instruction counts and the "
    "FMA-share figures, but to bank the numbers, time all three through the "
    "benchmark harness with repeats rather than through "
    "<font face='Courier'>ncu</font>.",

    "<b>Contradicted by the data.</b> Any memory-side explanation. "
    "<font face='Courier'>radom</font> shows the <i>best</i> memory profile "
    "of the three (L2 hit 60.4% vs 53.5%, 2.18 GB vs 2.53 GB read from DRAM) "
    "and is still the slowest. None of the three is close to DRAM-bound "
    "(22.6%, 25.4%, 26.2% of peak), so that spread is run-to-run L2 variance "
    "between separate profiling sessions, not a property of any kernel.",

    "<b>Also negligible.</b> The shared-store bank-conflict spread (23.1 K / "
    "64.6 K / 33.5 K). Against 33.6 M store wavefronts that is 0.07–0.19%, "
    "and all three report the identical "
    "<font face='Courier'>wavefronts / inst</font> of 1.60 (st) and 2.00 "
    "(ld). The layout change cannot have caused it either: every buffer "
    "stride involved — 8320, 4224, 4096 — is a multiple of 128 bytes, so "
    "every buffer starts on bank 0 and the within-warp conflict pattern is "
    "unchanged by construction.",
])

# ---------------------------------------------------------------------------
story.append(PageBreak())
h1("Part IV — Reference")
h1("7. The C++ syntax, from the ground up")

p("Section 4 used these constructs in context. This section defines them "
  "properly, for reference.")

h2("7.1  <font face='Courier'>struct</font>, "
   "<font face='Courier'>sizeof</font>, "
   "<font face='Courier'>alignas</font>")

bullets([
    "<b><font face='Courier'>struct</font></b> groups fields into one object, "
    "and C++ guarantees they are laid out <i>in declaration order, "
    "contiguously</i>. So <font face='Courier'>A</font> comes first and "
    "<font face='Courier'>B</font> immediately follows. Section 4.3 depends "
    "entirely on this guarantee.",

    "<b><font face='Courier'>sizeof(Tile)</font></b> is the total size of one "
    "object: 4224 + 4096 = <b>8320</b> bytes. It is evaluated by the "
    "compiler, never at runtime — it produces a literal in the generated "
    "code.",

    "<b><font face='Courier'>tiles[2]</font></b> is an array of two such "
    "objects, also contiguous. So the <i>same</i> byte offset moves a pointer "
    "from any field of <font face='Courier'>tiles[0]</font> to the "
    "corresponding field of <font face='Courier'>tiles[1]</font>.",

    "<b><font face='Courier'>alignas(16)</font></b> — place every "
    "<font face='Courier'>Tile</font> at an address divisible by 16. Required "
    "for the <font face='Courier'>float4</font> accesses.",
])

h2("7.2  <font face='Courier'>const</font> vs "
   "<font face='Courier'>constexpr</font>")

p("<font face='Courier'>const</font> means \"will not be reassigned\" — the "
  "value may still be computed at runtime. "
  "<font face='Courier'>constexpr</font> is stronger: \"fixed at compile "
  "time\", a literal by the time machine code exists. Both matter, for "
  "different reasons:")

code("""
  constexpr int FLIP = sizeof(Tile);   // a literal -> can go in the free
                                       //              immediate offset field
  float* const wrA = &tiles[0].A[...]; // computed at runtime from a_row/a_col,
                                       // but never reassigned -> no instruction
                                       //    needed to maintain it in the loop
""")

h2("7.3  Reading pointer declarations right to left")

code("""
  const float*  p;        "p is a pointer to a float that is const"
                           -> the DATA is frozen; p = q; is still legal

  float* const  p;        "p is a const pointer to a float"
                           -> the POINTER is frozen; *p = 1.0f; is still legal
                           -> must be initialised at its declaration and can
                              NEVER be reassigned

  const float* const p;   both frozen
""")

h2("7.4  Pointer arithmetic scales by element size")

code("""
  float* p;   p + 1   advances 4 bytes      Tile* t;  t + 1  advances 8320 bytes
  char*  q;   q + 1   advances 1 byte
""")

p("This is why <font face='Courier'>at()</font> casts to "
  "<font face='Courier'>char*</font>: to make "
  "<font face='Courier'>+ bytes</font> mean literally that. "
  "<font face='Courier'>reinterpret_cast&lt;T*&gt;(x)</font> means \"treat "
  "these bits as a <font face='Courier'>T*</font>\" and generates no "
  "instructions at all — it only changes how the compiler types the value.")

h2("7.5  Lambdas and <font face='Courier'>[&amp;]</font> capture")

code("""
auto load_tile = [&](float4& a4, float4& b4) { ...  pA += BK;  ... };
""")

bullets([
    "<b><font face='Courier'>[...](args) { body }</font></b> is a lambda — an "
    "anonymous function defined inline.",
    "<b><font face='Courier'>[&amp;]</font></b> is the capture list: "
    "\"everything I mention from the enclosing scope, take by reference\". "
    "That is why <font face='Courier'>pA += BK</font> inside the lambda "
    "modifies the real <font face='Courier'>pA</font> outside it.",
    "<b><font face='Courier'>float4&amp; a4</font></b> — "
    "<font face='Courier'>&amp;</font> on a parameter means pass by "
    "reference, so assigning to it writes the caller's variable.",
    "<b><font face='Courier'>auto</font></b> — deduce the type. Lambdas have "
    "unnameable types, so this is mandatory.",
    "These are purely organisational; every one is inlined and none appears "
    "in the generated code. <font face='Courier'>swap_buffers()</font> in "
    "<font face='Courier'>radom.cu</font> is not expensive <i>because</i> it "
    "is a lambda — it is expensive because of what it does to registers.",
])

h2("7.6  Remaining CUDA annotations")

table([
    ["Syntax", "What it means"],
    ["<font face='Courier'>__global__</font>",
     "a GPU entry point, launched with "
     "<font face='Courier'>&lt;&lt;&lt;grid, block&gt;&gt;&gt;</font>"],
    ["<font face='Courier'>__device__</font>",
     "compile for the GPU; callable only from GPU code"],
    ["<font face='Courier'>__forceinline__</font>",
     "paste the body at the call site rather than emitting a call"],
    ["<font face='Courier'>__shared__</font>",
     "allocate in the SM's scratchpad, one copy per block, visible to all 256 "
     "threads in it"],
    ["<font face='Courier'>__syncthreads()</font>",
     "barrier: no thread passes until all 256 arrive. Needed so a buffer is "
     "not overwritten while another warp is still reading it"],
    ["<font face='Courier'>__restrict__</font>",
     "a promise that no other pointer aliases this one — without it the "
     "compiler cannot keep the accumulators in registers across stores"],
    ["<font face='Courier'>__launch_bounds__(256, 2)</font>",
     "256 threads/block, ≥2 blocks resident per SM; caps the register "
     "allocator at 128 registers/thread"],
    ["<font face='Courier'>#pragma unroll</font>",
     "replicate the loop body, turning the induction variable into a "
     "compile-time constant"],
    ["<font face='Courier'>float acc[TM][TN] = {};</font>",
     "zero-initialised 8×8 array; lives in registers because after unrolling "
     "every index is constant"],
    ["<font face='Courier'>namespace X { ... }</font>",
     "scopes the names, so every kernel in the ladder can reuse "
     "<font face='Courier'>BM</font>, <font face='Courier'>kernel</font>, "
     "<font face='Courier'>launch</font>"],
], [2.1, 4.8])

# ---------------------------------------------------------------------------
h1("8. The transferable lessons")

note("<b>1. Know which pipe your overhead lands on.</b> An integer multiply "
     "on the FMA pipe steals a cycle from the arithmetic unit itself and no "
     "amount of warp parallelism hides it. A <font face='Courier'>MOV</font> "
     "on the ALU pipe only steals an issue slot, which other warps can often "
     "fill. \"Fewer instructions\" is the wrong target; \"fewer instructions "
     "on the bottleneck\" is the right one. "
     "<font face='Courier'>radom</font> illustrates the difference by "
     "accidentally trading one for the other and gaining nothing.")

note("<b>2. Lay your memory out so one number describes the step.</b> A and B "
     "needed different strides only because A was padded for an unrelated "
     "bank-conflict reason — and that asymmetry propagated all the way into "
     "the instruction stream. Gluing them into one "
     "<font face='Courier'>struct</font> made it invisible: one stride, one "
     "constant, one thing to track.")

note("<b>3. State that alternates between compile-time constants is not "
     "really state.</b> It is a property of the iteration's parity. Encode it "
     "in the address arithmetic and the hardware's free immediate-offset "
     "field absorbs it. Carry it in registers and you pay to shuffle those "
     "registers back into place on every trip through the loop, forever. In "
     "C++, the test is simple: <b>if a pointer cannot be declared "
     "<font face='Courier'>const</font>, it is loop-carried state, and "
     "loop-carried state costs instructions.</b>")

p("And one meta-lesson from Section 6: having found a real, "
  "exactly-quantified inefficiency, removing it bought under half a percent — "
  "because the resource it freed was not the one that was full. Confirm what "
  "the bottleneck is "
  "(<font face='Courier'>sm__pipe_fma_cycles_active</font> at 97% here) "
  "before assuming that removing work will make things faster.")

h1("9. Reproducing every number here")

code("""
./colab.sh ncu double_buffer_pairs 4096   # -> reports/double_buffer_pairs.table.csv
./colab.sh ncu random 4096                # -> reports/random.table.csv
./colab.sh ncu double_buffer_ptr 4096     # -> reports/double_buffer_ptr.table.csv
./colab.sh sass 09_double_buffer_ptr      # the disassembly this document lacks
./colab.sh sass 08_double_buffer_pairs
""")

table([
    ["Claim", "Counter that settles it"],
    ["08 runs 3 integer multiplies per warp-iteration; 09 and "
     "<font face='Courier'>radom</font> run 1",
     "<font face='Courier'>smsp__inst_executed_pipe_fma.sum</font> minus "
     "<i>M³</i>/32, divided by 1024 × 8 × 511"],
    ["<font face='Courier'>radom</font> spends 8 extra ALU ops per "
     "warp-iteration",
     "<font face='Courier'>smsp__inst_executed_pipe_alu.sum</font>, same "
     "denominator"],
    ["Identical arithmetic in all three",
     "<font face='Courier'>sm__sass_thread_inst_executed_op_ffma_pred_on.sum</font> "
     "= <i>M³</i> = 68,719,476,736"],
    ["Identical memory instruction counts",
     "<font face='Courier'>smsp__inst_executed_op_shared_ld / _st</font> and "
     "<font face='Courier'>smsp__inst_executed_pipe_lsu.sum</font>"],
    ["Useful-instruction fraction",
     "<font face='Courier'>pipe_fma.sum / smsp__inst_executed.sum</font> — "
     "89.54% / 89.34% / 91.41%"],
    ["The FMA pipe is the bottleneck, not addressing",
     "<font face='Courier'>sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active</font> "
     "≈ 97% in all three"],
    ["Same shared footprint and occupancy",
     "<font face='Courier'>launch__shared_mem_per_block_static</font> = "
     "16,640; <font face='Courier'>launch__occupancy_limit_registers</font> "
     "= 2"],
    ["Nothing spilled",
     "<font face='Courier'>l1tex__t_sectors_pipe_lsu_mem_local_op_ld/st</font> "
     "= 0"],
    ["None is memory bound",
     "<font face='Courier'>dram__throughput...pct_of_peak</font> = 25.4% / "
     "22.6% / 26.2%"],
    ["Comparable clocks",
     "<font face='Courier'>gpc__cycles_elapsed.avg.per_second</font> ≈ "
     "0.90 GHz for all three"],
], [2.5, 4.4])

small("Generated by "
      "<font face='Courier'>tools/make_buffer_flip_report.py</font> from "
      "<font face='Courier'>kernels/09_double_buffer_ptr.cu</font>, "
      "<font face='Courier'>kernels/08_double_buffer_pairs.cu</font>, "
      "<font face='Courier'>kernels/radom.cu</font> and their reports in "
      "<font face='Courier'>reports/</font>.")


# ---------------------------------------------------------------------------
def decorate(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#8a8580"))
    canvas.drawString(0.8 * inch, 0.52 * inch,
                      "The Buffer Flip — radom.cu vs 09_double_buffer_ptr.cu")
    canvas.drawRightString(7.7 * inch, 0.52 * inch, str(doc.page))
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(0.8 * inch, 0.68 * inch, 7.7 * inch, 0.68 * inch)
    canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=LETTER,
                      leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                      topMargin=0.75 * inch, bottomMargin=0.85 * inch,
                      title="The Buffer Flip: radom.cu vs 09_double_buffer_ptr.cu",
                      author="CUDA GEMM ladder")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=decorate)])
doc.build(story)
print("wrote", OUT)
