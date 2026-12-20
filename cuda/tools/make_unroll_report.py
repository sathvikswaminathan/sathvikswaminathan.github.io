#!/usr/bin/env python3
"""Render the #pragma unroll regression analysis to PDF.

    pip install reportlab
    python3 tools/make_unroll_report.py

Writes 01_reg_block_unroll_analysis.pdf at the repo root. Every number in the
document came from the run captured in reports/ -- see the final section for
the exact commands.
"""
import html
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether,
                                PageBreak, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle, XPreformatted)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "01_reg_block_unroll_analysis.pdf")

INK = colors.HexColor("#1a1a1a")
ACCENT = colors.HexColor("#8a2a12")
RULE = colors.HexColor("#c9c2b6")
CODEBG = colors.HexColor("#f4f2ed")
NOTEBG = colors.HexColor("#f0f4f6")
WARNBG = colors.HexColor("#fbf1e8")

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
CODES = ParagraphStyle("CODES", parent=CODE, fontSize=6.8, leading=8.5)
SMALL = ParagraphStyle("SMALL", parent=BODY, fontSize=9.1, leading=12.6)
TINY = ParagraphStyle("TINY", parent=BODY, fontSize=8.2, leading=11.0)
TITLE = ParagraphStyle("TITLE", parent=ss["Title"], fontName="Helvetica-Bold",
                       fontSize=23, leading=27, textColor=INK, spaceAfter=4)
SUB = ParagraphStyle("SUB", parent=ss["Title"], fontName="Helvetica",
                     fontSize=11.5, leading=15, textColor=ACCENT, spaceAfter=20)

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


def code(text, style=CODE):
    txt = html.escape(text.strip("\n").rstrip())
    block = Table([[XPreformatted(txt, style)]], colWidths=[6.9 * inch])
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


def _box(text, bg, bar):
    inner = Paragraph(text, SMALL)
    block = Table([[inner]], colWidths=[6.9 * inch])
    block.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 2.2, bar),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(block)
    story.append(Spacer(1, 8))


def note(text):
    _box(text, NOTEBG, ACCENT)


def warn(text):
    _box(text, WARNBG, colors.HexColor("#b5761f"))


def table(rows, widths, align_right=(), style=SMALL, hl=()):
    t = Table([[Paragraph(c, style) for c in r] for r in rows],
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
    for r in hl:
        st.append(("BACKGROUND", (0, r), (-1, r), NOTEBG))
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 9))


def C(s):
    return "<font face='Courier'>%s</font>" % s


# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
story.append(Spacer(1, 0.6 * inch))
story.append(Paragraph("Why <font face='Courier'>#pragma unroll</font> "
                       "Made This Kernel Slower", TITLE))
story.append(Paragraph("Five registers, one occupancy cliff: "
                       "<font face='Courier'>01_reg_block_tiling.cu</font> vs "
                       "<font face='Courier'>01_reg_block_tiling_nounroll.cu</font> "
                       "on a Tesla T4", SUB))

p("The register-and-block-tiling kernel ships in two forms. "
  + C("01_reg_block_tiling.cu") + " carries a " + C("#pragma unroll") +
  " on every one of its six loops; " + C("01_reg_block_tiling_nounroll.cu") +
  " is byte-for-byte the same kernel with those six pragmas deleted. The "
  "pragmas were supposed to be the load-bearing part &mdash; the register "
  "file is not addressable, so " + C("acc[8][8]") + " can only live in "
  "registers if every subscript is a compile-time constant. Yet on a T4 the "
  "version <i>without</i> them is consistently the faster one, by about 13% "
  "in cycles.")

p("This document answers why. The short version: the pragmas do not change "
  "a single instruction in the final machine code &mdash; both kernels emit "
  "exactly 512 " + C("FFMA") + ", 32 " + C("LDS.U.128") + ", 2 " +
  C("LDG.E.128") + ", 2 " + C("STS.128") + " and 2 " + C("BAR.SYNC") +
  " per k-tile, in the same software-pipelined order. What they change is "
  "the <b>register allocation</b>: 133 registers per thread instead of 128. "
  "On a T4 that is precisely the boundary between two resident CTAs per SM "
  "and one. Occupancy halves, the kernel's one unhidden global-memory "
  "latency stops being hidden, and the load/store pipe falls from 96% of "
  "peak to 85%.")

note("<b>The result in one line.</b> Both kernels are identical machine code. "
     "The unrolled one asks for 5 more registers (133 vs 128); 128&times;256 "
     "threads = 32,768 registers is exactly half a T4's 65,536-register file, "
     "so 128 fits two CTAs per SM and 133 fits one. Measured occupancy: "
     "<b>25.49% vs 49.40%</b>. Measured cost: <b>46.78M vs 41.26M cycles</b>, "
     "a 13.4% regression. Re-compiling the pragma version with "
     + C("__launch_bounds__(256, 2)") + ", which forces it back to 128 "
     "registers while keeping every pragma, recovers the entire difference "
     "(41.41M cycles).")

h1("1. The measurement, and why it is quoted in cycles")

p("Colab does not grant the permission needed to lock GPU clocks "
  "(" + C("nvidia-smi -lgc") + " fails there), and a T4 is a 70&nbsp;W card "
  "that boosts to 1590&nbsp;MHz and then sags under a sustained GEMM. The "
  "harness therefore samples the SM clock inside each row's own timed loop. "
  "The spread across one " + C("./gemm all") + " run is large enough to "
  "invert a ranking if you read milliseconds alone:")

table([
    ["kernel", "ms", "TFLOP/s", "SM MHz", "Mcycles (ms&times;MHz)"],
    ["cuBLAS (reference)", "28.66", "4.79", "975*", "27.94"],
    ["reg_block_tiling (unrolled)", "34.60", "3.97", "1350", "46.71"],
    ["reg_block_nounroll", "33.18", "4.14", "1275", "42.30"],
    ["reg_block_lb2 (unrolled, capped)", "33.24", "4.13", "1260", "41.88"],
], [2.45, 0.75, 0.9, 0.85, 1.65], align_right=(1, 2, 3, 4))

p("Note what the clock column exposes. The unrolled kernel ran at a "
  "<i>higher</i> clock than both of the others and still took longer in "
  "wall-clock time &mdash; so its deficit is strictly understated by the "
  "milliseconds. Converted to cycles, which is the clock-invariant quantity, "
  "it needs about 11% more of them. Nsight Compute, profiling each kernel in "
  "its own process at its own (again different) clock, independently "
  "measures the same thing:")

table([
    ["kernel", "regs", "achieved clock", "duration", "sm__cycles_elapsed.avg"],
    ["reg_block_tiling", "133", "795 MHz", "58.09 ms", "<b>46,783,141</b>"],
    ["reg_block_nounroll", "128", "960 MHz", "42.83 ms", "<b>41,258,769</b>"],
    ["reg_block_lb2", "128", "1004 MHz", "40.94 ms", "<b>41,412,394</b>"],
], [1.9, 0.6, 1.25, 1.0, 1.95], align_right=(1, 2, 3, 4))

p("The three profiled clocks differ by 26%, the three durations are "
  "therefore meaningless against each other, and the cycle counts land "
  "within 2.5% of the cycle counts computed from the independent harness run "
  "above. <b>46.78M against 41.26M is a 13.4% cycle regression</b>, and that "
  "is the number this document explains.")

warn("<b>Methodological point.</b> Every comparison below is in cycles, "
     "instructions, or dimensionless ratios. On an unlocked GPU a "
     "millisecond figure confounds the kernel with the thermal state of the "
     "chip, and the two kernels here differ by less than the clock does.")

story.append(PageBreak())

h1("2. Reading the SASS")

p("Both kernels were compiled with " + C("nvcc -O3 -arch=sm_75") +
  " and disassembled with " + C("cuobjdump -sass") + ". The listing below is "
  "the unrolled kernel, with the hex encodings stripped. The structure is a "
  "prologue, one loop body, and an epilogue; there is no second loop, because "
  "the entire BK=8 k-loop has been flattened into the body. The walkthrough "
  "explains what the Turing instructions actually do, because the answer to "
  "the performance question is visible only once you can see that the two "
  "listings are the same.")

h2("2.1 Prologue: decomposing the thread index")

code("""
0000  MOV R1, c[0x0][0x28] ;                              // stack pointer from const bank 0
0010  S2R R7, SR_TID.X ;                                  // R7 = threadIdx.x
0020  ISETP.LT.AND P0, PT, RZ, c[0x0][0x168], PT ;        // P0 = (0 < K)      [K is param @0x168]
0030  S2R R4, SR_CTAID.X ;                                // R4 = blockIdx.x
0040  S2R R11, SR_CTAID.Y ;                               // R11 = blockIdx.y
0050  SHF.R.S32.HI R0, RZ, 0x1f, R7 ;                     // R0 = tid >> 31    (sign mask)
0060  LEA.HI R2, R0, R7, RZ, 0x5 ;                        // R2 = tid + (sign >>> 27)   bias for /32
0070  LEA.HI R10, R0, R7, RZ, 0x4 ;                       // R10 = tid + (sign >>> 28)  bias for /16
0080  LOP3.LUT R3, R2, 0x3fffffe0, RZ, 0xc0, !PT ;        // R3 = R2 & ~31     (LUT 0xc0 = AND)
0090  SHF.L.U32 R0, R4, 0x7, RZ ;                         // R0 = blockIdx.x * 128   (BN)
00a0  LOP3.LUT R104, R10, 0xfffffff0, RZ, 0xc0, !PT ;     // R104 = R10 & ~15
00b0  IADD3 R4, -R3, R7, RZ ;                             // R4 = tid % 32     ( = b_col/4 )
00c0  SHF.L.U32 R11, R11, 0x7, RZ ;                       // R11 = blockIdx.y * 128  (BM)
00d0  SHF.R.S32.HI R10, RZ, 0x4, R10 ;                    // R10 = tid / 16    ( = ty )
00e0  SHF.R.S32.HI R2, RZ, 0x5, R2 ;                      // R2  = tid / 32    ( = b_row )
00f0  IADD3 R104, -R104, R7, RZ ;                         // R104 = tid % 16   ( = tx )
0100  SHF.L.U32 R3, R4, 0x2, RZ ;                         // R3 = (tid%32) * 4 ( = b_col )
0110  @P0 BRA 0x330 ;                                     // if K > 0, enter the main path
""")

p("Six lines of C &mdash; " + C("tid%16") + ", " + C("tid/16") + ", " +
  C("tid/2") + ", " + C("(tid%2)*4") + ", " + C("tid/32") + ", " +
  C("(tid%32)*4") + " &mdash; become this. The recurring "
  "shift/" + C("LEA.HI") + "/" + C("LOP3") + " triple is the standard "
  "signed-division-by-a-power-of-two idiom: C requires that " + C("-1/16") +
  " truncate toward zero, so the compiler adds a bias of " + C("sign >> (32-n)") +
  " before the arithmetic shift. " + C("LEA.HI Rd, Ra, Rb, RZ, n") +
  " computes " + C("Rb + (Ra >>> (32-n))") + " in one instruction; "
  + C("LOP3.LUT") + " is Turing's three-input bitwise ALU, where the "
  "immediate is the truth table of the operation (" + C("0xc0") + " is a "
  "two-input AND). " + C("IADD3 Rd, -Ra, Rb, RZ") + " is a three-input add "
  "with a negated operand, i.e. a subtract. None of this is in the inner "
  "loop; it runs once.")

h2("2.2 Zeroing the accumulators")

code("""
0120  CS2R R74, SRZ ;      // acc[..] = 0.0f, two registers at a time
0130  CS2R R72, SRZ ;
0140  CS2R R70, SRZ ;
 ...                       // 32 of these: 32 x 2 registers = 64 accumulators
""")

p(C("CS2R") + " (&ldquo;convert special register to register&rdquo;) writing "
  + C("SRZ") + " is the cheap way to zero a <i>pair</i> of registers: one "
  "instruction, 64 bits of result, and it does not occupy the main integer "
  "pipe. 32 of them clear the 64 registers that hold " + C("acc[8][8]") +
  ". This block appears twice in the listing &mdash; once on the "
  + C("K <= 0") + " path that skips the loop entirely and once on the main "
  "path &mdash; which is why the whole-file census counts 64. <b>The fact "
  "that the accumulators are registers at all, and that there is no "
  "local-memory traffic anywhere in the listing, is the pragmas' claim "
  "being validated: " + C("ptxas") + " reports 0 bytes of stack frame and 0 "
  "bytes of spill for both kernels.</b>")

h2("2.3 Setting up the shared-memory addresses")

code("""
0330  LEA.HI R5, R7, R7, RZ, 0x1 ;      // \\
0370  LOP3.LUT R6, R5, 0xfffffffe, ...  //  |  R5 = tid/2  = a_row
0390  SHF.R.S32.HI R5, RZ, 0x1, R5 ;    //  |  R6 = tid%2  = a_col/4
03b0  IADD3 R6, -R6, R7, RZ ;           // /
0350  LEA R9,  R104, 0x1000, 0x5 ;      // R9 = 0x1000 + tx*32     -> &Bs[0][tx*8]      (B LOAD base)
03d0  LEA R7,  R2,   0x1000, 0x9 ;      // R7 = 0x1000 + b_row*512 -> &Bs[b_row][0]
0410  LEA R4,  R4,   R7,     0x4 ;      // R4 = R7 + (tid%32)*16   -> &Bs[b_row][b_col] (B STORE addr)
0430  LEA R6,  R5,   R6,     0x1 ;      // R6 = a_row*2 + a_col/4  -> As index in 16B units
0450  SHF.L.U32 R7, R10, 0x8, RZ ;      // R7 = ty*256             -> &As[ty*8][0]      (A LOAD base)
03f0  SHF.L.U32 R8, R6, 0x2, RZ ;       // \\  R8 = a_row*K + a_col  (global A element index)
0440  IMAD R8, R5, c[0x0][0x168], R8 ;  // /
0470  MOV R5, RZ ;                      // k0 = 0
""")

p("The shared-memory block is 8192 bytes: " + C("As[128][8]") + " occupies "
  "bytes 0&ndash;4095 and " + C("Bs[8][128]") + " occupies 4096&ndash;8191, "
  "which is the " + C("0x1000") + " that appears as an immediate in every "
  + C("Bs") + " address. The row strides fall straight out of the layout and "
  "will reappear in the load offsets: an " + C("As") + " row is 8 floats = "
  "32 bytes, a " + C("Bs") + " row is 128 floats = " + C("0x200") + " bytes. "
  "Note " + C("R7") + " being recycled at " + C("0450") + " &mdash; it held a "
  + C("Bs") + " store address and now holds the " + C("As") + " load base, "
  "which is the sort of reuse that makes register pressure a global, "
  "whole-kernel property rather than a local one.")

story.append(PageBreak())

h2("2.4 The loop body, part one: global load, shared store, barrier")

code("""
05f0  IADD3 R78, R2, R5, RZ ;                        // b_row + k0
0600  IMAD R79, R11, c[0x0][0x168], RZ ;             // (blockIdx.y*128) * K
0610  IADD3 R76, R8, R5, RZ ;                        // a_row*K + a_col + k0
0620  IMAD R77, R78, c[0x0][0x164], R3 ;             // (k0+b_row)*N + b_col
0630  IADD3 R79, P1, R79, R76, RZ ;                  // \\
0650  LEA.HI.X.SX32 R76, R76, RZ, 0x1, P1 ;          //  |  sign-extend to 64-bit
0660  LEA R108, P1, R79, c[0x0][0x170], 0x2 ;        //  |  byte address of &A[...]
0690  LEA.HI.X R109, R79, c[0x0][0x174], R76, 0x2, P1 ; // /  (A is param @0x170)
0680  LEA R106, P0, R78, c[0x0][0x178], 0x2 ;        // byte address of &B[...]  (B @0x178)
06a0  LEA.HI.X R107, R78, c[0x0][0x17c], R77, 0x2, P0 ;

06b0  LDG.E.128.CONSTANT.SYS R108, [R108] ;          // 16B of A  -> R108..R111
06c0  LDG.E.128.CONSTANT.SYS R112, [R106] ;          // 16B of B  -> R112..R115
06d0  IADD3 R5, R5, 0x8, RZ ;                        // k0 += BK
06e0  ISETP.GE.AND P0, PT, R5, c[0x0][0x168], PT ;   // P0 = (k0 >= K)  -- loop exit test
06f0  STS.128 [R6.X16], R108 ;                       // store A float4 into As
0700  STS.128 [R4], R112 ;                           // store B float4 into Bs
0710  BAR.SYNC 0x0 ;                                 // __syncthreads()
""")

bullets([
    C("LDG.E.128.CONSTANT.SYS") + " &mdash; a global load. " + C(".E") +
    " means an extended (64-bit) address, " + C(".128") + " that each thread "
    "fetches 16 bytes into a four-register vector, and " + C(".CONSTANT") +
    " that the compiler proved the data is read-only for the kernel's "
    "lifetime (from " + C("const __restrict__") + ") and routed it through "
    "the non-coherent read-only path &mdash; the " + C("__ldg") + " route.",
    C("STS.128 [R6.X16]") + " &mdash; a 16-byte shared store. The "
    + C(".X16") + " suffix is a free address mode: the index register is "
    "scaled by 16 before use, which is why " + C("R6") + " was built as an "
    "index in 16-byte units rather than a byte offset.",
    C("LEA.HI.X") + " / " + C(".SX32") + " &mdash; the extended (carry-in) "
    "and sign-extending forms used to build 64-bit addresses out of 32-bit "
    "pieces; the " + C("P0") + "/" + C("P1") + " predicates carry the high "
    "bit between the two halves.",
])

p("<b>This is the critical sequence, and it is the whole reason occupancy "
  "matters for this kernel.</b> The " + C("LDG") + " at " + C("06b0") +
  " writes " + C("R108") + ", and the " + C("STS") + " four instructions "
  "later at " + C("06f0") + " reads " + C("R108") + ". A global load on a T4 "
  "takes several hundred cycles when it misses L2. There is no prefetch and "
  "no double-buffering here: the warp issues the load for tile <i>k0</i>, "
  "and then the very next thing it needs is the result of that load, so it "
  "stalls. Every other warp in the CTA is doing the same thing at the same "
  "time, because they all just came through the barrier together. Then they "
  "all hit " + C("BAR.SYNC") + " and wait for each other.")

p("During that window the SM has useful work available only if some "
  "<i>other</i> CTA is resident, because every warp of this one is either "
  "waiting on its own " + C("LDG") + " or parked on the barrier. That is the "
  "latency the second CTA exists to cover, and it is exactly what the "
  "unrolled kernel gives up.")

h2("2.5 The loop body, part two: the pipelined LDS/FFMA block")

code("""
0710  BAR.SYNC 0x0 ;
0720  LDS.U.128 R76,  [R9] ;         // Bs[0][tx*8 .. +3]
0730  LDS.U.128 R80,  [R7] ;         // As[ty*8+0][0..3]
0740  LDS.U.128 R84,  [R9+0x10] ;    // Bs[0][tx*8+4 .. +7]
0750  LDS.U.128 R88,  [R7+0x20] ;    // As[ty*8+1][0..3]
0760  LDS.U.128 R92,  [R7+0x40] ;    // As[ty*8+2][0..3]
0780  LDS.U.128 R96,  [R7+0x60] ;    // As[ty*8+3][0..3]
0770  LDS.U.128 R100, [R7+0x80] ;    // As[ty*8+4][0..3]
0790  FFMA R105, R76, R80, R28 ;     // the first of 512
07a0  FFMA R106, R77, R80.reuse, R29 ;
 ...
07e0  LDS.U.128 R28, [R7+0xa0] ;     // next operand fetched *while* FFMAs run
07f0  FFMA R110, R85, R80.reuse, R33 ;
 ...                                 // 512 FFMA and 32 LDS.U.128 interleaved
2920  BAR.SYNC 0x0 ;                 // second __syncthreads()
2930  @!P0 BRA 0x5f0 ;               // loop back if k0 < K
""")

p("Seven shared loads are hoisted immediately behind the barrier, and from "
  "there the scheduler interleaves the remaining " + C("LDS") + " with the "
  + C("FFMA") + " stream so that each operand arrives a few hundred "
  "instructions before its first use. This is software pipelining performed "
  "by " + C("ptxas") + ", and it is the direct cause of the register demand: "
  "the further ahead a load is hoisted, the longer its destination registers "
  "stay live. <b>Both kernels get the same schedule</b>; the unrolled one "
  "simply needs five more registers to hold it.")

p("The " + C(".reuse") + " flags are Turing's operand-reuse cache: when the "
  "next instruction reads the same register in the same operand slot, the "
  "hardware keeps it in a bypass latch instead of spending another register-"
  "file read port. The no-pragma build happens to get slightly more of them "
  "(336 vs 308), a second-order effect pointing the same way.")

note("<b>An incidental finding that contradicts the source comment.</b> "
     + C("01_reg_block_tiling.cu") + " claims the natural " + C("As[m][k]") +
     " layout &ldquo;leaves the inner loop reading a column of As with stride "
     "BK &mdash; 8 scalar LDS per k step instead of 2 vector ones.&rdquo; The "
     "SASS says otherwise. The A-side load addresses are "
     + C("[R7], [R7+0x10], [R7+0x20] ... [R7+0xf0]") + " &mdash; sixteen "
     "<i>contiguous</i> 16-byte loads covering 256 bytes. Once the k-loop is "
     "unrolled, a thread's whole 8&times;8 A footprint " + C("As[ty*8 .. +7][0..7]") +
     " is one contiguous 256-byte block, and " + C("ptxas") + " re-vectorises "
     "it completely. There are no scalar shared loads in either kernel. The "
     "cost of the " + C("As[m][k]") + " layout is real but it is bank "
     "conflicts, not load count: Nsight measures 268,435,456 shared-load bank "
     "conflicts, identical in both kernels.")

h2("2.6 Epilogue")

code("""
29b0  LEA R2, P0, R0, c[0x0][0x180], 0x2 ;   // &C[row*N + tx*8]   (C is param @0x180)
29e0  STG.E.128.SYS [R2], R28 ;              // acc[m][0..3]
2a00  STG.E.128.SYS [R2+0x10], R32 ;         // acc[m][4..7]
 ...                                         // 16 stores = 8 rows x 2 float4
2b40  EXIT ;
""")

p("Sixteen 128-bit global stores write the 8&times;8 register tile back as "
  "eight pairs of " + C("float4") + ". " + C(".SYS") + " is the memory scope "
  "(system-wide coherence), the default for a plain global store.")

story.append(PageBreak())

h1("3. The two listings are the same program")

p("A full opcode census over both disassemblies, counting every instruction "
  "in the kernel:")

table([
    ["instruction", "unrolled", "no pragma", "what it is"],
    [C("FFMA"), "512", "512", "the rank-1 updates, 64 per k step &times; 8"],
    [C("LDS.U.128"), "32", "32", "shared loads: 16 for A, 16 for B"],
    [C("CS2R"), "64", "64", "accumulator zeroing (2 paths &times; 32)"],
    [C("STG.E.128.SYS"), "16", "16", "the C write-back"],
    [C("STS.128"), "2", "2", "the shared-memory tile stores"],
    [C("LDG.E.128.CONSTANT.SYS"), "2", "2", "the global tile loads"],
    [C("BAR.SYNC"), "2", "2", C("__syncthreads()") + " &times; 2"],
    [C("BRA"), "2", "2", "loop back-edge and the K&le;0 skip"],
    ["integer/address ALU", "~50", "~47", "prologue and loop-head arithmetic"],
], [1.9, 0.75, 0.8, 3.45], align_right=(1, 2))

p("Every number that matters is identical. The kernels differ only in the "
  "scalar address arithmetic around the edges, and there the no-pragma build "
  "is marginally <i>better</i>: it offloads part of the block-index "
  "computation onto Turing's uniform datapath, a separate per-warp scalar "
  "register file that does not consume thread registers at all.")

code("""
no-pragma build only -- uniform datapath, 7 instructions, 3 uniform registers:
      S2UR UR4, SR_CTAID.Y ;            // blockIdx.y into a UNIFORM register
      ULDC UR6, c[0x0][0x164] ;         // N
      S2UR UR5, SR_CTAID.X ;            // blockIdx.x
      USHF.L.U32 UR4, UR4, 0x7, URZ ;   // blockIdx.y * 128
      USHF.L.U32 UR5, UR5, 0x7, URZ ;   // blockIdx.x * 128
      UIMAD UR4, UR4, UR6, UR5 ;        // (blockIdx.y*128)*N + blockIdx.x*128
      IADD3 R3, P0, R0, UR4, RZ ;       // ...folded into a thread address

unrolled build: the same values, computed in R4/R11 with S2R/SHF.L/IMAD,
occupying ordinary thread registers.
""")

p("These values are warp-uniform &mdash; " + C("blockIdx") + " is the same "
  "for all 32 lanes &mdash; so the uniform register file is exactly where "
  "they belong. " + C("ptxas") + " found that placement in one build and not "
  "the other. The visible consequence is the register high-water mark: the "
  "unrolled kernel's highest allocated register is " + C("R130") + ", the "
  "no-pragma kernel's is " + C("R125") + ".")

h1("4. Why the pragmas change the allocation: who does the unrolling")

p("The pragmas do not survive to SASS, but they do change which compiler "
  "stage performs the unrolling, and that changes what the register "
  "allocator sees. Dumping the intermediate PTX from both kernels:")

table([
    ["PTX statistic", "with pragmas", "without pragmas"],
    ["total lines", "874", "373"],
    [C("fma.rn.f32") + " instructions", "512", "<b>64</b>"],
    [C("ld.shared") + " instructions", "80", "<b>10</b>"],
    ["basic-block labels", "4", "5"],
], [2.6, 1.6, 1.6], align_right=(1, 2))

p("64 FMAs is one k step (8&times;8), and 10 shared loads is one k step's "
  "worth of operands (8 scalar A plus 2 vector B). So without the pragmas "
  "NVVM &mdash; the front end &mdash; unrolls only the inner " + C("m") +
  " and " + C("n") + " loops and leaves the BK=8 k-loop <b>rolled</b>, "
  "handing " + C("ptxas") + " a compact loop with an extra basic block. With "
  "the pragmas NVVM flattens the k-loop too, handing " + C("ptxas") + " 512 "
  "FMAs of straight-line code.")

p("Both paths converge on the same machine code, because " + C("ptxas") +
  " unrolls the k-loop itself when NVVM has not. But the allocator reaches "
  "that code from different directions. Given the rolled loop, " + C("ptxas") +
  " still knows which quantities are loop-invariant and warp-uniform, and it "
  "promotes them to the uniform register file before unrolling. Given 512 "
  "pre-flattened FMAs, that loop structure has been erased; the allocator "
  "sees one enormous basic block, schedules it at least as aggressively, and "
  "lands five registers higher.")

warn("<b>This is the honest conclusion about the pragmas, and it is not the "
     "one the source comment predicted.</b> The no-pragma file's header "
     "guesses that if the SASS comes out near-identical then &ldquo;the "
     "pragmas were load-bearing documentation rather than load-bearing "
     "codegen.&rdquo; The SASS <i>is</i> near-identical &mdash; and the "
     "pragmas are still load-bearing codegen, just not where anyone was "
     "looking. They do not change the instruction stream. They change the "
     "register allocation by 5 registers, and on this GPU that is worth 13% "
     "of the runtime.")

story.append(PageBreak())

h1("5. The cliff: 128 registers is not an arbitrary number")

p("A Turing SM has a 65,536-entry 32-bit register file. Registers are "
  "allocated per warp and rounded up to a granularity of 256 per warp "
  "(8 per thread). This kernel launches 256 threads = 8 warps per CTA.")

code("""
no-pragma / capped build -- 128 registers per thread
    128 x 32 lanes          = 4,096 registers per warp   (already a multiple of 256)
    4,096 x 8 warps         = 32,768 registers per CTA
    65,536 / 32,768         = 2 CTAs per SM          <-- exactly fits, twice
    2 CTAs x 8 warps        = 16 of the SM's 32 warp slots = 50% occupancy

unrolled build -- 133 registers per thread
    133 -> round up to 136  = 4,352 registers per warp   (136 x 32, next multiple of 256)
    4,352 x 8 warps         = 34,816 registers per CTA
    65,536 / 34,816         = 1 CTA per SM           <-- the second CTA misses by 4,096
    1 CTA x 8 warps         =  8 of the SM's 32 warp slots = 25% occupancy
""")

p("Shared memory is not the constraint: 8,192 bytes per CTA against 64&nbsp;KB "
  "per SM would allow eight CTAs. Nothing else is close. The register file is "
  "the sole limiter, and 128 registers per thread is the exact break-even "
  "point for a 256-thread CTA on this chip &mdash; a 256-thread block at 128 "
  "registers consumes precisely half the file. The unrolled kernel misses it "
  "by five registers, which the 8-register granularity rounds up to eight.")

p("Nsight reports both the cause and the effect directly, with no inference "
  "required:")

table([
    ["metric", "unrolled", "no pragma", "capped"],
    [C("launch__registers_per_thread"), "<b>133</b>", "128", "128"],
    [C("launch__occupancy_limit_registers"), "<b>1 block</b>", "2 blocks", "2 blocks"],
    [C("launch__shared_mem_per_block_static"), "8,192 B", "8,192 B", "8,192 B"],
    [C("sm__warps_active.avg.pct_of_peak_sustained_active"),
     "<b>25.49%</b>", "49.40%", "49.58%"],
], [3.3, 1.2, 1.2, 1.2], align_right=(1, 2, 3))

p("25.49% of 32 warp slots is 8.16 warps &mdash; one CTA, as predicted. "
  "49.40% is 15.8 warps &mdash; two.")

h1("6. What the lost occupancy costs, counter by counter")

table([
    ["metric", "unrolled", "no pragma", "reading"],
    [C("sm__cycles_elapsed.avg"), "46.78M", "41.26M", "the regression: +13.4%"],
    [C("smsp__warp_issue_stalled_long_scoreboard"),
     "<b>18.27%</b>", "12.67%",
     "waiting on global memory &mdash; the " + C("LDG") + "&rarr;" + C("STS") +
     " chain, now unhidden"],
    [C("smsp__warp_issue_stalled_mio_throttle"),
     "11.63%", "<b>31.06%</b>",
     "LSU queue full &mdash; <i>saturation</i>, the healthy stall"],
    [C("smsp__warp_issue_stalled_short_scoreboard"),
     "1.32%", "4.78%", "waiting on shared memory"],
    [C("smsp__warp_issue_stalled_barrier"),
     "7.62%", "8.31%", "at " + C("__syncthreads()")],
    [C("l1tex__throughput.avg.pct_of_peak"),
     "<b>84.72%</b>", "<b>96.07%</b>", "the load/store pipe &mdash; the real ceiling"],
    [C("sm__pipe_fma_cycles_active.avg.pct_of_peak"),
     "59.39%", "66.67%", "FP32 pipe utilisation"],
    [C("smsp__issue_active.avg.pct_of_peak"),
     "32.39%", "36.96%", "warp issue slots used"],
], [2.5, 0.85, 0.85, 2.7], align_right=(1, 2))

p("The stall profile inverts in a way that is diagnostic. The unrolled "
  "kernel spends 18.3% of its warp-active time blocked on "
  + C("long_scoreboard") + " &mdash; a global-memory dependency, which is the "
  + C("LDG") + "&rarr;" + C("STS") + " chain from &sect;2.4 with no second "
  "CTA to cover it. The no-pragma kernel spends 31.1% on "
  + C("mio_throttle") + ", which sounds worse and is not: that stall means "
  "the load/store queue is <i>full</i>, i.e. there is more memory work "
  "offered than the pipe can retire. One kernel is starved, the other is "
  "saturated. Note these are per-warp-active percentages, so they are "
  "directly comparable despite the 2&times; occupancy difference.")

p("The " + C("l1tex") + " throughput figure says what the ceiling actually "
  "is, and the arithmetic checks out exactly. Both kernels issue 792,731,648 "
  "LSU wavefronts across the T4's 20 TPCs, i.e. 39.64M per TPC, against a "
  "peak of one wavefront per cycle:")

code("""
unrolled :  39,636,582 wavefronts / 46,783,141 cycles = 0.847  ->  84.7%   (Nsight: 84.72%)
no pragma:  39,636,582 wavefronts / 41,258,769 cycles = 0.961  ->  96.1%   (Nsight: 96.07%)
""")

p("So this kernel is load/store-bound, not FMA-bound &mdash; its FFMA floor "
  "is 68,719,476,736 thread-FFMAs / (40 SMs &times; 64 lanes) = 26.84M "
  "cycles, far below either measurement. The LSU floor is 39.64M cycles. "
  "<b>The no-pragma kernel is within 4% of that floor; the unrolled one is "
  "18% above it.</b> Losing half the occupancy did not make the pipe slower, "
  "it made the kernel unable to keep the pipe fed.")

note("<b>The instruction count runs the wrong way, which rules out the "
     "obvious alternative explanation.</b> " + C("smsp__inst_executed.sum") +
     " is 2,370,560,000 for the unrolled kernel and 2,395,701,248 for the "
     "no-pragma one. The faster kernel executes <b>25 million more "
     "instructions</b> and still finishes 5.5M cycles sooner. Whatever is "
     "happening, it is not that unrolling reduced instruction count and "
     "should therefore have won. Both kernels also execute exactly "
     "68,719,476,736 thread-level FFMAs = 4096&sup3;, confirming neither does "
     "redundant arithmetic, and exactly 0 tensor-pipe instructions.")

story.append(PageBreak())

h1("7. The controlled experiment")

p("Everything above is consistent with the register-cliff explanation, but "
  "consistency is not causation: the two kernels came out of different "
  "compiler paths, and in principle some other difference could be doing the "
  "work. The way to settle it is to change the register count and nothing "
  "else.")

p(C("__launch_bounds__(256, 2)") + " does exactly that. The second argument "
  "is a minimum-CTAs-per-SM promise, so " + C("ptxas") + " must fit two "
  "256-thread blocks into the register file &mdash; 128 registers per thread "
  "&mdash; and will spill if it cannot. " + C("01_reg_block_tiling_lb2.cu") +
  " is the unrolled kernel with every pragma intact and that one annotation "
  "changed:")

code("""
-  __global__ void __launch_bounds__(256)
+  __global__ void __launch_bounds__(256, 2)
""")

table([
    ["", "unrolled", "no pragma", "<b>unrolled + lb(2)</b>"],
    ["pragmas present", "yes", "no", "<b>yes</b>"],
    ["registers/thread", "133", "128", "<b>128</b>"],
    ["spill stores / loads", "0 / 0", "0 / 0", "<b>0 / 0</b>"],
    ["CTAs per SM", "1", "2", "<b>2</b>"],
    ["occupancy", "25.49%", "49.40%", "<b>49.58%</b>"],
    [C("smsp__inst_executed.sum"), "2,370,560,000", "2,395,701,248",
     "<b>2,370,560,000</b>"],
    ["cycles", "46.78M", "41.26M", "<b>41.41M</b>"],
    ["L1/LSU throughput", "84.72%", "96.07%", "<b>95.71%</b>"],
], [1.75, 1.35, 1.45, 1.75], align_right=(1, 2, 3), hl=(7,))

p("The capped build executes <b>the identical instruction count as the "
  "unrolled build</b> &mdash; 2,370,560,000, to the instruction &mdash; "
  "because it came through the same compiler path from the same pragma-laden "
  "source. The only thing that changed is that the allocator was forced to "
  "fit in 128 registers, which it did without spilling a single byte. The "
  "entire 13% regression disappears.")

p("That closes the argument. Same instructions, 133 registers: 46.78M "
  "cycles. Same instructions, 128 registers: 41.41M cycles. The unrolling "
  "was never the problem; the five registers were.")

h1("8. The cliff is not a one-off: it eats the warp-tiling kernel too")

p("Rungs 02 and 03 of the ladder keep the same 128&times;128&times;8 CTA tile "
  "and 8&times;8 register tile and change only the thread&rarr;tile mapping: "
  + C("02_reg_block_warp_tiling.cu") + " splits the CTA tile into eight "
  "32&times;64 warp tiles so each warp touches 96 distinct floats per k step "
  "instead of 144, and " + C("03_reg_block_warp_A_transpose.cu") + " adds the "
  + C("As[k][m]") + " transpose on top. Both carry the same six pragmas and "
  "the same bare " + C("__launch_bounds__(256)") + " as rung 01. Profiling "
  "them with the counters from &sect;5 shows the identical failure:")

table([
    ["kernel", "regs", "CTAs/SM", "occupancy", "cycles", "L1/LSU",
     "smem ld conflicts"],
    ["01 reg_block_tiling", "133", "<b>1</b>", "25.49%", "46.78M", "84.72%",
     "268M"],
    ["01 reg_block_nounroll", "128", "2", "49.40%", "41.26M", "96.07%", "268M"],
    ["01 reg_block_lb2", "128", "2", "49.58%", "41.41M", "95.71%", "268M"],
    ["<b>02 warp tiling</b>", "<b>137</b>", "<b>1</b>", "<b>25.46%</b>",
     "<b>51.71M</b>", "89.63%", "<b>403M</b>"],
    ["<b>03 warp + A&#8407;</b>", "<b>117</b>", "<b>2</b>", "49.39%",
     "<b>41.73M</b>", "<b>96.99%</b>", "268M"],
], [1.75, 0.5, 0.6, 0.85, 0.75, 0.7, 1.05], align_right=(1, 2, 3, 4, 5, 6),
    style=TINY, hl=(4,))

p("The warp-tiling kernel asks for <b>137 registers</b> &mdash; four more "
  "than rung 01 and nine past the cliff &mdash; so it also gets one CTA per "
  "SM and 25.46% occupancy. It is the <i>slowest</i> tiled kernel on the "
  "ladder at 51.71M cycles, 24% worse than the kernel it is supposed to "
  "improve on. A reader comparing rungs 01 and 02 at face value would "
  "conclude that warp tiling is a pessimisation. It is not; it is standing "
  "on the same five-register landmine, four registers deeper.")

p("Capping it the same way the control in &sect;7 was capped is instructive, "
  "because this time the register demand is real rather than slack:")

code("""
02_reg_block_warp_tiling.cu with __launch_bounds__(256, 2):
    ptxas: Used 128 registers, 8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
    measured: 36.26 ms @ 1305 MHz = 47.3 Mcycles   (was 37.92 ms @ 1365 MHz = 51.8 Mcycles)
""")

p("Forcing two CTAs recovers about 8.6% of the cycles even while paying for "
  "an 8-byte spill &mdash; the occupancy is worth more than the spill costs "
  "&mdash; but it does not close the gap to rung 03, and it leaves the "
  "kernel with local-memory traffic it did not have before. That is the "
  "honest shape of the trade: for rung 01 the cliff was free to fix, for "
  "rung 02 it is not, because 137 registers is genuine demand.")

p("Rung 03 needs no intervention at all. Transposing A into shared memory "
  "replaces eight scalar " + C("LDS") + " per k step with two "
  + C("LDS.128") + ", which drops the register count to <b>117</b> &mdash; "
  "comfortably inside the 2-CTA budget &mdash; and simultaneously removes "
  "the A-side bank conflicts. Both effects are visible above, and both "
  "confirm the kernels' own header comments:")

bullets([
    "<b>Rung 02's predicted 4-way A conflict is there.</b> Shared-load bank "
    "conflicts rise from 268,435,456 to 402,653,184. The excess, "
    "134,217,728, is exactly the shared-load instruction count &mdash; one "
    "extra conflict cycle per instruction.",
    "<b>Rung 03 removes exactly that excess.</b> Load conflicts return to "
    "268,435,456, the same floor every other kernel pays on the B side.",
    "<b>Rung 03's predicted 2-way store conflict is also there.</b> It is "
    "the only kernel on the ladder with nonzero shared-<i>store</i> "
    "conflicts: 16,777,216, against 0 everywhere else. It is a good trade "
    "&mdash; 16.8M store conflicts bought the removal of 134.2M load "
    "conflicts &mdash; and rung 03 ends up with the highest LSU utilisation "
    "on the ladder at 96.99%.",
])

warn("<b>The practical lesson for the ladder.</b> Three of the six tiled "
     "kernels measured here land on the wrong side of 128 registers, and in "
     "every case the symptom is a kernel that looks like a failed "
     "optimisation. Before attributing a rung's disappointing number to its "
     "idea, check " + C("launch__occupancy_limit_registers") + ". The "
     "build already prints the register count &mdash; " + C("-Xptxas -v") +
     " is in " + C("CFLAGS") + " &mdash; so the cliff is visible at compile "
     "time, for free, on every single build.")

story.append(PageBreak())

h1("9. Takeaways")

bullets([
    "<b>" + C("#pragma unroll") + " is a register-allocation decision in "
    "disguise.</b> Here it changed no instructions at all and still cost 13% "
    "by moving the allocator five registers in the wrong direction.",
    "<b>Occupancy thresholds are cliffs, not slopes.</b> 128 registers per "
    "thread at 256 threads per block is the exact 2-CTA break-even on a "
    "65,536-register SM. 129 would have cost the same 13% as 133. Check "
    + C("launch__occupancy_limit_registers") + " before believing any "
    "register-count number is &ldquo;close enough.&rdquo;",
    "<b>A kernel with no prefetch is maximally occupancy-sensitive.</b> The "
    + C("LDG") + "&rarr;" + C("STS") + "&rarr;" + C("BAR.SYNC") + " chain in "
    "&sect;2.4 has no instruction-level parallelism to hide it, so the only "
    "cover available is another CTA. Double-buffering the tile load would "
    "make this kernel far less sensitive to the cliff &mdash; at the cost of "
    "more registers, which is the next rung's tension.",
    "<b>Pair every pragma with " + C("__launch_bounds__") + ".</b> The "
    "minimum-blocks argument converts a silent occupancy loss into a "
    "constraint the compiler must satisfy or report. It cost one line here "
    "and recovered the whole regression.",
    "<b>Read cycles, not milliseconds, on an unlocked GPU.</b> The unrolled "
    "kernel ran at a higher clock than both rivals and still lost; at a "
    "different thermal moment the millisecond column alone could have shown "
    "it winning.",
    "<b>" + C("ptxas") + " vectorised the A-column loads that the source "
    "comment assumes are scalar.</b> Both kernels issue 16 contiguous "
    + C("LDS.U.128") + " for A, not 64 scalar loads. The " + C("As[m][k]") +
    " layout still costs bank conflicts (268M of them, identically in both), "
    "but not instruction count &mdash; worth correcting in the post.",
])

story.append(PageBreak())

h1("10. Reproducing all of it")

p("Everything in this document comes from a free-tier Colab T4 driven by "
  + C("./colab.sh") + ". The full sequence, from nothing:")

code("""
# --- session -----------------------------------------------------------------
./colab.sh install                   # once: installs the Colab CLI via uv
./colab.sh up                        # provision a T4 session named $COLAB_SESSION
./colab.sh probe                     # GPU / nvcc / ncu / counter permissions
./colab.sh nsight-install            # install ncu on the runtime if missing

# --- the measurement ---------------------------------------------------------
# Builds the ladder and runs every kernel at 4096^3 with 20 timed iterations.
# The per-row "SM MHz" column is sampled inside each row's own timed loop.
./colab.sh bench 4096 20             # -> reports/gemm.4096.txt, reports/clocks.csv

# Register counts and spill report come from the build itself (-Xptxas -v):
./colab.sh build gemm 2>&1 | grep -E 'Used [0-9]+ registers|spill'

# --- SASS --------------------------------------------------------------------
./colab.sh sass 01_reg_block_tiling           # -> reports/01_reg_block_tiling.sass
./colab.sh sass 01_reg_block_tiling_nounroll  # -> reports/..._nounroll.sass

# Strip the hex encodings to get the listings quoted in section 2:
sed -E 's@^\\s+/\\*([0-9a-f]+)\\*/\\s+@\\1  @; s@\\s+/\\* 0x[0-9a-f]+ \\*/@@' \\
    reports/01_reg_block_tiling.sass

# Opcode census (section 3):
grep -oE '/\\*[0-9a-f]{4}\\*/\\s+[A-Z][A-Z0-9_.]*' reports/01_reg_block_tiling.sass \\
  | awk '{print $2}' | sort | uniq -c | sort -rn | head -20

# Register high-water mark and uniform-datapath use (section 3):
grep -oE '\\bR[0-9]+\\b'  reports/01_reg_block_tiling.sass | sort -u -tR -k2 -n | tail -1
grep -nE 'S2UR|USHF|ULDC|UIMAD' reports/01_reg_block_tiling_nounroll.sass

# --- PTX, to see which stage unrolled (section 4) -----------------------------
./colab.sh sh "cd /content/gemm && for k in 01_reg_block_tiling 01_reg_block_tiling_nounroll; do
  nvcc -O3 -std=c++17 -arch=sm_75 -ptx kernels/\\$k.cu -o \\$k.ptx
  echo \\"\\$k: \\$(grep -c fma.rn.f32 \\$k.ptx) fma, \\$(grep -c ld.shared \\$k.ptx) ld.shared\\"
done"

# --- Nsight Compute counters (sections 5 and 6) -------------------------------
# metrics.txt drives the counter list; 'prof' mode gives ncu a process with
# exactly one kernel launch, so no --launch-skip is needed.
./colab.sh ncu reg_block_tiling   4096        # -> reports/reg_block_tiling.ncu.csv
./colab.sh ncu reg_block_nounroll 4096        # -> reports/reg_block_nounroll.ncu.csv
./colab.sh ncu reg_block_lb2      4096        # -> reports/reg_block_lb2.ncu.csv

# The warp-tiling rungs of section 8, same counter list:
./colab.sh ncu reg_block_warp_tiling     4096
./colab.sh ncu reg_block_warp_A_transpose 4096

# Stall and scheduler sections, straight to stdout:
./colab.sh ncu-quick reg_block_tiling 4096

# --- the controlled experiment (section 7) ------------------------------------
# kernels/01_reg_block_tiling_lb2.cu is the unrolled kernel with
# __launch_bounds__(256) changed to __launch_bounds__(256, 2). It registers
# itself, so it appears in the ladder automatically:
./colab.sh run all 4096 20

# --- this PDF ------------------------------------------------------------------
python3 tools/make_unroll_report.py

# --- and do not forget ---------------------------------------------------------
./colab.sh down
""", CODES)

h2("Environment")

table([
    ["GPU", "Tesla T4 (sm_75), 40 SMs, 1.59 GHz nominal boost, driver 580.82.07"],
    ["Toolchain", C("nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo -Xptxas -v")],
    ["Problem", "4096 &times; 4096 &times; 4096 FP32, 20 timed iterations"],
    ["Clocks", "unlocked (Colab denies " + C("nvidia-smi -lgc") + "); "
               + C("ncu --clock-control none")],
    ["Profiler", "Nsight Compute, one launch per process via " + C("./gemm prof")],
], [1.1, 5.8])

small("Generated by " + C("tools/make_unroll_report.py") + ". Source data in "
      + C("reports/") + ": " + C("gemm.4096.txt") + ", "
      + C("reg_block_{tiling,nounroll,lb2}.ncu.csv") + ", "
      + C("01_reg_block_tiling{,_nounroll}.sass") + ".")


# ---------------------------------------------------------------------------
def decorate(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#8a8580"))
    canvas.drawString(0.8 * inch, 0.52 * inch,
                      "#pragma unroll vs the T4 register file "
                      "— 01_reg_block_tiling.cu")
    canvas.drawRightString(7.7 * inch, 0.52 * inch, str(doc.page))
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(0.8 * inch, 0.68 * inch, 7.7 * inch, 0.68 * inch)
    canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=LETTER,
                      leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                      topMargin=0.75 * inch, bottomMargin=0.85 * inch,
                      title="Why #pragma unroll made this kernel slower",
                      author="CUDA GEMM ladder")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=decorate)])
doc.build(story)
print("wrote", OUT)
