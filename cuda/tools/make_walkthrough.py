#!/usr/bin/env python3
"""Render the 01_reg_block_tiling line-by-line walkthrough to PDF.

    pip install reportlab
    python3 tools/make_walkthrough.py

Writes 01_reg_block_tiling_walkthrough.pdf next to the other walkthroughs.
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
OUT = os.path.join(ROOT, "01_reg_block_tiling_walkthrough.pdf")

INK = colors.HexColor("#1a1a1a")
ACCENT = colors.HexColor("#8a2a12")
RULE = colors.HexColor("#c9c2b6")
CODEBG = colors.HexColor("#f4f2ed")
NOTEBG = colors.HexColor("#f0f4f6")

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


def code(text, keep=True):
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


def note(text):
    inner = Paragraph(text, SMALL)
    block = Table([[inner]], colWidths=[6.9 * inch])
    block.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NOTEBG),
        ("LINEBEFORE", (0, 0), (0, -1), 2.2, ACCENT),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(block)
    story.append(Spacer(1, 8))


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


# ---------------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------------
story.append(Spacer(1, 0.7 * inch))
story.append(Paragraph("Register &amp; Block Tiling", TITLE))
story.append(Paragraph("A line-by-line reading of "
                       "<font face='Courier'>kernels/01_reg_block_tiling.cu</font>",
                       SUB))
p("This kernel is rung 01 of the GEMM ladder. It computes the same "
  "<i>C = A·B</i> as the naive kernel at rung 00, but instead of giving each "
  "thread one output element fed straight from global memory, it gives each "
  "<b>block</b> a 128×128 tile of <i>C</i> staged through shared memory and "
  "each <b>thread</b> an 8×8 sub-tile held in registers. Those two levels of "
  "tiling are what take the arithmetic intensity from 0.5 FMAs per loaded "
  "float to 64, and the math-to-shared-load ratio from 0.5 to 6.4.")
p("Everything below is derived from the source as written. Where a claim "
  "depends on hardware behaviour that should be measured rather than argued, "
  "it is marked and the Nsight metric that settles it is named.")

note("<b>Target.</b> All concrete hardware numbers are for the Turing T4 "
     "(<font face='Courier'>sm_75</font>): 40 SMs, 64 FP32 lanes per SM, "
     "64 KB shared memory and 65,536 32-bit registers per SM, 32 warps "
     "resident per SM maximum, 32 banks of 4 bytes in shared memory. "
     "Peak FP32 at the 1590 MHz boost clock is "
     "40 × 64 × 2 × 1.59e9 = <b>8.14 TFLOP/s</b>.")

h1("1. The five numbers, and the identities between them")

code("""
constexpr int BM = 128, BN = 128, BK = 8;
constexpr int TM = 8,   TN = 8;
""")

p("Five tile parameters fix the entire shape of the kernel. Three describe "
  "the <b>CTA tile</b> — the chunk of the problem one thread block owns — "
  "and two describe the <b>register tile</b>, the chunk one thread owns.")

table([
    ["Name", "Value", "Meaning"],
    ["BM", "128", "rows of <i>C</i> (and of <i>A</i>) a block covers"],
    ["BN", "128", "columns of <i>C</i> (and of <i>B</i>) a block covers"],
    ["BK", "8", "depth of one <i>k</i> step: how much of the reduction is staged at a time"],
    ["TM", "8", "rows of <i>C</i> a single thread accumulates"],
    ["TN", "8", "columns of <i>C</i> a single thread accumulates"],
], [0.7, 0.6, 5.6])

p("These are not independent. The kernel launches 256 threads arranged "
  "logically as 16×16, and three identities have to hold or the kernel is "
  "silently wrong:")

code("""
(BM / TM) * (BN / TN)  ==  blockDim.x      (128/8) * (128/8) = 16*16 = 256   OK
BM * BK                ==  blockDim.x * 4  128*8 = 1024 = 256 floats4        OK
BN * BK                ==  blockDim.x * 4  8*128 = 1024 = 256 floats4        OK
""")

p("The first says the 16×16 grid of 8×8 register tiles exactly covers the "
  "128×128 CTA tile, with no thread idle and no output written twice. The "
  "second and third say each shared tile is exactly 1024 floats, which is "
  "exactly 256 threads × one <font face='Courier'>float4</font> each — so "
  "both staging loads are a single vector instruction per thread with no "
  "loop, no predicate, and no leftover elements. BK = 8 is chosen to make "
  "that arithmetic work out; it is not arbitrary.")

h1("2. Why 128×128: the arithmetic-intensity argument")

p("A block processes one <i>k</i> step by loading a BM×BK slab of <i>A</i> and "
  "a BK×BN slab of <i>B</i>, then doing every multiply-add those two slabs "
  "support:")

code("""
floats loaded per k step   =  BM*BK + BK*BN  =  128*8 + 8*128  =  2048 floats (8 KB)
FMAs performed per k step  =  BM*BN*BK       =  128*128*8      =  131,072
intensity                  =  131072 / 2048  =  64 FMAs per float loaded
""")

p("The general form is <i>BM·BN·BK / (BM·BK + BK·BN)</i>, which simplifies "
  "to the harmonic mean <i>1 / (1/BM + 1/BN)</i> — independent of BK. That is "
  "the key structural fact: <b>BK does not change the global-memory "
  "intensity at all</b>. It trades shared-memory capacity against the number "
  "of barriers, nothing more. Only growing BM and BN reduces DRAM traffic. "
  "Against the rest of the ladder:")

table([
    ["Rung", "Shape", "FMAs per float loaded from global"],
    ["00 naive", "1 output / thread, no staging", "0.5"],
    ["(smem)", "32×32×32 CTA, 1 output / thread", "16"],
    ["<b>01 this kernel</b>", "<b>128×128×8 CTA, 8×8 / thread</b>", "<b>64</b>"],
], [1.3, 2.5, 3.1])

p("At <i>M = N = K = 4096</i> this kernel reads "
  "2 × 4096² × (4096/128) × 4 bytes = 4.3 GB from L2/DRAM instead of the "
  "naive kernel's 550 GB. The compulsory minimum — each matrix touched once "
  "— is 201 MB, so a 128×128 tile still re-reads each input 32 times; that "
  "is the gap the larger tiles and L2-aware block rasterisation later in the "
  "post close further.")

story.append(PageBreak())

h1("3. The C++ and CUDA syntax used in this file")

p("This file is dense with constructs that are either CUDA extensions, "
  "compiler directives, or corners of C++ that rarely come up outside "
  "performance code. This section works through every one of them before the "
  "line-by-line reading assumes them.")

h2("3.1 — What is C++, what is CUDA, and what is neither")

table([
    ["Token", "Kind", "Processed by"],
    ["<font face='Courier'>constexpr</font>, "
     "<font face='Courier'>namespace</font>, "
     "<font face='Courier'>reinterpret_cast</font>, "
     "<font face='Courier'>const</font>",
     "standard C++", "any C++ compiler"],
    ["<font face='Courier'>__global__</font>, "
     "<font face='Courier'>__shared__</font>, "
     "<font face='Courier'>__launch_bounds__</font>, "
     "<font face='Courier'>__restrict__</font>, "
     "<font face='Courier'>float4</font>, "
     "<font face='Courier'>dim3</font>, "
     "<font face='Courier'>&lt;&lt;&lt; &gt;&gt;&gt;</font>",
     "CUDA C++ extension", "<font face='Courier'>nvcc</font> front end"],
    ["<font face='Courier'>#pragma unroll</font>",
     "compiler directive, not a language feature",
     "<font face='Courier'>nvcc</font>; silently ignored elsewhere"],
    ["<font face='Courier'>REGISTER_KERNEL</font>",
     "preprocessor macro defined in <font face='Courier'>harness.cuh</font>",
     "the preprocessor, before the compiler sees anything"],
], [2.5, 2.0, 2.4])

p("A useful mental model: <font face='Courier'>nvcc</font> is a driver. It "
  "splits the file into device code (anything reachable from "
  "<font face='Courier'>__global__</font>) and host code, compiles the "
  "device half to PTX and then to SASS via "
  "<font face='Courier'>ptxas</font>, compiles the host half with the system "
  "C++ compiler, and stitches the result together. The host half of this file "
  "is just <font face='Courier'>launch()</font> and the registration line; "
  "everything else is device code.")

h2("3.2 — The CUDA declaration specifiers")

code("""
__global__ void __launch_bounds__(256)
kernel(int M, int N, int K, const float* __restrict__ A, ...)
""")

p("<b><font face='Courier'>__global__</font></b> is an <i>execution space "
  "specifier</i>. It marks a function that runs on the device but is launched "
  "from the host. Three hard rules follow from that: it must return "
  "<font face='Courier'>void</font> (there is nowhere to return a value to — "
  "the launch is asynchronous), it cannot be "
  "<font face='Courier'>static</font> or have a reference return, and it is "
  "called only through the <font face='Courier'>&lt;&lt;&lt; &gt;&gt;&gt;</font> "
  "syntax. Its siblings are "
  "<font face='Courier'>__device__</font> (device-only, callable from device "
  "code, returns normally) and <font face='Courier'>__host__</font> (the "
  "default). A function can be both "
  "<font face='Courier'>__host__ __device__</font>, which is how "
  "<font face='Courier'>make_float4</font> is usable on either side.")

p("<b><font face='Courier'>__launch_bounds__(256)</font></b> is an attribute, "
  "not a statement, and its position is unusual: it sits between the return "
  "type and the function name. It takes one or two arguments —")

code("""
__launch_bounds__(maxThreadsPerBlock)
__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)
""")

p("— and both are promises the programmer makes that "
  "<font face='Courier'>ptxas</font> is allowed to optimise against. The "
  "first says no launch will exceed that block size, which bounds the "
  "per-thread register budget from above. The second, if given, additionally "
  "demands that many blocks fit concurrently, which bounds it harder and will "
  "make the compiler spill to local memory rather than violate the promise. "
  "Violating the first promise at runtime is not undefined behaviour — the "
  "launch simply fails with "
  "<font face='Courier'>cudaErrorInvalidValue</font>.")

p("<b><font face='Courier'>__restrict__</font></b> is CUDA's spelling of "
  "C99's <font face='Courier'>restrict</font>, which standard C++ never "
  "adopted. On a pointer parameter it is a promise to the compiler that, for "
  "the lifetime of that pointer, the memory it reaches is not reached through "
  "any other pointer. The compiler cannot verify this; if the promise is "
  "false the behaviour is undefined and the symptom is usually a wrong answer "
  "under <font face='Courier'>-O3</font> only. What it buys is the right to "
  "cache loaded values in registers across intervening stores, and to reorder "
  "loads and stores freely — without it, every store to <i>C</i> would be a "
  "barrier for every load of <i>A</i> and <i>B</i>.")

p("<b><font face='Courier'>__shared__</font></b> is a <i>storage class</i>, "
  "parallel to <font face='Courier'>static</font> or "
  "<font face='Courier'>thread_local</font>. A "
  "<font face='Courier'>__shared__</font> object has one instance per thread "
  "block, lives for the lifetime of the block, is visible to all its threads, "
  "and is <b>not initialised</b> — you cannot write "
  "<font face='Courier'>__shared__ float As[8] = {};</font>. Its address is "
  "in a separate address space; the generated instructions are "
  "<font face='Courier'>LDS</font>/<font face='Courier'>STS</font> rather "
  "than <font face='Courier'>LDG</font>/<font face='Courier'>STG</font>.")

p("<b><font face='Courier'>__align__(n)</font></b>, used in the hardening "
  "suggestion later, expands to "
  "<font face='Courier'>__attribute__((aligned(n)))</font> and raises an "
  "object's alignment. It is how <font face='Courier'>float4</font> itself is "
  "declared 16-byte aligned.")

h2("3.3 — <font face='Courier'>constexpr</font>, and why not "
   "<font face='Courier'>#define</font>")

code("""
constexpr int BM = 128, BN = 128, BK = 8;
""")

p("One declaration with three <i>declarators</i>; the "
  "<font face='Courier'>constexpr int</font> specifier applies to all three. "
  "<font face='Courier'>constexpr</font> on a variable means two things at "
  "once: the variable is <font face='Courier'>const</font>, and its "
  "initialiser is a <i>constant expression</i> evaluated at compile time. "
  "That second property is what makes it usable where the grammar demands a "
  "constant expression — array bounds, template arguments, "
  "<font face='Courier'>static_assert</font>, case labels.")

p("<font face='Courier'>__shared__ float As[BM][BK];</font> is exactly such a "
  "position. A plain <font face='Courier'>const int</font> initialised by a "
  "constant would also work in C++ (unlike C), but "
  "<font face='Courier'>constexpr</font> states the intent and fails to "
  "compile if the initialiser is not actually constant.")

p("Against the <font face='Courier'>#define BM 128</font> the original draft "
  "used: a macro is a textual substitution performed before the compiler "
  "exists. It has no type, so there is no diagnostic if it is misused; it has "
  "no scope, so it leaks past the closing brace of the namespace and into "
  "every line below, including other headers; it is invisible to the "
  "debugger; and it will happily collide with an identically named macro from "
  "another rung if the files are ever combined. "
  "<font face='Courier'>constexpr</font> has none of those problems and is "
  "equally free — the value is a compile-time literal in both cases.")

h2("3.4 — <font face='Courier'>namespace</font> and the One Definition Rule")

code("""
namespace reg_block_tiling {
  __global__ void kernel(...) { ... }
  void launch(...) { ... }
}  // namespace reg_block_tiling

REGISTER_KERNEL(..., reg_block_tiling::launch);
""")

p("The One Definition Rule says a program may contain at most one definition "
  "of any given non-inline function. The Makefile compiles every "
  "<font face='Courier'>kernels/*.cu</font> into an object file and links "
  "them all into one <font face='Courier'>./gemm</font>, and every rung "
  "names its functions <font face='Courier'>kernel</font> and "
  "<font face='Courier'>launch</font>. Without namespaces that is an "
  "immediate <font face='Courier'>multiple definition of 'launch'</font> link "
  "error.")

p("A namespace solves it by becoming part of the mangled symbol name: "
  "<font face='Courier'>launch</font> inside "
  "<font face='Courier'>reg_block_tiling</font> links as something like "
  "<font face='Courier'>_ZN16reg_block_tiling6launchEiiPKfS0_Pf</font>, which "
  "cannot collide with <font face='Courier'>naive::launch</font>. "
  "<font face='Courier'>reg_block_tiling::launch</font> at the registration "
  "site is a <i>qualified-id</i> naming that symbol.")

p("An unnamed namespace (<font face='Courier'>namespace { ... }</font>) would "
  "also work — it gives everything inside internal linkage, invisible to "
  "other translation units. A named one is used here because the name "
  "documents which rung the symbol belongs to in profiler output and in "
  "SASS dumps, which matters when "
  "<font face='Courier'>cuobjdump -sass gemm</font> prints every kernel in "
  "the binary at once.")

h2("3.5 — Reading the pointer declarations")

code("""
const float* __restrict__ A
""")

p("Read declarations right to left from the identifier: <i>A</i> is a "
  "restrict pointer to a const float. Two different things could have been "
  "made const and only one was:")

table([
    ["Declaration", "Pointer reseatable?", "Pointee writable?"],
    ["<font face='Courier'>const float* A</font>", "yes", "no"],
    ["<font face='Courier'>float* const A</font>", "no", "yes"],
    ["<font face='Courier'>const float* const A</font>", "no", "no"],
], [2.6, 2.0, 2.3])

p("This file uses the first form, and the choice is load-bearing: "
  "<font face='Courier'>A += blockIdx.y * BM * K;</font> on line 31 "
  "<i>reseats the pointer</i>, which the second and third forms would forbid. "
  "The <font face='Courier'>const</font> that is present — low-level const, "
  "on the pointee — is what tells the compiler the data is read-only and "
  "licenses the read-only cache path.")

p("That the parameter can be reassigned at all is worth stating plainly: "
  "<b>function parameters in C++ are local variables</b>, initialised by copy "
  "from the argument. Modifying <i>A</i> inside the kernel changes only this "
  "thread's copy of the 8-byte pointer value. Each of the 262,144 threads has "
  "its own.")

h2("3.6 — Pointer arithmetic, and a word on overflow")

code("""
A += blockIdx.y * BM * K;      // advance by (blockIdx.y * 128 * K) floats
...
A[a_row * K + k0 + a_col]      // equivalent to *(A + a_row*K + k0 + a_col)
""")

p("Adding an integer <i>n</i> to a <font face='Courier'>float*</font> "
  "advances it by <i>n</i> × <font face='Courier'>sizeof(float)</font> = "
  "4<i>n</i> bytes; the scaling is implicit in the type. Subscripting is "
  "defined as exactly that addition followed by a dereference, which is why "
  "<font face='Courier'>A[i]</font> and "
  "<font face='Courier'>*(A + i)</font> are interchangeable.")

p("The arithmetic <i>inside</i> the brackets, though, is ordinary integer "
  "arithmetic done before any scaling, and it is done in 32 bits. "
  "<font face='Courier'>blockIdx.y</font> has type "
  "<font face='Courier'>unsigned int</font>, so "
  "<font face='Courier'>blockIdx.y * BM * K</font> promotes the "
  "<font face='Courier'>int</font> operands to unsigned and evaluates in "
  "32-bit unsigned arithmetic. <font face='Courier'>row * N + tx * TN + n</font> "
  "on line 81 is all <font face='Courier'>int</font>, so 32-bit signed.")

note("At the sizes in this post the margin is enormous — the largest index "
     "computed at <i>M = N = K</i> = 4096 is about 1.7 × 10⁷, against a "
     "signed 32-bit ceiling of 2.1 × 10⁹. But the idiom does not scale: a "
     "matrix with more than 2³¹ elements silently overflows and reads "
     "garbage. The habit in production kernels is "
     "<font face='Courier'>(size_t)row * N + ...</font>, which costs 64-bit "
     "address arithmetic in the inner loop — one of many reasons real "
     "libraries template over the index type.")

h2("3.7 — Two-dimensional arrays are not arrays of pointers")

code("""
__shared__ float As[BM][BK];   //  128 arrays of 8 floats, laid out contiguously

As[i]        has type  float[BK],  decays to float*
As[i][j]     means     *(*(As + i) + j)
             computes  *(&As[0][0] + i*BK + j)
&As[i][j]    has type  float*
""")

p("<font face='Courier'>float As[128][8]</font> is a single contiguous block "
  "of 1024 floats — an array <i>of arrays</i>, not an array of pointers. "
  "There is no indirection and no pointer table; the two-dimensional "
  "subscript is pure address arithmetic, and the row stride is BK.")

p("This is why the <i>minor</i> dimension must be a compile-time constant: "
  "the compiler needs BK to turn <font face='Courier'>As[i][j]</font> into "
  "<font face='Courier'>i*BK + j</font>. It is also why swapping the "
  "declaration to <font face='Courier'>As[BK][BM]</font> — the transpose "
  "discussed throughout — changes nothing about the storage and everything "
  "about which index is contiguous.")

p("<font face='Courier'>&amp;As[a_row][a_col]</font> on line 46 is therefore "
  "just <font face='Courier'>&amp;As[0][0] + a_row*8 + a_col</font>, an "
  "ordinary <font face='Courier'>float*</font> into the middle of that flat "
  "block — which is exactly what the next construct needs.")

h2("3.8 — <font face='Courier'>reinterpret_cast</font> and the vector-access "
   "idiom")

p("This is the most important and least obvious construct in the file. The "
  "full idiom:")

code("""
*reinterpret_cast<float4*>(&As[a_row][a_col]) =
    *reinterpret_cast<const float4*>(&A[a_row * K + k0 + a_col]);
""")

p("Taken apart, right to left:")

bullets([
    "<font face='Courier'>&amp;A[...]</font> — a "
    "<font face='Courier'>const float*</font> pointing at the first of four "
    "floats the thread wants.",
    "<font face='Courier'>reinterpret_cast&lt;const float4*&gt;(...)</font> — "
    "reinterpret that address as pointing to a "
    "<font face='Courier'>float4</font>. No code is generated; no bits move. "
    "It is a compile-time assertion about how to read memory.",
    "the leading <font face='Courier'>*</font> — dereference it, producing a "
    "<font face='Courier'>float4</font> lvalue covering 16 bytes.",
    "the same two steps on the destination, then "
    "<font face='Courier'>=</font> — a single 16-byte "
    "<font face='Courier'>float4</font> assignment, which the compiler emits "
    "as one <font face='Courier'>LDG.E.128</font> and one "
    "<font face='Courier'>STS.128</font>.",
])

h2("Why <font face='Courier'>reinterpret_cast</font> specifically")

table([
    ["Cast", "Behaviour here"],
    ["<font face='Courier'>static_cast&lt;float4*&gt;(p)</font>",
     "<b>compile error</b> — <font face='Courier'>float</font> and "
     "<font face='Courier'>float4</font> are unrelated types, and "
     "<font face='Courier'>static_cast</font> only performs conversions the "
     "language already sanctions"],
    ["<font face='Courier'>(float4*)p</font> (C-style)",
     "works — but a C-style cast tries "
     "<font face='Courier'>const_cast</font>, "
     "<font face='Courier'>static_cast</font> and "
     "<font face='Courier'>reinterpret_cast</font> in turn, so what it "
     "actually did is not visible at the call site, and it can silently strip "
     "<font face='Courier'>const</font>"],
    ["<font face='Courier'>reinterpret_cast&lt;float4*&gt;(p)</font>",
     "works, says exactly one thing, is greppable, and <b>cannot</b> remove "
     "<font face='Courier'>const</font> — which is why the source side must "
     "be spelled <font face='Courier'>&lt;const float4*&gt;</font>"],
], [2.3, 4.6])

p("That last row is the reason for the asymmetry between the two halves of "
  "the assignment. <i>A</i> is a <font face='Courier'>const float*</font>, so "
  "<font face='Courier'>&amp;A[...]</font> is "
  "<font face='Courier'>const float*</font>, and "
  "<font face='Courier'>reinterpret_cast</font> is only allowed to change the "
  "pointed-to type, never the cv-qualification. Dropping the "
  "<font face='Courier'>const</font> from the cast target is a compile error, "
  "not a warning.")

h2("Two caveats the compiler will not warn about")

p("<b>Alignment.</b> <font face='Courier'>float4</font> is declared with "
  "16-byte alignment, and the hardware enforces it: a 128-bit load from an "
  "address that is not a multiple of 16 is a "
  "<font face='Courier'>misaligned address</font> fault that kills the "
  "kernel, not a slow path. Every use in this file is checked in section 9 — "
  "they hold because <font face='Courier'>cudaMalloc</font> returns 256-byte "
  "aligned pointers and every offset involved is a multiple of 4 floats.")

p("<b>Strict aliasing.</b> Reading an object of type "
  "<font face='Courier'>float</font> through an lvalue of type "
  "<font face='Courier'>float4</font> is, by the letter of the C++ standard, "
  "undefined behaviour — the rule is that an object may only be accessed "
  "through its own type or a narrow list of exceptions, and this is not one. "
  "In practice this is <i>the</i> canonical CUDA vectorisation idiom, used "
  "throughout NVIDIA's own samples and CUTLASS, and "
  "<font face='Courier'>nvcc</font> guarantees it works. The guarantee comes "
  "from the compiler vendor rather than the language, and it is worth knowing "
  "that is the footing you are on.")

note("The alternative that is formally clean — "
     "<font face='Courier'>memcpy</font> of 16 bytes, which the compiler is "
     "required to turn back into a single vector move — is what you would use "
     "in portable code. In CUDA, nobody does.")

h2("3.9 — <font face='Courier'>float4</font> and "
   "<font face='Courier'>make_float4</font>")

code("""
struct __align__(16) float4 { float x, y, z, w; };          // vector_types.h
float4 make_float4(float x, float y, float z, float w);     // __host__ __device__
""")

p("<font face='Courier'>float4</font> is an ordinary struct of four floats "
  "with its alignment raised to 16 so that it maps onto the hardware's "
  "128-bit load and store instructions. The alignment, not the struct, is the "
  "point — four separate floats would generate four instructions.")

p("CUDA's vector types are plain aggregates with no user-declared "
  "constructors, which is why a <font face='Courier'>make_</font> factory "
  "exists for each. On line 80 "
  "<font face='Courier'>make_float4(acc[m][n], ...)</font> gathers four "
  "accumulators into one; aggregate initialisation "
  "(<font face='Courier'>float4 out = {a, b, c, d};</font>) is equivalent and "
  "the helper is just the conventional spelling.")

h2("3.10 — <font face='Courier'>= {}</font>: value initialisation of an "
   "aggregate")

code("""
float acc[TM][TN] = {};      //  all 64 elements are 0.0f
float a[TM], b[TN];          //  indeterminate -- deliberately
""")

p("An empty braced-init-list on an aggregate performs aggregate "
  "initialisation with zero initialiser-clauses, so every element is "
  "value-initialised, which for <font face='Courier'>float</font> means "
  "zero. The older <font face='Courier'>= {0}</font> has the same effect and "
  "the same cost; <font face='Courier'>= {}</font> states it without naming "
  "an element.")

p("Without the initialiser, a local of automatic storage duration has "
  "<i>indeterminate</i> value — not zero, and reading it is undefined "
  "behaviour. For an accumulator that is the difference between a correct "
  "kernel and one that returns noise, and it is a single-token mistake. "
  "<font face='Courier'>a</font> and <font face='Courier'>b</font> are left "
  "uninitialised on purpose: every element is written before it is read, and "
  "zeroing them would be 16 pointless instructions in the prologue.")

h2("3.11 — <font face='Courier'>#pragma unroll</font>")

code("""
#pragma unroll        // unroll completely; the trip count must be known
#pragma unroll 4      // unroll by a factor of 4
#pragma unroll 1      // do not unroll at all
""")

p("Not a language feature — a directive to <font face='Courier'>nvcc</font>, "
  "which must appear immediately before a "
  "<font face='Courier'>for</font>, <font face='Courier'>while</font> or "
  "<font face='Courier'>do</font> statement and applies only to that loop. "
  "Another compiler ignores it with at most a warning.")

p("Its effect here goes well beyond removing branches. Unrolling turns the "
  "loop variable into a literal at each copy of the body, and in this kernel "
  "the loop variables are <i>array indices</i>. That is the mechanism that "
  "keeps <font face='Courier'>acc</font>, <font face='Courier'>a</font> and "
  "<font face='Courier'>b</font> in registers: the register file is not "
  "addressable, so an array can only live there if every subscript is known "
  "at compile time. Remove the two <font face='Courier'>#pragma unroll</font> "
  "lines around the rank-1 update and "
  "<font face='Courier'>acc[m][n]</font> becomes a dynamic access, the array "
  "is demoted to local memory — which is DRAM-backed, per-thread — and the "
  "kernel loses roughly an order of magnitude.")

p("<font face='Courier'>kernels/01_reg_block_tiling_nounroll.cu</font> is this kernel with every pragma removed, registered as "
  "<font face='Courier'>reg_block_nounroll</font>, so the claim can be measured rather than asserted. Removing the pragma is only a request, "
  "though: every trip count here is a compile-time constant, so "
  "<font face='Courier'>nvcc</font> at <font face='Courier'>-O3</font> may unroll anyway. <font face='Courier'>#pragma unroll 1</font> is the "
  "spelling that actually forbids it.")

h2("3.12 — <font face='Courier'>dim3</font> and the "
   "<font face='Courier'>&lt;&lt;&lt; &gt;&gt;&gt;</font> launch syntax")

code("""
dim3 block(256);                                  // -> (256, 1, 1)
dim3 grid(ceil_div(N, BN), ceil_div(M, BM));      // -> (32, 32, 1)
kernel<<<grid, block>>>(M, N, K, A, B, C);
""")

p("<font face='Courier'>dim3</font> is a small struct of three "
  "<font face='Courier'>unsigned int</font>s with a constructor defaulting "
  "<i>y</i> and <i>z</i> to 1, which is why "
  "<font face='Courier'>dim3 block(256)</font> means a 256×1×1 block. Inside "
  "the kernel the same values appear as the built-in variables "
  "<font face='Courier'>blockDim</font>, <font face='Courier'>gridDim</font>, "
  "<font face='Courier'>blockIdx</font> and "
  "<font face='Courier'>threadIdx</font>.")

p("The <font face='Courier'>&lt;&lt;&lt; &gt;&gt;&gt;</font> execution "
  "configuration takes up to four arguments:")

code("""
kernel<<< grid, block, dynamicSharedBytes = 0, stream = 0 >>>(args...);
""")

p("Only the first two are used here; the shared memory in this kernel is "
  "statically declared, so the third stays at its default. "
  "<font face='Courier'>nvcc</font> rewrites the whole construct into a "
  "<font face='Courier'>cudaLaunchKernel</font> call.")

p("The launch is <b>asynchronous</b> — it returns as soon as the work is "
  "queued, and errors surface later, either from "
  "<font face='Courier'>cudaGetLastError()</font> or from the next "
  "synchronising call. That is why there is no error check in "
  "<font face='Courier'>launch()</font>: the harness synchronises and checks "
  "around the timing loop, which is the only place an error can meaningfully "
  "be attributed.")

h2("3.13 — Integer division and modulo on powers of two")

code("""
const int tx = tid % 16;          // -> tid & 15
const int ty = tid / 16;          // -> tid >> 4
const int a_col = (tid % 2) * 4;  // -> (tid & 1) << 2
""")

p("Written as division and remainder for readability; compiled as a mask and "
  "a shift, because every divisor here is a power of two and "
  "<font face='Courier'>tid</font> is provably non-negative. That provability "
  "matters — for a possibly-negative <font face='Courier'>int</font>, "
  "<font face='Courier'>/</font> truncates toward zero and "
  "<font face='Courier'>%</font> can return a negative result, so the "
  "compiler must emit a correction sequence rather than a bare shift. Here "
  "<font face='Courier'>tid</font> comes from "
  "<font face='Courier'>threadIdx.x</font>, which is "
  "<font face='Courier'>unsigned</font>, so the optimisation is "
  "unconditional and these four lines are free.")

h2("3.14 — The <font face='Courier'>REGISTER_KERNEL</font> macro, expanded")

p("The registration line is the densest preprocessor construct in the "
  "project. From <font face='Courier'>harness.cuh</font>:")

code("""
#define CUDA_HARNESS_CAT2(a, b) a##b
#define CUDA_HARNESS_CAT(a, b)  CUDA_HARNESS_CAT2(a, b)

#define REGISTER_KERNEL(order, name, section, shape, align, ...)   \\
  static const bool CUDA_HARNESS_CAT(cuda_harness_reg_, __LINE__) =\\
      register_kernel(Kernel{(order), (name), (section), (shape),  \\
                             (align), (__VA_ARGS__)})
""")

p("Four separate techniques are in play.")

p("<b>Variadic macro parameters.</b> The last parameter is "
  "<font face='Courier'>...</font>, substituted as "
  "<font face='Courier'>__VA_ARGS__</font>. The reason is commas: the "
  "preprocessor splits arguments on commas with no knowledge of C++, so a "
  "launcher written as "
  "<font face='Courier'>naive::launch&lt;32, 8&gt;</font> would arrive as "
  "<i>two</i> macro arguments and fail to compile. Putting the launcher last "
  "and swallowing it with <font face='Courier'>...</font> lets it contain as "
  "many commas as it likes. This rung does not need that, but it shares the "
  "macro with rungs that do.")

p("<b>Token pasting, and why it takes two macros.</b> "
  "<font face='Courier'>##</font> glues two tokens into one, so "
  "<font face='Courier'>a##b</font> with "
  "<font face='Courier'>cuda_harness_reg_</font> and "
  "<font face='Courier'>99</font> yields the identifier "
  "<font face='Courier'>cuda_harness_reg_99</font>. The catch is that macro "
  "arguments are <i>not</i> expanded before being pasted — a single-level "
  "macro would produce the literal "
  "<font face='Courier'>cuda_harness_reg___LINE__</font>. The standard "
  "workaround is the extra level of indirection: "
  "<font face='Courier'>CUDA_HARNESS_CAT</font> expands its arguments "
  "normally (so <font face='Courier'>__LINE__</font> becomes "
  "<font face='Courier'>99</font>) and only then hands them to "
  "<font face='Courier'>CUDA_HARNESS_CAT2</font>, which pastes. The point of "
  "all this is to generate a unique variable name so two "
  "<font face='Courier'>REGISTER_KERNEL</font> lines in one file do not "
  "collide.")

p("<b>Aggregate initialisation.</b> "
  "<font face='Courier'>Kernel{(order), (name), ...}</font> is C++11 brace "
  "initialisation of a plain struct: the six values fill the six members in "
  "declaration order. Because it uses braces rather than parentheses it also "
  "rejects narrowing conversions — passing a "
  "<font face='Courier'>double</font> where an "
  "<font face='Courier'>int</font> is expected is a compile error rather than "
  "a silent truncation. Each parameter is wrapped in its own parentheses to "
  "protect against operator-precedence surprises in whatever the caller "
  "passed.")

p("<b>A static with a dynamic initialiser.</b> "
  "<font face='Courier'>static const bool ... = register_kernel(...)</font> "
  "declares a namespace-scope variable whose initialiser is a function call. "
  "The language guarantees such initialisers run before "
  "<font face='Courier'>main()</font>, so the side effect — pushing this "
  "kernel into the registry — happens automatically, with no central list to "
  "edit. <font face='Courier'>static</font> gives it internal linkage, so the "
  "same generated name appearing in two translation units is not an ODR "
  "violation. The <font face='Courier'>bool</font> result is never read; it "
  "exists only because a variable needs a type and a value.")

note("<b>The static initialisation order problem, and how the harness dodges "
     "it.</b> The order in which static initialisers across different "
     "translation units run is unspecified. If the registry were a "
     "namespace-scope <font face='Courier'>std::vector</font>, a "
     "<font face='Courier'>REGISTER_KERNEL</font> in another file could run "
     "<i>before</i> that vector was constructed, and push into an object that "
     "does not exist yet. "
     "<font face='Courier'>harness.cu</font> instead makes it a "
     "<b>function-local static</b> inside "
     "<font face='Courier'>kernel_registry()</font>. Function-local statics "
     "are initialised on first call — and thread-safely so, since C++11 — so "
     "whichever registration runs first constructs the vector, and the "
     "ordering question disappears.")

h2("3.15 — The function-pointer type the macro expects")

code("""
using LaunchFn = void (*)(int M, int N, int K, const float* A,
                          const float* B, float* C);
""")

p("A type alias (the modern spelling of "
  "<font face='Courier'>typedef</font>) for <i>pointer to function taking "
  "those six parameters and returning void</i>. The parentheses around "
  "<font face='Courier'>*</font> are required: without them the declaration "
  "would read as a function returning "
  "<font face='Courier'>void*</font>.")

p("Writing <font face='Courier'>reg_block_tiling::launch</font> without "
  "parentheses names the function rather than calling it, and a function name "
  "in a value context decays to a pointer to that function — so it binds to "
  "<font face='Courier'>LaunchFn</font> directly, with no "
  "<font face='Courier'>&amp;</font> needed. This is the whole mechanism by "
  "which the harness calls a dozen kernels through one signature while "
  "knowing nothing about any of their tile parameters: each rung buries its "
  "own geometry inside its <font face='Courier'>launch</font> and exposes "
  "only this uniform type.")

story.append(PageBreak())

h1("4. Line-by-line")

p("Section 3 covered what the constructs <i>mean</i>; this section reads the "
  "file in order for what each line <i>does</i> and what it costs. Where the "
  "syntax of a line is subtle, the relevant part of section 3 is named.")

# ---------------------------------------------------------------------------
h2("Lines 1–13 — header comment and the only include")

code("""
 1  // Kernel 01 -- block tiling into shared memory plus a register tile.
 ...
13  #include "../harness.cuh"
""")

p("A kernel file in this ladder pulls in exactly one header. "
  "<font face='Courier'>harness.cuh</font> supplies "
  "<font face='Courier'>ceil_div</font>, the "
  "<font face='Courier'>Kernel</font> struct, and the "
  "<font face='Courier'>REGISTER_KERNEL</font> macro. Allocation, the cuBLAS "
  "reference, the correctness check, the timing loop and "
  "<font face='Courier'>main()</font> all live in "
  "<font face='Courier'>harness.cu</font> and are shared by every rung, so "
  "the only thing this file is responsible for is the kernel, its grid math, "
  "and one registration line.")

h2("Lines 15–18 — namespace and tile constants")

code("""
15  namespace reg_block_tiling {
16
17  constexpr int BM = 128, BN = 128, BK = 8;
18  constexpr int TM = 8, TN = 8;
""")

p("The namespace matters more than it looks. The Makefile globs "
  "<font face='Courier'>kernels/*.cu</font> and links every rung into one "
  "<font face='Courier'>./gemm</font> binary, so every file defines a symbol "
  "called <font face='Courier'>kernel</font> and a symbol called "
  "<font face='Courier'>launch</font>. Without the namespace that is an "
  "immediate multiple-definition link error.")
p("<font face='Courier'>constexpr</font> rather than "
  "<font face='Courier'>#define</font>: these participate in the type system, "
  "are visible to the debugger, respect scope, and — crucially — are "
  "compile-time constants that let <font face='Courier'>ptxas</font> fully "
  "unroll every loop below and resolve every array index statically. That "
  "last property is what keeps <font face='Courier'>acc</font> in registers.")

h2("Lines 20–22 — signature, launch bounds, aliasing")

code("""
20  __global__ void __launch_bounds__(256)
21  kernel(int M, int N, int K, const float* __restrict__ A,
22         const float* __restrict__ B, float* __restrict__ C) {
""")

p("<b><font face='Courier'>__launch_bounds__(256)</font></b> is a contract "
  "with the register allocator. It promises that no launch will use more than "
  "256 threads per block, and in exchange "
  "<font face='Courier'>ptxas</font> guarantees the register allocation is "
  "small enough for such a block to actually launch: at most "
  "65536 / 256 = 256 registers per thread (capped at the architectural 255). "
  "Without it the compiler optimises against a default assumption, and a "
  "register-hungry kernel like this one can compile to something that fails "
  "at launch with "
  "<font face='Courier'>too many resources requested</font>. It is also a "
  "tuning knob: adding a second argument "
  "(<font face='Courier'>__launch_bounds__(256, 2)</font>) would additionally "
  "demand two resident blocks per SM, forcing the allocator to spill rather "
  "than exceed 128 registers.")
p("<b><font face='Courier'>__restrict__</font></b> on all three pointers "
  "promises they do not alias. Without it the compiler must assume a store "
  "to <i>C</i> could change <i>A</i> or <i>B</i>, which would forbid hoisting "
  "loads across stores and keeping values in registers across the loop. With "
  "it, and with <font face='Courier'>const</font> on <i>A</i> and <i>B</i>, "
  "the compiler is free to issue the loads through the read-only data path "
  "(<font face='Courier'>LDG.E.CI</font>), which uses the texture/L1 cache "
  "without coherence traffic.")
p("Note the parameters are taken <b>by value</b>. The "
  "<font face='Courier'>A +=</font> on line 31 mutates this thread's private "
  "copy of the pointer, not anything the caller sees.")

h2("Lines 23–24 — the two shared tiles")

code("""
23    __shared__ float As[BM][BK];  // A tile, natural layout: As[m][k]
24    __shared__ float Bs[BK][BN];  // B tile: Bs[k][n]
""")

p("8 KB per block, statically allocated: 128×8×4 = 4096 bytes each. Both "
  "hold the same number of elements but with the <i>k</i> index on opposite "
  "sides, and that asymmetry drives most of the performance analysis below.")
p("<font face='Courier'>As</font> keeps <i>A</i>'s natural row-major order: "
  "<font face='Courier'>As[m][k]</font>, with <i>k</i> contiguous. That makes "
  "the <b>store</b> from global cheap (a thread's four consecutive <i>k</i> "
  "values land in four consecutive floats, so one vector store works) but "
  "makes the <b>load</b> in the inner loop expensive, because what the inner "
  "loop wants is eight consecutive <i>m</i> values at one fixed <i>k</i> — "
  "a column, stride BK = 8 floats.")
p("<font face='Courier'>Bs</font> keeps <i>B</i>'s natural order too, "
  "<font face='Courier'>Bs[k][n]</font> with <i>n</i> contiguous, and here "
  "that is exactly what the inner loop wants: eight consecutive <i>n</i> at "
  "fixed <i>k</i> is contiguous and vectorises. <i>B</i> gets the layout for "
  "free; <i>A</i> does not. That is the whole content of the post's "
  "<i>A Transpose</i> section, and section 8 below quantifies it.")

note("<b>Alignment caveat.</b> The language only guarantees a "
     "<font face='Courier'>__shared__ float[]</font> is 4-byte aligned, yet "
     "lines 46 and 49 store to it through a "
     "<font face='Courier'>float4*</font>, which requires 16. "
     "<font face='Courier'>nvcc</font> over-aligns shared arrays in practice "
     "so this works, but it is relying on an implementation detail. "
     "<font face='Courier'>__shared__ __align__(16) float As[BM][BK];</font> "
     "makes it explicit and costs nothing.")

h2("Lines 26–28 — one dimension of threads, two dimensions of work")

code("""
26    const int tid = threadIdx.x;
27    const int tx = tid % 16;      // thread's column in the 16x16 thread grid
28    const int ty = tid / 16;      // thread's row
""")

p("The block is launched 1-D (line 91: <font face='Courier'>dim3 "
  "block(256)</font>) and the 16×16 logical grid is recovered by hand. This "
  "is deliberate: the same 256 threads have to be re-interpreted under "
  "<i>three different</i> mappings in this kernel — 16×16 for the compute "
  "phase, 128×2 for staging <i>A</i>, and 8×32 for staging <i>B</i>. A 2-D "
  "<font face='Courier'>blockDim</font> would privilege one of them and leave "
  "the other two to be reconstructed from "
  "<font face='Courier'>threadIdx.y * blockDim.x + threadIdx.x</font> anyway.")
p("Thread <font face='Courier'>(tx, ty)</font> owns the 8×8 block of the CTA "
  "tile at rows <font face='Courier'>[ty*8, ty*8+8)</font> and columns "
  "<font face='Courier'>[tx*8, tx*8+8)</font>. With "
  "<font face='Courier'>ty = tid/16</font>, a warp (32 consecutive "
  "<font face='Courier'>tid</font>) spans exactly two <i>ty</i> values and "
  "all sixteen <i>tx</i> values, so a warp's footprint in <i>C</i> is a "
  "<b>16×128 slab</b> — very wide and very short.")

note("That warp shape is the thing the post's <i>Warp Tiling</i> section "
     "fixes. A 16×128 warp tile needs 16 + 128 = 144 operand floats per "
     "<i>k</i> to produce 2048 FMAs; a square-ish 32×64 warp tile needs only "
     "96, a 33% cut in shared-memory traffic for identical arithmetic. This "
     "kernel leaves that on the table on purpose — it is the next rung.")

h2("Lines 30–33 — moving the pointers to this block's tiles")

code("""
30    // Move pointers to this block's tiles
31    A += blockIdx.y * BM * K;
32    B += blockIdx.x * BN;
33    C += blockIdx.y * BM * N + blockIdx.x * BN;
""")

p("The grid is indexed <b>x over N, y over M</b> (line 92), matching the "
  "convention that <font face='Courier'>blockIdx.x</font> varies fastest and "
  "should therefore track the contiguous dimension of the row-major output.")
p("All three matrices are row-major. <i>A</i> is <i>M×K</i>, so skipping "
  "<font face='Courier'>blockIdx.y</font> row-blocks means skipping "
  "<font face='Courier'>blockIdx.y * BM</font> rows of <i>K</i> elements — "
  "the block then walks <i>right</i> along its 128 rows as <i>k0</i> advances. "
  "<i>B</i> is <i>K×N</i>, so a column-block offset is just "
  "<font face='Courier'>blockIdx.x * BN</font> elements — the block walks "
  "<i>down</i> its 128 columns. <i>C</i> needs both.")
p("Doing this once up front means every index inside the loop is "
  "tile-relative, which keeps the addressing arithmetic in the inner loop "
  "small — and inner-loop address arithmetic competes for the same issue "
  "slots as the FFMAs.")

h2("Lines 35–39 — the global-to-shared load mapping")

code("""
35    // Global -> shared load mapping: 1024 floats per tile = 256 threads x float4
36    const int a_row = tid / 2;          // 0..127
37    const int a_col = (tid % 2) * 4;    // float4 start: 0 or 4 (covers 0..7)
38    const int b_row = tid / 32;         // 0..7
39    const int b_col = (tid % 32) * 4;   // float4 start: 0..124 (covers 0..127)
""")

p("Two independent re-interpretations of the same 256 threads, each chosen so "
  "that one <font face='Courier'>float4</font> per thread tiles the slab "
  "exactly.")

table([
    ["", "<i>A</i> tile (128×8)", "<i>B</i> tile (8×128)"],
    ["thread grid", "128 rows × 2 columns", "8 rows × 32 columns"],
    ["row index", "<font face='Courier'>tid/2</font>, 0…127",
     "<font face='Courier'>tid/32</font>, 0…7"],
    ["column index<br/><font size='8'>(float4 start offset)</font>",
     "<font face='Courier'>(tid%2)*4</font> ∈ {0, 4}<br/>"
     "<font size='8'>each thread covers 4, so the two of them span columns 0–7</font>",
     "<font face='Courier'>(tid%32)*4</font> ∈ {0, 4, …, 124}<br/>"
     "<font size='8'>each thread covers 4, so the 32 of them span columns 0–127</font>"],
    ["per warp", "16 rows × 8 floats", "1 full row of 128 floats"],
], [1.1, 2.9, 2.9])

p("The <i>B</i> mapping is the good one: a warp is 32 lanes × "
  "<font face='Courier'>float4</font> = 512 contiguous bytes, exactly one row "
  "of the <i>B</i> tile, which is four 128-byte cache lines with nothing "
  "wasted.")
p("The <i>A</i> mapping cannot be that good, because the <i>A</i> slab is "
  "only <b>8 floats = 32 bytes wide</b>. Two lanes cover a row; a warp "
  "therefore touches 16 different rows of <i>A</i>, which at <i>K</i> = 4096 "
  "are 16 KB apart. Every byte fetched is used — each 32-byte chunk is a "
  "full sector — so there is no <i>bandwidth</i> waste, but the warp's "
  "single load instruction resolves to 16 distinct 128-byte lines instead of "
  "4, so it costs four times as many L1 wavefronts as the <i>B</i> load does.")

note("Confirm with <font face='Courier'>l1tex__data_pipe_lsu_wavefronts.sum / "
     "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum</font> (both already in "
     "<font face='Courier'>metrics.txt</font>). This narrowness is the "
     "structural reason the post argues for BK ≥ 8: at BK = 4 the <i>A</i> "
     "slab is 16 bytes wide, half a sector, and the fetch efficiency itself "
     "collapses.")

h2("Lines 41–42 — the register file as the real accumulator")

code("""
41    float acc[TM][TN] = {};
42    float a[TM], b[TN];
""")

p("<font face='Courier'>acc</font> is 64 floats — <b>64 registers</b>, a "
  "quarter of the architectural maximum of 255, held live across the entire "
  "<i>K</i> loop. This single declaration is what the whole kernel is "
  "organised around.")
p("<font face='Courier'>= {}</font> value-initialises all 64 to zero. It is "
  "not decoration: without it the accumulators start as garbage and the "
  "kernel produces noise. The compiler emits 64 "
  "<font face='Courier'>MOV R, RZ</font> in the prologue.")
p("<font face='Courier'>a</font> and <font face='Courier'>b</font> are the "
  "per-<i>k</i> operand slices, 16 more registers. They exist so the 64 FFMAs "
  "of one rank-1 update read registers rather than shared memory — that is "
  "precisely the trade the register tile buys.")

note("<b>These arrays only stay in registers because every index is a "
     "compile-time constant.</b> The register file is not addressable; if any "
     "index became dynamic — which is what happens if the "
     "<font face='Courier'>#pragma unroll</font> directives below are removed "
     "— the compiler must move the array to <b>local memory</b>, which is "
     "DRAM-backed. A 64-float spill in the innermost loop is roughly a "
     "10× regression. If <font face='Courier'>-Xptxas -v</font> ever reports "
     "a nonzero <font face='Courier'>lmem</font> figure for this kernel, "
     "something has gone wrong.")

h2("Line 44 — the k loop")

code("""
44    for (int k0 = 0; k0 < K; k0 += BK) {
""")

p("The reduction over <i>K</i>, in steps of 8. At <i>K</i> = 4096 that is 512 "
  "iterations, each one a stage-then-compute pair separated by barriers. Note "
  "there is no remainder handling — <i>K</i> must be a multiple of 8 "
  "(guaranteed by the <font face='Courier'>align</font> = 128 registration).")
p("Every thread in the block executes every iteration, and all 256 "
  "participate in both the staging and the compute phase. There is no "
  "producer/consumer split.")

h2("Lines 45–50 — staging both tiles, one vector instruction each")

code("""
45      // Load the 128x8 A tile and the 8x128 B tile, one float4 per thread each
46      *reinterpret_cast<float4*>(&As[a_row][a_col]) =
47          *reinterpret_cast<const float4*>(&A[a_row * K + k0 + a_col]);
48
49      *reinterpret_cast<float4*>(&Bs[b_row][b_col]) =
50          *reinterpret_cast<const float4*>(&B[(k0 + b_row) * N + b_col]);
""")

p("Each of these is one <font face='Courier'>LDG.E.128</font> plus one "
  "<font face='Courier'>STS.128</font> per thread. Four floats move per "
  "instruction instead of one, which cuts the instruction count fourfold and "
  "— more importantly on this architecture — cuts the number of memory "
  "<i>requests</i> fourfold, since request issue, not bandwidth, is what the "
  "naive kernel was choking on.")

h2("The shared-memory store addresses are perfect")

p("Worth checking explicitly, because it is the one place this layout wins. "
  "For the <i>A</i> store, thread <i>t</i>'s float index into "
  "<font face='Courier'>As</font> is:")

code("""
a_row*BK + a_col  =  (t/2)*8 + (t%2)*4  =  4t        for every t

so lane t writes bytes [16t, 16t+16) -- the 32 lanes of a warp cover
bytes 0..511 of As contiguously, with no gaps and no overlap.
""")

p("A contiguous 512-byte vector store across a warp is the conflict-free "
  "case by construction. The <i>B</i> store is the same: within a warp "
  "<font face='Courier'>b_row</font> is constant and the float index is "
  "<font face='Courier'>const + 4t</font>, again 512 contiguous bytes. "
  "<b>Both shared stores are bank-conflict-free.</b> Keep this result — "
  "section 8 shows that transposing <font face='Courier'>As</font> gives it "
  "up, and why that is still worth doing.")

h2("Line 52 — the first barrier")

code("""
52      __syncthreads();
""")

p("Read-after-write across threads. Thread <i>t</i> staged a specific 16 "
  "bytes of each tile; it is about to read slices written by other threads. "
  "Without the barrier there is no ordering between those stores and these "
  "loads, and the answer is wrong non-deterministically.")

h2("Lines 54–55 — the inner k loop, fully unrolled")

code("""
54  #pragma unroll
55      for (int k = 0; k < BK; k++) {
""")

p("Eight iterations, unrolled completely. Three distinct reasons, in "
  "increasing order of importance:")
bullets([
    "The loop counter, compare and branch disappear — 8 instructions "
    "removed from a loop body that is 80 instructions long.",
    "<i>k</i> becomes a literal in every shared-memory address, so the "
    "addressing collapses into the <font face='Courier'>LDS</font> immediate "
    "offset field and costs no separate integer instructions.",
    "The eight bodies become one straight-line block of 640 instructions, "
    "giving the scheduler enough independent work to hide "
    "<font face='Courier'>LDS</font> latency by hoisting the next iteration's "
    "loads above the current iteration's FFMAs.",
])

h2("Lines 56–58 — the A slice: eight scalar loads, and a bank conflict")

code("""
56        // A's slice is a column of As, so it comes in as TM scalar loads
57  #pragma unroll
58        for (int m = 0; m < TM; m++) a[m] = As[ty * TM + m][k];
""")

p("This is the line that pays for keeping <font face='Courier'>As</font> in "
  "natural layout. The thread wants rows "
  "<font face='Courier'>ty*8 … ty*8+7</font> at a single fixed <i>k</i>. In "
  "an <font face='Courier'>As[m][k]</font> layout those eight floats are "
  "<b>stride BK = 8 floats = 32 bytes apart</b>, so they cannot be "
  "vectorised: eight separate <font face='Courier'>LDS.32</font> "
  "instructions, where the transposed layout would need two "
  "<font face='Courier'>LDS.128</font>.")
p("It is worse than the 4× instruction count, because the addresses also "
  "conflict. Work it out for one warp. A warp spans exactly two "
  "<font face='Courier'>ty</font> values, call them <i>2w</i> and "
  "<i>2w+1</i>; within each, all 16 lanes read the <i>same</i> address, which "
  "the hardware broadcasts for free. So each "
  "<font face='Courier'>LDS</font> has just two distinct addresses:")

code("""
float index for ty = 2w    :  (2w*8     + m)*8 + k  =  128w      + 8m + k
float index for ty = 2w+1  :  ((2w+1)*8 + m)*8 + k  =  128w + 64 + 8m + k

bank = index mod 32:
    (128w + 8m + k)      mod 32  =  (8m + k) mod 32      since 128w = 0 mod 32
    (128w + 64 + 8m + k) mod 32  =  (8m + k) mod 32      since  64  = 0 mod 32

  -> same bank, different addresses  ->  2-way conflict, every time
""")

p("Two distinct addresses in one bank cannot be broadcast and cannot be "
  "served together; the access serialises into two cycles. So each of the "
  "eight loads takes two wavefronts: <b>16 shared-load wavefronts per "
  "<i>k</i> step for <i>A</i> alone</b>, against the two the transposed "
  "layout needs.")

note("<b>Why padding does not rescue this.</b> The usual fix — widening the "
     "row to <font face='Courier'>As[BM][BK+pad]</font> — needs "
     "<font face='Courier'>8 × stride ≢ 0 (mod 32)</font>, i.e. a stride that "
     "is not a multiple of 4 floats. But the vector store on line 46 needs a "
     "stride that <i>is</i> a multiple of 4 floats to stay 16-byte aligned. "
     "The two requirements are mutually exclusive: you can have the "
     "conflict-free load or the vectorised store, not both. Transposing "
     "<font face='Courier'>As</font> escapes the dilemma entirely, which is "
     "why the next rung does that instead of padding.")

h2("Lines 60–62 — the B slice: this one vectorises")

code("""
60        // B's slice is contiguous along n, so it vectorises
61        *reinterpret_cast<float4*>(&b[0]) = *reinterpret_cast<float4*>(&Bs[k][tx * TN]);
62        *reinterpret_cast<float4*>(&b[4]) = *reinterpret_cast<float4*>(&Bs[k][tx * TN + 4]);
""")

p("Eight consecutive <i>n</i> at fixed <i>k</i> is eight contiguous floats in "
  "<font face='Courier'>Bs[k][·]</font>, so two "
  "<font face='Courier'>LDS.128</font> cover it. Two instructions rather than "
  "one because the shared-memory load path tops out at 128 bits per "
  "instruction.")
p("The access pattern is 16 distinct 16-byte chunks at a 32-byte stride "
  "(lanes differing only in <font face='Courier'>ty</font> read the same "
  "address and are broadcast). That strided-vector pattern is the classic "
  "shape that produces shared-load bank conflicts on a 32-bank machine, and "
  "it is what the post's <i>Vectorized Shared-Memory Loads</i> and "
  "<i>Swizzling</i> sections are about.")

note("Unlike the <i>A</i> conflict above, the exact cost here depends on how "
     "the hardware splits a 128-bit warp access into phases, which is worth "
     "measuring rather than arguing. Read it off "
     "<font face='Courier'>l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum</font> "
     "and the wavefronts-per-instruction ratio "
     "<font face='Courier'>l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum / "
     "smsp__inst_executed_op_shared_ld.sum</font>, which is 1.0 when clean.")

h2("Lines 64–68 — the rank-1 update")

code("""
64        // Rank-1 update of the 8x8 register tile
65  #pragma unroll
66        for (int m = 0; m < TM; m++)
67  #pragma unroll
68          for (int n = 0; n < TN; n++) acc[m][n] += a[m] * b[n];
""")

p("The heart of the kernel, and after unrolling it is 64 back-to-back "
  "<font face='Courier'>FFMA</font> instructions with no branches, no memory "
  "traffic and no address arithmetic. Mathematically it is the <b>outer "
  "product</b> <i>a ⊗ b</i> accumulated into the tile — a rank-1 update. "
  "Summed over all <i>k</i>, the rank-1 updates reconstruct the matrix "
  "product.")
p("This is the inversion that makes the kernel fast. The naive kernel's inner "
  "loop computes one output by sweeping <i>k</i> (an inner product): two "
  "loads per FMA. Here the loop order is turned inside out so that the <i>k</i> "
  "sweep is on the outside and each <i>k</i> contributes to <b>all 64</b> "
  "outputs at once:")

table([
    ["", "Operand loads", "FMAs", "Loads per FMA"],
    ["Inner product (rung 00)", "2 global", "1", "2.0"],
    ["Rank-1 update, 8×8 tile", "8 + 8 = 16 shared", "64", "0.25"],
], [2.2, 1.7, 0.9, 1.4])

p("Sixteen operands produce sixty-four products because every <i>a</i> is "
  "reused across eight <i>n</i> and every <i>b</i> across eight <i>m</i>. The "
  "reuse is quadratic in the tile edge while the operand cost is linear — "
  "that is the entire argument for register tiling, and it is why TM = TN = 8 "
  "rather than 4 (which would give 8 operands for 16 FMAs, a ratio of 0.5).")
p("The dependency structure also matters: all 64 FFMAs are mutually "
  "independent (different destinations), so none of them stalls on another. "
  "Each does carry a loop-carried dependency on its own "
  "<font face='Courier'>acc[m][n]</font> from the previous <i>k</i>, but with "
  "64 of them interleaved there is always other work to issue while an FFMA's "
  "~4-cycle latency resolves.")

note("64 FFMAs reading 16 operand registers in a fixed pattern is exactly the "
     "situation that produces <b>register bank conflicts</b> — when all "
     "three source registers of an FFMA land in the same register-file bank, "
     "the instruction takes an extra cycle. The compiler mitigates this by "
     "assigning registers and setting reuse-cache flags. It is the subject of "
     "the post's SASS section; it cannot be controlled from CUDA C.")

h2("Line 71 — the second barrier")

code("""
71      __syncthreads();
""")

p("Easy to think redundant; it is not. This one is "
  "<b>write-after-read</b>. Without it, a fast warp that has finished its "
  "compute phase would race ahead into the next iteration and overwrite "
  "<font face='Courier'>As</font> and <font face='Courier'>Bs</font> while "
  "slower warps in the same block are still reading them.")
p("The two barriers per iteration are also the kernel's main source of idle "
  "issue slots: between them, the whole block drains to the slowest warp, and "
  "during the staging phase every warp sits on a global-load latency with no "
  "arithmetic to overlap. Double-buffering — prefetching iteration "
  "<i>k0+BK</i> into registers before computing on <i>k0</i>, so one barrier "
  "disappears and the global latency hides under the FFMAs — is what the "
  "post's <i>Eliminating Idle Slots</i> section does. Watch "
  "<font face='Courier'>smsp__warp_issue_stalled_barrier_per_warp_active.pct</font>.")

h2("Lines 74–83 — the epilogue")

code("""
74    // Write the 8x8 register tile back to C
75  #pragma unroll
76    for (int m = 0; m < TM; m++) {
77      int row = ty * TM + m;
78  #pragma unroll
79      for (int n = 0; n < TN; n += 4) {
80        float4 out = make_float4(acc[m][n], acc[m][n+1], acc[m][n+2], acc[m][n+3]);
81        *reinterpret_cast<float4*>(&C[row * N + tx * TN + n]) = out;
82      }
83    }
""")

p("8 rows × 2 vector stores = <b>16 <font face='Courier'>STG.E.128</font> "
  "per thread</b>, once, after the entire <i>K</i> reduction. Writing <i>C</i> "
  "costs <i>M·N</i> stores total no matter how the kernel is organised, so at "
  "<i>K</i> = 4096 the epilogue is about 2% of the kernel's memory "
  "instructions — it is not a bottleneck, but it should not be gratuitously "
  "bad either.")
p("It is not. Fix <i>m</i> and <i>n</i> and look at one store instruction "
  "across a warp: lanes 0–15 (<font face='Courier'>ty</font> = 2<i>w</i>) "
  "write 16 lanes × 16 bytes = 256 contiguous bytes in one row of <i>C</i>, "
  "and lanes 16–31 write 256 contiguous bytes in another. Two runs of two "
  "128-byte lines each, every byte written. No partial sectors, no "
  "read-modify-write.")
p("<font face='Courier'>make_float4</font> on line 80 is a copy out of four "
  "accumulator registers into a 4-register aligned group, because nothing "
  "guarantees <font face='Courier'>acc[m][n..n+3]</font> were allocated "
  "consecutively. <font face='Courier'>ptxas</font> usually makes the copy "
  "free by choosing the allocation to match; when it cannot, the cost is a "
  "handful of <font face='Courier'>MOV</font>s outside any loop.")
p("<font face='Courier'>row * N</font> uses <i>N</i>, not <i>K</i> — <i>C</i> "
  "is <i>M×N</i>. Mixing those up is the classic way to get a kernel that is "
  "correct only on square matrices. There is no bounds check on either index.")

h2("Lines 86–94 — the launcher")

code("""
86  // 256 threads laid out 1D; the 16x16 thread grid is recovered inside the
87  // kernel. No bounds checks anywhere, which is what the align=128 registration
88  // below buys: the harness refuses sizes that are not a multiple of the CTA
89  // tile.
90  void launch(int M, int N, int K, const float* A, const float* B, float* C) {
91    dim3 block(256);
92    dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
93    kernel<<<grid, block>>>(M, N, K, A, B, C);
94  }
""")

p("The harness never sees a tile parameter — every rung exposes the same "
  "<font face='Courier'>LaunchFn</font> signature and does its own grid math "
  "here. <font face='Courier'>dim3 block(256)</font> must agree with "
  "<font face='Courier'>__launch_bounds__(256)</font> and with every "
  "<font face='Courier'>tid</font>-derived constant above; those three are "
  "coupled by hand and nothing checks them.")
p("<font face='Courier'>grid.x</font> counts column-blocks "
  "(<font face='Courier'>ceil_div(N, BN)</font>) and "
  "<font face='Courier'>grid.y</font> row-blocks, matching lines 31–33. At "
  "<i>M = N = 4096</i> that is a 32×32 grid — 1024 blocks, 262,144 threads, "
  "each owning 64 outputs, totalling 16,777,216 = 4096² exactly.")
p("<font face='Courier'>ceil_div</font> would round a non-multiple size up and "
  "launch blocks that run off the end of the matrices, which this kernel has "
  "no code to survive. That is what the registration's "
  "<font face='Courier'>align</font> argument exists to prevent.")

h2("Lines 98–101 — registration")

code("""
 98  // order, name, section, shape, align, launcher
 99  REGISTER_KERNEL(10, "reg_block_tiling", "Register & Block Tiling",
100                  "128x128x8 CTA, 8x8 out/thread", 128,
101                  reg_block_tiling::launch);
""")

p("One static initialiser that pushes a "
  "<font face='Courier'>Kernel</font> record into a function-local static "
  "registry before <font face='Courier'>main()</font> runs. Nothing central "
  "has to be edited to add a rung.")
bullets([
    "<b>10</b> — sort order in the ladder. 0–2 are the naive block-shape "
    "sweep, 1000 is cuBLAS, so this lands between them.",
    "<b>\"reg_block_tiling\"</b> — what you type: "
    "<font face='Courier'>./gemm reg_block_tiling 4096</font>.",
    "<b>\"Register &amp; Block Tiling\"</b> — the post section this rung "
    "belongs to.",
    "<b>128</b> — the alignment contract. The harness's "
    "<font face='Courier'>size_ok</font> refuses any size that is not a "
    "multiple of this, which is what licenses the complete absence of bounds "
    "checks in the kernel. Both BM and BN are 128, and 128 is a multiple of "
    "BK = 8, so one number covers all three constraints.",
])

story.append(PageBreak())

h1("5. Resource budget and occupancy")

h2("Shared memory")
code("""
As : BM * BK * 4 = 128 * 8 * 4 = 4096 B
Bs : BK * BN * 4 = 8 * 128 * 4 = 4096 B
                                 -------
                                 8192 B per block

T4 shared memory per SM = 64 KB  ->  64/8 = 8 blocks' worth
""")
p("Shared memory is not the binding constraint. Eight blocks × 8 warps = 64 "
  "warps, double the 32-warp architectural limit, so something else runs out "
  "first — the registers.")

h2("Registers")
p("The live set is at least <font face='Courier'>acc</font> (64) + "
  "<font face='Courier'>a</font> (8) + <font face='Courier'>b</font> (8) = 80, "
  "before addresses, loop state and the staging values in flight. Expect "
  "<font face='Courier'>ptxas</font> to land somewhere around 96–128. Read "
  "the real number off the "
  "<font face='Courier'>-Xptxas -v</font> line the Makefile already enables, "
  "or from <font face='Courier'>launch__registers_per_thread</font>.")
code("""
blocks per SM = floor(65536 / (regs_per_thread * 256))

  regs = 64  ->  4 blocks = 32 warps = 100% occupancy
  regs = 96  ->  2 blocks = 16 warps =  50%
  regs = 128 ->  2 blocks = 16 warps =  50%
  regs = 160 ->  1 block  =  8 warps =  25%   <- cliff
""")
p("So the realistic landing spot is <b>2 blocks per SM, 16 of 32 warps, 50% "
  "occupancy</b> — and that is fine. Occupancy is a means of hiding latency, "
  "and this kernel hides latency with instruction-level parallelism instead: "
  "64 independent FFMAs per <i>k</i> step keep the pipe busy without needing "
  "other warps to switch to. The 160-register cliff is the one to watch, "
  "because dropping to one block per SM also means the barrier can no longer "
  "be covered by a second block.")

h2("Launch geometry at M = N = K = 4096")
table([
    ["Quantity", "Value"],
    ["Grid", "32 × 32 = 1024 blocks"],
    ["Threads", "1024 × 256 = 262,144"],
    ["Outputs per thread", "64"],
    ["<i>k0</i> iterations per block", "4096 / 8 = 512"],
    ["Resident blocks (at 2/SM)", "80"],
    ["Waves", "1024 / 80 = 12.8"],
    ["Total work", "2 × 4096³ = 137.4 GFLOP"],
], [2.8, 4.1])
p("12.8 waves means the last wave is 80% full — roughly a 1.5% quantisation "
  "loss, small here but the reason the post's <i>Wave Quantization</i> "
  "section exists for other shapes.")

h1("6. Instruction mix: where the issue slots go")

p("Count what one thread executes per <i>k0</i> iteration — that is the "
  "steady state, repeated 512 times.")

table([
    ["Instruction", "Count", "Source"],
    ["<font face='Courier'>LDG.E.128</font>", "2", "lines 47, 50"],
    ["<font face='Courier'>STS.128</font>", "2", "lines 46, 49"],
    ["<font face='Courier'>LDS.32</font> (A slice)", "64", "line 58, 8 per <i>k</i> × 8"],
    ["<font face='Courier'>LDS.128</font> (B slice)", "16", "lines 61–62, 2 per <i>k</i> × 8"],
    ["<font face='Courier'>FFMA</font>", "<b>512</b>", "line 68, 64 per <i>k</i> × 8"],
    ["<font face='Courier'>BAR.SYNC</font>", "2", "lines 52, 71"],
], [2.6, 0.9, 3.4], align_right=(1,))

p("Ignoring loop and address overhead, the FFMA share of issued instructions "
  "is <b>512 / 598 ≈ 86%</b>. That is the ceiling on issue-slot efficiency "
  "for this kernel: even with every stall perfectly hidden, 14% of slots go "
  "to something other than arithmetic. Transposing "
  "<font face='Courier'>As</font> replaces those 64 "
  "<font face='Courier'>LDS.32</font> with 16 "
  "<font face='Courier'>LDS.128</font> and lifts the ceiling to about "
  "<b>93%</b>.")

note("On the T4 the FP32 pipe accepts one warp instruction every <i>other</i> "
     "cycle, so the efficiency figure the post calls η is "
     "<font face='Courier'>smsp__inst_executed_pipe_fma.sum / "
     "(smsp__cycles_elapsed.sum / 2)</font>. The gap between measured η and "
     "the 86% ceiling above is pure stall, and the "
     "<font face='Courier'>warp_issue_stalled_*</font> family in "
     "<font face='Courier'>metrics.txt</font> says which kind.")

h1("7. The reuse ladder in one table")

p("Three ratios, each measuring reuse at a different level of the memory "
  "hierarchy, for this kernel against the one below it:")

table([
    ["Ratio", "Rung 00 naive", "Rung 01 (this)", "Set by"],
    ["FMAs per global float", "0.5", "<b>64</b>", "BM, BN"],
    ["FMAs per shared load instruction", "n/a", "<b>6.4</b>", "TM, TN and the <i>A</i> layout"],
    ["FMAs per register operand", "0.5", "<b>4.0</b>", "TM, TN"],
], [2.4, 1.1, 1.2, 2.2])

p("Read it as three nested amplifiers. BM and BN decide how much DRAM traffic "
  "the kernel generates; TM and TN decide how much shared-memory traffic the "
  "arithmetic generates; the layout of <font face='Courier'>As</font> decides "
  "how many instructions that shared traffic costs. This kernel sets the "
  "first two well and the third badly — on purpose.")

h1("8. What this kernel deliberately does not do")

p("Each item is a measurable cost here and a named section of the post.")

h2("It does not transpose As")
p("The single largest remaining instruction-level cost, quantified in "
  "sections 4 and 6: 64 conflicted "
  "<font face='Courier'>LDS.32</font> per <i>k0</i> step instead of 16 clean "
  "<font face='Courier'>LDS.128</font>, dropping the issue-slot ceiling from "
  "~93% to ~86%.")
p("Storing <font face='Courier'>As[k][m]</font> instead costs something on "
  "the way in — the vector store on line 46 becomes four scalar stores, and "
  "those are themselves 2-way bank conflicted, since with a row of 128 floats "
  "the four target rows all land in the same bank as each other. So the "
  "transpose is not free. It is simply a very good trade: <b>4 conflicted "
  "stores paid once per <i>k0</i> step, against 64 conflicted loads saved per "
  "<i>k0</i> step.</b>")

h2("It does not double-buffer")
p("Staging and computing alternate behind two barriers, so the global-load "
  "latency on lines 46–50 is exposed rather than overlapped. Prefetching the "
  "next tile into registers during the current compute phase removes one "
  "barrier and hides the latency underneath the FFMAs.")

h2("It has no warp tile")
p("Lanes map to the output tile as a 16×128 slab per warp, because "
  "<font face='Courier'>ty = tid/16</font> gives a warp only two row values. "
  "A squarer 32×64 lane grid would cut shared-memory operand traffic by about "
  "a third for identical arithmetic.")

h2("It does not pad or swizzle shared memory")
p("Established above: padding cannot fix the <i>A</i> load conflict without "
  "breaking the vectorised <i>A</i> store, and the <i>B</i> load's "
  "strided-vector pattern is left for the swizzling section to address.")

h2("It handles no edges and tunes nothing")
p("No bounds checks — sizes must be multiples of 128. BK = 8 and "
  "TM = TN = 8 are hardcoded rather than template parameters, so the "
  "autotuning sweep cannot reach this rung as written.")

h1("9. Correctness contract")

bullets([
    "<b><i>M</i> and <i>N</i> multiples of 128</b> — no bounds checks "
    "exist. Enforced by <font face='Courier'>align = 128</font> in the "
    "registration, checked by the harness's "
    "<font face='Courier'>size_ok</font>.",
    "<b><i>K</i> a multiple of 8</b> — the <i>k0</i> loop has no remainder "
    "path. Implied by the same alignment, since the harness uses square sizes.",
    "<b><i>K</i> a multiple of 4 and <i>A</i> 16-byte aligned</b> — the "
    "<font face='Courier'>float4</font> load on line 47. "
    "<font face='Courier'>cudaMalloc</font> returns 256-byte-aligned "
    "pointers, so only the stride matters.",
    "<b><i>N</i> a multiple of 4</b> — the <font face='Courier'>float4</font> "
    "accesses to <i>B</i> and <i>C</i> on lines 50 and 81.",
    "<b>blockDim exactly 256</b> — every <font face='Courier'>tid</font> "
    "decomposition above assumes it, as does "
    "<font face='Courier'>__launch_bounds__</font>.",
    "<b>Both <font face='Courier'>#pragma unroll</font> directives on the "
    "rank-1 update must stay</b> — without them "
    "<font face='Courier'>acc</font> spills to local memory.",
])

h1("10. Build, run, profile")

p("There is no GPU on the authoring machine, so everything routes through "
  "<font face='Courier'>colab.sh</font> to a T4 runtime:")

code("""
cd /home/saswamin/blog/cuda

./colab.sh up                                 # provision the T4 session (once)
./colab.sh probe                              # GPU / nvcc / ncu / counter permission

./colab.sh solo 01_reg_block_tiling all 4096 20   # this kernel alone -- the iteration loop
./colab.sh run  all 4096 20                   # whole ladder vs one cuBLAS reference
./colab.sh list                               # confirm it registered

./colab.sh down                               # stop the session
""")

note("<b>Argument order.</b> <font face='Courier'>argv[1]</font> is the kernel name, or one of <font face='Courier'>all</font> / <font face='Courier'>list</font> / <font face='Courier'>prof</font>; the size and iteration count follow it. A solo binary still needs the leading <font face='Courier'>all</font> — <font face='Courier'>./bin/01_reg_block_tiling 4096 20</font> is parsed as a request for a kernel named <font face='Courier'>4096</font> and fails.")

p("On a machine with a GPU the same thing is just:")
code("""
make bin/01_reg_block_tiling && ./bin/01_reg_block_tiling all 4096 20
make && ./gemm all 4096 20
""")

p("The build line to read is <font face='Courier'>-Xptxas -v</font>, which "
  "the Makefile already passes. Two numbers matter: registers per thread "
  "(expect ~96–128; anything over 160 costs a resident block) and "
  "<font face='Courier'>lmem</font>, which must be <b>0</b>.")

h2("Profiling the specific claims above")
code("""
./colab.sh ncu-quick 01_reg_block_tiling 4096   # stall breakdown, to stdout
./colab.sh ncu reg_block_tiling 4096            # full metrics.txt -> reports/
./colab.sh sass 01_reg_block_tiling             # SASS -> reports/
""")

table([
    ["Claim in this document", "Metric"],
    ["A-slice shared loads are 2-way conflicted",
     "<font face='Courier'>l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum</font>, "
     "and wavefronts / instruction = "
     "<font face='Courier'>l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum / "
     "smsp__inst_executed_op_shared_ld.sum</font> (2.0, not 1.0)"],
    ["Shared <i>stores</i> are conflict-free",
     "<font face='Courier'>l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum</font> = 0"],
    ["A's global load costs 4× B's in L1 wavefronts",
     "<font face='Courier'>l1tex__data_pipe_lsu_wavefronts.sum / "
     "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum</font>"],
    ["86% issue-slot ceiling",
     "<font face='Courier'>smsp__inst_executed_pipe_fma.sum / "
     "smsp__inst_executed.sum</font>"],
    ["Barriers are a top stall reason",
     "<font face='Courier'>smsp__warp_issue_stalled_barrier_per_warp_active.pct</font>"],
    ["50% occupancy, 2 blocks/SM",
     "<font face='Courier'>sm__warps_active.avg.pct_of_peak_sustained_active</font>, "
     "<font face='Courier'>launch__registers_per_thread</font>"],
    ["No extra arithmetic (exactly 2<i>MNK</i> FLOPs)",
     "<font face='Courier'>sm__sass_thread_inst_executed_op_ffma_pred_on.sum</font> "
     "= <i>M·N·K</i>"],
    ["CUDA cores only, no tensor pipe",
     "<font face='Courier'>sm__inst_executed_pipe_tensor.sum</font> = 0"],
], [2.0, 4.9])

small("Generated by <font face='Courier'>tools/make_walkthrough.py</font> "
      "from <font face='Courier'>kernels/01_reg_block_tiling.cu</font>.")


# ---------------------------------------------------------------------------
def decorate(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#8a8580"))
    canvas.drawString(0.8 * inch, 0.52 * inch,
                      "01_reg_block_tiling.cu — Register & Block Tiling")
    canvas.drawRightString(7.7 * inch, 0.52 * inch, str(doc.page))
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(0.8 * inch, 0.68 * inch, 7.7 * inch, 0.68 * inch)
    canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=LETTER,
                      leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                      topMargin=0.75 * inch, bottomMargin=0.85 * inch,
                      title="Register & Block Tiling: 01_reg_block_tiling.cu",
                      author="CUDA GEMM ladder")
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=decorate)])
doc.build(story)
print("wrote", OUT)
