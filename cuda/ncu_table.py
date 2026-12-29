#!/usr/bin/env python3
"""Pivot ncu's long-form CSV into one column per kernel.

`ncu --csv` emits one row per (launch, metric) with eleven columns of launch
identification repeated on every line, which is unreadable and impossible to
diff across kernels. This turns N of those files into a single table:

    Metric Name,Metric Unit,naive_32x8,naive_16x16,naive_8x32
    -- derived,,,,
    TFLOP/s,,0.45,0.36,0.23
    eta  (FMA warp inst / issue slot),,0.11,0.09,0.06
    -- checks,,,,
    CHECK register spills,,ok -- 0 local sectors,...
    -- raw counters,,,,
    dram__bytes_read.sum,byte,"51,750,752,480",...

Three sections, in this order:

  derived   quantities the raw counters only imply -- eta, achieved DRAM GB/s,
            sectors per request, wavefronts per shared instruction, the
            occupancy limiter, tail-wave waste. These are the numbers the post
            quotes; the raw counters below are the audit trail.
  checks    the derived quantities adjudicated against what they should be, so
            a regression announces itself instead of sitting in row 47. Every
            check reads `ok`, a loud failure word, or `n/a` when the metric it
            needs was not in the profile -- a check never passes by default.
  raw       every metric ncu returned, alphabetically, verbatim.

A profile taken before a metric was added to metrics.txt simply lacks it; the
derived row goes empty and the check goes `n/a`, rather than either of them
quietly reporting zero.

Usage:
    ./ncu_table.py reports/naive.ncu.csv [more.ncu.csv ...] > table.csv
    ./ncu_table.py --raw reports/*.ncu.csv      # strip thousands separators
    ./ncu_table.py --only-raw reports/*.ncu.csv # no derived/checks sections
    ./ncu_table.py --label a --label b f1 f2    # override column headers

Column headers come from the kernel's REGISTER_KERNEL entry: the registered
name, suffixed with the shape token when the name does not already carry it,
so `naive` (registered as "32x8 block, 1 out/thread") becomes `naive_32x8` and
is not mistaken for its 16x16 sibling three columns over.

TFLOP/s is derived, not collected: 2*M^3 / gpu__time_duration.sum, with M read
from the `profiled <kernel> at <M>^3` line `gemm prof` prints into the file.
It is one profiled launch, not the mean of the harness's timed loop, so treat
it as a cross-check on the benchmark number rather than a replacement for it.
"""
import csv
import glob
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# "profiled naive at 4096^3 (3 warm-up launches, ...)" -- gemm's own stdout,
# which lands in the CSV because ncu writes its CSV to the same stream.
PROFILED_RE = re.compile(r"profiled\s+(\S+)\s+at\s+(\d+)\^3")
REGISTER_RE = re.compile(
    r'REGISTER_KERNEL\(\s*[^,]*,\s*"([^"]*)"\s*,\s*"[^"]*"\s*,\s*"([^"]*)"'
)

# The four occupancy limits, all in CTAs per SM, so the smallest one binds.
OCC_LIMITS = [
    ("registers", "launch__occupancy_limit_registers"),
    ("shared mem", "launch__occupancy_limit_shared_mem"),
    ("warp slots", "launch__occupancy_limit_warps"),
    ("blocks/SM", "launch__occupancy_limit_blocks"),
]

LOCAL_LD = "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"
LOCAL_ST = "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"


def shape_labels():
    """name -> label, from the REGISTER_KERNEL lines in kernels/*.cu.

    The registered name is the label, except for the one case it reads wrong:
    a kernel whose siblings extend its name with their shape. `naive` sits
    next to `naive_16x16` and `naive_8x32`, so a bare `naive` column looks
    like the odd one out rather than the 32x8 member of the set -- it gets the
    shape appended, giving `naive_32x8`. `reg_block_tiling` has no such
    siblings (`reg_block_nounroll` is a different name, not an extension of
    it), so it stays as registered instead of growing a `_128x128x8` tail that
    says nothing its neighbours do not also say.
    """
    reg = {}
    for path in sorted(glob.glob(os.path.join(HERE, "kernels", "*.cu"))):
        with open(path) as f:
            reg.update(dict(REGISTER_RE.findall(f.read())))

    out = {}
    for name, shape in reg.items():
        extended = any(o.startswith(name + "_") for o in reg if o != name)
        tok = shape.split()[0] if shape.split() else ""
        out[name] = f"{name}_{tok}" if extended and tok and tok not in name \
            else name
    return out


def parse(path):
    """-> (label_key, size_M, {metric: (unit, value)})."""
    kernel, size = None, None
    rows, header = [], None
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            if header is None:
                # Everything before ncu's header is the profiled program's own
                # stdout plus ncu's ==PROF== chatter.
                m = PROFILED_RE.search(",".join(row))
                if m:
                    kernel, size = m.group(1), int(m.group(2))
                if row[0] == "ID":
                    header = row
                continue
            rows.append(row)

    if header is None:
        sys.exit(f"{path}: no ncu CSV header found (did the profile fail?)")

    mi, ui, vi = (header.index(c) for c in
                  ("Metric Name", "Metric Unit", "Metric Value"))
    ids = {r[0] for r in rows}
    if len(ids) > 1:
        sys.exit(f"{path}: {len(ids)} profiled launches; expected exactly one "
                 "(use --launch-count 1)")

    metrics = {r[mi]: (r[ui], r[vi]) for r in rows}
    if kernel is None:
        kernel = os.path.basename(path).split(".")[0]
    return kernel, size, metrics


# ---------------------------------------------------------------------------
# Reading metrics back out.
#
# Everything below distinguishes "collected and zero" from "not collected",
# because the two mean opposite things for a check: 0 local-memory sectors is
# the pass condition for register spills, and a missing local-memory metric is
# a profile that cannot answer the question at all. None is the second one and
# propagates through every arithmetic helper.
# ---------------------------------------------------------------------------
def reader(metrics):
    def get(name):
        if name not in metrics:
            return None
        try:
            return float(metrics[name][1].replace(",", ""))
        except ValueError:
            return None
    return get


def div(a, b):
    return None if a is None or b in (None, 0) else a / b


def add(*vals):
    """Sum, but None (not collected) poisons the total rather than reading 0."""
    return None if any(v is None for v in vals) else sum(vals)


def pct(a, b):
    return div(None if a is None else 100.0 * a, b)


def num(v, nd=2):
    return "" if v is None else f"{v:,.{nd}f}"


def limiter(g):
    """-> (which budget binds occupancy, its value in CTAs/SM)."""
    vals = [(k, g(m)) for k, m in OCC_LIMITS]
    vals = [(k, v) for k, v in vals if v is not None]
    if not vals:
        return None, None
    lo = min(v for _, v in vals)
    return " + ".join(k for k, v in vals if v == lo), lo


def sector_eff(g, op):
    """Bytes the instructions asked for, over bytes the L1 actually fetched.

    Width-agnostic, unlike sectors-per-request: a sector is 32 B, so a request
    wanting `bytes` would touch `bytes / 32` sectors if no fetched byte went
    unused. 100% is perfect for an LDG.32 and an LDG.128 alike.

    Treat it as ~100%, not as a hard ceiling. The two counters are taken at
    different stages -- bytes at SM instruction issue, sectors at the L1 tag
    stage -- so they do not have to reconcile exactly, and the ladder measures
    101-102% on several kernels (16.00 ideal sectors/request against 15.76
    counted). The check allows anything >= 99%.

    The numerator has to be smsp__sass_data_bytes (bytes *requested*, each
    unique address counted once). l1tex__t_bytes is not a substitute: it is
    t_sectors * 32 exactly, both measured at the tag stage, so it would make
    this ratio 1.0 for every kernel -- a check that can only pass.
    """
    sectors = g(f"l1tex__t_sectors_pipe_lsu_mem_global_op_{op}.sum")
    nbytes = g(f"smsp__sass_data_bytes_mem_global_op_{op}.sum")
    return pct(div(nbytes, 32.0), sectors)


def tail_waste(g):
    """Fraction of the last wave's SM-time that runs empty.

    waves_per_multiprocessor is the grid in machine-fulls. 1.1 waves is a full
    wave plus a tail holding a tenth of the CTAs, and that tail still costs a
    whole wave of wall clock -- so 1.1 waves wastes (2 - 1.1) / 2 = 45% of the
    time the kernel is resident. Below one wave the grid never fills the GPU
    once, which the same arithmetic reports correctly.
    """
    w = g("launch__waves_per_multiprocessor")
    if w is None or w <= 0:
        return None
    return (math.ceil(w) - w) / math.ceil(w) * 100.0


# ---------------------------------------------------------------------------
# Derived rows: (label, unit, fn(get, size) -> float | None).
# ---------------------------------------------------------------------------
DERIVED = [
    ("TFLOP/s", "",
     lambda g, m: None if m is None else
     div(2.0 * m ** 3 / 1e12, div(g("gpu__time_duration.sum"), 1e9))),

    ("achieved SM clock", "GHz",
     lambda g, m: div(g("gpc__cycles_elapsed.avg.per_second"), 1e9)),

    # The T4's FFMA pipe takes one warp instruction every other cycle, so the
    # available issue slots are cycles/2 -- see the post's Issue Slot
    # Efficiency section.
    ("eta  (FMA warp inst / issue slot)", "",
     lambda g, m: div(g("smsp__inst_executed_pipe_fma.sum"),
                      div(g("smsp__cycles_elapsed.sum"), 2))),

    # What the issue slots that were not FMA went to. A ladder kernel that is
    # 60% FMA is spending the rest on address math and loads.
    ("FMA share of issued inst", "%",
     lambda g, m: pct(g("smsp__inst_executed_pipe_fma.sum"),
                      g("smsp__inst_executed.sum"))),
    ("ALU share of issued inst", "%",
     lambda g, m: pct(g("smsp__inst_executed_pipe_alu.sum"),
                      g("smsp__inst_executed.sum"))),
    ("LSU share of issued inst", "%",
     lambda g, m: pct(g("smsp__inst_executed_pipe_lsu.sum"),
                      g("smsp__inst_executed.sum"))),

    ("divergence  (threads / inst, 32 = none)", "",
     lambda g, m: g("smsp__thread_inst_executed_per_inst_executed.ratio")),

    # The hierarchy top to bottom. Read these together: a low DRAM % with a
    # low L2 hit rate and a saturated L2 throughput means L2 is the stage in
    # the way, which the DRAM number on its own reads as "memory is idle".
    ("L1 hit rate", "%", lambda g, m: g("l1tex__t_sector_hit_rate.pct")),
    ("L2 hit rate", "%", lambda g, m: g("lts__t_sector_hit_rate.pct")),
    ("L2 throughput", "% peak",
     lambda g, m: g("lts__throughput.avg.pct_of_peak_sustained_elapsed")),
    ("DRAM throughput", "% peak",
     lambda g, m: g("dram__throughput.avg.pct_of_peak_sustained_elapsed")),
    ("DRAM traffic", "GB/s",
     lambda g, m: div(add(g("dram__bytes_read.sum"),
                          g("dram__bytes_write.sum")),
                      g("gpu__time_duration.sum"))),

    # Ideal is 4.0 for a scalar warp load and 16.0 for an LDG.128 -- ncu
    # counts one request per warp instruction whatever its width. The
    # efficiency row below is the one that is comparable across kernels.
    ("global sectors / request  (ld)", "",
     lambda g, m: div(g("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"),
                      g("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"))),
    ("global sectors / request  (st)", "",
     lambda g, m: div(g("l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"),
                      g("l1tex__t_requests_pipe_lsu_mem_global_op_st.sum"))),
    ("global sector efficiency  (ld)", "%",
     lambda g, m: sector_eff(g, "ld")),
    ("global sector efficiency  (st)", "%",
     lambda g, m: sector_eff(g, "st")),

    ("SMEM wavefronts / inst  (ld)", "",
     lambda g, m: div(g("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"),
                      g("smsp__inst_executed_op_shared_ld.sum"))),
    ("SMEM wavefronts / inst  (st)", "",
     lambda g, m: div(g("l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum"),
                      g("smsp__inst_executed_op_shared_st.sum"))),

    ("local (spill) sectors  ld+st", "sector",
     lambda g, m: add(g(LOCAL_LD), g(LOCAL_ST))),

    ("occupancy limit  (min of the four)", "block/SM",
     lambda g, m: limiter(g)[1]),
    ("tail-wave waste", "%", lambda g, m: tail_waste(g)),
]


# ---------------------------------------------------------------------------
# Checks: (label, fn(get, size) -> str). Each returns a short verdict string
# beginning with "ok", a failure word, or "n/a".
# ---------------------------------------------------------------------------
def chk_cache(g, m):
    """Informational, not pass/fail: no hit rate is right for every kernel.

    What makes it a check rather than three derived rows is that the three
    numbers only mean anything together. A GEMM reading each A/B tile once per
    CTA should miss in L1 and hit in L2 (the neighbouring CTA already pulled
    the tile); a naive kernel misses in both and sits at the DRAM roof.
    """
    l1 = g("l1tex__t_sector_hit_rate.pct")
    l2 = g("lts__t_sector_hit_rate.pct")
    l2tp = g("lts__throughput.avg.pct_of_peak_sustained_elapsed")
    dram = g("dram__throughput.avg.pct_of_peak_sustained_elapsed")
    if l2 is None:
        return "n/a -- L2 hit rate not in this profile"
    parts = [f"L2 hit {l2:.1f}%"]
    if l1 is not None:
        parts.insert(0, f"L1 hit {l1:.1f}%")
    if l2tp is not None:
        parts.append(f"L2 {l2tp:.1f}% of peak")
    if dram is not None:
        parts.append(f"DRAM {dram:.1f}% of peak")
    verdict = ""
    if l2tp is not None and dram is not None and l2tp > 60 and dram < 40:
        verdict = "  <- L2-bound, not DRAM-bound"
    elif dram is not None and dram > 60:
        verdict = "  <- at the DRAM roof"
    return ", ".join(parts) + verdict


def chk_spills(g, m):
    ld, st = g(LOCAL_LD), g(LOCAL_ST)
    if ld is None or st is None:
        return "n/a -- local-memory sectors not in this profile"
    if ld + st == 0:
        return "ok -- 0 local sectors, nothing spilled"
    return (f"SPILLING -- {ld + st:,.0f} local sectors "
            f"(ld {ld:,.0f} / st {st:,.0f}); the register tile does not fit")


def chk_tensor(g, m):
    v = g("sm__inst_executed_pipe_tensor.sum")
    if v is None:
        return "n/a -- tensor pipe not in this profile"
    return "ok -- 0, pure FP32 CUDA cores" if v == 0 else \
        f"TENSOR CORES USED -- {v:,.0f} inst; not comparable to this ladder"


def chk_fp16(g, m):
    v = g("smsp__inst_executed_pipe_fp16.sum")
    if v is None:
        return "n/a -- fp16 pipe not in this profile"
    return "ok -- 0" if v == 0 else f"FP16 WORK -- {v:,.0f} inst"


def chk_divergence(g, m):
    v = g("smsp__thread_inst_executed_per_inst_executed.ratio")
    if v is None:
        return "n/a -- divergence ratio not in this profile"
    if v >= 31.95:
        return f"ok -- {v:.2f}/32 threads active per inst"
    return (f"DIVERGENT -- {v:.2f}/32 threads active per inst, "
            f"{100 * (1 - v / 32):.1f}% of lane-slots wasted")


def chk_waves(g, m):
    w = g("launch__waves_per_multiprocessor")
    if w is None:
        return "n/a -- waves/SM not in this profile"
    waste = tail_waste(g)
    if w < 1:
        return (f"UNDER ONE WAVE -- {w:.2f} waves; the grid never fills the "
                f"GPU, {waste:.0f}% of SM-time idle")
    # A tail is only cheap when there are enough full waves to amortise it.
    if waste <= 5:
        return f"ok -- {w:.2f} waves, {waste:.0f}% tail waste"
    return (f"QUANTIZED -- {w:.2f} waves; the tail wave leaves most SMs idle "
            f"for {waste:.0f}% of the kernel's SM-time")


def chk_coalescing(g, m):
    """Graded on bytes-per-sector, not sectors-per-request.

    Sectors-per-request cannot be compared against a constant: 4.0 is perfect
    for a scalar load and 16.0 is perfect for the LDG.128 the register-tiled
    kernels issue, so a fixed 4.0 threshold fails every vectorized kernel for
    doing the right thing. Efficiency has the width divided out.
    """
    spr = div(g("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"),
              g("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"))
    eff = sector_eff(g, "ld")
    if eff is None:
        if spr is None:
            return "n/a -- global sector/request counters not in this profile"
        return (f"n/a -- {spr:.2f} sectors/request, but grading needs "
                f"smsp__sass_data_bytes_... (4.0 scalar, 16.0 for LDG.128)")
    if eff >= 99.0:
        return f"ok -- {eff:.1f}% sector efficiency, {spr:.2f} sectors/req"
    # Over-fetch is not always waste: a warp reading one float out of a sector
    # whose neighbours the *next* iteration wants pays for it once and hits in
    # L1 after that, which is the naive kernel's A load. The L1 hit rate is
    # what says whether that happened, so report it alongside.
    l1 = g("l1tex__t_sector_hit_rate.pct")
    recov = f", but L1 hit {l1:.1f}% so most was reused" if l1 and l1 > 50 else ""
    return (f"OVER-FETCH -- {eff:.1f}% sector efficiency at {spr:.2f} "
            f"sectors/req; {100 / eff:.2f}x the bytes it asked for{recov}")


def chk_bank_conflicts(g, m):
    ld = g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum")
    st = g("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum")
    if ld is None or st is None:
        return "n/a -- bank-conflict counters not in this profile"
    if ld + st == 0:
        return "ok -- 0 conflicts"
    parts = []
    if ld:
        parts.append(f"ld {ld:,.0f}")
    if st:
        parts.append(f"st {st:,.0f}")
    return "CONFLICTS -- " + ", ".join(parts)


def chk_icache(g, m):
    v = g("smsp__warp_issue_stalled_no_instruction_per_warp_active.pct")
    if v is None:
        return "n/a -- no_instruction stall not in this profile"
    if v < 1.0:
        return f"ok -- {v:.2f}% no_instruction"
    return (f"I-CACHE PRESSURE -- {v:.2f}% of warp-cycles stalled on "
            f"no_instruction; the unroll overran the L0 I-cache")


def chk_ffma(g, m):
    v = g("sm__sass_thread_inst_executed_op_ffma_pred_on.sum")
    if v is None:
        return "n/a -- thread FFMA count not in this profile"
    if m is None:
        return f"{v:,.0f} FFMA (no size parsed, cannot compare to M^3)"
    want = float(m) ** 3
    if abs(v - want) / want < 0.001:
        return f"ok -- {v:,.0f} FFMA == M^3, no redundant work"
    return (f"OFF BY {v / want:.3f}x -- {v:,.0f} FFMA vs M^3 = {want:,.0f}")


def chk_limiter(g, m):
    who, lo = limiter(g)
    if who is None:
        return "n/a -- occupancy limits not in this profile"
    ach = g("sm__warps_active.avg.pct_of_peak_sustained_active")
    theo = g("sm__maximum_warps_per_active_cycle_pct")
    tail = f"{lo:,.0f} block(s)/SM"
    if theo is not None:
        tail += f", {theo:.1f}% theoretical"
    if ach is not None:
        tail += f", {ach:.1f}% achieved"
    return f"bound by {who} -- {tail}"


CHECKS = [
    ("register spills", chk_spills),
    ("tensor pipe unused", chk_tensor),
    ("fp16 pipe unused", chk_fp16),
    ("warp divergence", chk_divergence),
    ("wave quantization", chk_waves),
    ("global coalescing", chk_coalescing),
    ("SMEM bank conflicts", chk_bank_conflicts),
    ("cache hierarchy", chk_cache),
    ("instruction cache", chk_icache),
    ("FFMA count == M^3", chk_ffma),
    ("occupancy limiter", chk_limiter),
]


def main(argv):
    labels, paths, raw, only_raw = [], [], False, False
    i = 0
    while i < len(argv):
        if argv[i] == "--raw":
            raw = True
        elif argv[i] == "--only-raw":
            only_raw = True
        elif argv[i] == "--label":
            i += 1
            if i >= len(argv):
                sys.exit("--label needs a value")
            labels.append(argv[i])
        elif argv[i].startswith("-"):
            sys.exit(__doc__)
        else:
            paths.append(argv[i])
        i += 1

    if not paths:
        sys.exit(__doc__)

    registry = shape_labels()
    cols, data, sizes = [], [], []
    for n, path in enumerate(paths):
        kernel, size, metrics = parse(path)
        if n < len(labels):
            cols.append(labels[n])
        else:
            cols.append(registry.get(kernel, kernel))
        data.append(metrics)
        sizes.append(size)

    gets = [reader(d) for d in data]

    # Union, so a kernel missing a metric leaves a hole rather than shifting
    # every row below it.
    names = sorted({m for d in data for m in d})

    def fmt(v):
        return v.replace(",", "") if raw else v

    def section(title):
        w.writerow([f"-- {title}", ""] + [""] * len(cols))

    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["Metric Name", "Metric Unit"] + cols)

    if not only_raw:
        section("derived")
        for label, unit, fn in DERIVED:
            w.writerow([label, unit] +
                       [num(fn(g, s)) for g, s in zip(gets, sizes)])

        section("checks")
        for label, fn in CHECKS:
            w.writerow([f"CHECK {label}", ""] +
                       [fn(g, s) for g, s in zip(gets, sizes)])

        section("raw counters")

    for name in names:
        units = {d[name][0] for d in data if name in d and d[name][0]}
        w.writerow([name, units.pop() if len(units) == 1 else ""] +
                   [fmt(d[name][1]) if name in d else "" for d in data])


if __name__ == "__main__":
    main(sys.argv[1:])
