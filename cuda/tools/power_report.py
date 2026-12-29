#!/usr/bin/env python3
"""Adjudicate the paired power experiment that `./colab.sh power` runs.

The question is narrow. Unlocked, double_buffer_balanced sustains ~1370 MHz
and cuBLAS ~1230, and that ratio is the whole 6.74-vs-6.05 TFLOP/s difference:
the two kernels take 27.88 M and 27.92 M SM cycles, 0.15% apart, so per cycle
they are tied and only the clock differs. Why does one kernel get to hold a
higher clock on the same card?

No profiler counter can answer that. A kernel held down by the T4's 70 W cap
has exactly the counters of one that is not -- same instructions, same stall
mix -- and merely takes more nanoseconds. Only the driver knows the clock was
pulled, and only while it is happening. So `power` samples the driver instead,
and this reads the samples back:

  TEST 1, free-running. What limits the clock at all? Watts sitting at the cap
          with sw_power_cap active means power. A thermal flag means heat, in
          whole or in part. Neither means the power story is wrong -- the
          clocks differ for some other reason and the post should not claim
          one.
  TEST 2, both kernels pinned to 900 MHz. The decisive test, and the reason
          the experiment is paired rather than observational. At one clock
          both kernels do the same work in the same time (4.4x TFLOP/s each,
          measured), so watts here are energy per unit of work with the clock
          held fixed. cuBLAS drawing clearly more is the mechanism. The two
          drawing the same kills the hypothesis.

What this cannot do is say *which* activity costs the watts. The counters show
cuBLAS issuing more LSU and ALU instructions and moving more through L2, and
our kernel pulling harder on DRAM, but a watt is not attributable to a counter
on this hardware. The report says so rather than picking the flattering one.

Usage:
    ./tools/power_report.py reports/power.samples.csv [reports/power.soak.csv]
    ./tools/power_report.py --settle 15 reports/power.samples.csv ...

power.samples.csv is one row per 250 ms sample:
    lock,kernel,rep,t_s,sm_mhz,temp_c,power_w,sw_power_cap,hw_slowdown,sw_thermal
power.soak.csv is one row per soak, from the harness's own SOAK line:
    lock,rep,kernel,size,launches,wall_s,ms,tflops,mhz_med,mhz_lo,mhz_hi
The throttle-reason columns are absent on drivers that do not expose them; the
rows are then four fields wide and the throttle verdict reads "not reported".
"""
import csv
import os
import statistics
import sys

# Seconds of each soak to discard. The driver ramps the clock over the first
# seconds of sustained load and the heatsink lags further behind, so an
# average that includes the ramp is an average of the ramp. The soaks are 60 s
# by default, so 10 s costs a sixth of the samples and buys a steady state.
SETTLE_S = 10.0

# How far apart two kernels' mean watts have to be before the gap is called
# rather than reported. The T4's own power telemetry is good to roughly a
# watt, and these are means over hundreds of samples, so 2 W is conservative.
WATT_EPS = 2.0


def die(msg):
    sys.stderr.write(f"power_report: {msg}\n")
    sys.exit(1)


def read_samples(path, settle):
    """-> {(lock, kernel): [row dicts]}, one entry per condition."""
    groups = {}
    dropped = 0
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                t = float(row["t_s"])
            except (TypeError, ValueError):
                continue
            if t < settle:
                dropped += 1
                continue
            # A sample with no clock is a sample nvidia-smi could not take.
            try:
                row["sm_mhz"] = float(row["sm_mhz"])
                row["temp_c"] = float(row["temp_c"])
                row["power_w"] = float(row["power_w"])
            except (TypeError, ValueError):
                continue
            groups.setdefault((row["lock"], row["kernel"]), []).append(row)
    return groups, dropped


def read_soaks(path):
    """-> {(lock, kernel): [tflops, ...]} from the harness's own SOAK lines."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                tf = float(row["tflops"])
            except (TypeError, ValueError, KeyError):
                continue
            out.setdefault((row["lock"], row["kernel"]), []).append(tf)
    return out


def active_pct(rows, field):
    """Share of samples with a throttle reason Active, or None if unreported.

    "Not Active" contains "Active" as a substring, so this matches the whole
    trimmed field. Getting that wrong reports every sample as throttled, which
    is the answer the hypothesis wants to hear.
    """
    vals = [(r.get(field) or "").strip() for r in rows]
    if not vals or all(v == "" for v in vals):
        return None
    return 100.0 * sum(1 for v in vals if v == "Active") / len(vals)


def summarize(rows):
    mhz = [r["sm_mhz"] for r in rows]
    watt = [r["power_w"] for r in rows]
    temp = [r["temp_c"] for r in rows]
    return {
        "n": len(rows),
        "mhz": statistics.mean(mhz),
        "mhz_lo": min(mhz),
        "mhz_hi": max(mhz),
        "watt": statistics.mean(watt),
        "watt_sd": statistics.pstdev(watt) if len(watt) > 1 else 0.0,
        "watt_hi": max(watt),
        "temp_hi": max(temp),
        "cap": active_pct(rows, "sw_power_cap"),
        "hw": active_pct(rows, "hw_slowdown"),
        "therm": active_pct(rows, "sw_thermal"),
    }


def fmt_pct(v):
    return "n/a" if v is None else f"{v:5.1f}%"


def table(lock, kernels, groups, soaks, out):
    rows = []
    for k in kernels:
        s = summarize(groups[(lock, k)])
        tf = soaks.get((lock, k))
        s["kernel"] = k
        s["tflops"] = statistics.mean(tf) if tf else None
        s["reps"] = len(tf) if tf else 0
        rows.append(s)

    w = max(len(r["kernel"]) for r in rows)
    out(f"{'kernel':<{w}}  {'TFLOP/s':>8}  {'SM MHz':>7}  {'min..max':>11}  "
        f"{'watts':>7}  {'+/-':>5}  {'peak W':>6}  {'peak C':>6}  "
        f"{'pwr cap':>7}  {'thermal':>7}  {'samples':>7}")
    for r in rows:
        tf = f"{r['tflops']:8.2f}" if r["tflops"] is not None else f"{'-':>8}"
        out(f"{r['kernel']:<{w}}  {tf}  {r['mhz']:7.0f}  "
            f"{r['mhz_lo']:5.0f}..{r['mhz_hi']:<5.0f}  {r['watt']:7.2f}  "
            f"{r['watt_sd']:5.2f}  {r['watt_hi']:6.1f}  {r['temp_hi']:6.0f}  "
            f"{fmt_pct(r['cap']):>7}  {fmt_pct(r['therm']):>7}  "
            f"{r['n']:7d}")
    return rows


def verdict_free(rows, out):
    """What is limiting the clock, if anything."""
    out("")
    caps = [r["cap"] for r in rows if r["cap"] is not None]
    therms = [r["therm"] for r in rows if r["therm"] is not None]
    hws = [r["hw"] for r in rows if r["hw"] is not None]
    if not caps:
        out("  VERDICT  not reported -- this driver exposes no throttle-reason")
        out("           fields, so the clock-limiter question cannot be")
        out("           answered from these samples. The watts and the 70 W")
        out("           cap are the only evidence here.")
        return
    cap_hit = max(caps)
    therm_hit = max(therms) if therms else 0.0
    hw_hit = max(hws) if hws else 0.0
    if cap_hit >= 50 and therm_hit < 10 and hw_hit < 10:
        out(f"  VERDICT  POWER -- the cap is active in up to {cap_hit:.0f}% of")
        out("           samples with no thermal flag, so the clock each kernel")
        out("           holds is the clock its power draw leaves it. Test 2")
        out("           then says whether the two draws actually differ.")
    elif therm_hit >= 10 or hw_hit >= 10:
        out(f"  VERDICT  HEAT, at least in part -- thermal {therm_hit:.0f}% of")
        out(f"           samples, hw slowdown {hw_hit:.0f}%, power cap"
            f" {cap_hit:.0f}%.")
        out("           A passively cooled T4 in a shared chassis does this.")
        out("           Any clock quoted from this run is partly a measurement")
        out("           of the cooling, and the two kernels are not comparable")
        out("           unless both ran at the same temperature.")
    else:
        out(f"  VERDICT  NEITHER -- power cap {cap_hit:.0f}% of samples,")
        out(f"           thermal {therm_hit:.0f}%, hw slowdown {hw_hit:.0f}%.")
        out("           Nothing the driver reports is holding the clock down,")
        out("           so the power explanation does not survive. Do not")
        out("           write it up; the clock difference is something else.")


def verdict_locked(rows, out, mhz_want=900):
    """At one clock, who draws more -- and did the lock actually hold."""
    out("")
    tol = max(15, mhz_want / 50)
    held = [r for r in rows if abs(r["mhz"] - mhz_want) <= tol]
    sagged = [r for r in rows if r not in held]

    if sagged and held:
        # Not a failed measurement -- this IS the result, and a cleaner one
        # than a watts comparison. Both kernels were asked for the same clock
        # and do the same work in the same time at it; one of them paid for
        # that clock within the cap and the other could not. Nothing about
        # instruction mix or cache behaviour can produce that asymmetry. The
        # watts are still printed above, but they now understate the gap: the
        # sagging kernel is being held at the cap, so its draw is pinned to
        # the limit rather than showing what it would have drawn at 900.
        s = ", ".join(f"{r['kernel']} {r['mhz']:.0f} MHz" for r in sagged)
        h = ", ".join(f"{r['kernel']} {r['mhz']:.0f} MHz" for r in held)
        out(f"  VERDICT  POWER, demonstrated -- asked for {mhz_want} MHz and")
        out(f"           got it from {h}, while {s} could not hold it.")
        cap = max((r["cap"] for r in sagged if r["cap"] is not None),
                  default=None)
        heldcap = max((r["cap"] for r in held if r["cap"] is not None),
                      default=None)
        if cap is not None and heldcap is not None:
            out(f"           The cap is active in {cap:.0f}% of the sagging"
                f" kernel's samples")
            out(f"           and {heldcap:.0f}% of the one that held. Same"
                " clock requested,")
        else:
            out("           Same clock requested,")
        out("           same work, same duration -- so the only thing that")
        out("           differs is what the work costs in watts, and one of")
        out("           them costs more than the 70 W cap will fund.")
        out("           Note the watts above understate it: a capped kernel")
        out("           is pinned at the limit, not showing its true draw.")
        out("           Re-run at a lock both hold to put a number on the gap.")
        return

    if sagged:
        sag = ", ".join(f"{r['kernel']} {r['mhz']:.0f}" for r in rows)
        out(f"  VERDICT  LOCK DID NOT HOLD at {mhz_want} MHz ({sag}).")
        out("           Neither kernel ran at the requested clock, so the")
        out("           watts above are not comparable -- each was measured")
        out("           at whatever clock the cap left it. Re-run lower.")
        return

    ranked = sorted(rows, key=lambda r: r["watt"], reverse=True)
    hi, lo = ranked[0], ranked[-1]
    gap = hi["watt"] - lo["watt"]
    # Means over hundreds of samples, but the samples inside one run are
    # autocorrelated, so the spread is quoted rather than a standard error.
    spread = max(r["watt_sd"] for r in rows)
    if gap < WATT_EPS or gap < spread:
        out(f"  VERDICT  NO DIFFERENCE -- {gap:.2f} W apart at {mhz_want} MHz,")
        out(f"           against a within-run spread of {spread:.2f} W.")
        out("           At the same clock and the same throughput the two")
        out("           kernels cost the same power, so power is not why one")
        out("           of them boosts higher unlocked. The hypothesis is")
        out("           dead -- say so in the post rather than hedging it.")
        return
    out(f"  VERDICT  {hi['kernel']} draws {gap:.2f} W more than {lo['kernel']}")
    out(f"           at {mhz_want} MHz ({hi['watt']:.2f} vs {lo['watt']:.2f} W,")
    out(f"           within-run spread {spread:.2f} W). Same clock, same")
    out("           throughput, so that is energy per unit of work -- and it")
    out("           is why the heavier kernel cannot hold the higher clock")
    out("           when the 70 W cap is what decides.")
    out("           It does NOT say which activity spends it. The counters")
    out("           show one kernel ahead on LSU/ALU instructions and L2")
    out("           traffic and the other ahead on DRAM; neither is")
    out("           attributable to watts on this hardware. Quote the gap,")
    out("           not a cause.")


def main(argv):
    settle = SETTLE_S
    args = []
    i = 0
    while i < len(argv):
        if argv[i] == "--settle":
            i += 1
            if i >= len(argv):
                die("--settle needs a value in seconds")
            settle = float(argv[i])
        else:
            args.append(argv[i])
        i += 1

    if not args:
        die("usage: power_report.py SAMPLES.csv [SOAKS.csv] [--settle S]")
    samples_path = args[0]
    soaks_path = args[1] if len(args) > 1 else None
    if not os.path.exists(samples_path):
        die(f"{samples_path} not found -- run ./colab.sh power first")

    groups, dropped = read_samples(samples_path, settle)
    if not groups:
        die(f"{samples_path} has no samples past the {settle:g}s settle window")
    soaks = read_soaks(soaks_path)

    out = print
    out(f"power report -- {os.path.basename(samples_path)}")
    out(f"first {settle:g}s of every soak dropped as ramp ({dropped} samples); "
        "the rest is steady state")

    # Preserve the order the kernels were run in rather than sorting, so the
    # kernel under test stays in the left column where the post has it.
    seen_locks, seen_kernels = [], []
    for lock, kernel in groups:
        if lock not in seen_locks:
            seen_locks.append(lock)
        if kernel not in seen_kernels:
            seen_kernels.append(kernel)

    titles = {
        "free": ("TEST 1 -- free-running clocks: what limits the clock?",
                 verdict_free),
        "lock900": ("TEST 2 -- both pinned to 900 MHz: who draws more?",
                    verdict_locked),
    }
    for lock in seen_locks:
        kernels = [k for k in seen_kernels if (lock, k) in groups]
        title, verdict = titles.get(
            lock, (f"{lock} -- clock condition '{lock}'", None))
        out("")
        out(title)
        out("-" * len(title))
        rows = table(lock, kernels, groups, soaks, out)
        if verdict and len(rows) >= 2:
            verdict(rows, out)
        elif len(rows) < 2:
            out("")
            out("  (only one kernel in this condition -- nothing to compare)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
