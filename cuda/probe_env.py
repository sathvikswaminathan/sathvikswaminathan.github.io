"""Probe a Colab runtime for everything the GEMM experiments need.

Run with:  colab exec -f probe_env.py

The important question is the last one: whether Nsight Compute can read the GPU
performance counters. Colab VMs load the NVIDIA driver before the notebook
starts, so `NVreg_RestrictProfilingToAdminUsers` cannot be changed from inside
the session -- if it reports 1, `ncu` will fail with ERR_NVGPUCTRPERM and the
per-kernel metrics in the post have to come from somewhere else.
"""

import glob
import shutil
import subprocess


def find_tool(name):
    """Locate a profiler. Colab does not always put ncu/nsys on PATH."""
    found = shutil.which(name)
    if found:
        return found
    for pattern in (
        f"/usr/local/cuda/bin/{name}",
        f"/opt/nvidia/nsight-compute/*/{name}",
        f"/opt/nvidia/nsight-systems/*/{name}",
    ):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[-1]
    return None


def run(cmd):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        return (p.stdout + p.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return f"<failed: {e}>"


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


section("GPU")
print(run("nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,memory.total "
          "--format=csv"))

section("Toolkit")
print("nvcc :", shutil.which("nvcc") or "NOT FOUND")
print(run("nvcc --version | tail -2"))

section("Profilers (PATH, then the usual toolkit locations)")
for tool in ("ncu", "nsys", "cuobjdump", "nvdisasm"):
    print(f"{tool:10s} {find_tool(tool) or 'NOT FOUND -- try ./colab.sh nsight-install'}")

section("THE BLOCKER: GPU performance counter permission")
params = run("grep -i 'RmProfilingAdminOnly' /proc/driver/nvidia/params")
print(params or "<param not found>")
if "RmProfilingAdminOnly: 0" in params:
    print(">>> OK: non-admin profiling is ENABLED. ncu should work.")
elif "RmProfilingAdminOnly: 1" in params:
    print(">>> RESTRICTED: ncu will likely fail with ERR_NVGPUCTRPERM.")
    print(">>> Try as root anyway (below); if that fails, fall back to nsys + "
          "CUDA events, or profile on a VM where the driver module can be reloaded.")

section("Is this session root?")
print(run("id"))

section("Clock control: can this runtime pin the SM clock?")
# `nvidia-smi -lgc` needs the GPU's control plane, which a VM may not hand
# over. Ask the GPU rather than assuming either answer: lock to a mid clock,
# read it back, and reset. A lock also sets a floor, so an idle GPU that
# honoured it reports the locked clock instead of its idle clock.
#
# This only settles whether the lock is *permitted*, which on Colab it is:
# the session is root and -lgc goes through. Whether a 70 W T4 can *hold* a
# given clock under a sustained GEMM is a separate question that an idle probe
# cannot answer -- that is what the [clock] block in `./colab.sh bench` is for.
# Measured there: 900 MHz holds the whole ladder, 1050 and 1245 hold every
# hand-written kernel and let cuBLAS alone sag to ~930 MHz on the power cap.
supported = run("nvidia-smi --query-supported-clocks=gr --format=csv,noheader "
                "| tr -d ' MHz' | sort -n | uniq")
clocks = [int(c) for c in supported.split() if c.isdigit()]
if not clocks:
    print("could not read supported clocks:", supported.splitlines()[:2])
else:
    want = min(clocks, key=lambda c: abs(c - 900))
    print(f"supported: {clocks[0]}..{clocks[-1]} MHz ({len(clocks)} steps), "
          f"testing {want} MHz")
    run("nvidia-smi -pm 1")
    lock_out = run(f"nvidia-smi -lgc {want},{want}")
    got = run("nvidia-smi --query-gpu=clocks.current.sm "
              "--format=csv,noheader,nounits").strip()
    run("nvidia-smi -rgc")
    if got.isdigit() and abs(int(got) - want) <= 15:
        print(f">>> OK: clocks CAN be locked (asked {want}, read back {got}).")
        print(f">>>     Use: COLAB_LOCK_SM={want} ./colab.sh bench")
    else:
        print(f">>> NO: asked for {want} MHz, GPU reads {got or '?'} MHz.")
        print(f">>>     {lock_out.splitlines()[0] if lock_out else 'no output'}")
        print(">>>     Benchmarks run at a floating clock; compare kernels on "
              "the harness TF/GHz column.")

section("Live ncu smoke test")
smoke = r"""
#include <cstdio>
__global__ void k(float* o){ o[threadIdx.x] = threadIdx.x * 2.0f; }
int main(){ float* d; cudaMalloc(&d, 128*sizeof(float)); k<<<1,32>>>(d);
            cudaDeviceSynchronize(); printf("kernel ran\n"); return 0; }
"""
with open("/tmp/smoke.cu", "w") as f:
    f.write(smoke)
print(run("nvcc -O3 -arch=sm_75 /tmp/smoke.cu -o /tmp/smoke && /tmp/smoke"))

ncu = find_tool("ncu")
if ncu:
    out = run(f"{ncu} --metrics sm__cycles_elapsed.avg --target-processes all "
              "/tmp/smoke 2>&1 | tail -25")
    print(out)
    if "ERR_NVGPUCTRPERM" in out:
        print("\n>>> VERDICT: counters are locked. Use `./colab.sh nsys` for "
              "timings; per-kernel metrics need a VM you control.")
    elif "sm__cycles_elapsed" in out:
        print("\n>>> VERDICT: ncu works. `./colab.sh ncu <kernel>` will collect "
              "the full metric set.")
else:
    print("ncu not installed. Run: ./colab.sh nsight-install")
