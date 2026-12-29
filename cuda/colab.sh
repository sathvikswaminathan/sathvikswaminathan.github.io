#!/usr/bin/env bash
# Drive a Colab free-tier T4 runtime from this terminal.
#
#   SETUP
#     ./colab.sh install            install the Colab CLI (uv tool install)
#     ./colab.sh up                 provision a T4 session named $COLAB_SESSION
#     ./colab.sh probe              GPU / nvcc / ncu / counter permission
#     ./colab.sh status             session + GPU summary
#
#   BUILD AND RUN
#     ./colab.sh sync               push this directory to the runtime
#     ./colab.sh build [target]     sync + make (default target: gemm)
#     ./colab.sh run [args...]      build + ./gemm args...   (default: all 4096 20)
#     ./colab.sh bench              build + ./gemm all 4096 20, tee'd to reports/
#     ./colab.sh solo FILE [args]   build + run ONE kernel file as its own
#                                   binary. args are the harness's own:
#                                   <kernel|all> [size] [iters], so
#                                   `solo 00_naive all 4096 20`. A bare
#                                   `solo 00_naive` defaults to all 4096 20.
#                                   Note the `all` -- argv[1] is the kernel
#                                   selector, so `solo 00_naive 4096 20` is
#                                   read as the kernel name "4096" and exits
#                                   with `unknown kernel '4096'`.
#     ./colab.sh naive              build + run the standalone naive kernel
#     ./colab.sh list               the kernel ladder
#     ./colab.sh clocks             current / max / supported / locked SM clocks
#
#   Every timed row is the mean of [iters] launches (default 20), taken after
#   kWarmupLaunches (harness.cuh, currently 3) warm-up launches that are issued
#   and synced before the start event is recorded -- no warm-up is inside the
#   timed region.
#
#   CLOCKS
#     ./colab.sh lock [MHz]         pin the SM clock ($COLAB_LOCK_SM, else 900)
#     ./colab.sh unlock             hand the clock back to the driver
#
#   A T4 is a 70 W card that boosts to 1590 MHz and then sags under a sustained
#   GEMM, so an unlocked run measures the kernel and the clock at the same time.
#   Set COLAB_LOCK_SM to pin the clock for every run/bench/solo/naive:
#
#       COLAB_LOCK_SM=900 ./colab.sh bench
#       COLAB_LOCK_SM=900 ./colab.sh lock      # or pin it once for the session
#
#   Locking does work on a Colab T4 -- the session is root and `nvidia-smi
#   -lgc` is permitted -- but it is still best effort and is never assumed to
#   have worked. Every lock is read back from the driver, and clock_report then
#   checks the clocks actually sampled during the run against the requested
#   value, because a lock above what the card can hold is accepted by the
#   driver and then quietly undercut by the power cap.
#
#   900 MHz is the default because it is the highest clock measured to hold for
#   the whole ladder at 4096^3 (min == max == 900 over 157 samples, 63 W peak
#   against a 70 W cap). Higher does not survive cuBLAS: at a 1050 or 1245 MHz
#   lock every hand-written kernel holds, and cuBLAS alone sags to 930-990 MHz
#   with power pinned at 71 W. It is the densest row in the table and the one
#   every "vs cuBLAS" ratio divides by, so letting it throttle while the rows
#   above it run at full clock flatters every kernel in the ladder.
#
#   Unlocked, or when the lock is refused, the clock is reported at two scales:
#     - the harness prints an SM MHz column per row, sampled inside that row's
#       own timed loop -- cuBLAS included, since that is the row every other
#       row is divided by;
#     - the [clock] block under the results is the whole-process median, which
#       also covers the host-side verification gaps between rows.
#   The GFLOP/s are only meaningful next to the clock that produced them, so
#   the harness also prints a TF/GHz column -- TFLOP/s over that row's own SM
#   MHz -- which is the one to compare across rows that clocked differently.
#
#   NSIGHT
#     ./colab.sh nsight-install     install ncu/nsys on the runtime if missing
#     ./colab.sh ncu KERNEL [SIZE]        metrics.txt -> reports/KERNEL.ncu.csv
#                                         (+ KERNEL.table.csv, the readable form)
#     ./colab.sh ncu-all [SIZE]           metrics.txt for every kernel
#     ./colab.sh ncu-table [KERNEL...]    one column per kernel, metric per row,
#                                         from profiles already in reports/
#     ./colab.sh ncu-check                validate metrics.txt against the GPU
#     ./colab.sh ncu-quick KERNEL [SIZE]  stall + scheduler sections, to stdout
#     ./colab.sh ncu-source KERNEL [SIZE] per-source-line stall sampling
#     ./colab.sh ncu-rep KERNEL [SIZE]    full .ncu-rep for the GUI (slow)
#     ./colab.sh ncu-raw KERNEL [SIZE] -- ncu args...   anything else
#     ./colab.sh nsys [args...]           timeline + stats, no counters needed
#     ./colab.sh sass [gemm|FILE]         SASS -> reports/
#     ./colab.sh lsass KERNEL             SASS with source lines interleaved
#                                         (nvdisasm -g -gi) -> reports/
#     ./colab.sh dmon [SECONDS]           power / thermal throttling live
#
#   POWER
#     ./colab.sh power [SECONDS] [SIZE]   why two kernels at the same cycle
#                                         count sustain different clocks
#     ./colab.sh power-report [CSV...]    re-print the table from fetched logs
#
#   `power` is the experiment behind the clock gap. Unlocked, the final kernel
#   holds ~1370 MHz and cuBLAS ~1230, and that ratio is the entire throughput
#   difference -- their SM cycle counts are 0.15% apart, so per cycle they are
#   tied. ncu cannot say why: a kernel held down by the 70 W cap has the same
#   counters as one that is not, and simply takes longer. So each kernel is
#   soaked alone for $SECONDS while nvidia-smi samples clock, watts, temperature
#   and the driver's throttle reasons, first with the clock free (what limits
#   it?) and then with both pinned to 900 MHz (at the same clock and the same
#   throughput, who draws more?). The second is the decisive one. Runs start
#   from the same temperature and the kernel order alternates between repeats.
#   Budget 25-45 minutes at the defaults; COLAB_POWER_REPS and
#   COLAB_POWER_KERNELS change the shape.
#
#   The ncu/ncu-all tables are not raw counter dumps. ncu_table.py adds two
#   sections above the counters: `derived`, the quantities the post actually
#   quotes (eta, achieved DRAM GB/s, L1 and L2 hit rates, sectors per request
#   and sector efficiency, the occupancy limiter, tail-wave waste), and
#   `checks`, those quantities adjudicated -- register spills, wave
#   quantization, divergence, coalescing, bank conflicts, I-cache pressure,
#   FFMA count against M^3, and which of the four budgets binds occupancy.
#   A check reads `ok`, a loud failure word, or `n/a` when the profile lacks
#   the metric it needs; it never passes by default. So a profile taken before
#   a metric joined metrics.txt reports `n/a`, not a false pass -- reprofile.
#
#   Three things live outside that table on purpose:
#     - the full stall histogram. metrics.txt carries the reasons this ladder
#       argues about; `ncu-quick` runs --section WarpStateStats, which reports
#       every reason at once, and is what to use when the subset does not add
#       up to the issue-slot deficit.
#     - which instruction is to blame. Every counter in the table is a
#       kernel-wide total. `ncu-source` attributes stalls to source lines and
#       SASS instructions, which is how you find the specific LDS or IMAD.
#     - throttling. ncu cannot see it: a kernel slowed by the power cap has
#       the same counters as a fast one and just takes longer. run/bench
#       sample the driver's throttle reasons alongside the clock and say so in
#       the [clock] block; `dmon` is the live view.
#
#   ncu's own default is --clock-control base, which drops the GPU to 585 MHz
#   for the profiled launch and makes its durations incomparable to the
#   cudaEvent timings above. Every ncu command here passes --clock-control none
#   instead, which leaves whatever lock is in place alone. COLAB_LOCK_SM works
#   on these commands exactly as it does on run/bench/solo -- the lock is set
#   before ncu starts and released after -- so counters and wall-clock come
#   from the same clock. Override the control mode with COLAB_NCU_CLOCK=base.
#   ncu prints "Running with unmodified GPU clocks" regardless: that is it
#   saying it is not managing the clock itself, not that the clock is unpinned.
#   Each ncu command says so inline when a lock is in force, and samples the
#   clock across the profile to print the same [clock] block run/bench do, so
#   a profile reports whether its own lock held instead of leaving ncu's
#   warning as the last word. Those samples go to KERNEL.clocks.csv on the
#   runtime, not the clocks.csv that bench writes and archives.
#
#   ncu writes its log -- ==WARNING==, ==PROF==, ==ERROR== -- to stdout, the
#   same stream as the CSV, so the .ncu.err file beside a profile is empty
#   even when the profile failed. The ==lines== are pulled back out of the
#   CSV instead. Nor is ncu's exit code the test: a launch selector that
#   matched nothing exits 0 with a banner and no counters, which would reach
#   ncu-table as an empty column. A profile with no "ID" header row is
#   rejected on the runtime and not fetched.
#
#   The counters come from ONE launch, and it is the same launch a timed
#   iteration would be: `gemm prof` runs the harness's warm-ups first and then
#   the launch to profile, and ncu is passed --launch-skip <warm-ups>
#   --launch-count 1 so it steps over them. The warm-up count is read out of
#   harness.cuh (kWarmupLaunches), so it cannot drift from the timed path.
#   Without the skip the profiled launch would be the first warm-up: same
#   kernel, but cold caches and a clock still ramping.
#   ncu-raw passes your arguments through verbatim and adds no skip of its own.
#
#   MISC
#     ./colab.sh sh 'nvidia-smi'    arbitrary shell command on the runtime
#     ./colab.sh shell              interactive ssh into the runtime
#     ./colab.sh pull REMOTE [LOCAL]
#     ./colab.sh down               STOP THE SESSION (do not forget this one)
#
# Transport: everything goes through `colab exec` (Python on stdin), not
# `colab ssh`, so no local ssh key is needed and it works non-interactively.
# The websocket under it drops now and then, which the CLI reports as a rich
# traceback ending in RuntimeError("Connection was lost."); calls that had not
# started running anything yet are reconnected and retried $COLAB_RETRIES
# times (default 3). See the colab_exec comment for what is and is not retried.
# The short subcommands either side of it -- `download`, `status` -- are also
# bounded at $COLAB_CLI_TIMEOUT seconds (default 120) and retried, because the
# CLI's own HTTP limit is 300 s *between bytes*: a stalled fetch of a finished
# profile otherwise sits mute for five minutes with the remote work already
# done and every line of its output already on screen, which looks exactly
# like a hang at the end of the run.

set -euo pipefail

SESSION="${COLAB_SESSION:-gemm}"
GPU="${COLAB_GPU:-T4}"
ARCH="${ARCH:-sm_75}"              # Turing / T4. sm_90 for an H100 session.
REMOTE_DIR="${COLAB_REMOTE_DIR:-/content/gemm}"
# `colab exec --timeout` is an *idle* limit: how long output may be silent.
# The remote wrapper emits a heartbeat, so this only trips on a dead session.
IDLE="${COLAB_TIMEOUT:-180}"
# How many times to re-issue a call the Colab websocket dropped. See
# colab_exec below for which failures are retried and why. 1 disables it.
RETRIES="${COLAB_RETRIES:-3}"
# Wall-clock ceiling, in seconds, for the short `colab` subcommands that are
# not `exec` -- download and status. Those move at most a few hundred KB and
# should take a second; the CLI's own HTTP timeout is (30 s connect, 300 s
# between bytes), so a stalled transfer sits silent for five minutes and then
# fails. A `./colab.sh ncu` that has printed everything the runtime had to say
# and then appears to hang forever is this. Bounded and retried instead.
# `exec` is deliberately not covered: a bench or an `ncu --set full` really can
# run for tens of minutes, and $IDLE (silence, not duration) is its limit.
CLI_TIMEOUT="${COLAB_CLI_TIMEOUT:-120}"
# SM clock to pin before every timed run, in MHz. Empty = leave the clock to
# the driver (boost, then sag). 900 is what a T4 holds through a 4096^3 GEMM
# with cuBLAS in the ladder; see the CLOCKS block at the top for the numbers.
LOCK_SM="${COLAB_LOCK_SM:-}"
LOCK_DEFAULT=900
# ncu clock control. "none" keeps whatever LOCK_SM set; "base" is ncu's own
# default and pins the profiled launch to 585 MHz on a T4.
NCU_CLOCK="${COLAB_NCU_CLOCK:-none}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORTS="$HERE/reports"
mkdir -p "$REPORTS"

die() { printf '%s\n' "$*" >&2; exit 1; }

need_cli() {
  command -v colab >/dev/null 2>&1 ||
    die "colab CLI not found. Run: ./colab.sh install"
}

# An unauthenticated CLI prints an OAuth URL and then blocks reading the
# authorization code from stdin. Every call site here either redirects stdout
# to /dev/null or feeds a script in on stdin, so that prompt is invisible and
# the script just hangs. Fail loudly instead: </dev/null turns the blocking
# read into an immediate EOF.
need_auth() {
  need_cli
  colab sessions </dev/null >/dev/null 2>&1 ||
    die "colab CLI is not authenticated (or the token expired).
Run the OAuth flow interactively, then retry:

  colab sessions

It prints a URL, you approve in a browser, and paste the code back.

If that *also* warns about the OS keyring, the token is not being saved and
every command will re-prompt. Reinstall with the file backend:

  ./colab.sh install"
}

# ---------------------------------------------------------------------------
# Transient websocket drops.
#
# The CLI has no reconnect. When the socket to the runtime goes away it raises
# RuntimeError("Connection was lost.") out of colab_cli/runtime.py and typer
# dumps a full rich traceback to stderr -- which looks like a bug in this
# script and is not: the session is still up, and the next `colab exec`
# reconnects and works. `./colab.sh list` failing on the build while the sync
# immediately before it succeeded is the signature.
#
# A retry is only unambiguously safe when the attempt printed nothing. Every
# drop seen so far has been inside the preamble `colab exec` runs before our
# payload (an `os.makedirs('/content'); os.chdir('/content')`), so no remote
# work had started. A drop mid-command is a different animal -- make, ncu or a
# benchmark may still be running on the runtime, and re-issuing would put two
# of them on one GPU -- so that one is reported rather than quietly repeated.
#
# Note the asymmetry with the idle timeout: a TimeoutError is never retried,
# because that one means the remote command really did go silent.
# ---------------------------------------------------------------------------
TRANSIENT='Connection was lost|Kernel .* before the code finished|ConnectionClosed|RemoteDisconnected|Connection reset by peer|Broken pipe|Server disconnected'

# colab_exec ARGS... < payload   -- `colab exec`, retried through a drop.
colab_exec() {
  need_cli
  local payload out err rc try=1
  payload="$(mktemp)"; out="$(mktemp)"; err="$(mktemp)"
  cat > "$payload"
  while :; do
    rc=0
    # stderr to a file, not the terminal: it is where the traceback lands, and
    # printing one before a successful retry is exactly the noise being fixed.
    # pipefail (set above) makes this status colab's, not tee's.
    { colab exec "$@" < "$payload" 2> "$err" | tee "$out"; } || rc=$?
    if [ "$rc" -eq 0 ] || [ "$try" -ge "$RETRIES" ] || [ -s "$out" ] ||
       ! grep -qE "$TRANSIENT" "$err"; then
      break
    fi
    printf '[colab.sh] %s -- reconnecting (attempt %d of %d)\n' \
      "$(grep -oE "$TRANSIENT" "$err" | head -1)" "$((try + 1))" "$RETRIES" >&2
    try=$((try + 1))
    sleep $((try * 2))
  done
  if [ "$rc" -ne 0 ] && [ -s "$err" ]; then cat "$err" >&2; fi
  if [ "$rc" -ne 0 ] && grep -qE "$TRANSIENT" "$err"; then
    if [ -s "$out" ]; then
      printf '%s\n' \
        '[colab.sh] The websocket dropped mid-command, so this was NOT retried:' \
        '           whatever it started may still be running on the runtime.' >&2
    else
      printf '[colab.sh] The websocket dropped on all %d attempts.\n' "$RETRIES" >&2
    fi
    printf '%s\n' \
      '           The session itself is probably fine -- `./colab.sh status`,' \
      '           then re-run. COLAB_RETRIES raises the retry count.' >&2
  fi
  rm -f "$payload" "$out" "$err"
  return "$rc"
}

# colab_retry SUBCOMMAND ARGS...  -- same, for `colab` subcommands that run
# nothing on the runtime (download, status). Those are idempotent, so there is
# no mid-command case to worry about and every drop is retried.
#
# Two things here that colab_exec does not need:
#
#   - a wall-clock timeout. These calls are a single HTTP round trip against
#     the contents API, and the CLI bounds it at 300 s *between bytes*, not
#     end to end. A transfer that stalls therefore produces no output, no
#     error and no exit for five minutes, which from the outside is
#     indistinguishable from a hang -- and it lands after the remote command
#     has already printed its last line, so the run looks wedged at the very
#     end. $CLI_TIMEOUT turns that into a retry.
#   - </dev/null. stderr is captured to a file here, so if the CLI ever
#     decided to prompt (an expired token drops into the OAuth flow, which
#     ends in a bare `input()`), the prompt would be invisible and the read
#     would block forever. EOF makes it fail instead.
colab_retry() {
  need_cli
  local err rc try=1 why
  err="$(mktemp)"
  while :; do
    rc=0
    timeout "$CLI_TIMEOUT" colab "$@" </dev/null 2> "$err" || rc=$?
    # 124 is timeout(1)'s "I killed it". Retryable for the same reason a
    # dropped socket is: nothing ran on the runtime, so re-issuing is free.
    why=""
    if [ "$rc" -eq 124 ]; then
      why="no response in ${CLI_TIMEOUT}s"
    elif [ "$rc" -ne 0 ] && grep -qE "$TRANSIENT" "$err"; then
      why="$(grep -oE "$TRANSIENT" "$err" | head -1)"
    fi
    if [ "$rc" -eq 0 ] || [ -z "$why" ] || [ "$try" -ge "$RETRIES" ]; then
      break
    fi
    printf '[colab.sh] %s -- retrying `colab %s` (attempt %d of %d)\n' \
      "$why" "$1" "$((try + 1))" "$RETRIES" >&2
    try=$((try + 1))
    sleep $((try * 2))
  done
  if [ "$rc" -ne 0 ] && [ -s "$err" ]; then cat "$err" >&2; fi
  if [ "$rc" -eq 124 ]; then
    printf '%s\n' \
      "[colab.sh] \`colab $1\` got no response in ${CLI_TIMEOUT}s on all $RETRIES attempts." \
      '           The runtime is probably fine and the work is already done on it --' \
      '           this is only the transfer back. Check with `./colab.sh status`, then' \
      "           re-fetch with \`./colab.sh pull\`. COLAB_CLI_TIMEOUT raises the ceiling." >&2
  fi
  rm -f "$err"
  return "$rc"
}

# ---------------------------------------------------------------------------
# Remote execution.
#
# The command is base64'd so nothing has to survive two layers of shell
# quoting. The remote wrapper streams stdout+stderr line by line (the original
# capture_output=True buffered everything to the end, which guarantees a
# timeout on any long benchmark) and propagates the exit code, so `set -e`
# here actually sees remote failures.
# ---------------------------------------------------------------------------
remote() {
  need_cli
  local b64
  b64="$(printf '%s' "$1" | base64 -w0)"
  sed "s|@@CMD@@|$b64|" <<'PY' | colab_exec -s "$SESSION" --timeout "$IDLE"
import base64, subprocess, sys, threading, time

cmd = base64.b64decode("@@CMD@@").decode()
p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1,
                     executable="/bin/bash")

# Heartbeat: nvcc on the templated kernels and any ncu replay can go minutes
# without printing. Without this the idle timeout kills the run.
done = threading.Event()
last = [time.monotonic()]

def beat():
    while not done.wait(5.0):
        if time.monotonic() - last[0] > 25:
            print("  ... still running", flush=True)
            last[0] = time.monotonic()

threading.Thread(target=beat, daemon=True).start()
for line in p.stdout:
    last[0] = time.monotonic()
    print(line, end="", flush=True)
done.set()

rc = p.wait()
if rc:
    print(f"[remote exit {rc}]", flush=True)
    sys.exit(rc)
PY
}

# Push the whole source tree in one shot. `colab upload` is one file at a time,
# and the build needs harness.cu, harness.cuh and every kernels/*.cu together.
#
# Extracting a tar only ever adds and overwrites, so a kernel deleted locally
# stays on the runtime, keeps getting picked up by the Makefile's
# `wildcard kernels/*.cu`, and keeps putting its REGISTER_KERNEL row in
# `./gemm list` -- a ladder entry for a file that no longer exists in the
# repo, which is both confusing and, in a bench table, wrong. So kernels/ is
# mirrored rather than merged: any kernels/*.cu on the runtime that is not in
# the tar is removed, along with its .o and its solo binary. Nothing else is
# touched -- reports, profiles and the rest of $REMOTE_DIR are left alone.
do_sync() {
  need_cli
  local b64 names
  # The kernel basenames this sync is pushing; anything else under kernels/ on
  # the runtime is stale. Passed as a newline-separated list, not a glob, so
  # the runtime does not have to re-derive it.
  names="$(cd "$HERE" && ls kernels/*.cu 2>/dev/null | xargs -r -n1 basename)"
  b64="$(tar -czf - -C "$HERE" \
          --exclude='reports' --exclude='bin' --exclude='old' \
          --exclude='*.o' --exclude='*.cubin' \
          --exclude='*.sass' --exclude='*.lsass' \
          --exclude='*.ncu-rep' --exclude='*.nsys-rep' \
          harness.cu harness.cuh kernels standalone Makefile metrics.txt \
        | base64 -w0)"
  sed -e "s|@@TAR@@|$b64|" -e "s|@@KEEP@@|$(printf '%s' "$names" | base64 -w0)|" \
    <<PY | colab_exec -s "$SESSION" --timeout "$IDLE"
import base64, io, os, tarfile
dst = "$REMOTE_DIR"
os.makedirs(dst, exist_ok=True)
tf = tarfile.open(fileobj=io.BytesIO(base64.b64decode("@@TAR@@")), mode="r:gz")
try:
    tf.extractall(dst, filter="data")   # Python >= 3.12
except TypeError:
    tf.extractall(dst)
print("synced ->", dst)

keep = set(base64.b64decode("@@KEEP@@").decode().split())
kdir = os.path.join(dst, "kernels")
pruned = 0
for f in sorted(os.listdir(kdir)) if os.path.isdir(kdir) else []:
    if not f.endswith(".cu") or f in keep:
        continue
    stem = f[:-3]
    for p in (os.path.join(kdir, f), os.path.join(kdir, stem + ".o"),
              os.path.join(dst, "bin", stem)):
        if os.path.exists(p):
            os.remove(p)
            pruned += 1
            print("  pruned (deleted locally) ->", os.path.relpath(p, dst))

# Dropping the .o is not enough. It is already linked into ./gemm, and once it
# is gone it is no longer a prerequisite either -- so make finds gemm newer
# than everything left and reports "up to date" while the binary still carries
# the removed kernel's REGISTER_KERNEL. The ladder would keep listing a kernel
# whose source is gone from both ends. Drop the link target so make relinks.
if pruned:
    g = os.path.join(dst, "gemm")
    if os.path.exists(g):
        os.remove(g)
        print("  pruned -> gemm (forcing a relink without it)")
PY
}

do_build() {
  do_sync
  remote "cd $REMOTE_DIR && make ARCH=$ARCH ${1:-gemm} 2>&1"
}

# Resolve ncu/nsys on the runtime. Colab does not always put them on PATH, and
# when it ships them at all they may live under /opt/nvidia.
find_tool='
find_tool() {
  command -v "$1" 2>/dev/null && return 0
  for p in /usr/local/cuda/bin/"$1" /opt/nvidia/nsight-compute/*/"$1" \
           /opt/nvidia/nsight-systems/*/"$1"; do
    [ -x "$p" ] && { echo "$p"; return 0; }
  done
  return 1
}'

# ncu writes its own log -- ==WARNING==, ==PROF== and, crucially, ==ERROR== --
# to STDOUT, the same stream the CSV goes to. Not to stderr. So the obvious
# `--csv > k.ncu.csv 2> k.ncu.err` leaves k.ncu.err at zero bytes on a good
# run and on a bad one alike, and `tail k.ncu.err` prints nothing precisely
# when there is something to report; the failure text is sitting in the CSV.
#
# Success is also not the exit code. ncu exits 0 with a CSV containing only
# its banner when the launch selector matched nothing -- so a wrong
# --launch-skip, or a kernel that ran fewer times than expected, is silent,
# and the hole only turns up later as an empty column in ncu-table. The test
# that means anything is whether the CSV has ncu's "ID" header row.
ncu_report='
ncu_report() {   # ncu_report CSV ERRFILE RC
  grep -aE "^==" "$1" | tail -20
  [ -s "$2" ] || rm -f "$2"
  [ -s "$2" ] && { echo "[ncu] stderr:"; tail -5 "$2"; }
  if grep -qa "^\"ID\"," "$1"; then
    echo "[ncu] $(grep -ca "^\"[0-9]" "$1") metric rows in $1"
    return "$3"
  fi
  echo "[ncu] EMPTY PROFILE: $1 has no \"ID\" header row, so ncu collected"
  echo "[ncu] nothing. The ==ERROR==/==WARNING== lines above are the reason."
  echo "[ncu] A launch selector that matched no launch exits 0 and looks like"
  echo "[ncu] this; so does a metric the device refuses. Not fetching it."
  [ "$3" -eq 0 ] && return 1
  return "$3"
}
'

# Pin the SM clock if one was asked for, sample it while the benchmark runs,
# and print what it actually did next to the numbers it produced.
#
# The T4 is a 70 W card: 585 MHz base, 1590 MHz boost. It will not hold boost
# through a sustained GEMM, so unlocked, the clock is not a constant across a
# run or across sessions and the GFLOP/s are whatever that varying clock
# delivered. Locking it removes that variable -- when the runtime allows it.
#
# Three things can happen to a lock request and only the last is a real lock:
#   1. nvidia-smi refuses outright, because the Colab VM does not hand over the
#      GPU's control plane. It exits nonzero and says so.
#   2. nvidia-smi accepts it and nothing changes. rc is 0 and the command looks
#      like it worked; the only tell is the clock read back afterwards.
#   3. nvidia-smi accepts it, the driver honours it at idle, and then the 70 W
#      cap undercuts it the moment the GEMM starts. Nothing at lock time can
#      see this -- only the clocks sampled during the run can.
# So the lock is verified twice: read back at idle here, and checked against
# the samples in clock_report. Nothing downstream assumes it took.
#
# A lock set by `./colab.sh lock` is meant to outlive the command that set it,
# and nothing in the driver reports back "there is a lock in effect" -- an idle
# clock sitting high is a hint, not an answer. So the MHz is recorded in
# $SM_LOCK_FILE on the runtime, and a run with no COLAB_LOCK_SM of its own
# inherits it from there (and leaves it alone on the way out).
clock_lock='
clock_lock() {
  LOCK_WANT=""
  LOCK_INHERITED=""
  if [ -z "${1:-}" ]; then
    if [ -s "${SM_LOCK_FILE:-/tmp/.sm_lock}" ]; then
      LOCK_WANT=$(cat "${SM_LOCK_FILE:-/tmp/.sm_lock}")
      LOCK_INHERITED=1
      echo "[lock] inheriting the session lock at $LOCK_WANT MHz"
    fi
    return 0
  fi
  nvidia-smi -pm 1 >/dev/null 2>&1 || true
  local out
  if ! out=$(nvidia-smi -lgc "$1,$1" 2>&1); then
    echo "[lock] REFUSED by the runtime: $(echo "$out" | grep -v "^$" | head -2 | paste -sd" ")"
    echo "[lock] continuing with the clock unlocked -- see the [clock] block below"
    return 0
  fi
  LOCK_WANT="$1"
  sleep 1
  local got
  got=$(nvidia-smi --query-gpu=clocks.current.sm --format=csv,noheader,nounits \
        2>/dev/null | head -1 | tr -d " ")
  # -lgc sets a floor as well as a ceiling, so an idle GPU that honours the
  # lock reports the locked clock rather than its idle clock.
  if [ "$got" = "$1" ]; then
    echo "[lock] SM clock locked to $1 MHz (read back $got MHz at idle)"
  else
    echo "[lock] nvidia-smi accepted $1 MHz but the GPU reads $got MHz at idle;"
    echo "[lock] the lock may not have taken -- the [clock] block below decides"
  fi
}

# Releases only a lock this invocation set. A session lock from
# `./colab.sh lock` is left standing; `./colab.sh unlock` is what clears that.
# ncu prints "Running with unmodified GPU clocks" at every --clock-control
# setting, including when a lock is in force -- it is ncu saying it is not
# managing the clock itself, not that the clock is unpinned. It reads like the
# exact opposite, and it is the first thing on screen after the lock is
# confirmed, so say so there rather than only in the header comment.
clock_ncu_note() {
  [ -n "${LOCK_WANT:-}" ] || return 0
  echo "[lock] ncu will warn \"Running with unmodified GPU clocks\": that is"
  echo "[lock] --clock-control leaving the $LOCK_WANT MHz lock alone, not the"
  echo "[lock] lock failing. The [clock] block below is what adjudicates it."
}

clock_unlock() {
  if [ -n "${LOCK_WANT:-}" ] && [ -z "${LOCK_INHERITED:-}" ]; then
    if nvidia-smi -rgc >/dev/null 2>&1; then
      echo "[lock] SM clock released"
    else
      echo "[lock] could not release the clock (nvidia-smi -rgc failed)"
    fi
  fi
}
'

# The sampled view. This is the coarse one: a median over the entire process,
# which includes the idle stretches where the host is copying C back and
# verifying it, so it reads lower than any individual kernel's clock. The
# per-row SM MHz column the harness prints is the one to compare kernels with
# -- it samples only inside each timed loop, and the cuBLAS reference gets its
# own figure there rather than being lumped in with everything else.
#
# When a lock was requested, this is also where it is adjudicated: the spread
# of the samples is what proves the clock held, not nvidia-smi's exit code.
clock_watch='
# Throttle reasons are the one thing no profiler counter can see. A kernel
# slowed down by the 70 W cap looks, in every metric ncu collects, exactly
# like a kernel that is slow: same instruction counts, same stall mix, more
# nanoseconds. Only the driver knows the clock was pulled, and only while it
# is happening -- so it is sampled here, in the same loop as the clock.
#
# The fields were renamed clocks_event_reasons.* in newer drivers, with
# clocks_throttle_reasons.* kept as an alias, and older drivers have only the
# old name. Probe for a spelling that works and fall back to sampling without
# them, rather than letting an unknown field kill the whole sampler.
clock_fields() {
  CLOCK_Q="clocks.current.sm,temperature.gpu,power.draw"
  for r in clocks_throttle_reasons clocks_event_reasons; do
    if nvidia-smi --format=csv,noheader \
         --query-gpu="$r.sw_power_cap,$r.hw_slowdown,$r.sw_thermal_slowdown" \
         >/dev/null 2>&1; then
      CLOCK_Q="$CLOCK_Q,$r.sw_power_cap,$r.hw_slowdown,$r.sw_thermal_slowdown"
      return 0
    fi
  done
  echo "[clock] driver exposes no throttle-reason fields; sampling clock only"
}

# clock_start [FILE] -- FILE defaults to clocks.csv, which is what run/bench
# write and what `bench` archives. The ncu commands pass their own name: a
# profile and a bench of the same kernel are routinely run back to back, and
# sharing one filename would have the second quietly overwrite the first.
clock_start() {
  CLOCK_CSV="${1:-clocks.csv}"
  rm -f "$CLOCK_CSV"
  clock_fields
  nvidia-smi --query-gpu="$CLOCK_Q" \
    --format=csv,noheader,nounits -lms 250 > "$CLOCK_CSV" 2>/dev/null &
  CLOCK_PID=$!
}

# Columns 4-6, when present, are sw_power_cap / hw_slowdown /
# sw_thermal_slowdown, each "Active" or "Not Active" per sample. Matching has
# to be on the whole field -- "Not Active" contains "Active" as a substring,
# so a grep for it reports every sample as throttled.
clock_throttle() {
  [ "$(head -1 "$CLOCK_CSV" | awk -F, "{print NF}")" -ge 6 ] || return 1
  awk -F, "function t(s) { gsub(/^ +| +\$/, \"\", s); return s }
    { if (t(\$4) == \"Active\") p++
      if (t(\$5) == \"Active\") h++
      if (t(\$6) == \"Active\") c++ }
    END { printf \"%d %d %d\", p + 0, h + 0, c + 0 }" "$CLOCK_CSV"
}

clock_report() {
  CLOCK_CSV="${CLOCK_CSV:-clocks.csv}"
  if [ -n "${CLOCK_PID:-}" ]; then
    kill $CLOCK_PID 2>/dev/null
    wait $CLOCK_PID 2>/dev/null
  fi
  if [ ! -s "$CLOCK_CSV" ]; then
    echo "[clock] sampling unavailable on this runtime"
    if [ -n "${LOCK_WANT:-}" ]; then
      echo "[clock] so the $LOCK_WANT MHz lock could not be verified under load"
    fi
    return 0
  fi
  cut -d, -f1 "$CLOCK_CSV" | tr -d " " | sort -n > clocks.sm
  n=$(wc -l < clocks.sm)
  lo=$(head -1 clocks.sm)
  hi=$(tail -1 clocks.sm)
  med=$(sed -n "$((n / 2 + 1))p" clocks.sm)
  tmax=$(cut -d, -f2 "$CLOCK_CSV" | tr -d " " | sort -n | tail -1)
  pmax=$(cut -d, -f3 "$CLOCK_CSV" | tr -d " " | sort -n | tail -1)
  rm -f clocks.sm
  echo
  echo "[clock] SM $med MHz median over $n samples (min $lo, max $hi)"
  echo "[clock] peak ${tmax}C, ${pmax}W"
  if thr=$(clock_throttle); then
    set -- $thr
    if [ "$1" -eq 0 ] && [ "$2" -eq 0 ] && [ "$3" -eq 0 ]; then
      echo "[clock] throttle: none -- no power-cap, hw-slowdown or thermal"
      echo "[clock] sample in the whole run, so the clock above is the clock"
      echo "[clock] the kernels asked for"
    else
      echo "[clock] THROTTLED: power cap active in $1/$n samples,"
      echo "[clock] hw slowdown $2/$n, thermal $3/$n. ncu cannot see this --"
      echo "[clock] a throttled kernel has the same counters as a fast one and"
      echo "[clock] simply takes longer, so any GFLOP/s above is a measurement"
      echo "[clock] of the power cap as much as of the kernel. Lower the lock"
      echo "[clock] until this reads none."
    fi
  fi
  if [ -n "${LOCK_WANT:-}" ]; then
    # 2% of the requested clock, floored at one 15 MHz step: the driver rounds
    # a lock to a supported clock, so an exact match is not the right test.
    tol=$((LOCK_WANT / 50))
    if [ "$tol" -lt 15 ]; then tol=15; fi
    if [ $((LOCK_WANT - lo)) -le "$tol" ] && [ $((hi - LOCK_WANT)) -le "$tol" ]; then
      echo "[clock] lock HELD at $LOCK_WANT MHz for the whole run (+/- $tol MHz),"
      echo "[clock] so every row above ran at one clock and the GFLOP/s compare"
      echo "[clock] directly. Quote $LOCK_WANT MHz next to any number you publish."
    else
      echo "[clock] lock NOT HELD: asked for $LOCK_WANT MHz, saw $lo..$hi MHz."
      echo "[clock] Either the runtime ignored it or the power cap undercut it."
      echo "[clock] The SM MHz column above says which: if the peak W printed"
      echo "[clock] here is at the cap and only the densest rows (cuBLAS first)"
      echo "[clock] sit below $LOCK_WANT, it is the cap. Retry at 900, which is"
      echo "[clock] measured to hold the whole ladder on a T4 at 4096^3."
    fi
  else
    echo "[clock] clocks were NOT locked, so the GFLOP/s above are at ~$med MHz,"
    echo "[clock] not at the nominal boost clock. Compare rows on TF/GHz, or pin"
    echo "[clock] the clock with COLAB_LOCK_SM=900 ./colab.sh ..."
  fi
}
'

metric_list() {
  grep -vE '^[[:space:]]*(#|$)' "$HERE/metrics.txt" | paste -sd,
}

# Kernel names, read straight out of the REGISTER_KERNEL lines, so `ncu-all`
# does not need a round trip to the runtime just to learn the ladder.
kernel_names() {
  grep -h 'REGISTER_KERNEL(' "$HERE"/kernels/*.cu |
    sed -n 's/.*REGISTER_KERNEL([^,]*, *"\([^"]*\)".*/\1/p'
}

# ncu needs a process whose launches are all the kernel under test, which is
# what `gemm prof` is for.
prof_cmd() {
  local kernel="${1:?usage: ./colab.sh <ncu-cmd> KERNEL [SIZE]}"
  local size="${2:-4096}"
  printf './gemm prof %s %s' "$kernel" "$size"
}

# The ncu commands take KERNEL [SIZE] and nothing else. `run`/`solo` take the
# harness's own <kernel|all> [size] [iters], and typing that form here used to
# sail straight through: "all" landed in the size slot, the harness atoi'd it
# to 0, and the only symptom was `needs a size that is a multiple of 128; got
# 0` -- after a sync, a build and a clock lock. Catch it locally instead. The
# check cannot live in prof_cmd: that runs inside $(...), where die() kills
# only the subshell and the remote command would go out truncated.
check_prof_args() {
  local cmd="$1" kernel="$2" size="${3:-}" extra=("${@:4}")
  local hint="./colab.sh $cmd${kernel:+ $kernel}"
  if [ -n "$kernel" ] && ! kernel_names | grep -qxF -- "$kernel"; then
    die "unknown kernel '$kernel'. The ladder is:
  $(kernel_names | paste -sd' ')"
  fi
  if [ -n "$size" ] && [[ ! $size =~ ^[1-9][0-9]*$ ]]; then
    die "$cmd takes KERNEL [SIZE]; '$size' is not a size.
'all' and an iteration count are \`run\`/\`solo\` arguments -- ncu profiles a
single launch of one kernel, so it needs neither.
Try: $hint 4096"
  fi
  if [ "${#extra[@]}" -gt 0 ]; then
    die "$cmd takes KERNEL [SIZE] only; don't know what to do with: ${extra[*]}
Try: $hint ${size:-4096}"
  fi
}

# `gemm prof` warms up before the launch worth profiling, exactly as the timed
# path does, so the counters come from a launch in the same state as one of the
# timed iterations rather than from a cold-cache first launch. ncu has to skip
# those warm-ups to land on it. The count lives in harness.cuh and is read back
# from there, so changing it in one place changes it everywhere.
ncu_select() {
  local n
  n="$(sed -n 's/^inline constexpr int kWarmupLaunches = \([0-9]\+\);.*/\1/p' \
       "$HERE/harness.cuh" | head -1)"
  printf -- '--launch-skip %s --launch-count 1' "${n:-3}"
}

# fetch REMOTE_BASENAME -> reports/
#
# Announced before it starts, not just on success. This is the last step of
# every profiling command and the only one with no output of its own, so a
# stalled transfer used to look like the whole script hanging after the
# runtime had finished -- with nothing on screen to say which file, or even
# that a transfer was what it was waiting on.
fetch() {
  echo "fetching $1 ..." >&2
  colab_retry download -s "$SESSION" "$REMOTE_DIR/$1" "$REPORTS/$1" &&
    echo "-> reports/$1"
}

case "${1:-}" in
  install)
    # keyrings.alt is not optional on a headless box. The CLI stores its OAuth
    # token through `keyring`, which on a machine with no gnome-keyring/kwallet
    # resolves to the `fail` backend: every command warns, re-runs the whole
    # browser OAuth flow, and then throws the token away again. keyrings.alt
    # supplies a file backend (~/.local/share/python_keyring/keyring_pass.cfg,
    # mode 0600) so the token actually persists. It is stored in the clear --
    # it is a Colab/Drive scoped token, so that is the tradeoff being made.
    if command -v uv >/dev/null 2>&1; then
      uv tool install google-colab-cli --with keyrings.alt
    else
      die "uv not found. Install it (https://docs.astral.sh/uv/) or:
  pip install google-colab-cli keyrings.alt   # needs Python >= 3.12"
    fi
    echo "Now run: ./colab.sh up   (first run opens a browser OAuth flow)"
    ;;

  up)
    need_auth
    if colab status -s "$SESSION" </dev/null >/dev/null 2>&1; then
      echo "session '$SESSION' already up"
    else
      colab new -s "$SESSION" --gpu "$GPU"
    fi
    remote "mkdir -p $REMOTE_DIR && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"
    ;;

  status)
    need_cli
    colab_retry status -s "$SESSION" || true
    remote "nvidia-smi; nvcc --version | tail -2"
    ;;

  sessions) need_cli; colab sessions ;;

  probe)
    need_cli
    # Fed on stdin rather than with -f so it goes through colab_exec's retry
    # like every other payload; the CLI treats the two the same for a .py.
    colab_exec -s "$SESSION" --timeout "$IDLE" < "$HERE/probe_env.py"
    ;;

  sync)  do_sync ;;

  build) do_build "${2:-gemm}" ;;

  list)
    do_build gemm
    remote "cd $REMOTE_DIR && ./gemm list"
    ;;

  run)
    shift
    do_build gemm
    remote "SM_LOCK_FILE=$REMOTE_DIR/.sm_lock
      $clock_lock$clock_watch
      cd $REMOTE_DIR || exit 1
      clock_lock '$LOCK_SM'
      clock_start
      ./gemm ${*:-all 4096 20}; rc=\$?
      clock_report
      clock_unlock
      exit \$rc"
    ;;

  bench)
    do_build gemm
    size="${2:-4096}"; iters="${3:-20}"
    remote "SM_LOCK_FILE=$REMOTE_DIR/.sm_lock
      $clock_lock$clock_watch
      cd $REMOTE_DIR || exit 1
      # Redirected, not piped: a pipeline would run clock_lock in a subshell
      # and LOCK_WANT would never reach clock_report.
      clock_lock '$LOCK_SM' > gemm.$size.txt 2>&1; cat gemm.$size.txt
      clock_start
      ./gemm all $size $iters 2>&1 | tee -a gemm.$size.txt; rc=\${PIPESTATUS[0]}
      clock_report | tee -a gemm.$size.txt
      clock_unlock
      exit \$rc"
    # Archive under a unique name as well as the convenience one. Two benches
    # at different locks are the whole point of the lock workflow, and the
    # remote filenames depend only on $size -- without this the second run
    # silently overwrites the first, in reports/ as well as on the runtime.
    # The lock a report was taken at is its first line, so a timestamp is
    # enough to tell two runs apart.
    fetch "gemm.$size.txt" || true
    fetch "clocks.csv" || true
    stamp="$(date +%Y%m%d-%H%M%S)"
    for f in "gemm.$size.txt:gemm.$size.$stamp.txt" "clocks.csv:clocks.$stamp.csv"; do
      [ -f "$REPORTS/${f%%:*}" ] && cp "$REPORTS/${f%%:*}" "$REPORTS/${f##*:}" &&
        echo "   archived -> reports/${f##*:}"
    done
    ;;

  solo)
    file="${2:?usage: ./colab.sh solo <kernel-file, e.g. 02_regtile> [args...]}"
    shift 2
    do_build "bin/$file"
    remote "SM_LOCK_FILE=$REMOTE_DIR/.sm_lock
      $clock_lock$clock_watch
      cd $REMOTE_DIR || exit 1
      clock_lock '$LOCK_SM'
      clock_start
      ./bin/$file ${*:-all 4096 20}; rc=\$?
      clock_report
      clock_unlock
      exit \$rc"
    ;;

  naive)
    do_build naive
    remote "SM_LOCK_FILE=$REMOTE_DIR/.sm_lock
      $clock_lock$clock_watch
      cd $REMOTE_DIR || exit 1
      clock_lock '$LOCK_SM'
      clock_start
      ./naive; rc=\$?
      clock_report
      clock_unlock
      exit \$rc"
    ;;

  clocks)
    remote "nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,temperature.gpu,power.draw,power.limit --format=csv
      echo
      if [ -s $REMOTE_DIR/.sm_lock ]; then
        echo \"session lock: \$(cat $REMOTE_DIR/.sm_lock) MHz (./colab.sh unlock to clear)\"
      else
        echo 'session lock: none'
      fi
      echo
      echo 'supported SM clocks:'
      nvidia-smi --query-supported-clocks=gr --format=csv,noheader 2>&1 | paste -sd' '"
    ;;

  # Pin the clock for the rest of the session. Runs are free to set their own
  # with COLAB_LOCK_SM; one set here is what they fall back to.
  lock)
    want="${2:-${LOCK_SM:-$LOCK_DEFAULT}}"
    remote "SM_LOCK_FILE=$REMOTE_DIR/.sm_lock
      $clock_lock
      mkdir -p $REMOTE_DIR
      clock_lock '$want'
      if [ -n \"\$LOCK_WANT\" ]; then
        echo \"\$LOCK_WANT\" > $REMOTE_DIR/.sm_lock
        echo '[lock] recorded as the session lock; runs will report whether it held'
      else
        rm -f $REMOTE_DIR/.sm_lock
        exit 1
      fi"
    ;;

  unlock)
    remote "rm -f $REMOTE_DIR/.sm_lock
      if nvidia-smi -rgc; then echo '[lock] clock handed back to the driver'; fi
      nvidia-smi --query-gpu=clocks.current.sm --format=csv"
    ;;

  nsight-install)
    remote "$find_tool
      for t in ncu nsys; do
        if p=\$(find_tool \$t); then echo \"\$t already present: \$p\"; else
          echo \"installing \$t ...\"
          apt-get -qq update >/dev/null 2>&1
          apt-get -qq install -y nsight-compute nsight-systems >/dev/null 2>&1 ||
          apt-get -qq install -y cuda-nsight-compute-12-2 cuda-nsight-systems-12-2 >/dev/null 2>&1 ||
          echo '  apt install failed; see https://developer.nvidia.com/nsight-compute'
        fi
      done
      for t in ncu nsys; do echo \"\$t -> \$(find_tool \$t || echo NOT FOUND)\"; done"
    ;;

  ncu)
    kernel="${2:?usage: ./colab.sh ncu KERNEL [SIZE]}"
    check_prof_args ncu "$kernel" "${3:-}" "${@:4}"
    do_build gemm
    remote "SM_LOCK_FILE=$REMOTE_DIR/.sm_lock
      $find_tool
      $ncu_report
      $clock_lock$clock_watch
      NCU=\$(find_tool ncu) || { echo 'ncu not found; run ./colab.sh nsight-install'; exit 127; }
      cd $REMOTE_DIR || exit 1
      clock_lock '$LOCK_SM'
      clock_ncu_note
      clock_start $kernel.clocks.csv
      \$NCU --target-processes all --clock-control $NCU_CLOCK \
        $(ncu_select) --metrics '$(metric_list)' --csv \
        $(prof_cmd "$kernel" "${3:-}") > $kernel.ncu.csv 2> $kernel.ncu.err
      rc=\$?
      ncu_report $kernel.ncu.csv $kernel.ncu.err \$rc; rc=\$?
      clock_report
      clock_unlock
      exit \$rc"
    fetch "$kernel.ncu.csv"
    # ncu's own CSV is one row per metric with eleven columns of launch
    # identification repeated on every line. Pivot it into a column of values
    # the moment it lands, so the readable form is never a step someone forgets.
    "$HERE/ncu_table.py" "$REPORTS/$kernel.ncu.csv" > "$REPORTS/$kernel.table.csv" &&
      echo "-> reports/$kernel.table.csv"
    ;;

  ncu-all)
    check_prof_args ncu-all "" "${2:-}" "${@:3}"
    size="${2:-4096}"
    done_k=()
    for k in $(kernel_names); do
      echo "=== ncu $k @ $size ==="
      if "$0" ncu "$k" "$size"; then done_k+=("$k"); else
        echo "  ($k failed, continuing)"
      fi
    done
    [ ${#done_k[@]} -gt 0 ] && "$0" ncu-table "${done_k[@]}" >/dev/null
    ;;

  # Pivot one or more profiles into a single table, one column per kernel:
  #   ./colab.sh ncu-table                     every reports/*.ncu.csv
  #   ./colab.sh ncu-table naive naive_8x32    those two, in that order
  # Reads only what is already in reports/, so it needs no runtime.
  ncu-table)
    shift
    files=()
    if [ $# -eq 0 ]; then
      for f in "$REPORTS"/*.ncu.csv; do [ -f "$f" ] && files+=("$f"); done
    else
      for k in "$@"; do
        [ -f "$REPORTS/$k.ncu.csv" ] ||
          die "no profile for '$k'; run ./colab.sh ncu $k first"
        files+=("$REPORTS/$k.ncu.csv")
      done
    fi
    [ ${#files[@]} -gt 0 ] || die "no reports/*.ncu.csv to tabulate"
    "$HERE/ncu_table.py" "${files[@]}" | tee "$REPORTS/ncu-table.csv"
    echo "-> reports/ncu-table.csv" >&2
    ;;

  # Validate metrics.txt by actually collecting it, at a size small enough to
  # be quick. Metric names are not portable across architectures, so a list
  # that works on a T4 can be wrong the first time it meets an sm_90 session.
  #
  # Collection is the only authoritative test, for two reasons:
  #
  #   1. ncu does NOT fail on a bad metric name. It exits 0 and reports the
  #      metric with the value "n/a", so a typo is silent -- no error, no
  #      nonzero exit, just a column of holes in the table that reads exactly
  #      like a metric the kernel legitimately did not exercise.
  #   2. `ncu --query-metrics` does not list every collectable metric. The
  #      whole launch__* family and sm__maximum_warps_per_active_cycle_pct are
  #      absent from it on a T4 and collect perfectly well, so checking names
  #      against that list reports eleven false failures.
  #
  # So: collect, then look for "n/a". That also exercises the rollup and
  # submetric suffixes, which a name-list check cannot see at all.
  ncu-check)
    kernel="${2:-reg_block_tiling}"
    check_prof_args ncu-check "$kernel" "${3:-}" "${@:4}"
    size="${3:-1024}"
    do_build gemm
    remote "$find_tool
      $ncu_report
      NCU=\$(find_tool ncu) || { echo 'ncu not found; run ./colab.sh nsight-install'; exit 127; }
      cd $REMOTE_DIR || exit 1
      \$NCU --target-processes all --clock-control $NCU_CLOCK \
        $(ncu_select) --metrics '$(metric_list)' --csv \
        $(prof_cmd "$kernel" "$size") > ncu-check.csv 2> ncu-check.err
      rc=\$?
      ncu_report ncu-check.csv ncu-check.err \$rc; rc=\$?
      exit \$rc"
    fetch "ncu-check.csv"
    python3 - "$REPORTS/ncu-check.csv" "$HERE/metrics.txt" <<'PY'
import csv, re, sys

prof, wanted = sys.argv[1], sys.argv[2]
rows, header = [], None
with open(prof, newline="") as f:
    for row in csv.reader(f):
        if not row:
            continue
        if header is None:
            if row[0] == "ID":
                header = row
            continue
        rows.append(row)
if header is None:
    sys.exit(f"{prof}: no ncu CSV header (did the profile fail?)")

mi, vi = header.index("Metric Name"), header.index("Metric Value")
got = {r[mi]: r[vi] for r in rows}

with open(wanted) as f:
    ask = [ln.strip() for ln in f
           if ln.strip() and not ln.lstrip().startswith("#")]

bad = []
for m in ask:
    if m not in got:
        bad.append((m, "dropped -- ncu returned no row for it"))
    elif got[m].strip().lower() in ("n/a", "", "nan"):
        bad.append((m, "n/a -- not collectable on this device"))

for m, why in bad:
    print(f"  {m}\n      {why}")
if bad:
    print(f"\n{len(bad)} of {len(ask)} metrics in metrics.txt are unusable here.")
    print("ncu --query-metrics-mode suffix --metrics <base> lists valid rollups.")
    sys.exit(1)
print(f"all {len(ask)} metrics in metrics.txt collect on this device")
PY
    ;;

  ncu-quick)
    kernel="${2:?usage: ./colab.sh ncu-quick KERNEL [SIZE]}"
    check_prof_args ncu-quick "$kernel" "${3:-}" "${@:4}"
    do_build gemm
    remote "SM_LOCK_FILE=$REMOTE_DIR/.sm_lock
      $find_tool
      $clock_lock$clock_watch
      NCU=\$(find_tool ncu) || { echo 'ncu not found; run ./colab.sh nsight-install'; exit 127; }
      cd $REMOTE_DIR || exit 1
      clock_lock '$LOCK_SM'
      clock_ncu_note
      clock_start $kernel.clocks.csv
      \$NCU --target-processes all --clock-control $NCU_CLOCK \
        $(ncu_select) --set detailed \
        --section SpeedOfLight --section WarpStateStats \
        --section SchedulerStats --section Occupancy --section MemoryWorkloadAnalysis \
        $(prof_cmd "$kernel" "${3:-}") 2>&1; rc=\$?
      clock_report
      clock_unlock
      exit \$rc"
    ;;

  # Per-source-line and per-SASS-instruction stall sampling. Every metric the
  # table reports is a kernel-wide total: it says 17% of warp-cycles went to
  # short_scoreboard, not *which* LDS caused them. SourceCounters is the
  # section that attributes stalls back to instructions, and -lineinfo (set in
  # the Makefile's CFLAGS) is what carries the mapping from SASS to .cu lines.
  #
  # Two steps: collect into a .ncu-rep, then re-open it with --page source to
  # get the per-line table as CSV. The .ncu-rep is fetched either way -- the
  # GUI's source/SASS side-by-side is better than the CSV, and the CSV export
  # is the part most likely to differ across ncu versions.
  ncu-source)
    kernel="${2:?usage: ./colab.sh ncu-source KERNEL [SIZE]}"
    check_prof_args ncu-source "$kernel" "${3:-}" "${@:4}"
    size="${3:-2048}"
    do_build gemm
    remote "SM_LOCK_FILE=$REMOTE_DIR/.sm_lock
      $find_tool
      $clock_lock$clock_watch
      NCU=\$(find_tool ncu) || { echo 'ncu not found; run ./colab.sh nsight-install'; exit 127; }
      cd $REMOTE_DIR || exit 1
      clock_lock '$LOCK_SM'
      clock_ncu_note
      clock_start $kernel.clocks.csv
      \$NCU --target-processes all --clock-control $NCU_CLOCK \
        $(ncu_select) --section SourceCounters --import-source yes \
        -f -o $kernel.source $(prof_cmd "$kernel" "$size") 2>&1 | tail -15
      rc=\${PIPESTATUS[0]}
      if [ \$rc -eq 0 ]; then
        \$NCU --import $kernel.source.ncu-rep --page source --csv \
          > $kernel.source.csv 2> $kernel.source.err ||
          { echo '[source] --page source export failed; use the GUI on the .ncu-rep:'
            tail -3 $kernel.source.err; rm -f $kernel.source.csv; }
      fi
      clock_report
      clock_unlock
      exit \$rc"
    fetch "$kernel.source.ncu-rep" || true
    fetch "$kernel.source.csv" || true
    echo "sort by stall samples, or open the report in the GUI:"
    echo "  ncu-ui reports/$kernel.source.ncu-rep"
    ;;

  # Power and thermal throttling, which ncu cannot report at all: a throttled
  # kernel has the same counters as an unthrottled one and simply takes
  # longer. `-s pucvm` selects power/temp, utilization, clocks, violations and
  # memory. The columns that matter on a T4, verified against a live session:
  #   pwr    watts against the 70 W cap
  #   pclk   the SM clock those watts bought
  #   pviol  % of the sample interval clocked down by the power cap
  #   tviol  thermal violation, boolean
  # Any nonzero pviol means the GFLOP/s measured alongside it are partly a
  # measurement of the power cap.
  dmon)
    secs="${2:-20}"
    remote "echo 'sampling for ${secs}s -- run a benchmark in another terminal'
      echo '(watch pviol/tviol: nonzero = throttled. pwr vs the cap and a'
      echo ' steady pclk are the corroborating columns)'
      nvidia-smi dmon -s pucvm -d 1 -c $secs"
    ;;

  # ---------------------------------------------------------------------------
  # The paired power experiment.
  #
  # Unlocked, double_buffer_balanced sustains ~1370 MHz and cuBLAS ~1230, and
  # the whole 6.74-vs-6.05 TFLOP/s gap is that ratio: the two kernels take the
  # same number of SM cycles (27.88 M vs 27.92 M, 0.15% apart), so per cycle
  # they are tied and only the clock differs. The standing hypothesis is power
  # -- a 70 W cap, and the kernel that spends less energy per cycle gets to
  # boost higher. No ncu counter can confirm or refute that. A kernel held
  # down by the cap has the same counters as one that is not and merely takes
  # longer, so this has to be measured from outside the process.
  #
  # Two tests, in this order:
  #
  #   free   clocks released (nvidia-smi -rgc). Says what limits the clock.
  #          Power pinned at the cap with sw_power_cap active = the cap binds.
  #          A thermal flag = heat, in whole or in part. Neither = the power
  #          story is wrong and the clocks differ for some other reason.
  #   900    both kernels pinned to the same clock. This is the decisive one:
  #          same clock, same throughput, so any difference in watts is a
  #          difference in energy per unit of work. If cuBLAS draws clearly
  #          more here, that is why it cannot hold 1370 MHz. If the two draw
  #          the same, the hypothesis is dead and the post should say so.
  #
  # Fairness, since this is a measurement of the cooling as much as the chip:
  #   - every soak starts from the same temperature, not merely "a similar"
  #     one -- the runtime idles down to the baseline taken before the first
  #     run, or waits out $COOL_MAX seconds trying;
  #   - the order of the two kernels alternates between repeats, so a bias
  #     from running second (hotter card) cancels instead of accumulating;
  #   - $REPS repeats per condition, defaulting to 3;
  #   - the sampled window is the soak and nothing else. `soak` mode exists
  #     for this: no cuBLAS reference, no copy back, no host-side verify, so
  #     there are no idle stretches inside the average. Setup is outside the
  #     sampled region entirely.
  #
  # Samples land in one combined CSV rather than a file per run, because the
  # only thing anyone does with them is group by (test, kernel) -- and 24
  # separate downloads over this websocket is its own kind of flaky.
  # tools/power_report.py does that grouping and prints the verdict.
  #
  #   ./colab.sh power [SECONDS] [SIZE]
  #   COLAB_POWER_REPS=5 COLAB_POWER_KERNELS="double_buffer_ptr cublas" \
  #     ./colab.sh power
  #
  # Budget it: 2 tests x $REPS repeats x 2 kernels x ($SECONDS + a cool-down)
  # is 25-45 minutes at the defaults, all of it on a Colab session that is
  # billing the whole time.
  # ---------------------------------------------------------------------------
  power)
    secs="${2:-60}"; size="${3:-4096}"
    kernels="${COLAB_POWER_KERNELS:-double_buffer_balanced cublas}"
    reps="${COLAB_POWER_REPS:-3}"
    cool_max="${COLAB_POWER_COOL_MAX:-180}"
    do_build gemm
    remote "SM_LOCK_FILE=$REMOTE_DIR/.sm_lock
      $clock_lock$clock_watch
      cd $REMOTE_DIR || exit 1

      SECS=$secs; SIZE=$size; REPS=$reps; COOL_MAX=$cool_max
      KERNELS='$kernels'
      set -- \$KERNELS
      KA=\$1; KB=\${2:?power needs two kernels to compare}

      # A session lock set by './colab.sh lock' has to be out of the way for
      # the free-running test, and put back when we are done, so this command
      # does not silently change the state every later run inherits.
      SAVED_LOCK=''
      [ -s \"\$SM_LOCK_FILE\" ] && SAVED_LOCK=\$(cat \"\$SM_LOCK_FILE\")

      gpu() { nvidia-smi --query-gpu=\$1 --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }

      # Idle until the card is back at the baseline it started from. Returns
      # either way -- a T4 under a Colab chassis does not always get there,
      # and a run that starts 3C hot and says so beats no run at all.
      BASE=''
      cool_down() {
        local tgt t waited=0
        tgt=\$((BASE + 3))
        while :; do
          t=\$(gpu temperature.gpu)
          [ -z \"\$t\" ] && return 0
          if [ \"\$t\" -le \"\$tgt\" ]; then
            echo \"[power] idle at \${t}C after \${waited}s (baseline \${BASE}C)\"
            return 0
          fi
          if [ \"\$waited\" -ge \"\$COOL_MAX\" ]; then
            echo \"[power] WARM START: \${t}C after \${COOL_MAX}s idle, baseline \${BASE}C.\"
            echo \"[power] Note it against this row -- it is the one thing the\"
            echo \"[power] alternating order does not cancel.\"
            return 0
          fi
          sleep 5; waited=\$((waited + 5))
        done
      }

      # One soak, sampled. \$1 test label, \$2 kernel, \$3 repeat number.
      # The sampler is the same one run/bench use (clock, temp, power and the
      # driver's throttle reasons, every 250 ms); clock_report prints its
      # verdict inline, and the raw rows are tagged and appended to the
      # combined CSV for tools/power_report.py.
      run_one() {
        local lab=\$1 k=\$2 rep=\$3 raw out
        raw=power.\$lab.\$k.\$rep.csv
        out=soak.\$lab.\$k.\$rep.txt
        echo
        echo \"=== [\$lab] \$k, repeat \$rep of \$REPS ===\"
        cool_down
        clock_start \"\$raw\"
        ./gemm soak \"\$k\" \"\$SIZE\" \"\$SECS\" 2>&1 | tee \"\$out\"
        local rc=\${PIPESTATUS[0]}
        clock_report
        [ \"\$rc\" -eq 0 ] || { echo \"[power] soak failed (rc \$rc)\"; return \$rc; }
        # Strip only the space nvidia-smi puts after each comma: 'Not Active'
        # has to survive as one field, and clock_throttle matches it whole.
        awk -F, -v l=\"\$lab\" -v k=\"\$k\" -v r=\"\$rep\" \\
          '{ gsub(/, +/, \",\"); print l \",\" k \",\" r \",\" (NR-1)*0.25 \",\" \$0 }' \\
          \"\$raw\" >> power.samples.csv
        grep '^SOAK,' \"\$out\" | sed \"s/^SOAK,/\$lab,\$rep,/\" >> power.soak.csv
      }

      # Both kernels, swapping which goes first on every other repeat.
      round() {
        local lab=\$1 rep=\$2
        if [ \$((rep % 2)) -eq 1 ]; then
          run_one \"\$lab\" \"\$KA\" \"\$rep\" && run_one \"\$lab\" \"\$KB\" \"\$rep\"
        else
          run_one \"\$lab\" \"\$KB\" \"\$rep\" && run_one \"\$lab\" \"\$KA\" \"\$rep\"
        fi
      }

      echo 'lock,kernel,rep,t_s,sm_mhz,temp_c,power_w,sw_power_cap,hw_slowdown,sw_thermal' > power.samples.csv
      echo 'lock,rep,kernel,size,launches,wall_s,ms,tflops,mhz_med,mhz_lo,mhz_hi' > power.soak.csv

      nvidia-smi --query-gpu=name,power.limit,clocks.max.sm --format=csv
      sleep 10
      BASE=\$(gpu temperature.gpu)
      echo \"[power] idle baseline \${BASE}C; every soak starts within 3C of it\"

      # Test 1 -- free-running. -rgc clears any lock, including a session one.
      echo; echo '################ TEST 1: free-running clocks ################'
      nvidia-smi -rgc >/dev/null 2>&1 || echo '[power] -rgc refused; the clock may already be pinned'
      LOCK_WANT=''; LOCK_INHERITED=''
      rep=1; while [ \$rep -le \$REPS ]; do round free \$rep; rep=\$((rep + 1)); done

      # Test 2 -- both kernels pinned to the same clock. clock_lock reads the
      # lock back at idle; clock_report checks it against the samples taken
      # under load, which is the check that matters -- the driver accepts a
      # lock the cap then undercuts.
      echo; echo '################ TEST 2: SM clock locked to 900 MHz ################'
      clock_lock 900
      rep=1; while [ \$rep -le \$REPS ]; do round lock900 \$rep; rep=\$((rep + 1)); done

      nvidia-smi -rgc >/dev/null 2>&1 || true
      if [ -n \"\$SAVED_LOCK\" ]; then
        nvidia-smi -lgc \"\$SAVED_LOCK,\$SAVED_LOCK\" >/dev/null 2>&1 &&
          echo \"[power] session lock restored to \$SAVED_LOCK MHz\"
      fi
      echo; echo '[power] done'
      wc -l power.samples.csv power.soak.csv"
    fetch "power.samples.csv" || true
    fetch "power.soak.csv" || true
    stamp="$(date +%Y%m%d-%H%M%S)"
    for f in power.samples.csv power.soak.csv; do
      [ -f "$REPORTS/$f" ] && cp "$REPORTS/$f" "$REPORTS/${f%.csv}.$stamp.csv" &&
        echo "   archived -> reports/${f%.csv}.$stamp.csv"
    done
    if [ -f "$REPORTS/power.samples.csv" ]; then
      echo
      python3 "$HERE/tools/power_report.py" "$REPORTS/power.samples.csv" \
        "$REPORTS/power.soak.csv" || true
    fi
    ;;

  power-report)
    python3 "$HERE/tools/power_report.py" \
      "${2:-$REPORTS/power.samples.csv}" "${3:-$REPORTS/power.soak.csv}"
    ;;

  ncu-rep)
    kernel="${2:?usage: ./colab.sh ncu-rep KERNEL [SIZE]}"
    check_prof_args ncu-rep "$kernel" "${3:-}" "${@:4}"
    # --set full replays the kernel many times; 2048 keeps it to minutes, not
    # tens of minutes. Pass a size explicitly if you want 4096.
    size="${3:-2048}"
    do_build gemm
    remote "SM_LOCK_FILE=$REMOTE_DIR/.sm_lock
      $find_tool
      $clock_lock$clock_watch
      NCU=\$(find_tool ncu) || { echo 'ncu not found; run ./colab.sh nsight-install'; exit 127; }
      cd $REMOTE_DIR || exit 1
      clock_lock '$LOCK_SM'
      clock_ncu_note
      clock_start $kernel.clocks.csv
      \$NCU --target-processes all --clock-control $NCU_CLOCK \
        $(ncu_select) --set full --import-source yes -f -o $kernel \
        $(prof_cmd "$kernel" "$size") 2>&1 | tail -20; rc=\${PIPESTATUS[0]}
      clock_report
      clock_unlock
      exit \$rc"
    fetch "$kernel.ncu-rep"
    echo "open with the Nsight Compute GUI: ncu-ui reports/$kernel.ncu-rep"
    ;;

  ncu-raw)
    kernel="${2:?usage: ./colab.sh ncu-raw KERNEL [SIZE] -- ncu args...}"
    shift 2
    # SIZE is optional and may be omitted entirely, in which case $1 is already
    # the "--" that introduces the passthrough ncu arguments.
    size=4096
    if [ "${1:-}" != "--" ] && [ -n "${1:-}" ]; then size="$1"; shift; fi
    if [ "${1:-}" = "--" ]; then shift; fi
    # No extra-argument check here: everything left is passthrough for ncu.
    check_prof_args ncu-raw "$kernel" "$size"
    do_build gemm
    remote "SM_LOCK_FILE=$REMOTE_DIR/.sm_lock
      $find_tool
      $clock_lock$clock_watch
      NCU=\$(find_tool ncu) || { echo 'ncu not found; run ./colab.sh nsight-install'; exit 127; }
      cd $REMOTE_DIR || exit 1
      clock_lock '$LOCK_SM'
      clock_ncu_note
      clock_start $kernel.clocks.csv
      \$NCU $* $(prof_cmd "$kernel" "$size") 2>&1; rc=\$?
      clock_report
      clock_unlock
      exit \$rc"
    ;;

  nsys)
    shift
    do_build gemm
    remote "$find_tool
      NSYS=\$(find_tool nsys) || { echo 'nsys not found; run ./colab.sh nsight-install'; exit 127; }
      cd $REMOTE_DIR && \$NSYS profile --force-overwrite true --stats=true \
        -o gemm ./gemm ${*:-all 4096 5} 2>&1 | tail -40"
    fetch "gemm.nsys-rep" || true
    ;;

  sass)
    # `sass` disassembles the linked binary (every kernel in one listing);
    # `sass 02_regtile` disassembles just that translation unit.
    target="${2:-gemm}"
    do_sync
    if [ "$target" = "gemm" ]; then
      remote "cd $REMOTE_DIR && make ARCH=$ARCH gemm.sass 2>&1"
    else
      remote "cd $REMOTE_DIR && make ARCH=$ARCH kernels/$target.sass 2>&1 &&
              cp kernels/$target.sass ."
    fi
    fetch "$target.sass"
    ;;

  lsass)
    # Line-correlated disassembly of ONE translation unit: the same SASS the
    # `sass` command prints, with `//## File "...", line N` markers from the
    # cubin's line table and the inline stack that names the lambdas. This is
    # the input to "which source line emitted that IMAD".
    #
    # Per-kernel only. nvdisasm takes a cubin, and the linked ./gemm is a host
    # executable with cubins embedded in it -- `make gemm.sass` works because
    # cuobjdump knows how to dig them out, nvdisasm does not.
    target="${2:?usage: ./colab.sh lsass KERNEL   (e.g. 08_double_buffer_pairs)}"
    do_sync
    remote "cd $REMOTE_DIR && make ARCH=$ARCH kernels/$target.lsass 2>&1 &&
            cp kernels/$target.lsass ."
    fetch "$target.lsass"
    ;;

  sh)    remote "${2:?usage: ./colab.sh sh 'command'}" ;;

  shell) need_cli; colab ssh -s "$SESSION" ;;

  pull)
    need_cli
    colab_retry download -s "$SESSION" \
      "${2:?usage: ./colab.sh pull REMOTE [LOCAL]}" \
      "${3:-$REPORTS/$(basename "$2")}"
    ;;

  clean) remote "rm -rf $REMOTE_DIR" ;;

  down)  need_cli; colab stop -s "$SESSION" ;;

  *)
    # The header comment block, minus the shebang, is the usage message.
    awk 'NR>1 && /^#/ { sub(/^# ?/, ""); print; next } NR>1 { exit }' \
      "${BASH_SOURCE[0]}"
    exit 1
    ;;
esac
