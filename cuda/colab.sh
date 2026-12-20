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
#                                   binary, e.g. `solo 02_regtile 4096 20`
#     ./colab.sh naive              build + run the standalone naive kernel
#     ./colab.sh list               the kernel ladder
#     ./colab.sh clocks             current / max / supported SM clocks
#
#   Clocks are reported at two scales, because Colab does not permit locking
#   them and a T4 boosts and then sags under a sustained GEMM:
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
#     ./colab.sh ncu-all [SIZE]           metrics.txt for every kernel
#     ./colab.sh ncu-quick KERNEL [SIZE]  stall + scheduler sections, to stdout
#     ./colab.sh ncu-rep KERNEL [SIZE]    full .ncu-rep for the GUI (slow)
#     ./colab.sh ncu-raw KERNEL [SIZE] -- ncu args...   anything else
#     ./colab.sh nsys [args...]           timeline + stats, no counters needed
#     ./colab.sh sass [gemm|FILE]         SASS -> reports/
#
#   MISC
#     ./colab.sh sh 'nvidia-smi'    arbitrary shell command on the runtime
#     ./colab.sh shell              interactive ssh into the runtime
#     ./colab.sh pull REMOTE [LOCAL]
#     ./colab.sh down               STOP THE SESSION (do not forget this one)
#
# Transport: everything goes through `colab exec` (Python on stdin), not
# `colab ssh`, so no local ssh key is needed and it works non-interactively.

set -euo pipefail

SESSION="${COLAB_SESSION:-gemm}"
GPU="${COLAB_GPU:-T4}"
ARCH="${ARCH:-sm_75}"              # Turing / T4. sm_90 for an H100 session.
REMOTE_DIR="${COLAB_REMOTE_DIR:-/content/gemm}"
# `colab exec --timeout` is an *idle* limit: how long output may be silent.
# The remote wrapper emits a heartbeat, so this only trips on a dead session.
IDLE="${COLAB_TIMEOUT:-180}"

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
  sed "s|@@CMD@@|$b64|" <<'PY' | colab exec -s "$SESSION" --timeout "$IDLE"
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
do_sync() {
  need_cli
  local b64
  b64="$(tar -czf - -C "$HERE" \
          --exclude='reports' --exclude='bin' --exclude='old' \
          --exclude='*.o' --exclude='*.cubin' \
          --exclude='*.sass' --exclude='*.ncu-rep' --exclude='*.nsys-rep' \
          harness.cu harness.cuh kernels standalone Makefile metrics.txt \
        | base64 -w0)"
  sed "s|@@TAR@@|$b64|" <<PY | colab exec -s "$SESSION" --timeout "$IDLE"
import base64, io, os, tarfile
dst = "$REMOTE_DIR"
os.makedirs(dst, exist_ok=True)
tf = tarfile.open(fileobj=io.BytesIO(base64.b64decode("@@TAR@@")), mode="r:gz")
try:
    tf.extractall(dst, filter="data")   # Python >= 3.12
except TypeError:
    tf.extractall(dst)
print("synced ->", dst)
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

# Sample the SM clock while a benchmark runs, and print it next to the numbers
# it produced.
#
# The T4 is a 70 W card: 585 MHz base, 1590 MHz boost. It will not hold boost
# through a sustained GEMM, and Colab does not grant the permissions needed to
# lock clocks (`nvidia-smi -lgc` fails there), so the clock is simply not a
# constant across a run or across sessions. The GFLOP/s the harness prints are
# whatever that varying clock delivered; the "boost" figure in its header is
# the nominal peak, not what the chip ran at. Reporting both makes the gap
# visible instead of silently folding it into the kernel comparison.
#
# This is the coarse view: one median over the entire process, which includes
# the idle stretches where the host is copying C back and verifying it, so it
# reads lower than any individual kernel's clock. The per-row SM MHz column
# the harness prints is the one to compare kernels with -- it samples only
# inside each timed loop, and the cuBLAS reference gets its own figure there
# rather than being lumped in with everything else.
clock_watch='
clock_start() {
  rm -f clocks.csv
  nvidia-smi --query-gpu=clocks.current.sm,temperature.gpu,power.draw \
    --format=csv,noheader,nounits -lms 250 > clocks.csv 2>/dev/null &
  CLOCK_PID=$!
}

clock_report() {
  if [ -n "${CLOCK_PID:-}" ]; then
    kill $CLOCK_PID 2>/dev/null
    wait $CLOCK_PID 2>/dev/null
  fi
  if [ ! -s clocks.csv ]; then
    echo "[clock] sampling unavailable on this runtime"
    return 0
  fi
  cut -d, -f1 clocks.csv | tr -d " " | sort -n > clocks.sm
  n=$(wc -l < clocks.sm)
  lo=$(head -1 clocks.sm)
  hi=$(tail -1 clocks.sm)
  med=$(sed -n "$((n / 2 + 1))p" clocks.sm)
  tmax=$(cut -d, -f2 clocks.csv | tr -d " " | sort -n | tail -1)
  pmax=$(cut -d, -f3 clocks.csv | tr -d " " | sort -n | tail -1)
  rm -f clocks.sm
  echo
  echo "[clock] SM $med MHz median over $n samples (min $lo, max $hi)"
  echo "[clock] peak ${tmax}C, ${pmax}W -- clocks are NOT locked on Colab, so the"
  echo "[clock] GFLOP/s above are at ~$med MHz, not at the nominal boost clock."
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

# ncu needs a process with exactly one launch, which is what `gemm prof` is for.
prof_cmd() {
  local kernel="${1:?usage: ./colab.sh <ncu-cmd> KERNEL [SIZE]}"
  local size="${2:-4096}"
  printf './gemm prof %s %s' "$kernel" "$size"
}

fetch() {  # fetch REMOTE_BASENAME -> reports/
  colab download -s "$SESSION" "$REMOTE_DIR/$1" "$REPORTS/$1" &&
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
    colab status -s "$SESSION" || true
    remote "nvidia-smi; nvcc --version | tail -2"
    ;;

  sessions) need_cli; colab sessions ;;

  probe)
    need_cli
    colab exec -s "$SESSION" --timeout "$IDLE" -f "$HERE/probe_env.py"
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
    remote "$clock_watch
      cd $REMOTE_DIR || exit 1
      clock_start
      ./gemm ${*:-all 4096 20}; rc=\$?
      clock_report
      exit \$rc"
    ;;

  bench)
    do_build gemm
    size="${2:-4096}"; iters="${3:-20}"
    remote "$clock_watch
      cd $REMOTE_DIR || exit 1
      clock_start
      ./gemm all $size $iters 2>&1 | tee gemm.$size.txt; rc=\${PIPESTATUS[0]}
      clock_report | tee -a gemm.$size.txt
      exit \$rc"
    fetch "gemm.$size.txt" || true
    fetch "clocks.csv" || true
    ;;

  solo)
    file="${2:?usage: ./colab.sh solo <kernel-file, e.g. 02_regtile> [args...]}"
    shift 2
    do_build "bin/$file"
    remote "$clock_watch
      cd $REMOTE_DIR || exit 1
      clock_start
      ./bin/$file ${*:-all 4096 20}; rc=\$?
      clock_report
      exit \$rc"
    ;;

  naive)
    do_build naive
    remote "$clock_watch
      cd $REMOTE_DIR || exit 1
      clock_start
      ./naive; rc=\$?
      clock_report
      exit \$rc"
    ;;

  clocks)
    remote "nvidia-smi --query-gpu=name,clocks.current.sm,clocks.max.sm,temperature.gpu,power.draw,power.limit --format=csv
      echo
      echo 'supported SM clocks:'
      nvidia-smi --query-supported-clocks=gr --format=csv,noheader 2>&1 | paste -sd' '"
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
    do_build gemm
    remote "$find_tool
      NCU=\$(find_tool ncu) || { echo 'ncu not found; run ./colab.sh nsight-install'; exit 127; }
      cd $REMOTE_DIR && \$NCU --target-processes all --clock-control none \
        --launch-count 1 --metrics '$(metric_list)' --csv \
        $(prof_cmd "$kernel" "${3:-}") > $kernel.ncu.csv 2> $kernel.ncu.err
      rc=\$?; tail -20 $kernel.ncu.err; head -3 $kernel.ncu.csv; exit \$rc"
    fetch "$kernel.ncu.csv"
    ;;

  ncu-all)
    size="${2:-4096}"
    for k in $(kernel_names); do
      echo "=== ncu $k @ $size ==="
      "$0" ncu "$k" "$size" || echo "  ($k failed, continuing)"
    done
    ;;

  ncu-quick)
    kernel="${2:?usage: ./colab.sh ncu-quick KERNEL [SIZE]}"
    do_build gemm
    remote "$find_tool
      NCU=\$(find_tool ncu) || { echo 'ncu not found; run ./colab.sh nsight-install'; exit 127; }
      cd $REMOTE_DIR && \$NCU --target-processes all --clock-control none \
        --launch-count 1 --set detailed \
        --section SpeedOfLight --section WarpStateStats \
        --section SchedulerStats --section Occupancy --section MemoryWorkloadAnalysis \
        $(prof_cmd "$kernel" "${3:-}") 2>&1"
    ;;

  ncu-rep)
    kernel="${2:?usage: ./colab.sh ncu-rep KERNEL [SIZE]}"
    # --set full replays the kernel many times; 2048 keeps it to minutes, not
    # tens of minutes. Pass a size explicitly if you want 4096.
    size="${3:-2048}"
    do_build gemm
    remote "$find_tool
      NCU=\$(find_tool ncu) || { echo 'ncu not found; run ./colab.sh nsight-install'; exit 127; }
      cd $REMOTE_DIR && \$NCU --target-processes all --clock-control none \
        --launch-count 1 --set full --import-source yes -f -o $kernel \
        $(prof_cmd "$kernel" "$size") 2>&1 | tail -20"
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
    do_build gemm
    remote "$find_tool
      NCU=\$(find_tool ncu) || { echo 'ncu not found; run ./colab.sh nsight-install'; exit 127; }
      cd $REMOTE_DIR && \$NCU $* $(prof_cmd "$kernel" "$size") 2>&1"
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

  sh)    remote "${2:?usage: ./colab.sh sh 'command'}" ;;

  shell) need_cli; colab ssh -s "$SESSION" ;;

  pull)
    need_cli
    colab download -s "$SESSION" "${2:?usage: ./colab.sh pull REMOTE [LOCAL]}" \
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
