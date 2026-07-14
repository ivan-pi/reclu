#!/usr/bin/env bash
# Runtime sweep: build the tile benchmarks natively and collect throughput plus,
# where available, hardware counters (cache misses, branch misses, IPC) per tile.
#
# Unlike the register sweep, this MUST run on the machine you are characterizing
# -- it executes the kernels. Produces CSVs consumed by plot_panel.gp:
#   perf_dger.csv       rb,jbs,size,gflops                     (throughput grid)
#   counters_dger.csv   rb,jbs,<counters>,ipc,miss_rate,...    (Linux perf only)
#   idamax_nway.csv     nw,size,gbps,gelemps                   (IDAMAX throughput)
#
# Counters come from `perf stat` on Linux. On macOS/Apple Silicon perf does not
# exist; the throughput CSVs are still produced, and for counters you can wrap
# the same `--tile` invocations under Instruments / xctrace (see README). Every
# `--tile` run does identical flops (fixed --size x --reps), so per-tile counters
# are directly comparable without normalization.
#
# Configuration (overridable from the environment / Makefile):
#   CXX        native compiler (default c++)
#   MARCH      arch flag (default -march=native)
#   RB_LIST / JBS_LIST   tile grid (must match the target vector width; see gen_tiles.py)
#   SIZES      panel sizes for the throughput grid (default "48 120 200")
#   PERF_SIZE / PERF_REPS   fixed workload per tile for the counter runs
#   PERF_EVENTS  perf event list (default cache/branch/instructions/cycles)
#   OUTDIR     where CSVs land (default results/ next to this script)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUTDIR="${OUTDIR:-$HERE/results}"
mkdir -p "$OUTDIR"

CXX="${CXX:-c++}"
MARCH="${MARCH:--march=native}"
SIZES="${SIZES:-48 120 200}"
PERF_SIZE="${PERF_SIZE:-192}"
PERF_REPS="${PERF_REPS:-300}"
PERF_EVENTS="${PERF_EVENTS:-cache-misses,cache-references,branch-misses,branches,instructions,cycles}"

# --- target vector width: NEON packs 2 doubles/vector, AVX2 packs 4 ---------
HOST_ARCH="$(uname -m)"
if [[ "$HOST_ARCH" == "aarch64" || "$HOST_ARCH" == "arm64" ]]; then
    VEC=2
else
    VEC=4     # x86-64 AVX2 (the experiment assumes a SIMD baseline)
fi
RB_LIST="${RB_LIST:-2 4 6 8 10 12 16 20 24}"
JBS_LIST="${JBS_LIST:-1 2 3 4 6 8 10 12}"

# --- generate the tile table and build --------------------------------------
INC="$OUTDIR/tile_table.inc"
python3 "$HERE/gen_tiles.py" --vec "$VEC" --rb "$RB_LIST" --jbs "$JBS_LIST" -o "$INC"

BD="$OUTDIR/bench_dger_tiles"
BI="$OUTDIR/bench_idamax_nway"
echo "building (CXX=$CXX $MARCH, vec=$VEC)..." >&2
# shellcheck disable=SC2086
$CXX -O3 $MARCH -std=c++17 -I"$REPO/src" -I"$(dirname "$INC")" \
     "$HERE/bench_dger_tiles.cpp" -o "$BD"
# shellcheck disable=SC2086
$CXX -O3 $MARCH -std=c++17 -I"$HERE" "$HERE/bench_idamax_nway.cpp" -o "$BI"

# --- throughput grid (DGER) -------------------------------------------------
echo "timing DGER tile grid over sizes: $SIZES" >&2
"$BD" --grid --sizes "$SIZES" > "$OUTDIR/perf_dger.csv"
echo "wrote $OUTDIR/perf_dger.csv" >&2

# --- IDAMAX unroll-width throughput ----------------------------------------
"$BI" > "$OUTDIR/idamax_nway.csv" || true
echo "wrote $OUTDIR/idamax_nway.csv" >&2

# --- per-tile hardware counters (Linux perf) --------------------------------
CNT="$OUTDIR/counters_dger.csv"
if command -v perf >/dev/null 2>&1 && perf stat -x, true >/dev/null 2>&1; then
    echo "collecting perf counters per tile (size=$PERF_SIZE reps=$PERF_REPS)..." >&2
    echo "rb,jbs,cache_misses,cache_references,branch_misses,branches,instructions,cycles,ipc,miss_rate,branch_miss_rate" > "$CNT"
    while read -r RB JBS; do
        [[ -z "$RB" ]] && continue
        # Run under perf, capturing perf's -x, CSV on stderr (the bench's own
        # CSV goes to stdout, which we discard here).
        perfout="$(perf stat -x, -e "$PERF_EVENTS" \
                    "$BD" --tile "$RB" "$JBS" --size "$PERF_SIZE" --reps "$PERF_REPS" \
                    2>&1 1>/dev/null)"
        get() { awk -F, -v e="$1" '$3==e{print $1}' <<<"$perfout" | head -1; }
        cm="$(get cache-misses)";    cr="$(get cache-references)"
        bm="$(get branch-misses)";   br="$(get branches)"
        ins="$(get instructions)";   cyc="$(get cycles)"
        ipc="$(awk -v a="$ins" -v b="$cyc" 'BEGIN{if(b>0)printf "%.3f",a/b; else print "NA"}')"
        mr="$(awk -v a="$cm" -v b="$cr" 'BEGIN{if(b>0)printf "%.4f",a/b; else print "NA"}')"
        bmr="$(awk -v a="$bm" -v b="$br" 'BEGIN{if(b>0)printf "%.4f",a/b; else print "NA"}')"
        echo "$RB,$JBS,${cm:-NA},${cr:-NA},${bm:-NA},${br:-NA},${ins:-NA},${cyc:-NA},$ipc,$mr,$bmr" >> "$CNT"
    done < <("$BD" --list)
    echo "wrote $CNT" >&2
else
    echo "perf not available -- skipping hardware counters." >&2
    echo "  (Linux: install linux-perf; macOS: wrap '$BD --tile RB JBS' under" >&2
    echo "   xctrace/Instruments -- every --tile run does identical flops.)" >&2
    : > "$CNT"   # empty placeholder so plot_panel.gp can test for it
fi
