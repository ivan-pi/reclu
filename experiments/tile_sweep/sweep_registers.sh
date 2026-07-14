#!/usr/bin/env bash
# Static register-pressure sweep: compile each kernel variant, disassemble it,
# and record how many vector registers the hot loop uses and whether it spills.
#
# Produces two CSVs consumed by plot_panel.gp:
#   registers_dger.csv     rb,jbs,regs,vspills,ncallee,arith   (the RB x JBS tile grid)
#   registers_idamax.csv   nw,regs,vspills,ncallee,arith       (the unroll-width sweep)
#
# The measurement targets AArch64 NEON (the subject of the Apple-guide analysis).
# On an AArch64 host it uses the native compiler; on any other host it
# cross-compiles to AArch64 -- register allocation is a property of the target
# ISA (32 x 128-bit NEON registers), so a cross build reproduces the same counts
# a native build would, which is what lets this run in CI on x86.
#
# Configuration (all overridable from the environment / Makefile):
#   RB_LIST     rows per pass to sweep (even; NEON packs 2 doubles/vector)
#   JBS_LIST    jammed columns to sweep
#   NW_LIST     IDAMAX unroll widths to sweep
#   CXX         native compiler (used only when the host is AArch64)
#   CROSS_CXX   cross compiler (default: clang if present, else aarch64-linux-gnu-g++)
#   AARCH64_SYSROOT  sysroot for a clang cross build (default /usr/aarch64-linux-gnu)
#   MARCH       arch flag (default -march=armv8-a; e.g. -mcpu=apple-m1 natively)
#   OUTDIR      where the CSVs land (default: results/ next to this script)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUTDIR="${OUTDIR:-$HERE/results}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUTDIR"

RB_LIST="${RB_LIST:-2 4 6 8 10 12 16 20 24}"
JBS_LIST="${JBS_LIST:-1 2 3 4 6 8 10 12}"
NW_LIST="${NW_LIST:-2 3 4 5 6 7 8}"
MARCH="${MARCH:--march=armv8-a}"

# --- pick a compiler that emits AArch64 assembly ---------------------------
HOST_ARCH="$(uname -m)"
if [[ "$HOST_ARCH" == "aarch64" || "$HOST_ARCH" == "arm64" ]]; then
    CC="${CXX:-c++}"
    TARGET_FLAGS="$MARCH"
    MODE="native ($CC)"
else
    if [[ -n "${CROSS_CXX:-}" ]]; then
        CC="$CROSS_CXX"
    elif command -v clang >/dev/null 2>&1; then
        CC="clang"
    else
        CC="aarch64-linux-gnu-g++"
    fi
    SYSROOT="${AARCH64_SYSROOT:-/usr/aarch64-linux-gnu}"
    if [[ "$CC" == clang* ]]; then
        TARGET_FLAGS="--target=aarch64-linux-gnu --sysroot=$SYSROOT $MARCH"
    else
        TARGET_FLAGS="$MARCH"   # a native aarch64-*-g++ cross compiler
    fi
    MODE="cross ($CC, host $HOST_ARCH)"
fi
echo "register sweep: $MODE  $TARGET_FLAGS" >&2

compile_asm() { # <out.s> <extra -D flags...> -- source is $SRC
    local out="$1"; shift
    # shellcheck disable=SC2086
    $CC $TARGET_FLAGS -O3 -std=c++17 -I"$REPO/src" -I"$HERE" "$@" -S "$SRC" -o "$out"
}

# --- DGER tile grid --------------------------------------------------------
SRC="$HERE/probe_dger.cpp"
DGER_CSV="$OUTDIR/registers_dger.csv"
echo "rb,jbs,regs,vspills,ncallee,arith" > "$DGER_CSV"
for RB in $RB_LIST; do
    for JBS in $JBS_LIST; do
        s="$WORK/dger_${RB}_${JBS}.s"
        if compile_asm "$s" -DRECLU_PROBE_RB="$RB" -DRECLU_PROBE_JBS="$JBS" 2>/dev/null; then
            line="$(python3 "$HERE/analyze_asm.py" "$s")"
            regs="$(sed -n 's/.*regs=\([0-9NA]*\).*/\1/p' <<<"$line")"
            vsp="$(sed -n 's/.*vspills=\([0-9NA]*\).*/\1/p' <<<"$line")"
            arith="$(sed -n 's/.*arith=\([0-9]*\).*/\1/p' <<<"$line")"
            # count v8-v15 entries in callee_saved=[...]
            cs="$(sed -n 's/.*callee_saved=\[\([^]]*\)\].*/\1/p' <<<"$line")"
            ncs=0; [[ -n "$cs" ]] && ncs="$(tr ',' '\n' <<<"$cs" | grep -c '[0-9]')"
            echo "$RB,$JBS,$regs,$vsp,$ncs,$arith" >> "$DGER_CSV"
        else
            echo "$RB,$JBS,NA,NA,NA,0" >> "$DGER_CSV"   # invalid/failed tile
        fi
    done
done
echo "wrote $DGER_CSV ($(($(wc -l <"$DGER_CSV") - 1)) tiles)" >&2

# --- IDAMAX unroll-width sweep --------------------------------------------
SRC="$HERE/probe_idamax.cpp"
IDA_CSV="$OUTDIR/registers_idamax.csv"
echo "nw,regs,vspills,ncallee,arith" > "$IDA_CSV"
for NW in $NW_LIST; do
    s="$WORK/idamax_${NW}.s"
    if compile_asm "$s" -DRECLU_PROBE_NW="$NW" 2>/dev/null; then
        line="$(python3 "$HERE/analyze_asm.py" "$s")"
        regs="$(sed -n 's/.*regs=\([0-9NA]*\).*/\1/p' <<<"$line")"
        vsp="$(sed -n 's/.*vspills=\([0-9NA]*\).*/\1/p' <<<"$line")"
        arith="$(sed -n 's/.*arith=\([0-9]*\).*/\1/p' <<<"$line")"
        cs="$(sed -n 's/.*callee_saved=\[\([^]]*\)\].*/\1/p' <<<"$line")"
        ncs=0; [[ -n "$cs" ]] && ncs="$(tr ',' '\n' <<<"$cs" | grep -c '[0-9]')"
        echo "$NW,$regs,$vsp,$ncs,$arith" >> "$IDA_CSV"
    else
        echo "$NW,NA,NA,NA,0" >> "$IDA_CSV"
    fi
done
echo "wrote $IDA_CSV ($(($(wc -l <"$IDA_CSV") - 1)) widths)" >&2
