#!/usr/bin/env bash
#
# Build and run benchmarks/idamax.F90 with every Fortran compiler found on the
# PATH, printing each one's table back-to-back. This is the modern counterpart
# of the old per-algorithm "fast_pivot" script: idamax.F90 runs *all* pivot-
# search variants in a single binary (maxloc, the explicit loops, and BLAS
# idamax), so the only thing left to sweep over is the compiler/flags.
#
# Usage:
#   benchmarks/run_idamax.sh                  # auto-detect compilers
#   FC_LIST="gfortran ifx" benchmarks/run_idamax.sh
#   BLAS_LIB="-lopenblas" benchmarks/run_idamax.sh   # force the BLAS to link
#
# If a BLAS library is found (or BLAS_LIB is set) the reference idamax row is
# included; otherwise that variant is silently skipped.

set -u

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="$here/idamax.F90"
bin="$(mktemp -d)/idamax"

# Compilers to try, in preference order; override with FC_LIST.
candidates=(${FC_LIST:-ifx ifort gfortran flang-new flang nvfortran})

# Per-compiler optimization flags. The Intel compilers want -xHOST for the
# host ISA; the LLVM/GNU/NVIDIA ones use -march=native (nvfortran: -fast).
flags_for() {
    case "$1" in
        ifx|ifort)      echo "-O3 -xHOST" ;;
        nvfortran)      echo "-O3 -fast" ;;
        *)              echo "-O3 -march=native" ;;
    esac
}

# Locate a BLAS to satisfy idamax, unless the caller pinned BLAS_LIB. Probes by
# actually linking a trivial program, using a temp file so it works for every
# compiler (the Intel front ends do not accept "-x f95 -" stdin input).
detect_blas() {
    [ -n "${BLAS_LIB:-}" ] && { echo "$BLAS_LIB"; return; }
    local probe; probe="$(mktemp --suffix=.f90)"
    printf 'program p\nend program\n' > "$probe"
    for lib in openblas blas; do
        if "$1" "$probe" -l"$lib" -o /dev/null >/dev/null 2>&1; then
            rm -f "$probe"
            echo "-l$lib"
            return
        fi
    done
    rm -f "$probe"
    echo ""
}

ran_any=0
for fc in "${candidates[@]}"; do
    command -v "$fc" >/dev/null 2>&1 || continue
    ran_any=1

    fflags="$(flags_for "$fc")"
    blas="$(detect_blas "$fc")"
    def=""
    [ -n "$blas" ] && def="-DRECLU_BENCH_HAS_BLAS=1"

    echo "==================================================================="
    echo "$fc  ($fflags${blas:+  $blas})"
    echo "==================================================================="
    if ! "$fc" $fflags $def -o "$bin" "$src" $blas; then
        echo "  (compilation failed, skipping)"
        echo
        continue
    fi
    "$bin"
    echo
done

if [ "$ran_any" -eq 0 ]; then
    echo "No Fortran compiler found. Tried: ${candidates[*]}" >&2
    echo "Set FC_LIST to point at one, e.g. FC_LIST=gfortran $0" >&2
    exit 1
fi
