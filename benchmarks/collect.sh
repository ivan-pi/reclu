#!/usr/bin/env sh
#
# collect.sh -- build reclu, run its micro-benchmarks, and bundle the numeric
# results together with machine/toolchain metadata into a single archive that
# can be sent back for cross-architecture comparison.
#
# The idea (courtesy of a friend of the project): "I recover the project, run
# it locally, report a file with the results such that you could collect from
# different architectures." This script is that mechanism. It needs only a
# Fortran compiler, a C++ compiler, CMake (>= 3.15), and a BLAS library -- the
# same prerequisites as building reclu. gnuplot is NOT required; the plots are
# made later from the collected .dat tables.
#
# Usage:
#   ./benchmarks/collect.sh [options]
#
# Options:
#   -o, --output DIR     Directory to write results into (default: ./reclu-results)
#   -b, --build-dir DIR  CMake build directory (default: ./build-bench)
#   -j, --jobs N         Parallel build jobs (default: auto-detected)
#       --quick          Smaller/faster sweeps (good for a first smoke test)
#       --min-time SEC   Per-point timing budget passed to the benchmarks
#                        (default: 0.5, or 0.2 with --quick)
#       --no-native      Do not add -march=native / -mcpu=native
#       --fflags FLAGS   Extra Fortran flags, appended after the native flag
#                        (later flags win, so this overrides it; combine with
#                        --no-native for full manual control)
#       --cxxflags FLAGS Extra C++ flags, appended after the native flag
#                        (same override semantics as --fflags)
#       --bla-vendor V   Pass -DBLA_VENDOR=V to CMake (e.g. OpenBLAS, Intel10_64lp)
#       --blas-libraries PATH
#                        Pass -DBLAS_LIBRARIES=PATH to point CMake straight at a
#                        specific BLAS library (.so/.dylib/.a)
#       --no-archive     Leave the results directory in place, skip the tarball
#       --anon           Do not record hostname / username in the metadata
#   -h, --help           Show this help and exit
#
# On success it prints the path of a tar.gz archive (e.g.
# reclu-results-x86_64-linux-20260619.tar.gz). Mail/upload that one file.
#
set -eu

# ---------------------------------------------------------------------------
# Defaults and argument parsing
# ---------------------------------------------------------------------------
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/.." && pwd)

output_dir="$repo_root/reclu-results"
build_dir="$repo_root/build-bench"
jobs=""
quick=0
min_time=""
native=1
extra_fflags=""
extra_cxxflags=""
bla_vendor=""
blas_libraries=""
make_archive=1
anon=0

usage() {
    sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        -o|--output)     output_dir=$2; shift 2 ;;
        -b|--build-dir)  build_dir=$2; shift 2 ;;
        -j|--jobs)       jobs=$2; shift 2 ;;
        --quick)         quick=1; shift ;;
        --min-time)      min_time=$2; shift 2 ;;
        --no-native)     native=0; shift ;;
        --fflags)        extra_fflags=$2; shift 2 ;;
        --cxxflags)      extra_cxxflags=$2; shift 2 ;;
        --bla-vendor)    bla_vendor=$2; shift 2 ;;
        --blas-libraries) blas_libraries=$2; shift 2 ;;
        --no-archive)    make_archive=0; shift ;;
        --anon)          anon=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *) echo "collect.sh: unknown option '$1' (try --help)" >&2; exit 2 ;;
    esac
done

if [ -z "$min_time" ]; then
    if [ "$quick" -eq 1 ]; then min_time=0.2; else min_time=0.5; fi
fi

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
log()  { printf '==> %s\n' "$*" >&2; }
have() { command -v "$1" >/dev/null 2>&1; }

# Append "key: value" to the metadata file.
meta() { printf '%-22s %s\n' "$1:" "$2" >>"$meta_file"; }

# Best-effort number of CPUs for the build.
detect_jobs() {
    if [ -n "$jobs" ]; then echo "$jobs"; return; fi
    if have nproc; then nproc; return; fi
    if have sysctl; then sysctl -n hw.ncpu 2>/dev/null && return; fi
    echo 2
}

os=$(uname -s 2>/dev/null || echo unknown)
arch=$(uname -m 2>/dev/null || echo unknown)

# Map the OS to a short tag used in file names.
case "$os" in
    Linux)  os_tag=linux ;;
    Darwin) os_tag=macos ;;
    *)      os_tag=$(printf '%s' "$os" | tr '[:upper:]' '[:lower:]') ;;
esac

# ---------------------------------------------------------------------------
# Prepare output area
# ---------------------------------------------------------------------------
stamp=$(date -u +%Y%m%d-%H%M%S)
day=$(date -u +%Y%m%d)
tag="${arch}-${os_tag}-${day}"

rm -rf "$output_dir"
mkdir -p "$output_dir"
data_dir="$output_dir/data"
mkdir -p "$data_dir"
meta_file="$output_dir/metadata.txt"
: >"$meta_file"

# ---------------------------------------------------------------------------
# Toolchain discovery
# ---------------------------------------------------------------------------
if ! have cmake; then
    echo "collect.sh: cmake not found on PATH -- please install CMake >= 3.15" >&2
    exit 1
fi

# Pick a Fortran compiler (respect FC if set).
fc=${FC:-}
if [ -z "$fc" ]; then
    for cand in gfortran ifx ifort flang-new flang nvfortran lfortran; do
        if have "$cand"; then fc=$cand; break; fi
    done
fi
if [ -z "$fc" ]; then
    echo "collect.sh: no Fortran compiler found (set FC=...)" >&2
    exit 1
fi

cxx=${CXX:-}
if [ -z "$cxx" ]; then
    for cand in c++ g++ clang++; do
        if have "$cand"; then cxx=$cand; break; fi
    done
fi

# ---------------------------------------------------------------------------
# Record metadata
# ---------------------------------------------------------------------------
log "Collecting machine + toolchain metadata"

meta "reclu collect" "$stamp UTC"
meta "schema" "1"
if [ "$anon" -eq 0 ]; then
    meta "host" "$(hostname 2>/dev/null || echo unknown)"
    meta "user" "${USER:-${LOGNAME:-unknown}}"
fi
meta "os" "$os"
meta "arch" "$arch"
meta "uname" "$(uname -a 2>/dev/null || echo unknown)"

if [ "$os" = Darwin ] && have sw_vers; then
    meta "macos" "$(sw_vers -productVersion 2>/dev/null || echo unknown)"
fi

# CPU description and core counts, per platform.
cpu_model="unknown"
ncpu="unknown"
if [ "$os" = Linux ]; then
    if [ -r /proc/cpuinfo ]; then
        cpu_model=$(awk -F: '/model name/ {print $2; exit}' /proc/cpuinfo | sed 's/^ *//')
        [ -n "$cpu_model" ] || cpu_model=$(awk -F: '/^Hardware|^CPU part|^Model/ {print $2; exit}' /proc/cpuinfo | sed 's/^ *//')
    fi
    have nproc && ncpu=$(nproc)
    if have lscpu; then
        lscpu >"$data_dir/lscpu.txt" 2>/dev/null || true
    fi
elif [ "$os" = Darwin ]; then
    have sysctl && cpu_model=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)
    have sysctl && ncpu=$(sysctl -n hw.ncpu 2>/dev/null || echo unknown)
fi
meta "cpu" "${cpu_model:-unknown}"
meta "logical_cpus" "$ncpu"

# Compiler versions (first line is the most useful).
meta "fortran_compiler" "$fc"
fc_ver=$("$fc" --version 2>/dev/null | head -n1 || echo unknown)
meta "fortran_version" "$fc_ver"
if [ -n "$cxx" ]; then
    meta "cxx_compiler" "$cxx"
    cxx_ver=$("$cxx" --version 2>/dev/null | head -n1 || echo unknown)
    meta "cxx_version" "$cxx_ver"
fi
have cmake && meta "cmake_version" "$(cmake --version 2>/dev/null | head -n1)"

# Git provenance, so a result can be tied to an exact source state.
if have git && git -C "$repo_root" rev-parse --git-dir >/dev/null 2>&1; then
    meta "git_describe" "$(git -C "$repo_root" describe --always --dirty --tags 2>/dev/null || echo unknown)"
    meta "git_commit" "$(git -C "$repo_root" rev-parse HEAD 2>/dev/null || echo unknown)"
    meta "git_branch" "$(git -C "$repo_root" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
fi

# ---------------------------------------------------------------------------
# Architecture-appropriate "native" flags so the SIMD paths light up.
# ---------------------------------------------------------------------------
native_flag=""
if [ "$native" -eq 1 ]; then
    case "$arch" in
        x86_64|amd64) native_flag="-march=native" ;;
        arm64|aarch64) native_flag="-mcpu=native" ;;
        *) native_flag="" ;;
    esac
fi
# Final per-language flags: native base first, then any user-supplied overrides
# (compilers let later flags win, so --fflags/--cxxflags override the native
# base; --no-native drops the base entirely for full manual control).
fflags="$native_flag"
cxxflags="$native_flag"
[ -n "$extra_fflags" ]   && fflags="${fflags:+$fflags }$extra_fflags"
[ -n "$extra_cxxflags" ] && cxxflags="${cxxflags:+$cxxflags }$extra_cxxflags"

meta "native_flags" "${native_flag:-(none)}"
meta "fortran_flags" "${fflags:-(none)}"
meta "cxx_flags" "${cxxflags:-(none)}"
meta "bench_min_time" "$min_time"
meta "quick_mode" "$quick"

# ---------------------------------------------------------------------------
# Configure + build
# ---------------------------------------------------------------------------
log "Configuring (build dir: $build_dir)"
rm -rf "$build_dir"

set -- -B "$build_dir" -S "$repo_root" \
    -DCMAKE_BUILD_TYPE=Release \
    -DRECLU_BUILD_BENCHMARKS=ON \
    -DRECLU_BUILD_TESTS=OFF \
    -DCMAKE_Fortran_COMPILER="$fc"
[ -n "$cxx" ] && set -- "$@" -DCMAKE_CXX_COMPILER="$cxx"
[ -n "$bla_vendor" ] && set -- "$@" -DBLA_VENDOR="$bla_vendor"
[ -n "$blas_libraries" ] && set -- "$@" -DBLAS_LIBRARIES="$blas_libraries"
[ -n "$fflags" ]   && set -- "$@" -DCMAKE_Fortran_FLAGS="$fflags"
[ -n "$cxxflags" ] && set -- "$@" -DCMAKE_CXX_FLAGS="$cxxflags"

# Keep the full configure log -- it records which BLAS/LAPACK CMake found.
cmake "$@" 2>&1 | tee "$output_dir/cmake-configure.log"

# Record which BLAS/LAPACK CMake resolved. The configure log's "Found BLAS:"
# line is the most reliable source: it is printed whether the library was
# auto-detected, picked by BLA_VENDOR, or supplied via -DBLAS_LIBRARIES (the
# last case does not populate the BLAS_<vendor>_LIBRARY cache entries). Fall
# back to those cache entries if the log line is absent.
cfg_log="$output_dir/cmake-configure.log"
blas=$(grep -E '^-- Found BLAS:' "$cfg_log" 2>/dev/null | tail -n1 | sed 's/^-- Found BLAS: *//; s/ *$//' || true)
lap=$(grep -E '^-- Found LAPACK:' "$cfg_log" 2>/dev/null | tail -n1 | sed 's/^-- Found LAPACK: *//; s/ *$//' || true)
if [ -z "$blas" ] && [ -r "$build_dir/CMakeCache.txt" ]; then
    blas=$(grep -E '^BLAS_[A-Za-z0-9_]+_LIBRARY:FILEPATH=' "$build_dir/CMakeCache.txt" \
        | grep -v 'NOTFOUND' | cut -d= -f2- | paste -sd' ' - 2>/dev/null || true)
fi
meta "blas_libraries" "${blas:-unknown}"
meta "lapack_libraries" "${lap:-(not found)}"

njobs=$(detect_jobs)
log "Building with $njobs job(s)"
cmake --build "$build_dir" --config Release -j "$njobs" 2>&1 | tee "$output_dir/cmake-build.log"

bench_bin="$build_dir/benchmarks"

# ---------------------------------------------------------------------------
# Run the benchmarks. Each writes a whitespace table to stdout; we capture it.
# ---------------------------------------------------------------------------
# run NAME BINARY [args...] -> data/NAME.dat
run() {
    name=$1; shift
    bin=$1; shift
    if [ ! -x "$bin" ]; then
        log "skip $name (binary not built: $bin)"
        return
    fi
    log "Running $name"
    out="$data_dir/$name.dat"
    if "$bin" "$@" >"$out" 2>"$data_dir/$name.err"; then
        [ -s "$data_dir/$name.err" ] || rm -f "$data_dir/$name.err"
    else
        log "WARNING: $name exited non-zero (see $data_dir/$name.err)"
    fi
}

# All benchmarks take a positional START STOP STRIDE range with standard Fortran
# do-loop semantics (inclusive of STOP). An empty range falls back to each
# benchmark's built-in default size list.
if [ "$quick" -eq 1 ]; then
    lu_range="8 384 32"
    cross_range="64 768 128"   # 64,192,320,448,576,704
    dger_range="32 512 96"     # 32,128,224,320,416,512
    idamax_range="32 512 96"
else
    lu_range="8 500 16"        # 8,24,...,488 (matches the built-in default)
    cross_range="64 1024 64"   # 64,128,...,1024
    dger_range=""              # bench_dger uses its own default sweep
    idamax_range=""            # bench_idamax* use their own default sweep
fi

# shellcheck disable=SC2086
run bench_lu        "$bench_bin/bench_lu"        --min-time "$min_time" $lu_range
# shellcheck disable=SC2086
run bench_crossover "$bench_bin/bench_crossover" --min-time "$min_time" $cross_range
# shellcheck disable=SC2086
run bench_dger      "$bench_bin/bench_dger"      --min-time "$min_time" $dger_range
# shellcheck disable=SC2086
run bench_idamax    "$bench_bin/bench_idamax"    --min-time "$min_time" $idamax_range
# shellcheck disable=SC2086
run bench_idamax_tri "$bench_bin/bench_idamax_tri" --min-time "$min_time" $idamax_range

# ---------------------------------------------------------------------------
# Finish: show metadata and bundle.
# ---------------------------------------------------------------------------
log "Metadata:"
cat "$meta_file" >&2

if [ "$make_archive" -eq 1 ]; then
    archive="$repo_root/reclu-results-$tag.tar.gz"
    base=$(basename "$output_dir")
    parent=$(dirname "$output_dir")
    # Rename the directory inside the archive so it is self-describing.
    ( cd "$parent" && tar czf "$archive" -s "/^$base/reclu-results-$tag/" "$base" 2>/dev/null ) \
        || ( cd "$parent" && tar czf "$archive" --transform "s,^$base,reclu-results-$tag," "$base" 2>/dev/null ) \
        || ( cd "$parent" && tar czf "$archive" "$base" )
    log "Done."
    printf '%s\n' "$archive"
    echo "Please send this file back: $archive" >&2
else
    log "Done. Results in: $output_dir"
    printf '%s\n' "$output_dir"
fi
