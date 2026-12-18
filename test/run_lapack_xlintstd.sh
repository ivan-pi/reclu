#!/usr/bin/env bash
# Run the upstream Reference-LAPACK xlintstd double-precision linear-equation
# test suite with reclu's dgetf2 / dgetrf / dgetrs injected ahead of liblapack.a
# (via RECLU_EXPORT_LAPACK_SYMBOLS=ON).
#
# Usage:
#   ./test/run_lapack_xlintstd.sh
#
# Optional environment overrides:
#   LAPACK_VERSION       Reference-LAPACK release tag without 'v' (default: 3.12.1)
#   WORK_DIR             Scratch build directory (default: <repo>/build-lapack-test)
#   FC                   Fortran compiler (default: gfortran)
#   CXX                  C++ compiler (default: clang++ on macOS, g++ on Linux)
#   RECLU_ENABLE_OPENMP  ON or OFF (default: OFF)
#   JOBS                 Parallel build jobs (default: CPU count)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAPACK_VERSION="${LAPACK_VERSION:-3.12.1}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/build-lapack-test}"
RECLU_ENABLE_OPENMP="${RECLU_ENABLE_OPENMP:-OFF}"

OS="$(uname -s)"
if [[ "${OS}" == "Darwin" ]]; then
    FC="${FC:-gfortran}"
    CXX="${CXX:-clang++}"
    JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"
else
    FC="${FC:-gfortran}"
    CXX="${CXX:-g++}"
    JOBS="${JOBS:-$(nproc)}"
fi

LAPACK_SRC="${WORK_DIR}/lapack-${LAPACK_VERSION}"
LAPACK_BUILD="${WORK_DIR}/lapack-build"
RECLU_BUILD="${WORK_DIR}/reclu-build"
BIN="${WORK_DIR}/xlintstd_reclu"
MAP="${WORK_DIR}/xlintstd_reclu.map"

mkdir -p "${WORK_DIR}"

# 1. Fetch upstream Reference-LAPACK if not already cached.
if [[ ! -d "${LAPACK_SRC}/TESTING/LIN" ]]; then
    TARBALL="${WORK_DIR}/lapack-${LAPACK_VERSION}.tar.gz"
    URL="https://github.com/Reference-LAPACK/lapack/archive/refs/tags/v${LAPACK_VERSION}.tar.gz"
    echo "==> Downloading Reference-LAPACK v${LAPACK_VERSION}..."
    curl -fsSL "${URL}" -o "${TARBALL}"
    tar -xzf "${TARBALL}" -C "${WORK_DIR}"
fi

# 2. Build reclu with exported bare LAPACK symbols (dgetf2/dgetrf/dgetrs + XERBLA).
CMAKE_GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
    CMAKE_GEN_ARGS=(-G Ninja)
fi

echo "==> Building reclu (RECLU_EXPORT_LAPACK_SYMBOLS=ON, OpenMP=${RECLU_ENABLE_OPENMP})..."
cmake -S "${REPO_ROOT}" -B "${RECLU_BUILD}" \
    "${CMAKE_GEN_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_Fortran_COMPILER="${FC}" \
    -DCMAKE_CXX_COMPILER="${CXX}" \
    -DRECLU_ARCH=native \
    -DRECLU_EXPORT_LAPACK_SYMBOLS=ON \
    -DRECLU_HAS_LAPACK=OFF \
    -DRECLU_ENABLE_OPENMP="${RECLU_ENABLE_OPENMP}" \
    -DRECLU_BUILD_TESTS=OFF \
    -DRECLU_BUILD_EXAMPLES=OFF \
    -DRECLU_BUILD_BENCHMARKS=OFF
cmake --build "${RECLU_BUILD}" -j "${JOBS}"

# 3. Build Reference-LAPACK double-precision BLAS, LAPACK, TMGLIB, and xlintstd.
echo "==> Building Reference-LAPACK v${LAPACK_VERSION} xlintstd..."
cmake -S "${LAPACK_SRC}" -B "${LAPACK_BUILD}" \
    "${CMAKE_GEN_ARGS[@]}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_Fortran_COMPILER="${FC}" \
    -DBUILD_SINGLE=OFF \
    -DBUILD_DOUBLE=ON \
    -DBUILD_COMPLEX=OFF \
    -DBUILD_COMPLEX16=OFF \
    -DBUILD_INDEX64_EXT_API=OFF \
    -DBUILD_TESTING=ON
cmake --build "${LAPACK_BUILD}" --target xlintstd -j "${JOBS}"

# 4. Link xlintstd_reclu with libreclu.a ahead of liblapack.a.
EXTRA_LIBS=()
if [[ "${CXX}" == *clang* ]] && [[ "${OS}" == "Darwin" ]]; then
    EXTRA_LIBS+=(-lc++)
else
    EXTRA_LIBS+=(-lstdc++)
fi

if [[ "${RECLU_ENABLE_OPENMP}" == "ON" ]]; then
    if [[ "${OS}" == "Darwin" ]] && [[ -f /opt/homebrew/opt/libomp/lib/libomp.dylib ]]; then
        EXTRA_LIBS+=(/opt/homebrew/opt/libomp/lib/libomp.dylib)
    elif [[ "${OS}" == "Darwin" ]] && [[ -f /usr/local/opt/libomp/lib/libomp.dylib ]]; then
        EXTRA_LIBS+=(/usr/local/opt/libomp/lib/libomp.dylib)
    else
        EXTRA_LIBS+=(-fopenmp)
    fi
fi

if [[ "${OS}" == "Darwin" ]]; then
    MAP_FLAG="-Wl,-map,${MAP}"
else
    MAP_FLAG="-Wl,-Map=${MAP}"
fi

echo "==> Linking xlintstd_reclu with libreclu.a ahead of liblapack.a..."
"${FC}" -O2 -o "${BIN}" \
    "${LAPACK_BUILD}"/TESTING/LIN/CMakeFiles/xlintstd.dir/*.o \
    "${LAPACK_BUILD}/lib/libtmglib.a" \
    "${RECLU_BUILD}/src/libreclu.a" \
    "${LAPACK_BUILD}/lib/liblapack.a" \
    "${LAPACK_BUILD}/lib/libblas.a" \
    "${EXTRA_LIBS[@]}" \
    "${MAP_FLAG}"

# 5. Verify symbol injection via the linker map.
echo "==> Verifying symbol injection..."
for obj in reclu_dgetf2.F90.o reclu_dgetrf.F90.o reclu_dgetrs.F90.o; do
    if ! grep -q "${obj}" "${MAP}"; then
        echo "ERROR: Expected ${obj} from libreclu.a to be linked, but it was not found in ${MAP}" >&2
        exit 1
    fi
done
for ref_obj in dgetf2.f.o dgetrf.f.o dgetrs.f.o; do
    if grep -q "${ref_obj}" "${MAP}"; then
        echo "ERROR: Reference LAPACK ${ref_obj} was linked instead of reclu!" >&2
        exit 1
    fi
done
echo "    Confirmed: dgetf2, dgetrf, and dgetrs resolved from libreclu.a (reference objects not linked)."

check_output() {
    local label="$1"
    local outfile="$2"
    if ! grep -q "End of tests" "${outfile}"; then
        echo "ERROR: ${label} did not finish ('End of tests' missing in ${outfile})" >&2
        exit 1
    fi
    local bad
    bad="$(grep -iE 'failed|illegal|\*\*\* ' "${outfile}" || true)"
    if [[ -n "${bad}" ]]; then
        echo "ERROR: ${label} reported failures:" >&2
        echo "${bad}" >&2
        exit 1
    fi
}

# 6. Run the full unmodified upstream TESTING/dtest.in.
echo "==> Running full upstream TESTING/dtest.in..."
OUT_FULL="${WORK_DIR}/dtest_reclu.out"
"${BIN}" < "${LAPACK_SRC}/TESTING/dtest.in" > "${OUT_FULL}"
check_output "upstream dtest.in" "${OUT_FULL}"
grep -E "DGE|End of tests|Total time" "${OUT_FULL}"

# 7. Run an extended DGE sweep up to NMAX=132, MAXRHS=16 (exercises recursive
#    reclu_rlu for n > 72 and every reclu_dgetrs SIMD strip width 1,2,4,8 +
#    odd remainders + BLAS DTRSM dispatch for n*nrhs >= 1536).
EXT_IN="${WORK_DIR}/dtest_dge_large.in"
OUT_EXT="${WORK_DIR}/dtest_dge_large.out"
cat > "${EXT_IN}" << 'EOF'
Data file for extended DOUBLE PRECISION DGE tests (up to NMAX=132, MAXRHS=16)
12                     Number of values of M
0 1 2 3 5 10 50 72 73 100 128 132
12                     Number of values of N
0 1 2 3 5 10 50 72 73 100 128 132
8                      Number of values of NRHS
1 2 3 4 7 8 15 16
2                      Number of values of NB
1 20
1 1
2                      Number of values of RANK
30 90
30.0                   Threshold value of test ratio
T                      Put T to test the LAPACK routines
T                      Put T to test the driver routines
T                      Put T to test the error exits
DGE   11               List types on next line if 0 < NTYPES < 11
EOF

echo "==> Running extended DGE sweep (M,N <= 132, NRHS = 1,2,3,4,7,8,15,16)..."
"${BIN}" < "${EXT_IN}" > "${OUT_EXT}"
check_output "extended DGE sweep (full reclu workflow)" "${OUT_EXT}"
grep -E "DGE|End of tests|Total time" "${OUT_EXT}"

# 8. Cross-library interoperability test: Reference-LAPACK DGETRF + reclu DGETRS.
#    Places reclu_dgetrs.F90.o before liblapack.a and libreclu.a after liblapack.a,
#    so reference DGETRF/DGETF2 factor the matrices and reclu DGETRS solves them.
BIN_TRS="${WORK_DIR}/xlintstd_reclu_dgetrs"
MAP_TRS="${WORK_DIR}/xlintstd_reclu_dgetrs.map"
if [[ "${OS}" == "Darwin" ]]; then
    MAP_TRS_FLAG="-Wl,-map,${MAP_TRS}"
else
    MAP_TRS_FLAG="-Wl,-Map=${MAP_TRS}"
fi

echo "==> Linking xlintstd_reclu_dgetrs (Reference DGETRF + reclu DGETRS interop)..."
"${FC}" -O2 -o "${BIN_TRS}" \
    "${LAPACK_BUILD}"/TESTING/LIN/CMakeFiles/xlintstd.dir/*.o \
    "${LAPACK_BUILD}/lib/libtmglib.a" \
    "${RECLU_BUILD}/src/CMakeFiles/reclu.dir/fortran/reclu_dgetrs.F90.o" \
    "${LAPACK_BUILD}/lib/liblapack.a" \
    "${RECLU_BUILD}/src/libreclu.a" \
    "${LAPACK_BUILD}/lib/libblas.a" \
    "${EXTRA_LIBS[@]}" \
    "${MAP_TRS_FLAG}"

if ! grep -q "reclu_dgetrs.F90.o" "${MAP_TRS}" || grep -q "dgetrs.f.o" "${MAP_TRS}"; then
    echo "ERROR: Expected reclu_dgetrs.F90.o (and not reference dgetrs.f.o) in ${MAP_TRS}" >&2
    exit 1
fi
if ! grep -q "dgetrf.f.o" "${MAP_TRS}" || grep -q "reclu_dgetrf.F90.o" "${MAP_TRS}"; then
    echo "ERROR: Expected reference dgetrf.f.o (and not reclu_dgetrf.F90.o) in ${MAP_TRS}" >&2
    exit 1
fi
echo "    Confirmed: reference DGETRF + reclu DGETRS linked cleanly."

OUT_TRS="${WORK_DIR}/dtest_dge_reclu_dgetrs_interop.out"
echo "==> Running extended DGE sweep (Reference DGETRF + reclu DGETRS)..."
"${BIN_TRS}" < "${EXT_IN}" > "${OUT_TRS}"
check_output "Reference DGETRF + reclu DGETRS interop" "${OUT_TRS}"
grep -E "DGE|End of tests|Total time" "${OUT_TRS}"

# 9. Large-matrix DGE sweep (M, N in {257, 300, 520}, NRHS in {1, 7}):
#    Upstream dchkaa.F hardcodes NMAX=132, which stays below reclu's OpenMP
#    lookahead threshold (kOmpMinN=256), dgetrs heap-workspace boundary (256),
#    and large-column AVX2 pivot scan (n >= 512). Copy only dchkaa.F into
#    WORK_DIR with NMAX=520 so the cached LAPACK source/build stays untouched.
DCHKAA_SRC="${LAPACK_SRC}/TESTING/LIN/dchkaa.F"
if [[ ! -f "${DCHKAA_SRC}" ]]; then
    DCHKAA_SRC="${LAPACK_SRC}/TESTING/LIN/dchkaa.f"
fi
DCHKAA_BIG_SRC="${WORK_DIR}/dchkaa_big.F"
DCHKAA_BIG_OBJ="${WORK_DIR}/dchkaa_big.o"
BIN_BIG="${WORK_DIR}/xlintstd_reclu_big"
MAP_BIG="${WORK_DIR}/xlintstd_reclu_big.map"
if [[ "${OS}" == "Darwin" ]]; then
    MAP_BIG_FLAG="-Wl,-map,${MAP_BIG}"
else
    MAP_BIG_FLAG="-Wl,-Map=${MAP_BIG}"
fi

sed -E 's/PARAMETER[[:space:]]*\([[:space:]]*NMAX[[:space:]]*=[[:space:]]*132[[:space:]]*\)/PARAMETER          ( NMAX = 520 )/' \
    "${DCHKAA_SRC}" > "${DCHKAA_BIG_SRC}"
if ! grep -q 'NMAX = 520' "${DCHKAA_BIG_SRC}"; then
    echo "ERROR: Failed to raise NMAX to 520 in ${DCHKAA_BIG_SRC}" >&2
    exit 1
fi

echo "==> Building xlintstd_reclu_big (NMAX=520 for OpenMP lookahead & large-n paths)..."
"${FC}" -O2 -c -o "${DCHKAA_BIG_OBJ}" "${DCHKAA_BIG_SRC}"

XLINTSTD_OTHER_OBJS=()
for obj in "${LAPACK_BUILD}"/TESTING/LIN/CMakeFiles/xlintstd.dir/*.o; do
    case "$(basename "${obj}")" in
        dchkaa.F.o|dchkaa.f.o) continue ;;
        *) XLINTSTD_OTHER_OBJS+=("${obj}") ;;
    esac
done

"${FC}" -O2 -o "${BIN_BIG}" \
    "${DCHKAA_BIG_OBJ}" \
    "${XLINTSTD_OTHER_OBJS[@]}" \
    "${LAPACK_BUILD}/lib/libtmglib.a" \
    "${RECLU_BUILD}/src/libreclu.a" \
    "${LAPACK_BUILD}/lib/liblapack.a" \
    "${LAPACK_BUILD}/lib/libblas.a" \
    "${EXTRA_LIBS[@]}" \
    "${MAP_BIG_FLAG}"

for obj in reclu_dgetf2.F90.o reclu_dgetrf.F90.o reclu_dgetrs.F90.o; do
    if ! grep -q "${obj}" "${MAP_BIG}"; then
        echo "ERROR: Expected ${obj} from libreclu.a in ${MAP_BIG}" >&2
        exit 1
    fi
done
for ref_obj in dgetf2.f.o dgetrf.f.o dgetrs.f.o; do
    if grep -q "${ref_obj}" "${MAP_BIG}"; then
        echo "ERROR: Reference LAPACK ${ref_obj} was linked into xlintstd_reclu_big!" >&2
        exit 1
    fi
done

BIG_IN="${WORK_DIR}/dtest_dge_big.in"
OUT_BIG="${WORK_DIR}/dtest_dge_big.out"
cat > "${BIG_IN}" << 'EOF'
Data file for large DOUBLE PRECISION DGE tests (M,N in {257,300,520}, NRHS={1,7})
3                      Number of values of M
257 300 520
3                      Number of values of N
257 300 520
2                      Number of values of NRHS
1 7
1                      Number of values of NB
64
1
1                      Number of values of RANK
60
30.0                   Threshold value of test ratio
T                      Put T to test the LAPACK routines
T                      Put T to test the driver routines
F                      Put T to test the error exits
DGE   11               List types on next line if 0 < NTYPES < 11
EOF

echo "==> Running large DGE sweep (M,N in {257, 300, 520}, NRHS = 1, 7)..."
"${BIN_BIG}" < "${BIG_IN}" > "${OUT_BIG}"
check_output "large DGE sweep (M,N up to 520)" "${OUT_BIG}"
grep -E "DGE|End of tests|Total time" "${OUT_BIG}"

echo "==> ALL UPSTREAM LAPACK xlintstd TESTS PASSED!"
