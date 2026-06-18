#!/bin/bash
# SessionStart hook: install the build/test toolchain for reclu.
#
# reclu needs a C/C++ compiler plus GNU Fortran (gfortran). The LAPACK-dependent
# tests additionally require a BLAS + LAPACK implementation; we install OpenBLAS,
# which provides both and is auto-detected by CMake's FindBLAS/FindLAPACK.
#
# Synchronous (not async) so the toolchain is guaranteed present before the
# session begins. Idempotent and non-interactive: safe to re-run.
set -euo pipefail

# Only run in the remote Claude Code on the web environment; locally the user
# manages their own toolchain.
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

export DEBIAN_FRONTEND=noninteractive

# Use sudo only when we are not already root.
SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  SUDO="sudo"
fi

# gfortran    - GNU Fortran compiler (the C/C++ toolchain is preinstalled)
# libopenblas-dev - OpenBLAS: BLAS + LAPACK runtime/dev, registered as the
#                   system libblas.so / liblapack.so alternatives so CMake's
#                   find_package(BLAS)/find_package(LAPACK) pick it up
PACKAGES=(gfortran libopenblas-dev)

# Include the C/C++/clang packages too so the environment is self-contained even
# if the base image changes. apt-get is idempotent, so already-present packages
# are no-ops.
PACKAGES+=(gcc g++ clang cmake)

# `update` may report errors for unrelated third-party PPAs that are blocked by
# the environment's network policy; the main Ubuntu archives still refresh, so
# don't let those abort the hook. The install step below is the real gate.
$SUDO apt-get update -y || echo "warning: apt-get update reported errors (continuing)"
$SUDO apt-get install -y --no-install-recommends "${PACKAGES[@]}"

# Surface the resolved toolchain in the session log for easy debugging.
echo "reclu toolchain ready:"
gfortran --version | head -n1
gcc --version | head -n1
clang --version | head -n1
echo "OpenBLAS (libblas/liblapack alternatives):"
ls -l /usr/lib/x86_64-linux-gnu/libblas.so /usr/lib/x86_64-linux-gnu/liblapack.so 2>/dev/null || true
