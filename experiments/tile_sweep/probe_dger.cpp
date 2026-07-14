// Single-tile compile probe for the DGER register-pressure sweep.
//
// Instantiates the shipped register-tiled rank-1 update kernel at one tile
// size, chosen at compile time via -DRECLU_PROBE_RB / -DRECLU_PROBE_JBS, and
// exposes it as a lone external symbol so nothing else clutters the assembly.
// `sweep_registers.sh` compiles this once per (RB, JBS), disassembles it, and
// runs `analyze_asm.py` on the result to read off the live-register count and
// any spills for that tile.
//
// This calls dger_kernel<RB, JBS> -- the real dispatch in src/dger.hpp -- so
// the probe measures the production code path, not a reimplementation. The ISA
// is whatever the compiler targets: NEON on AArch64 (dger_neon_kernel, the
// subject of the Apple-guide analysis), AVX2 on x86-64, scalar otherwise.
//
//   RB   rows per pass (multiple of the vector width: 2 for NEON, 4 for AVX2)
//   JBS  trailing columns jammed per pass
//
// Build (cross to AArch64 from an x86 host, as the sweep does by default):
//   clang --target=aarch64-linux-gnu --sysroot=/usr/aarch64-linux-gnu \
//         -O3 -march=armv8-a -std=c++17 -I<repo>/src \
//         -DRECLU_PROBE_RB=8 -DRECLU_PROBE_JBS=4 -S probe_dger.cpp -o probe.s

#include "dger.hpp"

#ifndef RECLU_PROBE_RB
#define RECLU_PROBE_RB 8
#endif
#ifndef RECLU_PROBE_JBS
#define RECLU_PROBE_JBS 4
#endif

// __restrict__ mirrors the production call site (src/dger.cpp): the kernel
// relies on x, y and A not aliasing, and that assumption changes register
// allocation, so the probe must carry it too.
extern "C" void probe(int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    dger_kernel<RECLU_PROBE_RB, RECLU_PROBE_JBS>(m, n, x, y, incy, A, lda);
}
