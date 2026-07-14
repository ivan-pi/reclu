// Single-width compile probe for the IDAMAX unroll-factor sweep.
//
// Instantiates idamax_nway<NW> (see probe_idamax.hpp) at one unroll width,
// chosen at compile time via -DRECLU_PROBE_NW, as a lone external symbol.
// `sweep_registers.sh` compiles this once per NW, disassembles it, and runs
// `analyze_asm.py` to read off the live-register count and spills -- reproducing
// the "unroll 4 vs 5 vs 6 ..." table.
//
// NEON-only: on a non-AArch64 target idamax_nway is not defined, so the probe
// compiles to an empty symbol and the sweep records the width as skipped.
//
// Build (cross to AArch64 from an x86 host, as the sweep does by default):
//   clang --target=aarch64-linux-gnu --sysroot=/usr/aarch64-linux-gnu \
//         -O3 -march=armv8-a -std=c++17 \
//         -DRECLU_PROBE_NW=4 -S probe_idamax.cpp -o probe.s

#include "probe_idamax.hpp"

#ifndef RECLU_PROBE_NW
#define RECLU_PROBE_NW 4
#endif

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <cstdint>
extern "C" int32_t probe(const double* a, int32_t n)
{
    return idamax_nway<RECLU_PROBE_NW>(a, n);
}
#endif
