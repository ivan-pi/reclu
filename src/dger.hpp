#ifndef RECLU_DGER_HPP
#define RECLU_DGER_HPP

// Architecture-opaque dispatch for the register-tiled rank-1 update (DGER)
// micro-kernel, mirroring the find_pivot_c pattern: the ISA choice is confined
// to one #if so callers stay architecture-agnostic. Each branch pulls in a
// header that exposes the same daxpy_c / dger_kernel<MR, JBS> API:
//
//   __ARM_NEON   -> dger_neon.hpp (NEON, 2 doubles/vector)
//   otherwise    -> dger_avx2.hpp (AVX2+FMA, 4 doubles/vector; scalar fallback
//                   when AVX2/FMA are unavailable)
//
// Consumers -- src/dger.cpp (the C ABI dger_c), src/generic_lu.cpp (the C++ LU
// trailing update) and benchmarks/bench_kernels.cpp -- include this header and
// instantiate dger_kernel<MR, JBS> without naming an instruction set.

#if defined(__ARM_NEON)
#include "dger_neon.hpp"
#else
#include "dger_avx2.hpp"
#endif

#endif // RECLU_DGER_HPP
