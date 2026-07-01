#ifndef RECLU_DGER_HPP
#define RECLU_DGER_HPP

// Architecture-opaque dispatch for the register-tiled rank-1 update (DGER)
// micro-kernel. The ISA choice is confined here so callers stay architecture-
// agnostic. Exactly one implementation is compiled per target, and each keeps an
// ISA-specific name so a profile shows which path is running:
//
//   __ARM_NEON        -> dger_neon.hpp     : dger_neon_kernel     (2 doubles/vec)
//   __AVX2__ && __FMA__ -> dger_avx2.hpp   : dger_avx2_kernel     (4 doubles/vec)
//   otherwise         -> dger_fallback_kernel (plain nested loop, below)
//
// dger_kernel<RB, JBS> forwards to whichever of the three is live. Consumers --
// src/dger.cpp (the C ABI dger_c) and benchmarks/bench_kernels.cpp -- call it
// without naming an instruction set.

#if defined(__ARM_NEON)
#include "dger_neon.hpp"
#elif defined(__AVX2__) && defined(__FMA__)
#include "dger_avx2.hpp"
#endif

// Plain double-nested column-major loop -- the scalar reference, used when no
// SIMD path is compiled in. Kept here (not duplicated inside each SIMD header)
// so exactly one scalar implementation exists, and named so it is visible in a
// profile (with -g the profiler resolves it even when inlined). The tile
// parameters are meaningless for a scalar loop, so it is not templated on them.
inline void dger_fallback_kernel(int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
    for (int j = 0; j < n; j++) {
        const double yj = y[j * incy];
        double * __restrict__ c = &A[j * lda];
        for (int i = 0; i < m; i++)
            c[i] -= x[i] * yj;
    }
}

// Dispatch to the kernel compiled for this target. Thin, so it inlines away; the
// leaf (dger_neon_kernel / dger_avx2_kernel / dger_fallback_kernel) is what a
// profile attributes time to -- resolved from -g debug info even when the leaf is
// itself inlined into dger_c.
template<int RB, int JBS>
inline void dger_kernel(int m, int n,
    const double * __restrict__ x,
    const double * __restrict__ y, int incy,
    double * __restrict__ A, int lda)
{
#if defined(__ARM_NEON)
    dger_neon_kernel<RB, JBS>(m, n, x, y, incy, A, lda);
#elif defined(__AVX2__) && defined(__FMA__)
    dger_avx2_kernel<RB, JBS, /*vec_rem=*/true>(m, n, x, y, incy, A, lda);
#else
    dger_fallback_kernel(m, n, x, y, incy, A, lda);
#endif
}

#endif // RECLU_DGER_HPP
