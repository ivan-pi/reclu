#ifndef RECLU_KERNELS_COMMON_HPP
#define RECLU_KERNELS_COMMON_HPP

// Common compile-time ISA detection, compiler hint macros, and shared
// strip-dispatch utilities for all C++ micro-kernels in src/kernels/.

#if defined(__ARM_NEON) && defined(__aarch64__)
#  define RECLU_ISA_NEON 1
#elif defined(__AVX2__) && defined(__FMA__)
#  define RECLU_ISA_AVX2 1
#else
#  define RECLU_ISA_SCALAR 1
#endif

// Full-unroll hint for small compile-time-bounded register-tile loops.
// "#pragma GCC unroll N" is honored by both GCC and Clang; N must be a literal.
#ifndef RECLU_FULL_UNROLL
#  if defined(__GNUC__) || defined(__clang__)
#    define RECLU_FULL_UNROLL _Pragma("GCC unroll 16")
#  else
#    define RECLU_FULL_UNROLL
#  endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define RECLU_LIKELY(x)       __builtin_expect(!!(x), 1)
#  define RECLU_UNLIKELY(x)     __builtin_expect(!!(x), 0)
#  define RECLU_RESTRICT        __restrict__
#  define RECLU_ALWAYS_INLINE   __attribute__((always_inline)) inline
#  define RECLU_NOINLINE        __attribute__((noinline))
#else
#  define RECLU_LIKELY(x)       (x)
#  define RECLU_UNLIKELY(x)     (x)
#  define RECLU_RESTRICT
#  define RECLU_ALWAYS_INLINE   inline
#  define RECLU_NOINLINE
#endif

// Prevent LLVM/icpx from auto-unrolling register-saturated SIMD loops and
// spilling vector accumulators to the stack.
#if defined(__clang__)
#  define RECLU_NO_UNROLL       _Pragma("clang loop unroll(disable)")
#else
#  define RECLU_NO_UNROLL
#endif

#include <cstddef>

// Compile-time strip width tag and 4 -> 2 -> 1 column-strip dispatcher shared
// across NEON and AVX2 rank-4 and LTRI micro-kernels. Marked always_inline so
// Clang/GCC never outline the lambda with a stack capture struct.
template <int W>
struct RecluStripW { static constexpr int value = W; };

template <typename Fn>
RECLU_ALWAYS_INLINE void for_each_strip_421(int n, Fn &&fn) {
    int j = 0;
    for (; j + 4 <= n; j += 4) fn(RecluStripW<4>{}, j);
    if (j + 2 <= n) { fn(RecluStripW<2>{}, j); j += 2; }
    if (j < n)      { fn(RecluStripW<1>{}, j); }
}

#endif // RECLU_KERNELS_COMMON_HPP
