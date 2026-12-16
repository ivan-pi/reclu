#ifndef RECLU_ISA_HPP
#define RECLU_ISA_HPP

// Centralized compile-time ISA detection and compiler hint macros for all
// C++ SIMD micro-kernels in src/kernels/.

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
#  define RECLU_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define RECLU_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  define RECLU_RESTRICT    __restrict__
#  define RECLU_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#  define RECLU_LIKELY(x)   (x)
#  define RECLU_UNLIKELY(x) (x)
#  define RECLU_RESTRICT
#  define RECLU_ALWAYS_INLINE inline
#endif

#endif // RECLU_ISA_HPP
