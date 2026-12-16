#ifndef RECLU_LU_KERNELS_HPP
#define RECLU_LU_KERNELS_HPP

// Architecture-opaque inline dispatch for all LU factorization micro-kernels
// (pivot search, rank-1 DGER, rank-4 DGER4, fused update+pivot, and LTRI).

#include "kernels_common.hpp"
#include "kernels_scalar.hpp"

#if defined(RECLU_ISA_NEON)
#  include "lu_neon.hpp"
#elif defined(RECLU_ISA_AVX2)
#  include "lu_avx2.hpp"
#endif

inline int32_t find_pivot_inline(const double * RECLU_RESTRICT a, int32_t n) {
#if defined(RECLU_ISA_NEON)
    return find_pivot_neon(a, n);
#elif defined(RECLU_ISA_AVX2)
    return find_pivot_avx2(a, n);
#else
    return find_pivot_scalar(a, n);
#endif
}

template<int RB, int JBS>
inline void dger_kernel(int m, int n,
    const double * RECLU_RESTRICT x,
    const double * RECLU_RESTRICT y, std::ptrdiff_t incy,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda)
{
#if defined(RECLU_ISA_NEON)
    dger_neon_kernel<RB, JBS>(m, n, x, y, incy, A, lda);
#elif defined(RECLU_ISA_AVX2)
    dger_avx2_kernel<RB, JBS>(m, n, x, y, incy, A, lda);
#else
    dger_fallback_kernel(m, n, x, y, incy, A, lda);
#endif
}

inline void dger4_kernel(int m, int n,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT U, std::ptrdiff_t ldu,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda)
{
#if defined(RECLU_ISA_NEON)
    dger4_neon_kernel(m, n, L, ldl, U, ldu, A, lda);
#elif defined(RECLU_ISA_AVX2)
    dger4_avx2_kernel(m, n, L, ldl, U, ldu, A, lda);
#else
    dger4_scalar_kernel(m, n, L, ldl, U, ldu, A, lda);
#endif
}

inline int dger4_first_strip_pivot_kernel(int m, int n,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT U, std::ptrdiff_t ldu,
    double * RECLU_RESTRICT A, std::ptrdiff_t lda,
    int * RECLU_RESTRICT kp_out)
{
#if defined(RECLU_ISA_NEON)
    return dger4_first_strip_pivot_neon(m, n, L, ldl, U, ldu, A, lda, kp_out);
#elif defined(RECLU_ISA_AVX2)
    return dger4_first_strip_pivot_avx2(m, n, L, ldl, U, ldu, A, lda, kp_out);
#else
    return dger4_first_strip_pivot_scalar(m, n, L, ldl, U, ldu, A, lda, kp_out);
#endif
}

template<int K>
inline int update_col_and_find_pivot(int len,
    double * RECLU_RESTRICT col,
    const double * RECLU_RESTRICT L, std::ptrdiff_t ldl,
    const double * RECLU_RESTRICT u)
{
#if defined(RECLU_ISA_NEON)
    return update_col_and_find_pivot_neon<K>(len, col, L, ldl, u);
#elif defined(RECLU_ISA_AVX2)
    return update_col_and_find_pivot_avx2<K>(len, col, L, ldl, u);
#else
    return update_col_and_find_pivot_scalar<K>(len, col, L, ldl, u);
#endif
}

inline void ltri_small_panel_inline(int jb, int nrhs,
    const double * RECLU_RESTRICT L, std::ptrdiff_t lda,
    double * RECLU_RESTRICT U, std::ptrdiff_t ldb)
{
#if defined(RECLU_ISA_NEON)
    ltri_small_panel_neon(jb, nrhs, L, lda, U, ldb);
#elif defined(RECLU_ISA_AVX2)
    ltri_small_panel_avx2(jb, nrhs, L, lda, U, ldb);
#else
    ltri_small_panel_scalar(jb, nrhs, L, lda, U, ldb);
#endif
}

inline void ltri_base_inline(int t, int r,
    const double * RECLU_RESTRICT A, std::ptrdiff_t lda,
    double * RECLU_RESTRICT B, std::ptrdiff_t ldb)
{
#if defined(RECLU_ISA_NEON)
    ltri_base_neon(t, r, A, lda, B, ldb);
#elif defined(RECLU_ISA_AVX2)
    ltri_base_avx2(t, r, A, lda, B, ldb);
#else
    ltri_base_scalar(t, r, A, lda, B, ldb);
#endif
}

#endif // RECLU_LU_KERNELS_HPP
