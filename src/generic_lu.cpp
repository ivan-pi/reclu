#include "reclu.h"

#include <cmath>
#include <limits>

#ifdef RECLU_USE_DGER_C
/* Rank-1 trailing-submatrix update, exported with C linkage from src/dger.cpp
 * (which selects the AVX2/NEON/scalar kernel and tile internally). It is a
 * stable in-tree ABI symbol rather than part of the public header, so -- like
 * update_ispc below -- it is forward-declared here instead of being included
 * from a kernel header. Going through this symbol keeps the architecture choice
 * in one place. */
extern "C" void dger_c(int m, int n,
    const double *x, const double *y, int incy, double *A, int lda);
#endif

#ifdef RECLU_USE_ISPC
/* Experimental ISPC trailing-update kernels. `export` functions compile with C
 * linkage, so the prototypes are declared here directly rather than pulling in
 * the ispc-generated headers. Two kernels are available; RECLU_ISPC_TILED (set
 * by the RECLU_ISPC_KERNEL=foreach_tiled CMake option) selects which one drives
 * update_trailing below -- both expose the same dger_c-shaped ABI.
 *   dger_ispc        foreach over a hand-tiled JBS-column strip
 *                    (experiments/ispc/update_ispc.ispc)
 *   dger_ispc_tiled  foreach_tiled over the full 2D domain
 *                    (experiments/ispc/update_ispc_tiled.ispc) */
extern "C" void dger_ispc(int m, int n,
    const double *x, const double *y, int incy, double *A, int lda);
#ifdef RECLU_ISPC_TILED
extern "C" void dger_ispc_tiled(int m, int n,
    const double *x, const double *y, int incy, double *A, int lda);
#define RECLU_ISPC_DGER dger_ispc_tiled
#else
#define RECLU_ISPC_DGER dger_ispc
#endif
#endif

#ifdef RECLU_USE_VECTORCLASS
/* Experimental VCL (Agner Fog's vector class library) trailing-update kernel
 * (experiments/vectorclass/update_vc.cpp). Declared with C linkage so this
 * translation unit need not include <vectorclass.h>. x86-64 only. */
extern "C" void update_vc(int m, int n, double *A, int lda, int k);
#endif

namespace {

/* Lightweight, non-owning view of a column-major matrix: storage, leading
 * dimension, and the logical row/column extents. Cheap to pass by value;
 * all accessors are inline, so A(i, j) compiles to the same address
 * arithmetic the old `ida` macro produced. */
struct MatrixView {
    double *data;
    int lda;   /* leading dimension (column stride) */
    int rows;  /* number of rows    (m) */
    int cols;  /* number of columns (n) */

    /* Column-major element access. The method is const (the view does not
     * change) but yields a mutable reference into the underlying storage. */
    double &operator()(int i, int j) const { return data[i + j * lda]; }

    /* Base pointer of column j (unit stride down the rows). Used to obtain
     * __restrict locals for the vectorized inner loops. */
    double *col(int j) const { return data + j * lda; }
};

/* Index (0-based) of the largest magnitude entry in column k, searched over
 * rows k..rows-1 (the sub-diagonal block including the diagonal). */
inline int find_pivot_row(const MatrixView A, int k) {

    const int m = A.rows;
    int kp = k;
    double pmax = std::fabs(A(k, k));

    for (int i = k + 1; i < m; i++) {
        const double aik = std::fabs(A(i, k));
        if (aik > pmax) {
            pmax = aik;
            kp = i;
        }
    }
    return kp;
}

/* Swap rows k and kp across all columns. */
inline void swap_rows(const MatrixView A, int k, int kp) {

    const int n = A.cols;
    for (int j = 0; j < n; j++) {
        const double tmp = A(k, j);
        A(k, j) = A(kp, j);
        A(kp, j) = tmp;
    }
}

/* Compute the multipliers in the sub-diagonal of column k (rows k+1..rows-1).
 * Akk is the (already pivoted) diagonal element. For pivots at or above the
 * safe minimum we multiply by the reciprocal; for tiny/denormal pivots we
 * divide directly, to avoid overflow (matches LAPACK DGETF2). */
inline void scale_column(const MatrixView A, int k, double Akk) {

    const int m = A.rows;
    double *__restrict colk = A.col(k);

    /* Smallest safe number such that 1/sfmin does not overflow
     * (compile-time constant; LAPACK computes this via DLAMCH('S')). */
    constexpr double sfmin = std::numeric_limits<double>::min();

    if (std::fabs(Akk) >= sfmin) {
        const double Akkinv = 1.0 / Akk;
        #pragma omp simd
        for (int i = k + 1; i < m; i++) {
            colk[i] *= Akkinv;
        }
    } else {
        #pragma omp simd
        for (int i = k + 1; i < m; i++) {
            colk[i] /= Akk;
        }
    }
}

/* Rank-1 update of the trailing submatrix:
 *     A(i,j) -= A(i,k) * A(k,j)   for i,j in k+1..rows-1, k+1..cols-1.
 *
 * The default is the portable scalar baseline below (one #pragma omp simd
 * column loop per trailing column); enabling RECLU_USE_DGER_C routes it through
 * the stable dger_c kernel instead, and RECLU_USE_ISPC / RECLU_USE_VECTORCLASS
 * select the experimental kernels. With all of those off, no SIMD-intrinsic
 * path is compiled in. The pivot column is read once and reused across the
 * trailing columns. */
inline void update_trailing(const MatrixView A, int k) {

#if defined(RECLU_USE_ISPC)
    /* Experimental path: delegate the rank-1 update to the selected ISPC kernel
     * (RECLU_ISPC_DGER -- dger_ispc or dger_ispc_tiled) via its dger_c-shaped
     * symbol, which performs the identical
     *     A(k+1:, k+1:) -= A(k+1:, k) * A(k, k+1:).
     * Same operands as the dger_c branch below: the pivot column is contiguous
     * (incx = 1) and the pivot row is read in place with incy = lda. */
    RECLU_ISPC_DGER(A.rows - k - 1, A.cols - k - 1,
        &A(k + 1, k), &A(k, k + 1), A.lda, &A(k + 1, k + 1), A.lda);
#elif defined(RECLU_USE_VECTORCLASS)
    /* Experimental path: delegate the rank-1 update to the VCL kernel, which
     * performs the identical A(i,j) -= A(i,k)*A(k,j) over the trailing block. */
    update_vc(A.rows, A.cols, A.data, A.lda, k);
#elif defined(RECLU_USE_DGER_C)
    /* Rank-1 update of the trailing block via the stable dger_c symbol, which
     * picks the AVX2/NEON/scalar kernel internally:
     *     A(k+1:, k+1:) -= A(k+1:, k) * A(k, k+1:).
     * The pivot column is contiguous (incx = 1) and the pivot row is read in
     * place with incy = lda, so no operand is copied. */
    dger_c(A.rows - k - 1, A.cols - k - 1,
        &A(k + 1, k), &A(k, k + 1), A.lda, &A(k + 1, k + 1), A.lda);
#else
    /* Scalar baseline: the pivot column is read once; each trailing column is a
     * contiguous stride-1 loop. Columns j > k never alias column k, so __restrict
     * is safe and the inner loop vectorizes under #pragma omp simd. */
    const int m = A.rows;
    const int n = A.cols;
    const double *__restrict pivcol = A.col(k);

    for (int j = k + 1; j < n; j++) {
        const double akj = A(k, j);
        double *__restrict colj = A.col(j);
        #pragma omp simd
        for (int i = k + 1; i < m; i++) {
            colj[i] -= pivcol[i] * akj;
        }
    }
#endif
}

} /* namespace */

/* The C language linkage (extern "C") is inherited from the declaration in
 * reclu.h, which is included above; it need not be repeated here. */
void reclu_lu(int m, int n, double *Aptr, int lda, int *ipiv, int *info) {

    /* Test the input parameters (argument positions match the reference:
     * m, n, A, lda -> a bad value sets info to the negated position). */
    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (m < 1 ? 1 : m)) {
        *info = -4;
    }
    if (*info != 0) {
        return;
    }

    /* Quick return if possible. */
    if (m == 0 || n == 0) {
        return;
    }

    const MatrixView A{Aptr, lda, m, n};
    const int minmn = m < n ? m : n;

    for (int k = 0; k < minmn; k++) {

        /* Find pivot and record it (Fortran 1-based indexing). */
        const int kp = find_pivot_row(A, k);
        ipiv[k] = kp + 1;

        /* Pivot value (read before the swap; afterwards it sits at (k,k)). */
        const double Akk = A(kp, k);

        if (Akk != 0.0) {

            if (kp != k) {
                swap_rows(A, k, kp);
            }

            if (k < m - 1) {
                scale_column(A, k, Akk);
            }

        } else if (*info == 0) {
            /* Singular U: record the first zero pivot (Fortran 1-based). */
            *info = k + 1;
        }

        if (k < minmn - 1) {
            update_trailing(A, k);
        }
    }
}
