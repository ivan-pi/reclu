// SIMD trailing-update kernel for the unblocked LU factorization, written with
// Agner Fog's Vector Class Library (VCL, https://github.com/vectorclass/version2,
// https://agner.org/optimize/#vectorclass).
//
// This is an experiment: when reclu is configured with -DRECLU_USE_VECTORCLASS=ON
// the `update_trailing` step in src/generic_lu.cpp is replaced by a call to
// `update_vc` below (see experiments/vectorclass/README.md). The numerical
// result matches the scalar C++ kernel up to FMA rounding; only the trailing
// rank-1 update is vectorized, here through VCL's portable vector types.
//
// VCL is x86-64 only (it wraps SSE2/AVX/AVX-512 intrinsics), so this kernel is
// guarded behind RECLU_USE_VECTORCLASS in CMakeLists.txt, which also enforces
// an x86-64 host.

#include <vectorclass.h>

#include <cstddef>

// Vector type used for the update. Vec4d is four doubles (AVX); Vec8d (eight
// doubles, AVX-512) is also valid. Overridable at compile time
// (-DRECLU_VCL_VEC=Vec8d). VCL emulates wider-than-native widths with multiple
// registers, so the kernel compiles for any baseline >= SSE2.
#ifndef RECLU_VCL_VEC
#define RECLU_VCL_VEC Vec4d
#endif

// Column block width: number of trailing columns updated per pass. Holding the
// pivot-column vector xv in registers and reusing it across JBS columns gives
// JBS independent fnmadd chains in flight (latency hiding) and amortizes the
// xv load and loop overhead. Overridable at compile time (-DRECLU_VCL_JBS=).
#ifndef RECLU_VCL_JBS
#define RECLU_VCL_JBS 4
#endif

// y := y - a * x   over the trailing columns, blocked JBS columns at a time.
// This is the rank-1 update of the trailing block (A22 -= x * y^T), realized
// as a blocked sweep of per-column axpy operations. It is *not* a strict BLAS
// DGER: the scalar is fixed at -1 and the signature is column-range based
// rather than the (m, n, alpha, x, incx, y, incy, A, lda) BLAS form.
//
//   k    last completed pivot index (columns k+1..nn-1 are updated)
//   nn   number of columns of the host matrix
//   a    row-k entries A(k,j), accessed with column stride ldy
//   x    pivot-column entries A(k+1.., k), unit stride
//   y    trailing block base A(k+1, 0), column stride ldy
//   ldy  leading dimension (column stride) of y and a
//   len  number of rows updated (= m - k - 1)
template<typename VC, int JBS, bool vec_rem = true>
static void dymax_vc(
        int k,
        int nn,
        const double *__restrict a,
        const double *__restrict x, // stride 1
        double *__restrict y,       // stride (ldy,1)
        int ldy,
        std::size_t len)
{
#define idy(i,j) ((i) + (j)*ldy)

    constexpr auto vec_size = VC::size();

    int j = k + 1;

    // Main blocked sweep: JBS columns per pass.
    for (; j + JBS <= nn; j += JBS) {

        std::size_t i = 0;

        // Broadcast the row-k multipliers a[(j+jj)*ldy] once per block.
        VC av[JBS];
        for (int jj = 0; jj < JBS; jj++) {
            av[jj] = a[(j+jj)*ldy];
        }

        // Process in chunks of vec_size; reuse xv across the JBS columns.
        for (; i + vec_size <= len; i += vec_size) {
            VC xv;
            xv.load(&x[i]);
            for (int jj = 0; jj < JBS; jj++) {
                VC yv;
                yv.load(&y[idy(i,j+jj)]);
                yv -= av[jj] * xv;
                yv.store(&y[idy(i,j+jj)]);
            }
        }

        if constexpr (vec_rem) {
            // Handle the row remainder with masked partial load/store.
            std::size_t rem = len - i;
            if (rem > 0) {
                VC xv;
                xv.load_partial(static_cast<int>(rem), &x[i]);
                for (int jj = 0; jj < JBS; jj++) {
                    VC yv;
                    yv.load_partial(static_cast<int>(rem), &y[idy(i,j+jj)]);
                    yv -= av[jj] * xv;
                    yv.store_partial(static_cast<int>(rem), &y[idy(i,j+jj)]);
                }
            }
        } else {
            // Handle the row remainder with a scalar loop, one column at a time.
            for (int jj = 0; jj < JBS; jj++) {
                std::size_t ii = i;
                for (; ii < len; ii++) {
                    y[idy(ii,j+jj)] -= a[(j+jj)*ldy] * x[ii];
                }
            }
        }
    }

    // Column remainder: fewer than JBS columns left -> one per-column axpy each.
    // (This completes the original kernel's FIXME so the result is correct for
    // any column count, not only multiples of JBS.)
    for (; j < nn; j++) {

        std::size_t i = 0;
        VC av = a[j*ldy];

        for (; i + vec_size <= len; i += vec_size) {
            VC xv;
            xv.load(&x[i]);
            VC yv;
            yv.load(&y[idy(i,j)]);
            yv -= av * xv;
            yv.store(&y[idy(i,j)]);
        }

        if constexpr (vec_rem) {
            std::size_t rem = len - i;
            if (rem > 0) {
                VC xv;
                xv.load_partial(static_cast<int>(rem), &x[i]);
                VC yv;
                yv.load_partial(static_cast<int>(rem), &y[idy(i,j)]);
                yv -= av * xv;
                yv.store_partial(static_cast<int>(rem), &y[idy(i,j)]);
            }
        } else {
            for (; i < len; i++) {
                y[idy(i,j)] -= a[j*ldy] * x[i];
            }
        }
    }

#undef idy
}


// Update the trailing panel of the factorization
//
// The operation performed is
//
//    A_ij -= A_ik * A_kj
//
//    for i = k+1,...,m,
//        j = k+1,...,n
//
// The matrix A is stored in column major order with leading dimension lda.
extern "C"
void update_vc(int m, int n, double *A, int lda, int k) {

#define ida(i,j) ((i) + (j)*lda)

    const double *b = &A[ida(0,k)]; // pivot column, stride 1
    const double *c = &A[ida(k,0)]; // pivot row,    stride lda

    const std::size_t len = m - k - 1;

    dymax_vc<RECLU_VCL_VEC, RECLU_VCL_JBS>(k, n, c, &b[k+1], &A[ida(k+1,0)], lda, len);

#undef ida
}
