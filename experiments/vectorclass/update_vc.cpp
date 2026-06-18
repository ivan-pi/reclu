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

namespace {

// Update one block of NB adjacent trailing columns:
//
//     y(i, jj) -= a(jj) * x(i)   for i in 0..len-1, jj in 0..NB-1
//
// where column jj is laid out at stride `ldy` (a[jj*ldy], y[i + jj*ldy]). NB is
// a compile-time constant, so the inner column loops unroll and the NB broadcast
// multipliers stay in registers — NB independent fnmadd chains per loaded xv.
//
// The hot loop runs full-width vector chunks; the ragged row tail (len not a
// multiple of the vector width) is handled once, either with VCL's masked
// partial load/store (vec_rem) or a plain scalar loop.
template<typename VC, int NB, bool vec_rem>
void axpy_block(
        const double *__restrict a, // a[jj*ldy]      = multiplier for column jj
        const double *__restrict x, // x[i]           = pivot-column entry, stride 1
        double *__restrict y,       // y[i + jj*ldy]  = trailing element (i, jj)
        int ldy,
        std::size_t len)
{
    constexpr std::size_t W = VC::size();

    VC av[NB];
    for (int jj = 0; jj < NB; jj++) {
        av[jj] = a[jj*ldy];
    }

    std::size_t i = 0;
    for (; i + W <= len; i += W) {
        VC xv;
        xv.load(&x[i]);
        for (int jj = 0; jj < NB; jj++) {
            double *yj = &y[i + jj*ldy];
            VC yv;
            yv.load(yj);
            yv -= av[jj] * xv;
            yv.store(yj);
        }
    }

    const std::size_t rem = len - i;
    if (rem == 0) {
        return;
    }

    if constexpr (vec_rem) {
        const int n = static_cast<int>(rem);
        VC xv;
        xv.load_partial(n, &x[i]);
        for (int jj = 0; jj < NB; jj++) {
            double *yj = &y[i + jj*ldy];
            VC yv;
            yv.load_partial(n, yj);
            yv -= av[jj] * xv;
            yv.store_partial(n, yj);
        }
    } else {
        for (int jj = 0; jj < NB; jj++) {
            for (std::size_t ii = i; ii < len; ii++) {
                y[ii + jj*ldy] -= a[jj*ldy] * x[ii];
            }
        }
    }
}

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
//
// The JBS-wide sweep and the leftover columns are the same operation at two
// block widths, so both reuse axpy_block: JBS for the bulk, then 1 per column
// for the tail (which completes the original kernel's FIXME, making the result
// correct for any column count rather than only multiples of JBS).
template<typename VC, int JBS, bool vec_rem = true>
void dymax_vc(
        int k,
        int nn,
        const double *__restrict a,
        const double *__restrict x,
        double *__restrict y,
        int ldy,
        std::size_t len)
{
    int j = k + 1;
    for (; j + JBS <= nn; j += JBS) {
        axpy_block<VC, JBS, vec_rem>(a + j*ldy, x, y + j*ldy, ldy, len);
    }
    for (; j < nn; j++) {
        axpy_block<VC, 1, vec_rem>(a + j*ldy, x, y + j*ldy, ldy, len);
    }
}

} // namespace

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

    const double *a = &A[k];               // pivot row    A(k, .),     stride lda
    const double *x = &A[(k + 1) + k*lda]; // pivot column A(k+1.., k), stride 1
    double       *y = &A[k + 1];           // trailing base A(k+1, .),  stride lda

    const std::size_t len = static_cast<std::size_t>(m - k - 1);

    dymax_vc<RECLU_VCL_VEC, RECLU_VCL_JBS>(k, n, a, x, y, lda, len);
}
