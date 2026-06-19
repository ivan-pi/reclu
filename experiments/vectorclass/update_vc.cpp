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
//
// Variable names follow the BLAS DGER convention, A := alpha*x*y**T + A, with
// alpha fixed at -1: x is the column vector, y the row vector, A the matrix.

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

// Rank-1 update (DGER with alpha = -1) restricted to a block of NB adjacent
// columns of A:
//
//     A(i, jj) -= x(i) * y(jj)   for i in 0..len-1, jj in 0..NB-1
//
// i.e. the outer-product slice A -= x * y**T for NB columns. Column jj's row-
// vector entry is y[jj*incy]; its matrix entries are A[i + jj*lda] (unit row
// stride, contiguous for the vector loads). NB is a compile-time constant, so
// the inner column loops unroll and the NB broadcast y values stay in registers
// — NB independent fnmadd chains per loaded xv.
//
// The hot loop runs full-width vector chunks; the ragged row tail (len not a
// multiple of the vector width) is handled once, either with VCL's masked
// partial load/store (vec_rem) or a plain scalar loop.
template<typename Vector, int NB, bool vec_rem>
inline void rank1_update_block(
        const double *__restrict x,            // x[i]        = column-vector entry, stride 1
        const double *__restrict y, int incy,  // y[jj*incy]  = row-vector entry for column jj
        double *__restrict A, int lda,         // A[i+jj*lda] = matrix entry (i, jj)
        std::size_t len)
{
    constexpr std::size_t W = Vector::size();

    Vector yv[NB];
    for (int jj = 0; jj < NB; jj++) {
        yv[jj] = y[jj*incy];
    }

    std::size_t i = 0;
    for (; i + W <= len; i += W) {
        Vector xv;
        xv.load(&x[i]);
        for (int jj = 0; jj < NB; jj++) {
            double *Aj = &A[i + jj*lda];
            Vector Av;
            Av.load(Aj);
            Av -= yv[jj] * xv; // alpha = -1
            Av.store(Aj);
        }
    }

    const std::size_t rem = len - i;
    if (rem == 0) {
        return;
    }

    if constexpr (vec_rem) {
        const int n = static_cast<int>(rem);
        Vector xv;
        xv.load_partial(n, &x[i]);
        for (int jj = 0; jj < NB; jj++) {
            double *Aj = &A[i + jj*lda];
            Vector Av;
            Av.load_partial(n, Aj);
            Av -= yv[jj] * xv;
            Av.store_partial(n, Aj);
        }
    } else {
        for (int jj = 0; jj < NB; jj++) {
            for (std::size_t ii = i; ii < len; ii++) {
                A[ii + jj*lda] -= y[jj*incy] * x[ii];
            }
        }
    }
}

// A := A - x * y**T   over the trailing columns, blocked JBS columns at a time
// (DGER with alpha = -1). It is *not* a strict BLAS DGER: the scalar is fixed at
// -1 and the signature is column-range based rather than the
// (m, n, alpha, x, incx, y, incy, A, lda) form.
//
//   k     last completed pivot index (columns k+1..nn-1 are updated)
//   nn    number of columns of the host matrix
//   x     column vector, pivot-column entries A(k+1.., k), unit stride
//   y     row vector, pivot-row entries A(k, j), stride incy
//   A     matrix, trailing block base A(k+1, 0), column stride lda
//   incy  stride between successive row-vector entries y(k, j), y(k, j+1)
//   lda   column stride (leading dimension) of the trailing block A
//   len   number of rows updated (= m - k - 1)
//
// The JBS-wide sweep and the leftover columns are the same operation at two
// block widths, so both reuse rank1_update_block: JBS for the bulk, then 1 per
// column for the tail (which completes the original kernel's FIXME, making the
// result correct for any column count rather than only multiples of JBS).
template<typename Vector, int JBS, bool vec_rem = true>
inline void rank1_update(
        int k,
        int nn,
        const double *__restrict x,
        const double *__restrict y, int incy,
        double *__restrict A, int lda,
        std::size_t len)
{
    int j = k + 1;
    for (; j + JBS <= nn; j += JBS) {
        rank1_update_block<Vector, JBS, vec_rem>(x, y + j*incy, incy, A + j*lda, lda, len);
    }
    for (; j < nn; j++) {
        rank1_update_block<Vector, 1, vec_rem>(x, y + j*incy, incy, A + j*lda, lda, len);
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

    // Vector type and column block width are template parameters so future
    // performance studies can instantiate several widths side by side; the
    // defaults come from the RECLU_VCL_* build options.
    using Vector = RECLU_VCL_VEC;
    constexpr int JBS = RECLU_VCL_JBS;

    // DGER operands of the trailing update A22 -= x * y**T (alpha = -1).
    const double *x   = &A[(k + 1) + k*lda]; // column vector A(k+1.., k), stride 1
    const double *y   = &A[k];               // row vector    A(k, .),     stride lda
    double       *A22 = &A[k + 1];           // trailing base A(k+1, .),   stride lda

    const std::size_t len = static_cast<std::size_t>(m - k - 1);

    rank1_update<Vector, JBS>(k, n, x, y, lda, A22, lda, len);
}
