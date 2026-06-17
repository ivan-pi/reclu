// SPMD trailing-update kernels for the unblocked LU factorization, written
// in Intel ISPC (https://ispc.github.io).
//
// This is an experiment: when reclu is configured with -DRECLU_USE_ISPC=ON
// the `update_trailing` step in src/generic_lu.cpp is replaced by a call to
// `update_ispc` below (see experiments/ispc/README.md). The numerical result
// is identical to the scalar C++ kernel; only the trailing rank-1 update is
// vectorized through ISPC's foreach/gang model.
//
// Note what ISPC handles for us, compared to a hand-written AVX2 intrinsics
// kernel: `foreach` performs the lane splitting (4 doubles/AVX2, 8/AVX-512,
// ...) AND masks the ragged tail automatically, and the kernel re-targets to
// other ISAs from the same source. So the explicit vector loads/stores, the
// scalar/masked remainder handling, and any `vec_rem`-style switch have no
// counterpart here. The one optimization worth porting is the column blocking
// below.

// Column block width: number of trailing columns updated per pass. Holding the
// pivot-column value x[i] in a register and reusing it across JBS columns gives
// JBS independent fnmadd chains in flight (latency hiding) and amortizes the
// x[i] load and loop overhead. Overridable at compile time (-DRECLU_ISPC_JBS=).
#ifndef RECLU_ISPC_JBS
#define RECLU_ISPC_JBS 4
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
inline void rank1_update_ispc(
        uniform int k,
        uniform int nn,
        const uniform double a[],
        const uniform double x[], // stride 1
        uniform double y[],       // stride (ldy,1)
        uniform int ldy,
        uniform int len)
{
#define idy(i,j) ((i) + (j)*ldy)

    assume(nn > k+1);
    assume(len > 0);
    assume(ldy >= len);

    uniform int j = k + 1;

    // Main blocked sweep: RECLU_ISPC_JBS columns per pass.
    for (; j + RECLU_ISPC_JBS <= nn; j += RECLU_ISPC_JBS) {

        // Broadcast the row-k multipliers a[(j+jj)*ldy] once per block; the
        // fixed JBS lets these stay in registers after the loop is unrolled.
        uniform double av[RECLU_ISPC_JBS];
        #pragma unroll
        for (uniform int jj = 0; jj < RECLU_ISPC_JBS; jj++) {
            av[jj] = a[(j + jj) * ldy];
        }

        // foreach vectorizes over rows and masks the tail; the inner unrolled
        // loop reuses xv across the JBS columns -> JBS fnmadds per loaded xv.
        foreach (i = 0 ... len) {
            double xv = x[i];
            #pragma unroll
            for (uniform int jj = 0; jj < RECLU_ISPC_JBS; jj++) {
                y[idy(i, j + jj)] -= av[jj] * xv;
            }
        }
    }

    // Remainder: fewer than JBS columns left -> one per-column axpy each.
    for (; j < nn; j++) {
        uniform double atmp = a[j * ldy];
        foreach (i = 0 ... len) {
            y[idy(i, j)] -= atmp * x[i];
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
// The matrix A is stored in column major order
// with leading dimension lda.
//
export void update_ispc(
        uniform int m,
        uniform int n,
        uniform double A[],
        uniform int lda,
        uniform int k) {

#define ida(i,j) ((i) + (j)*lda)

    double * uniform b = &A[ida(0,k)]; // pivot column, stride 1
    double * uniform c = &A[ida(k,0)]; // pivot row,    stride lda

    uniform int len = m - k - 1;

    rank1_update_ispc(k, n, c, &b[k+1], &A[ida(k+1,0)], lda, len);

#undef ida
}
