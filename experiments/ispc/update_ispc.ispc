// SPMD trailing-update kernels for the unblocked LU factorization, written
// in Intel ISPC (https://ispc.github.io).
//
// This is an experiment: when reclu is configured with -DRECLU_USE_ISPC=ON
// the `update_trailing` step in src/generic_lu.cpp is replaced by a call to
// `update_ispc` below (see experiments/ispc/README.md). The numerical result
// is identical to the scalar C++ kernel; only the trailing rank-1 update is
// vectorized through ISPC's foreach/gang model.

// y := y - a * x   over the trailing columns, where each column is a unit
// stride-1 span of length `len`.
//
//   k    last completed pivot index (columns k+1..nn-1 are updated)
//   nn   number of columns of the host matrix
//   a    row-k entries A(k,j), accessed with column stride ldy
//   x    pivot-column entries A(k+1.., k), unit stride
//   y    trailing block base A(k+1, 0), column stride ldy
//   ldy  leading dimension (column stride) of y and a
//   len  number of rows updated (= m - k - 1)
inline void daxpy_ispc(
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

#if 1
    for (uniform int j = k+1; j < nn; j++) {
        uniform double atmp = a[j*ldy];
        foreach (i = 0 ... len) {
            y[idy(i,j)] -= atmp * x[i];
        }
    }
#else
    foreach (j = k+1 ... nn, i = 0 ... len) {
        y[idy(i,j)] -= a[j*ldy] * x[i];
    }
#endif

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

    daxpy_ispc(k, n, c, &b[k+1], &A[ida(k+1,0)], lda, len);

#undef ida
}
