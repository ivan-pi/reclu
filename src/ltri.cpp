#include "dger.hpp"

#include <algorithm>

namespace {

constexpr int prod_rb = 8;     // row block of the unit-lower factor L
constexpr int prod_jbs = 4;    // jammed RHS columns solved together
constexpr int prod_cbs = 64;   // cache block over RHS columns

template<int NB>
inline void solve_diag_block(int ib, const double * __restrict__ L, int lda,
    double * __restrict__ B, int ldb)
{
    for (int i = 1; i < ib; i++) {
        double rhs[NB];
        for (int c = 0; c < NB; c++)
            rhs[c] = B[i + c * ldb];

        for (int k = 0; k < i; k++) {
            const double lik = L[i + k * lda];
            for (int c = 0; c < NB; c++)
                rhs[c] -= lik * B[k + c * ldb];
        }

        for (int c = 0; c < NB; c++)
            B[i + c * ldb] = rhs[c];
    }
}

inline void solve_diag_block_dispatch(int ib, int nb,
    const double * __restrict__ L, int lda,
    double * __restrict__ B, int ldb)
{
    switch (nb) {
    case 4:
        solve_diag_block<4>(ib, L, lda, B, ldb);
        break;
    case 3:
        solve_diag_block<3>(ib, L, lda, B, ldb);
        break;
    case 2:
        solve_diag_block<2>(ib, L, lda, B, ldb);
        break;
    default:
        solve_diag_block<1>(ib, L, lda, B, ldb);
        break;
    }
}

inline void ltri_blocked_kernel(int t, int r,
    const double * __restrict__ A, int lda,
    double * __restrict__ B, int ldb)
{
    for (int jb = 0; jb < r; jb += prod_cbs) {
        const int cb = std::min(prod_cbs, r - jb);

        for (int k0 = 0; k0 < t; k0 += prod_rb) {
            const int ib = std::min(prod_rb, t - k0);

            for (int j = 0; j < cb; j += prod_jbs) {
                const int nb = std::min(prod_jbs, cb - j);
                solve_diag_block_dispatch(ib, nb,
                    &A[k0 + k0 * lda], lda,
                    &B[k0 + (jb + j) * ldb], ldb);
            }

            const int m = t - (k0 + ib);
            if (m <= 0)
                continue;

            for (int kk = 0; kk < ib; kk++) {
                const double * __restrict__ x = &A[(k0 + ib) + (k0 + kk) * lda];
                for (int j = 0; j < cb; j += prod_jbs) {
                    const int nb = std::min(prod_jbs, cb - j);
                    dger_kernel<prod_rb, prod_jbs>(m, nb,
                        x,
                        &B[(k0 + kk) + (jb + j) * ldb], ldb,
                        &B[(k0 + ib) + (jb + j) * ldb], ldb);
                }
            }
        }
    }
}

inline void ltri_scalar_kernel(int t, int r,
    const double * __restrict__ A, int lda,
    double * __restrict__ B, int ldb)
{
    for (int jb = 0; jb < r; jb += prod_cbs) {
        const int cb = std::min(prod_cbs, r - jb);

        for (int j = 0; j < cb; j += prod_jbs) {
            const int nb = std::min(prod_jbs, cb - j);
            solve_diag_block_dispatch(t, nb, A, lda, &B[(jb + j) * ldb], ldb);
        }
    }
}

} // namespace

extern "C"
void ltri_solve_c(int t, int r,
    const double * __restrict__ A, int lda,
    double * __restrict__ B, int ldb)
{
    if (t <= 0 || r <= 0)
        return;

#if defined(__ARM_NEON) || (defined(__AVX2__) && defined(__FMA__))
    ltri_blocked_kernel(t, r, A, lda, B, ldb);
#else
    ltri_scalar_kernel(t, r, A, lda, B, ldb);
#endif
}

extern "C"
void ltri_solve_c_(const int *t, const int *r,
    const double * __restrict__ A, const int *lda,
    double * __restrict__ B, const int *ldb)
{
    ltri_solve_c(*t, *r, A, *lda, B, *ldb);
}
