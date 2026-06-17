#include <immintrin.h>

#ifndef RECLU_AVX_JBS
#define RECLU_AVX_JBS 4
#endif

namespace {

inline void rank1_update_avx(
        int k,
        int nn,
        const double a[],
        const double x[],
        double y[],
        int ldy,
        int len) {

#define idy(i,j) ((i) + (j)*ldy)

    int j = k + 1;

    for (; j + RECLU_AVX_JBS <= nn; j += RECLU_AVX_JBS) {
        __m256d av[RECLU_AVX_JBS];
        for (int jj = 0; jj < RECLU_AVX_JBS; jj++) {
            av[jj] = _mm256_set1_pd(a[(j + jj) * ldy]);
        }

        int i = 0;
        for (; i + 4 <= len; i += 4) {
            const __m256d xv = _mm256_loadu_pd(x + i);
            for (int jj = 0; jj < RECLU_AVX_JBS; jj++) {
                double *col = y + idy(i, j + jj);
                const __m256d yv = _mm256_loadu_pd(col);
                _mm256_storeu_pd(col, _mm256_fnmadd_pd(av[jj], xv, yv));
            }
        }

        for (; i < len; i++) {
            const double xv = x[i];
            for (int jj = 0; jj < RECLU_AVX_JBS; jj++) {
                y[idy(i, j + jj)] -= a[(j + jj) * ldy] * xv;
            }
        }
    }

    for (; j < nn; j++) {
        const __m256d av = _mm256_set1_pd(a[j * ldy]);

        int i = 0;
        for (; i + 4 <= len; i += 4) {
            const __m256d xv = _mm256_loadu_pd(x + i);
            double *col = y + idy(i, j);
            const __m256d yv = _mm256_loadu_pd(col);
            _mm256_storeu_pd(col, _mm256_fnmadd_pd(av, xv, yv));
        }

        for (; i < len; i++) {
            y[idy(i, j)] -= a[j * ldy] * x[i];
        }
    }

#undef idy
}

}  // namespace

extern "C" void update_avx(
        int m,
        int n,
        double *A,
        int lda,
        int k) {

#define ida(i,j) ((i) + (j)*lda)

    double *b = &A[ida(0, k)];
    double *c = &A[ida(k, 0)];

    const int len = m - k - 1;
    rank1_update_avx(k, n, c, &b[k + 1], &A[ida(k + 1, 0)], lda, len);

#undef ida
}
