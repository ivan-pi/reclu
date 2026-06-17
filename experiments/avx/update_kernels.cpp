#include <immintrin.h>

#ifndef RECLU_AVX_JBS
#define RECLU_AVX_JBS 4
#endif

namespace {

constexpr int kVecLanes = 4;
constexpr int kJbs = RECLU_AVX_JBS;

static_assert(kJbs > 0, "RECLU_AVX_JBS must be positive");

inline int idy(int i, int j, int ldy) {
    return i + j * ldy;
}

template <int JBS>
inline void update_block(
        int j,
        const double a[],
        const double x[],
        double y[],
        int ldy,
        int len) {

    __m256d av[JBS];
    double as[JBS];
    for (int jj = 0; jj < JBS; jj++) {
        const double aj = a[(j + jj) * ldy];
        as[jj] = aj;
        av[jj] = _mm256_set1_pd(aj);
    }

    int i = 0;
    for (; i + kVecLanes <= len; i += kVecLanes) {
        const __m256d xv = _mm256_loadu_pd(x + i);
        for (int jj = 0; jj < JBS; jj++) {
            double *col = y + idy(i, j + jj, ldy);
            const __m256d yv = _mm256_loadu_pd(col);
            _mm256_storeu_pd(col, _mm256_fnmadd_pd(av[jj], xv, yv));
        }
    }

    for (; i < len; i++) {
        const double xv = x[i];
        for (int jj = 0; jj < JBS; jj++) {
            y[idy(i, j + jj, ldy)] -= as[jj] * xv;
        }
    }
}

inline void update_column(
        int j,
        const double a[],
        const double x[],
        double y[],
        int ldy,
        int len) {

    const __m256d av = _mm256_set1_pd(a[j * ldy]);

    int i = 0;
    for (; i + kVecLanes <= len; i += kVecLanes) {
        const __m256d xv = _mm256_loadu_pd(x + i);
        double *col = y + idy(i, j, ldy);
        const __m256d yv = _mm256_loadu_pd(col);
        _mm256_storeu_pd(col, _mm256_fnmadd_pd(av, xv, yv));
    }

    for (; i < len; i++) {
        y[idy(i, j, ldy)] -= a[j * ldy] * x[i];
    }
}

template <int JBS>
inline void rank1_update_avx(
        int k,
        int nn,
        const double a[],
        const double x[],
        double y[],
        int ldy,
        int len) {
    int j = k + 1;

    for (; j + JBS <= nn; j += JBS) {
        update_block<JBS>(j, a, x, y, ldy, len);
    }

    for (; j < nn; j++) {
        update_column(j, a, x, y, ldy, len);
    }
}

}  // namespace

extern "C" void update_avx(
        int m,
        int n,
        double *A,
        int lda,
        int k) {

    double *b = &A[k * lda];
    double *c = &A[k];

    const int len = m - k - 1;
    rank1_update_avx<kJbs>(k, n, c, &b[k + 1], A + (k + 1), lda, len);
}
