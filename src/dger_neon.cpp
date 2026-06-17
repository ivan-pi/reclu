#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

// daxpy: y += alpha * x
static void daxpy_c(int n, double alpha,
    const double * __restrict__ x,
    double * __restrict__ y)
{
    if (alpha == 0.0) return;
    int i = 0;

#ifdef __ARM_NEON
    float64x2_t v_alpha = vdupq_n_f64(alpha);

    for (; i + 3 < n; i += 4) {
        float64x2_t vx0 = vld1q_f64(&x[i]);
        float64x2_t vx1 = vld1q_f64(&x[i + 2]);
        float64x2_t vy0 = vld1q_f64(&y[i]);
        float64x2_t vy1 = vld1q_f64(&y[i + 2]);
        vy0 = vfmaq_f64(vy0, v_alpha, vx0);
        vy1 = vfmaq_f64(vy1, v_alpha, vx1);
        vst1q_f64(&y[i],     vy0);
        vst1q_f64(&y[i + 2], vy1);
    }
    if (i + 1 < n) {
        float64x2_t vx = vld1q_f64(&x[i]);
        float64x2_t vy = vld1q_f64(&y[i]);
        vy = vfmaq_f64(vy, v_alpha, vx);
        vst1q_f64(&y[i], vy);
        i += 2;
    }
#endif

    for (; i < n; i++)
        y[i] += alpha * x[i];
}

#define matA(i, j) A[(i) + (j) * lda]

template<int JBS>
static void dger_kernel(
    int m, int n, double alpha,
    const double * __restrict__ x,
    const double * __restrict__ y,
    double * __restrict__ A, int lda)
{
    if (alpha == 0.0) return;
    int j = 0;

#ifdef __ARM_NEON
    float64x2_t v_alpha = vdupq_n_f64(alpha);

    for (; j + (JBS - 1) < n; j += JBS) {
        float64x2_t ay[JBS];
        #pragma GCC unroll JBS
        for (int jj = 0; jj < JBS; jj++)
            ay[jj] = vmulq_f64(v_alpha, vdupq_n_f64(y[j + jj]));

        int i = 0;
        for (; i + 1 < m; i += 2) {
            float64x2_t vx = vld1q_f64(&x[i]);
            #pragma GCC unroll JBS
            for (int jj = 0; jj < JBS; jj++) {
                float64x2_t va = vld1q_f64(&matA(i, j + jj));
                va = vfmaq_f64(va, ay[jj], vx);
                vst1q_f64(&matA(i, j + jj), va);
            }
        }
        for (; i < m; i++)
            for (int jj = 0; jj < JBS; jj++)
                matA(i, j + jj) += (alpha * y[j + jj]) * x[i];
    }
#endif

    for (; j < n; j++)
        daxpy_c(m, alpha * y[j], x, &matA(0, j));
}

#undef matA

extern "C"
void dger_c(int m, int n, double alpha,
    const double * __restrict__ x,
    const double * __restrict__ y,
    double * __restrict__ A, int lda)
{
    dger_kernel<4>(m, n, alpha, x, y, A, lda);
}
