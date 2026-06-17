#include <cstdint>
#include <cmath>

#ifdef __AVX2__
#include <immintrin.h>
#endif

extern "C" int32_t find_pivot_avx2(const double* a, int32_t n) {
    if (n < 1) return 0;

    int32_t best_idx = 0;
    double best_val = std::abs(a[0]);
    int32_t i = 0;

#ifdef __AVX2__
    int32_t vec_end = n - (n % 4);
    if (vec_end >= 4) {
        __m256d sign_bit = _mm256_set1_pd(-0.0);
        __m256d max_vals = _mm256_set1_pd(-1.0);
        __m256i max_idxs64 = _mm256_setzero_si256();
        __m256i curr_idxs64 = _mm256_set_epi64x(3, 2, 1, 0);
        __m256i fours = _mm256_set1_epi64x(4);
        
        for (; i < vec_end; i += 4) {
            __m256d vals = _mm256_loadu_pd(&a[i]);
            __m256d abs_vals = _mm256_andnot_pd(sign_bit, vals);
            
            __m256d cmp = _mm256_cmp_pd(abs_vals, max_vals, _CMP_GT_OQ);
            
            max_vals = _mm256_blendv_pd(max_vals, abs_vals, cmp);
            max_idxs64 = _mm256_castpd_si256(_mm256_blendv_pd(
                _mm256_castsi256_pd(max_idxs64), 
                _mm256_castsi256_pd(curr_idxs64), 
                cmp));
            
            curr_idxs64 = _mm256_add_epi64(curr_idxs64, fours);
        }
        
        double mvals[4];
        int64_t midxs[4];
        _mm256_storeu_pd(mvals, max_vals);
        _mm256_storeu_si256((__m256i*)midxs, max_idxs64);
        
        best_val = -1.0;
        for (int j = 0; j < 4; ++j) {
            if (mvals[j] > best_val) {
                best_val = mvals[j];
                best_idx = (int32_t)midxs[j];
            } else if (mvals[j] == best_val && midxs[j] < best_idx) {
                best_idx = (int32_t)midxs[j];
            }
        }
    }
#endif

    // Tail loop
#ifdef __AVX2__
    #pragma GCC unroll 1
#endif
    for (; i < n; ++i) {
        double abs_val = std::abs(a[i]);
        if (abs_val > best_val) {
            best_val = abs_val;
            best_idx = i;
        }
    }

    return best_idx + 1; // 1-based indexing for Fortran
}
