// Partial-pivot search (LAPACK IDAMAX): the 1-based index of the
// largest-magnitude element of a contiguous column, ties resolved to the lowest
// index, or 0 when n < 1.
//
// The file is organized as a set of fully self-contained, architecture-
// specialized static kernels plus a canonical scalar one. The public symbol
// find_pivot_c is just the #if/#elif/#else that dispatches to whichever kernel
// the target supports, so the architecture choice is confined to one place:
//
//   __AVX2__                       -> find_pivot_avx2 (4 doubles/lane)
//   __ARM_NEON && __aarch64__      -> find_pivot_neon (8 doubles/pass)
//   otherwise                      -> find_pivot_scalar (canonical C)
//
// Exactly one kernel is compiled per build, so there are no unused helpers.
//
// find_pivot_c is exposed with C linkage (stable, unmangled symbol) but
// deliberately not declared in any public header. The symbol is visible in the
// reclu library, so in-tree callers -- e.g. the Fortran pivot kernels' bind(c)
// interface -- resolve it at link time without it being part of the public API.

#include <cstdint>
#include <cmath>

#if defined(__AVX2__)
#include <immintrin.h>
#define RECLU_FIND_PIVOT_AVX2 1
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define RECLU_FIND_PIVOT_NEON 1
#endif

namespace {

#if defined(RECLU_FIND_PIVOT_AVX2)

// AVX2: scan 4 doubles per lane, keeping a running (max-|value|, index) vector
// updated with compare + blend, then fold to a scalar and finish the tail.
int32_t find_pivot_avx2(const double* a, int32_t n) {
    if (n < 1) return 0;

    int32_t best_idx = 0;                 // 0-based until the +1 return
    double  best_val = std::fabs(a[0]);
    int32_t i = 0;

    const int32_t vec_end = n - (n % 4);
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

    // Scalar tail: the < 4 trailing elements.
    #pragma GCC unroll 1
    for (; i < n; ++i) {
        const double av = std::fabs(a[i]);
        if (av > best_val) {
            best_val = av;
            best_idx = i;
        }
    }

    return best_idx + 1;
}

#elif defined(RECLU_FIND_PIVOT_NEON)

// NEON: branchless 4-way-unrolled argmax modeled on the code LLVM generates for
// RecursiveFactorization's _generic_lufact! pivot scan. Four (max-|value|,
// index) accumulator pairs scan 8 doubles per pass, updated with compare +
// bit-select (vcgtq_f64/vbslq_* mirror the asm's fcmgt.2d / bit.16b), then
// folded to a scalar and finished with the tail.
//
// Two folds are provided; the hot loop is identical either way. The default
// extracts the 8 lane candidates and reduces them scalar with an exact
// lowest-index tie-break -- correct but branchy, because AArch64 NEON has no
// 64-bit integer min. Defining RECLU_FIND_PIVOT_NEON_FOLD32 selects a branchless
// two-pass fold: pass 1 takes the max magnitude; pass 2 narrows the positions to
// 32-bit (where vmin_u32 exists) and min-reduces the indices of the lanes equal
// to that max, preserving the same lowest-index result.
#ifdef RECLU_FIND_PIVOT_NEON_FOLD32
int32_t find_pivot_neon(const double* a, int32_t n) {
    if (n < 1) return 0;

    int32_t best_idx;                     // 0-based until the +1 return
    double  best_val;
    int32_t i;

    const int32_t vec_end = n - (n % 8);
    if (vec_end >= 8) {
        float64x2_t m0 = vdupq_n_f64(0.0), m1 = m0, m2 = m0, m3 = m0;

        const uint64_t seed[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        uint64x2_t p0 = vld1q_u64(seed + 0);  // current lane positions
        uint64x2_t p1 = vld1q_u64(seed + 2);
        uint64x2_t p2 = vld1q_u64(seed + 4);
        uint64x2_t p3 = vld1q_u64(seed + 6);
        uint64x2_t b0 = p0, b1 = p1, b2 = p2, b3 = p3;   // argmax positions
        const uint64x2_t step = vdupq_n_u64(8);

        for (i = 0; i < vec_end; i += 8) {
            float64x2_t v0 = vabsq_f64(vld1q_f64(&a[i + 0]));
            float64x2_t v1 = vabsq_f64(vld1q_f64(&a[i + 2]));
            float64x2_t v2 = vabsq_f64(vld1q_f64(&a[i + 4]));
            float64x2_t v3 = vabsq_f64(vld1q_f64(&a[i + 6]));

            uint64x2_t c0 = vcgtq_f64(v0, m0);   // strict > : keep earliest on ties
            uint64x2_t c1 = vcgtq_f64(v1, m1);
            uint64x2_t c2 = vcgtq_f64(v2, m2);
            uint64x2_t c3 = vcgtq_f64(v3, m3);

            m0 = vbslq_f64(c0, v0, m0);
            m1 = vbslq_f64(c1, v1, m1);
            m2 = vbslq_f64(c2, v2, m2);
            m3 = vbslq_f64(c3, v3, m3);

            b0 = vbslq_u64(c0, p0, b0);
            b1 = vbslq_u64(c1, p1, b1);
            b2 = vbslq_u64(c2, p2, b2);
            b3 = vbslq_u64(c3, p3, b3);

            p0 = vaddq_u64(p0, step);
            p1 = vaddq_u64(p1, step);
            p2 = vaddq_u64(p2, step);
            p3 = vaddq_u64(p3, step);
        }

        // Pass 1: the largest magnitude across all 8 lanes.
        float64x2_t mm = vmaxq_f64(vmaxq_f64(m0, m1), vmaxq_f64(m2, m3));
        const double maxval = fmax(vgetq_lane_f64(mm, 0), vgetq_lane_f64(mm, 1));
        const float64x2_t maxbroad = vdupq_n_f64(maxval);

        // Pass 2: lowest index among the lanes equal to the max. Narrow the
        // 64-bit positions to 32-bit so vmin_u32 applies; lanes that do not hold
        // the max are forced to UINT32_MAX so they lose the min-reduction. At
        // least one lane equals maxval (it came from these lanes), so the result
        // is a real index. Per lane the stored position is already the earliest
        // hit (strict > in the loop), so the lane-min is the global earliest.
        const uint32x2_t big = vdup_n_u32(0xFFFFFFFFu);
        uint32x2_t c0 = vbsl_u32(vmovn_u64(vceqq_f64(m0, maxbroad)), vmovn_u64(b0), big);
        uint32x2_t c1 = vbsl_u32(vmovn_u64(vceqq_f64(m1, maxbroad)), vmovn_u64(b1), big);
        uint32x2_t c2 = vbsl_u32(vmovn_u64(vceqq_f64(m2, maxbroad)), vmovn_u64(b2), big);
        uint32x2_t c3 = vbsl_u32(vmovn_u64(vceqq_f64(m3, maxbroad)), vmovn_u64(b3), big);
        uint32x2_t cm = vmin_u32(vmin_u32(c0, c1), vmin_u32(c2, c3));
        cm = vpmin_u32(cm, cm);              // fold the 2 lanes -> lane 0 = min

        best_val = maxval;
        best_idx = static_cast<int32_t>(vget_lane_u32(cm, 0));
        i = vec_end;
    } else {
        best_val = std::fabs(a[0]);
        best_idx = 0;
        i = 1;
    }

    // Scalar tail: strict > keeps the lower (vector-region) index on ties.
    #pragma GCC unroll 1
    for (; i < n; ++i) {
        const double av = std::fabs(a[i]);
        if (av > best_val) {
            best_val = av;
            best_idx = i;
        }
    }

    return best_idx + 1;
}
#else
int32_t find_pivot_neon(const double* a, int32_t n) {
    if (n < 1) return 0;

    int32_t best_idx = 0;                 // 0-based until the +1 return
    double  best_val = std::fabs(a[0]);
    int32_t i = 0;

    const int32_t vec_end = n - (n % 8);
    if (vec_end >= 8) {
        float64x2_t m0 = vdupq_n_f64(0.0), m1 = m0, m2 = m0, m3 = m0;

        const uint64_t seed[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        uint64x2_t p0 = vld1q_u64(seed + 0);  // current lane positions
        uint64x2_t p1 = vld1q_u64(seed + 2);
        uint64x2_t p2 = vld1q_u64(seed + 4);
        uint64x2_t p3 = vld1q_u64(seed + 6);
        uint64x2_t b0 = p0, b1 = p1, b2 = p2, b3 = p3;   // argmax positions
        const uint64x2_t step = vdupq_n_u64(8);

        for (; i < vec_end; i += 8) {
            float64x2_t v0 = vabsq_f64(vld1q_f64(&a[i + 0]));
            float64x2_t v1 = vabsq_f64(vld1q_f64(&a[i + 2]));
            float64x2_t v2 = vabsq_f64(vld1q_f64(&a[i + 4]));
            float64x2_t v3 = vabsq_f64(vld1q_f64(&a[i + 6]));

            uint64x2_t c0 = vcgtq_f64(v0, m0);   // strict > : keep earliest on ties
            uint64x2_t c1 = vcgtq_f64(v1, m1);
            uint64x2_t c2 = vcgtq_f64(v2, m2);
            uint64x2_t c3 = vcgtq_f64(v3, m3);

            m0 = vbslq_f64(c0, v0, m0);          // max := |a| where greater
            m1 = vbslq_f64(c1, v1, m1);
            m2 = vbslq_f64(c2, v2, m2);
            m3 = vbslq_f64(c3, v3, m3);

            b0 = vbslq_u64(c0, p0, b0);          // index := pos where greater
            b1 = vbslq_u64(c1, p1, b1);
            b2 = vbslq_u64(c2, p2, b2);
            b3 = vbslq_u64(c3, p3, b3);

            p0 = vaddq_u64(p0, step);            // advance all lanes by 8
            p1 = vaddq_u64(p1, step);
            p2 = vaddq_u64(p2, step);
            p3 = vaddq_u64(p3, step);
        }

        // Horizontal fold of the 8 lane candidates, lowest index on ties.
        double   mv[8];
        uint64_t mi[8];
        vst1q_f64(mv + 0, m0); vst1q_f64(mv + 2, m1);
        vst1q_f64(mv + 4, m2); vst1q_f64(mv + 6, m3);
        vst1q_u64(mi + 0, b0); vst1q_u64(mi + 2, b1);
        vst1q_u64(mi + 4, b2); vst1q_u64(mi + 6, b3);

        for (int j = 0; j < 8; ++j) {
            const int32_t idx = static_cast<int32_t>(mi[j]);
            if (mv[j] > best_val || (mv[j] == best_val && idx < best_idx)) {
                best_val = mv[j];
                best_idx = idx;
            }
        }
    }

    // Scalar tail: the < 8 trailing elements.
    #pragma GCC unroll 1
    for (; i < n; ++i) {
        const double av = std::fabs(a[i]);
        if (av > best_val) {
            best_val = av;
            best_idx = i;
        }
    }

    return best_idx + 1;
}
#endif

#else

// Canonical scalar C: a single running-max pass, lowest index on ties.
int32_t find_pivot_scalar(const double* a, int32_t n) {
    if (n < 1) return 0;

    int32_t best_idx = 0;                 // 0-based until the +1 return
    double  best_val = std::fabs(a[0]);

    for (int32_t i = 1; i < n; ++i) {
        const double av = std::fabs(a[i]);
        if (av > best_val) {
            best_val = av;
            best_idx = i;
        }
    }

    return best_idx + 1;
}

#endif

}  // namespace

extern "C" int32_t find_pivot_c(const double* a, int32_t n) {
#if defined(RECLU_FIND_PIVOT_AVX2)
    return find_pivot_avx2(a, n);
#elif defined(RECLU_FIND_PIVOT_NEON)
    return find_pivot_neon(a, n);
#else
    return find_pivot_scalar(a, n);
#endif
}
