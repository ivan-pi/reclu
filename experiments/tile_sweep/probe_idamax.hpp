#ifndef RECLU_TILE_SWEEP_PROBE_IDAMAX_HPP
#define RECLU_TILE_SWEEP_PROBE_IDAMAX_HPP

// Unroll-parameterized NEON IDAMAX (partial-pivot search), for the unroll-factor
// sweep.
//
// The shipped kernel in src/find_pivot.cpp (find_pivot_neon) is hand-unrolled
// exactly 4 wide -- four (max-|value|, index) accumulator pairs scanning 8
// doubles per pass. The register-pressure question "what would 5-wide, 6-wide,
// ... cost?" cannot be asked of that fixed kernel, so this header generalizes it
// to NW accumulator lanes (2*NW doubles per pass) while keeping the algorithm
// byte-for-byte the same: vabs -> vcgtq (strict >, earliest index wins ties) ->
// vbslq to update running max and its position, then advance the lane counters.
//
// idamax_nway<4> is intended to reproduce find_pivot_neon's inner loop
// identically; the other widths are the research variants the sweep compiles and
// times. This is NOT production code -- it lives in the experiment folder and is
// NEON-only (guarded), the same way the VCL experiment is x86-only.

#if defined(__ARM_NEON) && defined(__aarch64__)

#include <arm_neon.h>
#include <cstdint>
#include <cmath>

// #pragma unroll count must be a literal >= the largest NW swept.
#define RECLU_PROBE_UNROLL _Pragma("GCC unroll 16")

template<int NW>
inline int32_t idamax_nway(const double* a, int32_t n)
{
    static_assert(NW >= 1, "need at least one accumulator lane");
    if (n < 1) return 0;

    int32_t best_idx = 0;                 // 0-based until the +1 return
    double  best_val = std::fabs(a[0]);
    int32_t i = 0;

    const int STEP = NW * 2;              // doubles consumed per pass
    const int32_t vec_end = n - (n % STEP);
    if (vec_end >= STEP) {
        float64x2_t m[NW];                // running max |value| per lane pair
        uint64x2_t  p[NW];                // current index positions
        uint64x2_t  b[NW];                // argmax index positions
        RECLU_PROBE_UNROLL
        for (int k = 0; k < NW; ++k) {
            m[k] = vdupq_n_f64(0.0);
            const uint64_t seed[2] = {(uint64_t)(2 * k), (uint64_t)(2 * k + 1)};
            p[k] = vld1q_u64(seed);
            b[k] = p[k];
        }
        const uint64x2_t step = vdupq_n_u64((uint64_t)STEP);

        for (; i < vec_end; i += STEP) {
            float64x2_t v[NW];
            uint64x2_t  c[NW];
            RECLU_PROBE_UNROLL
            for (int k = 0; k < NW; ++k) v[k] = vabsq_f64(vld1q_f64(&a[i + 2 * k]));
            RECLU_PROBE_UNROLL
            for (int k = 0; k < NW; ++k) c[k] = vcgtq_f64(v[k], m[k]);   // strict >
            RECLU_PROBE_UNROLL
            for (int k = 0; k < NW; ++k) m[k] = vbslq_f64(c[k], v[k], m[k]);
            RECLU_PROBE_UNROLL
            for (int k = 0; k < NW; ++k) b[k] = vbslq_u64(c[k], p[k], b[k]);
            RECLU_PROBE_UNROLL
            for (int k = 0; k < NW; ++k) p[k] = vaddq_u64(p[k], step);
        }

        // Horizontal fold over the 2*NW lane candidates, lowest index on ties.
        double   mv[2 * NW];
        uint64_t mi[2 * NW];
        RECLU_PROBE_UNROLL
        for (int k = 0; k < NW; ++k) { vst1q_f64(mv + 2 * k, m[k]); vst1q_u64(mi + 2 * k, b[k]); }
        for (int j = 0; j < 2 * NW; ++j) {
            const int32_t idx = (int32_t)mi[j];
            if (mv[j] > best_val || (mv[j] == best_val && idx < best_idx)) {
                best_val = mv[j];
                best_idx = idx;
            }
        }
    }

    // Scalar tail: the < STEP trailing elements.
    #pragma GCC unroll 1
    for (; i < n; ++i) {
        const double av = std::fabs(a[i]);
        if (av > best_val) { best_val = av; best_idx = i; }
    }

    return best_idx + 1;
}

#endif // __ARM_NEON && __aarch64__
#endif // RECLU_TILE_SWEEP_PROBE_IDAMAX_HPP
