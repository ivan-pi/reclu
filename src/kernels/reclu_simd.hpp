#ifndef RECLU_SIMD_HPP
#define RECLU_SIMD_HPP

// Compact zero-overhead C++17 SIMD & register-tile primitives for reclu:
//   * Vec<W>          : W-wide double vector (W = 1, 2, 4, 8)
//   * ColVec<W, MR>   : (W * MR)-row in-register column slice
//   * Tile<W, MR, NB> : (W * MR) x NB register tile (load/store/fnmadd_outer/sub_panel_dot)
//   * sweep_rows      : unified peel -> main loop -> narrowing tail row driver

#include "kernels_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(RECLU_ISA_AVX2) || defined(__AVX512F__)
#  include <immintrin.h>
#elif defined(RECLU_ISA_NEON)
#  include <arm_neon.h>
#endif

template <int W> struct Vec;

// --- 1. Vec<W> value types --------------------------------------------------

template <>
struct Vec<1> {
    double raw;
    static constexpr int width = 1;

    static RECLU_ALWAYS_INLINE Vec load(const double* p)   { return { *p }; }
    static RECLU_ALWAYS_INLINE Vec gather(const double* p, std::ptrdiff_t) { return { *p }; }
    static RECLU_ALWAYS_INLINE Vec broadcast(double x)     { return { x }; }
    static RECLU_ALWAYS_INLINE Vec zero()                  { return { 0.0 }; }
    RECLU_ALWAYS_INLINE void   store(double* p) const      { *p = raw; }
    RECLU_ALWAYS_INLINE double lane0() const               { return raw; }
    template <int D> RECLU_ALWAYS_INLINE Vec<D> narrow() const {
        static_assert(D == 1, "cannot widen Vec<1>"); return *this;
    }

    friend RECLU_ALWAYS_INLINE Vec operator+(Vec a, Vec b) { return { a.raw + b.raw }; }
    friend RECLU_ALWAYS_INLINE Vec operator-(Vec a, Vec b) { return { a.raw - b.raw }; }
    friend RECLU_ALWAYS_INLINE Vec operator*(Vec a, Vec b) { return { a.raw * b.raw }; }
    friend RECLU_ALWAYS_INLINE Vec operator/(Vec a, Vec b) { return { a.raw / b.raw }; }
    friend RECLU_ALWAYS_INLINE Vec fmadd(Vec a, Vec b, Vec c)  { return { a.raw * b.raw + c.raw }; }
    friend RECLU_ALWAYS_INLINE Vec fnmadd(Vec a, Vec b, Vec c) { return { c.raw - a.raw * b.raw }; }
    friend RECLU_ALWAYS_INLINE Vec abs(Vec v)                  { return { std::fabs(v.raw) }; }
    // Matches x86 vmaxpd(a, b): if a is NaN and b is non-NaN, returns b.
    friend RECLU_ALWAYS_INLINE Vec max(Vec a, Vec b)           { return { (a.raw > b.raw) ? a.raw : b.raw }; }
    friend RECLU_ALWAYS_INLINE unsigned gt_mask(Vec a, Vec b)  { return a.raw > b.raw ? 1u : 0u; }
    friend RECLU_ALWAYS_INLINE unsigned ge_mask(Vec a, Vec b)  { return a.raw >= b.raw ? 1u : 0u; }
    friend RECLU_ALWAYS_INLINE unsigned eq_mask(Vec a, Vec b)  { return a.raw == b.raw ? 1u : 0u; }
    friend RECLU_ALWAYS_INLINE Vec    hmax_bcast(Vec v)        { return v; }
    friend RECLU_ALWAYS_INLINE double hsum(Vec v)              { return v.raw; }
};

#if defined(RECLU_ISA_AVX2)

template <>
struct Vec<2> {
    __m128d raw;
    static constexpr int width = 2;

    static RECLU_ALWAYS_INLINE Vec load(const double* p)        { return { _mm_loadu_pd(p) }; }
    static RECLU_ALWAYS_INLINE Vec set(double a, double b)      { return { _mm_setr_pd(a, b) }; }
    static RECLU_ALWAYS_INLINE Vec gather(const double* p, std::ptrdiff_t s) { return set(p[0], p[s]); }
    static RECLU_ALWAYS_INLINE Vec broadcast(double x)          { return { _mm_set1_pd(x) }; }
    static RECLU_ALWAYS_INLINE Vec zero()                       { return { _mm_setzero_pd() }; }
    RECLU_ALWAYS_INLINE void   store(double* p) const           { _mm_storeu_pd(p, raw); }
    RECLU_ALWAYS_INLINE double lane0() const                    { return _mm_cvtsd_f64(raw); }
    template <int L> RECLU_ALWAYS_INLINE Vec broadcast_lane() const {
        return { _mm_permute_pd(raw, L ? 0b11 : 0b00) };
    }
    template <int D> RECLU_ALWAYS_INLINE Vec<D> narrow() const {
        static_assert(D == 1 || D == 2, "invalid narrow target");
        if constexpr (D == 2) return *this; else return { lane0() };
    }

    friend RECLU_ALWAYS_INLINE Vec operator+(Vec a, Vec b)     { return { _mm_add_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator-(Vec a, Vec b)     { return { _mm_sub_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator*(Vec a, Vec b)     { return { _mm_mul_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator/(Vec a, Vec b)     { return { _mm_div_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec fmadd(Vec a, Vec b, Vec c)  { return { _mm_fmadd_pd(a.raw, b.raw, c.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec fnmadd(Vec a, Vec b, Vec c) { return { _mm_fnmadd_pd(a.raw, b.raw, c.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec abs(Vec v)                  { return { _mm_andnot_pd(_mm_set1_pd(-0.0), v.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec max(Vec a, Vec b)           { return { _mm_max_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE unsigned gt_mask(Vec a, Vec b)  { return static_cast<unsigned>(_mm_movemask_pd(_mm_cmp_pd(a.raw, b.raw, _CMP_GT_OQ))); }
    friend RECLU_ALWAYS_INLINE unsigned ge_mask(Vec a, Vec b)  { return static_cast<unsigned>(_mm_movemask_pd(_mm_cmp_pd(a.raw, b.raw, _CMP_GE_OQ))); }
    friend RECLU_ALWAYS_INLINE unsigned eq_mask(Vec a, Vec b)  { return static_cast<unsigned>(_mm_movemask_pd(_mm_cmp_pd(a.raw, b.raw, _CMP_EQ_OQ))); }
    friend RECLU_ALWAYS_INLINE Vec    hmax_bcast(Vec v)        { return { _mm_max_pd(v.raw, _mm_permute_pd(v.raw, 0b01)) }; }
    friend RECLU_ALWAYS_INLINE double hsum(Vec v)              { return _mm_cvtsd_f64(_mm_add_sd(v.raw, _mm_unpackhi_pd(v.raw, v.raw))); }
};

template <>
struct Vec<4> {
    __m256d raw;
    static constexpr int width = 4;

    static RECLU_ALWAYS_INLINE Vec load(const double* p)        { return { _mm256_loadu_pd(p) }; }
    static RECLU_ALWAYS_INLINE Vec set(double a, double b, double c, double d) { return { _mm256_setr_pd(a, b, c, d) }; }
    static RECLU_ALWAYS_INLINE Vec gather(const double* p, std::ptrdiff_t s) { return set(p[0], p[s], p[2 * s], p[3 * s]); }
    static RECLU_ALWAYS_INLINE Vec zext(Vec<2> lo)              { return { _mm256_zextpd128_pd256(lo.raw) }; }
    static RECLU_ALWAYS_INLINE Vec zext(Vec<1> lo)              { return { _mm256_zextpd128_pd256(_mm_set_sd(lo.raw)) }; }
    static RECLU_ALWAYS_INLINE Vec broadcast(double x)          { return { _mm256_set1_pd(x) }; }
    static RECLU_ALWAYS_INLINE Vec zero()                       { return { _mm256_setzero_pd() }; }
    RECLU_ALWAYS_INLINE void   store(double* p) const           { _mm256_storeu_pd(p, raw); }
    RECLU_ALWAYS_INLINE double lane0() const                    { return _mm_cvtsd_f64(_mm256_castpd256_pd128(raw)); }
    template <int L> RECLU_ALWAYS_INLINE Vec broadcast_lane() const {
        return { _mm256_permute4x64_pd(raw, _MM_SHUFFLE(L, L, L, L)) };
    }
    template <int D> RECLU_ALWAYS_INLINE Vec<D> narrow() const {
        static_assert(D == 1 || D == 2 || D == 4, "invalid narrow target");
        if constexpr (D == 4)      return *this;
        else if constexpr (D == 2) return { _mm256_castpd256_pd128(raw) };
        else                       return { lane0() };
    }

    friend RECLU_ALWAYS_INLINE Vec operator+(Vec a, Vec b)     { return { _mm256_add_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator-(Vec a, Vec b)     { return { _mm256_sub_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator*(Vec a, Vec b)     { return { _mm256_mul_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator/(Vec a, Vec b)     { return { _mm256_div_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec fmadd(Vec a, Vec b, Vec c)  { return { _mm256_fmadd_pd(a.raw, b.raw, c.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec fnmadd(Vec a, Vec b, Vec c) { return { _mm256_fnmadd_pd(a.raw, b.raw, c.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec abs(Vec v)                  { return { _mm256_andnot_pd(_mm256_set1_pd(-0.0), v.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec max(Vec a, Vec b)           { return { _mm256_max_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE unsigned gt_mask(Vec a, Vec b)  { return static_cast<unsigned>(_mm256_movemask_pd(_mm256_cmp_pd(a.raw, b.raw, _CMP_GT_OQ))); }
    friend RECLU_ALWAYS_INLINE unsigned ge_mask(Vec a, Vec b)  { return static_cast<unsigned>(_mm256_movemask_pd(_mm256_cmp_pd(a.raw, b.raw, _CMP_GE_OQ))); }
    friend RECLU_ALWAYS_INLINE unsigned eq_mask(Vec a, Vec b)  { return static_cast<unsigned>(_mm256_movemask_pd(_mm256_cmp_pd(a.raw, b.raw, _CMP_EQ_OQ))); }
    friend RECLU_ALWAYS_INLINE Vec hmax_bcast(Vec v) {
        __m256d t = _mm256_max_pd(v.raw, _mm256_permute_pd(v.raw, 0b0101));
        return { _mm256_max_pd(t, _mm256_permute2f128_pd(t, t, 1)) };
    }
    friend RECLU_ALWAYS_INLINE double hsum(Vec v) {
        return hsum(Vec<2>{ _mm_add_pd(_mm256_castpd256_pd128(v.raw), _mm256_extractf128_pd(v.raw, 1)) });
    }
};

#elif defined(RECLU_ISA_NEON)

template <>
struct Vec<2> {
    float64x2_t raw;
    static constexpr int width = 2;

    static RECLU_ALWAYS_INLINE Vec load(const double* p)        { return { vld1q_f64(p) }; }
    static RECLU_ALWAYS_INLINE Vec broadcast(double x)          { return { vdupq_n_f64(x) }; }
    static RECLU_ALWAYS_INLINE Vec zero()                       { return { vdupq_n_f64(0.0) }; }
    RECLU_ALWAYS_INLINE void   store(double* p) const           { vst1q_f64(p, raw); }
    RECLU_ALWAYS_INLINE double lane0() const                    { return vgetq_lane_f64(raw, 0); }
    template <int L> RECLU_ALWAYS_INLINE Vec broadcast_lane() const { return { vdupq_laneq_f64(raw, L) }; }
    template <int D> RECLU_ALWAYS_INLINE Vec<D> narrow() const {
        static_assert(D == 1 || D == 2, "invalid narrow target");
        if constexpr (D == 2) return *this; else return { lane0() };
    }

    friend RECLU_ALWAYS_INLINE Vec operator+(Vec a, Vec b)     { return { vaddq_f64(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator-(Vec a, Vec b)     { return { vsubq_f64(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator*(Vec a, Vec b)     { return { vmulq_f64(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator/(Vec a, Vec b)     { return { vdivq_f64(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec fmadd(Vec a, Vec b, Vec c)  { return { vfmaq_f64(c.raw, a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec fnmadd(Vec a, Vec b, Vec c) { return { vfmsq_f64(c.raw, a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec abs(Vec v)                  { return { vabsq_f64(v.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec max(Vec a, Vec b)           { return { vmaxnmq_f64(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE unsigned gt_mask(Vec a, Vec b)  { uint64x2_t m = vcgtq_f64(a.raw, b.raw); return static_cast<unsigned>((vgetq_lane_u64(m, 0) & 1u) | ((vgetq_lane_u64(m, 1) & 1u) << 1)); }
    friend RECLU_ALWAYS_INLINE unsigned ge_mask(Vec a, Vec b)  { uint64x2_t m = vcgeq_f64(a.raw, b.raw); return static_cast<unsigned>((vgetq_lane_u64(m, 0) & 1u) | ((vgetq_lane_u64(m, 1) & 1u) << 1)); }
    friend RECLU_ALWAYS_INLINE unsigned eq_mask(Vec a, Vec b)  { uint64x2_t m = vceqq_f64(a.raw, b.raw); return static_cast<unsigned>((vgetq_lane_u64(m, 0) & 1u) | ((vgetq_lane_u64(m, 1) & 1u) << 1)); }
    friend RECLU_ALWAYS_INLINE Vec    hmax_bcast(Vec v)        { return { vdupq_n_f64(vmaxnmvq_f64(v.raw)) }; }
    friend RECLU_ALWAYS_INLINE double hsum(Vec v)              { return vaddvq_f64(v.raw); }
};

#endif

#if defined(__AVX512F__)

template <>
struct Vec<8> {
    __m512d raw;
    static constexpr int width = 8;

    static RECLU_ALWAYS_INLINE Vec load(const double* p)        { return { _mm512_loadu_pd(p) }; }
    static RECLU_ALWAYS_INLINE Vec broadcast(double x)          { return { _mm512_set1_pd(x) }; }
    static RECLU_ALWAYS_INLINE Vec zero()                       { return { _mm512_setzero_pd() }; }
    RECLU_ALWAYS_INLINE void   store(double* p) const           { _mm512_storeu_pd(p, raw); }
    RECLU_ALWAYS_INLINE double lane0() const                    { return _mm_cvtsd_f64(_mm512_castpd512_pd128(raw)); }
    template <int D> RECLU_ALWAYS_INLINE Vec<D> narrow() const {
        static_assert(D == 1 || D == 2 || D == 4 || D == 8, "invalid narrow target");
        if constexpr (D == 8)      return *this;
        else if constexpr (D == 4) return { _mm512_castpd512_pd256(raw) };
        else if constexpr (D == 2) return { _mm512_castpd512_pd128(raw) };
        else                       return { lane0() };
    }

    friend RECLU_ALWAYS_INLINE Vec operator+(Vec a, Vec b)     { return { _mm512_add_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator-(Vec a, Vec b)     { return { _mm512_sub_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator*(Vec a, Vec b)     { return { _mm512_mul_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec operator/(Vec a, Vec b)     { return { _mm512_div_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec fmadd(Vec a, Vec b, Vec c)  { return { _mm512_fmadd_pd(a.raw, b.raw, c.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec fnmadd(Vec a, Vec b, Vec c) { return { _mm512_fnmadd_pd(a.raw, b.raw, c.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec abs(Vec v)                  { return { _mm512_abs_pd(v.raw) }; }
    friend RECLU_ALWAYS_INLINE Vec max(Vec a, Vec b)           { return { _mm512_max_pd(a.raw, b.raw) }; }
    friend RECLU_ALWAYS_INLINE unsigned gt_mask(Vec a, Vec b)  { return static_cast<unsigned>(_mm512_cmp_pd_mask(a.raw, b.raw, _CMP_GT_OQ)); }
    friend RECLU_ALWAYS_INLINE unsigned ge_mask(Vec a, Vec b)  { return static_cast<unsigned>(_mm512_cmp_pd_mask(a.raw, b.raw, _CMP_GE_OQ)); }
    friend RECLU_ALWAYS_INLINE unsigned eq_mask(Vec a, Vec b)  { return static_cast<unsigned>(_mm512_cmp_pd_mask(a.raw, b.raw, _CMP_EQ_OQ)); }
    friend RECLU_ALWAYS_INLINE Vec hmax_bcast(Vec v) {
        Vec<4> m4 = hmax_bcast(max(Vec<4>{ _mm512_castpd512_pd256(v.raw) },
                                   Vec<4>{ _mm512_extractf64x4_pd(v.raw, 1) }));
        return { _mm512_broadcastsd_pd(_mm256_castpd256_pd128(m4.raw)) };
    }
    friend RECLU_ALWAYS_INLINE double hsum(Vec v) {
        return hsum(Vec<4>{ _mm512_castpd512_pd256(v.raw) } +
                    Vec<4>{ _mm512_extractf64x4_pd(v.raw, 1) });
    }
};

#endif

// --- 2. ColVec<W, MR> & Tile<W, MR, NB> -------------------------------------

template <int W, int MR>
struct ColVec {
    Vec<W> r[MR];
    static RECLU_ALWAYS_INLINE ColVec load(const double* RECLU_RESTRICT p) {
        ColVec out;
        RECLU_FULL_UNROLL
        for (int i = 0; i < MR; ++i) out.r[i] = Vec<W>::load(p + W * i);
        return out;
    }
};

template <int W, int MR, int NB>
struct Tile {
    Vec<W> c[MR][NB];

    static RECLU_ALWAYS_INLINE Tile zero() {
        Tile t;
        RECLU_FULL_UNROLL
        for (int i = 0; i < MR; ++i)
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) t.c[i][j] = Vec<W>::zero();
        return t;
    }

    static RECLU_ALWAYS_INLINE Tile load(const double* RECLU_RESTRICT A, std::ptrdiff_t lda) {
        Tile t;
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j)
            RECLU_FULL_UNROLL
            for (int i = 0; i < MR; ++i)
                t.c[i][j] = Vec<W>::load(A + j * lda + W * i);
        return t;
    }

    RECLU_ALWAYS_INLINE void store(double* RECLU_RESTRICT A, std::ptrdiff_t lda) const {
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j)
            RECLU_FULL_UNROLL
            for (int i = 0; i < MR; ++i)
                c[i][j].store(A + j * lda + W * i);
    }

    RECLU_ALWAYS_INLINE ColVec<W, MR> col0() const {
        ColVec<W, MR> out;
        RECLU_FULL_UNROLL
        for (int i = 0; i < MR; ++i) out.r[i] = c[i][0];
        return out;
    }

    friend RECLU_ALWAYS_INLINE Tile operator+(const Tile& a, const Tile& b) {
        Tile t;
        RECLU_FULL_UNROLL
        for (int i = 0; i < MR; ++i)
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) t.c[i][j] = a.c[i][j] + b.c[i][j];
        return t;
    }

    // Rank-1 outer-product update: C -= l * u^T (narrowing u from W_u -> W).
    template <int W_u>
    RECLU_ALWAYS_INLINE void fnmadd_outer(const ColVec<W, MR>& l, const Vec<W_u> (&u)[NB]) {
        RECLU_FULL_UNROLL
        for (int j = 0; j < NB; ++j) {
            const Vec<W> uj = u[j].template narrow<W>();
            RECLU_FULL_UNROLL
            for (int i = 0; i < MR; ++i)
                c[i][j] = fnmadd(l.r[i], uj, c[i][j]);
        }
    }

    // Multi-bank left-looking panel dot (requires k_len % BANKS == 0):
    //   C -= A_row(0:W*MR-1, 0:k_len-1) * B(0:k_len-1, 0:NB-1)
    template <int BANKS>
    RECLU_ALWAYS_INLINE void sub_panel_dot(int k_len,
        const double* RECLU_RESTRICT A_row, std::ptrdiff_t lda,
        const double* RECLU_RESTRICT B, std::ptrdiff_t ldb)
    {
        static_assert(BANKS == 1 || BANKS == 2 || BANKS == 4, "BANKS must be 1, 2, or 4");
        Tile acc[BANKS];
        acc[0] = *this;
        RECLU_FULL_UNROLL
        for (int b = 1; b < BANKS; ++b) acc[b] = Tile::zero();

        for (int k = 0; k < k_len; k += BANKS) {
            RECLU_FULL_UNROLL
            for (int b = 0; b < BANKS; ++b) {
                Vec<W> u[NB];
                RECLU_FULL_UNROLL
                for (int j = 0; j < NB; ++j) u[j] = Vec<W>::broadcast(B[k + b + j * ldb]);
                acc[b].fnmadd_outer(ColVec<W, MR>::load(A_row + (k + b) * lda), u);
            }
        }

        if constexpr (BANKS == 1)      *this = acc[0];
        else if constexpr (BANKS == 2) *this = acc[0] + acc[1];
        else                           *this = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
};

// --- 3. Unified row-sweep driver & boolean specialization helper ------------

template <int W, int MR>
struct RowChunk { static constexpr int width = W, mr = MR; };

template <typename Fn>
RECLU_ALWAYS_INLINE decltype(auto) dispatch_bool(bool flag, Fn&& fn) {
    return flag ? fn(std::true_type{}) : fn(std::false_type{});
}

template <int W, int NB>
RECLU_ALWAYS_INLINE int align_peel_rows(const double* ptr, std::ptrdiff_t lda) {
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    if (RECLU_UNLIKELY((addr & 7u) != 0)) return 0;
    const std::uintptr_t elem = addr >> 3;
    if (NB == 1 || (lda & (W - 1)) == 0)
        return static_cast<int>((static_cast<std::uintptr_t>(W) - (elem & (W - 1))) & (W - 1));
    if constexpr (W >= 4) { if ((lda & 1) == 0) return static_cast<int>(elem & 1u); }
    return 0;
}

template <int W, int MR, int NB, bool Peel, bool NoUnroll = false, typename Fn>
RECLU_ALWAYS_INLINE void sweep_rows(int m, const double* align_ptr,
                                    std::ptrdiff_t lda, Fn&& step)
{
    int i = 0;
    if constexpr (Peel) {
        if (m >= 2 * W) {
            const int peel = align_peel_rows<W, NB>(align_ptr, lda);
            if (peel & 1) { step(RowChunk<1, 1>{}, i); i += 1; }
            if constexpr (W >= 4) { if (peel & 2) { step(RowChunk<2, 1>{}, i); i += 2; } }
            if constexpr (W >= 8) { if (peel & 4) { step(RowChunk<4, 1>{}, i); i += 4; } }
        }
    }

    if constexpr (NoUnroll) {
        RECLU_NO_UNROLL
        for (; i + W * MR <= m; i += W * MR) step(RowChunk<W, MR>{}, i);
    } else {
        for (; i + W * MR <= m; i += W * MR) step(RowChunk<W, MR>{}, i);
    }

    if constexpr (MR >= 4) { if (i + 2 * W <= m) { step(RowChunk<W, 2>{}, i); i += 2 * W; } }
    if constexpr (MR > 1)  { for (; i + W <= m; i += W) step(RowChunk<W, 1>{}, i); }
    if constexpr (W >= 8)  { if (i + 4 <= m) { step(RowChunk<4, 1>{}, i); i += 4; } }
    if constexpr (W >= 4)  { if (i + 2 <= m) { step(RowChunk<2, 1>{}, i); i += 2; } }
    if (i < m) step(RowChunk<1, 1>{}, i);
}

// Multi-column strided-row dot:
//   dst[j * ldb] -= sum_{k=0..k_len-1} a_row[k * lda] * B[k + j * ldb], j = 0..NB-1
template <int W, int NB>
RECLU_ALWAYS_INLINE void sub_strided_row_dot(int k_len,
    const double* RECLU_RESTRICT a_row, std::ptrdiff_t lda,
    const double* RECLU_RESTRICT B, std::ptrdiff_t ldb,
    double* RECLU_RESTRICT dst)
{
    Vec<W> s0[NB], s1[NB];
    RECLU_FULL_UNROLL
    for (int j = 0; j < NB; ++j) s0[j] = s1[j] = Vec<W>::zero();

    sweep_rows<W, 2, 1, false>(k_len, nullptr, 0, [&](auto chunk, int k) {
        constexpr int CW = decltype(chunk)::width, CM = decltype(chunk)::mr;
        RECLU_FULL_UNROLL
        for (int ii = 0; ii < CM; ++ii) {
            const Vec<CW> l = Vec<CW>::gather(a_row + (k + CW * ii) * lda, lda);
            Vec<W> (&acc)[NB] = (ii == 0) ? s0 : s1;
            RECLU_FULL_UNROLL
            for (int j = 0; j < NB; ++j) {
                const Vec<CW> b = Vec<CW>::load(B + j * ldb + k + CW * ii);
                if constexpr (CW == W) acc[j] = fmadd(l, b, acc[j]);
                else                   acc[j] = acc[j] + Vec<W>::zext(l * b);
            }
        }
    });

    RECLU_FULL_UNROLL
    for (int j = 0; j < NB; ++j) dst[j * ldb] -= hsum(s0[j] + s1[j]);
}

#endif // RECLU_SIMD_HPP
