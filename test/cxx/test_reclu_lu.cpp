// C++ public API invariant test suite for reclu.h:
//   reclu_lu, reclu_rlu, reclu_rlu_tuned, reclu_ltri_solve, reclu_laswp.

#include "reclu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

extern "C" std::int32_t find_pivot_c(const double *a, std::int32_t n);

namespace {

int g_checks   = 0;
int g_failures = 0;

void assert_ok(bool ok, const char *label) {
    ++g_checks;
    if (!ok) {
        std::printf("[FAIL] %s\n", label);
        ++g_failures;
    }
}

using LuFn = void (*)(int, int, double *, int, int *, int *);

void rlu_bs4(int m, int n, double *A, int lda, int *ipiv, int *info) {
    reclu_rlu_tuned(m, n, A, lda, ipiv, info, 4, 4);
}

double mat_norm1(int m, int n, const double *A, int lda) {
    double best = 0.0;
    for (int j = 0; j < n; ++j) {
        double s = 0.0;
        for (int i = 0; i < m; ++i) s += std::fabs(A[i + j * lda]);
        best = std::max(best, s);
    }
    return best;
}

void verify_lu(const char *tag, LuFn fn, int m, int n, int lda,
               const std::vector<double> &Aorig, int expect_info = 0)
{
    constexpr double eps = std::numeric_limits<double>::epsilon();
    constexpr double sentinel = -7.25e30;
    const int mn = std::min(m, n);

    std::vector<double> work(static_cast<std::size_t>(lda) * (n + 2), sentinel);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            work[i + j * lda] = Aorig[i + j * lda];

    std::vector<int> ipiv(std::max(mn, 1), -99);
    int info = -99;
    fn(m, n, work.data(), lda, ipiv.data(), &info);

    char lbl[128];
    std::snprintf(lbl, sizeof(lbl), "%s %dx%d ld=%d info", tag, m, n, lda);
    assert_ok(info == expect_info, lbl);

    // Padding untouched
    bool pad_ok = true;
    for (int j = 0; j < n + 2 && pad_ok; ++j) {
        int i0 = (j < n) ? m : 0;
        for (int i = i0; i < lda; ++i)
            if (work[i + j * lda] != sentinel) { pad_ok = false; break; }
    }
    std::snprintf(lbl, sizeof(lbl), "%s %dx%d ld=%d padding", tag, m, n, lda);
    assert_ok(pad_ok, lbl);
    if (mn == 0) return;

    // Pivot bounds + |L(i,j)| <= 1 + 2*eps
    bool piv_ok = true, l_ok = true, fin_ok = true;
    for (int k = 0; k < mn; ++k)
        if (ipiv[k] < k + 1 || ipiv[k] > m) piv_ok = false;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            if (!std::isfinite(work[i + j * lda])) fin_ok = false;
    for (int j = 0; j < mn; ++j)
        for (int i = j + 1; i < m; ++i)
            if (std::fabs(work[i + j * lda]) > 1.0 + 2.0 * eps) l_ok = false;

    std::snprintf(lbl, sizeof(lbl), "%s %dx%d ld=%d bounds/L/finite", tag, m, n, lda);
    assert_ok(piv_ok && l_ok && fin_ok, lbl);
    if (!piv_ok || !fin_ok) return;

    // Scaled backward error ||PA - LU||_1 / (max(m,n) * ||A||_1 * eps)
    std::vector<int> perm(m);
    for (int i = 0; i < m; ++i) perm[i] = i;
    for (int k = 0; k < mn; ++k) std::swap(perm[k], perm[ipiv[k] - 1]);

    std::vector<double> diff(static_cast<std::size_t>(m) * n);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double lu = 0.0;
            const int kmax = std::min(mn, std::min(i + 1, j + 1));
            for (int k = 0; k < kmax; ++k) {
                const double lik = (i == k) ? 1.0 : work[i + k * lda];
                const double ukj = work[k + j * lda];
                lu += lik * ukj;
            }
            diff[i + j * m] = Aorig[perm[i] + j * lda] - lu;
        }
    }
    const double na = mat_norm1(m, n, Aorig.data(), lda);
    const double nr = mat_norm1(m, n, diff.data(), m);
    const bool ok_res = (na == 0.0) ? (nr == 0.0)
        : (nr / (static_cast<double>(std::max(m, n)) * na * eps) <= 50.0);
    std::snprintf(lbl, sizeof(lbl), "%s %dx%d ld=%d ||PA-LU||_1", tag, m, n, lda);
    assert_ok(ok_res, lbl);
}

void test_variant(const char *tag, LuFn fn) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    const int sizes[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 25, 33, 49, 65};
    for (int s : sizes) {
        // Square contiguous & padded
        for (int pad : {0, 3}) {
            const int lda = s + pad;
            std::vector<double> A(static_cast<std::size_t>(lda) * s);
            for (double &v : A) v = dist(rng);
            verify_lu(tag, fn, s, s, lda, A);
        }
        // Tall & wide
        if (s <= 33) {
            const int m = s + 5, n = s, lda = m + 3;
            std::vector<double> A(static_cast<std::size_t>(lda) * n);
            for (double &v : A) v = dist(rng);
            verify_lu(tag, fn, m, n, lda, A);
        }
        if (s <= 33) {
            const int m = s, n = s + 5, lda = m + 1;
            std::vector<double> A(static_cast<std::size_t>(lda) * n);
            for (double &v : A) v = dist(rng);
            verify_lu(tag, fn, m, n, lda, A);
        }
    }

    // Singular column sweep + reconstruction
    {
        const int n = 19;
        std::vector<double> base(n * n);
        for (double &v : base) v = dist(rng);
        for (int i = 0; i < n; ++i) base[i + i * n] += n;

        std::vector<double> A = base;
        for (int i = 0; i < n; ++i) A[i + 11 * n] = 0.0;
        verify_lu(tag, fn, n, n, n, A, /*expect_info=*/12);
    }

    // Subnormal pivot (sfmin direct-division guard)
    {
        const int n = 9;
        std::vector<double> A(n * n, 0.0);
        for (int i = 0; i < n; ++i) A[i + i * n] = 1e-315;
        for (int i = 1; i < n; ++i) A[i] = 0.5e-315;
        std::vector<int> ipiv(n);
        int info = -1;
        fn(n, n, A.data(), n, ipiv.data(), &info);
        bool ok = (info == 0);
        for (double v : A) if (!std::isfinite(v)) ok = false;
        assert_ok(ok, "subnormal sfmin guard");
    }

    // Argument checks & quick returns
    {
        double a = 1.0;
        int ip = 0, info = -99;
        fn(-1,  1, &a, 1, &ip, &info); assert_ok(info == -1, "m<0");
        fn( 1, -1, &a, 1, &ip, &info); assert_ok(info == -2, "n<0");
        fn( 3,  3, &a, 2, &ip, &info); assert_ok(info == -4, "lda<m");
        fn( 0,  5, &a, 1, &ip, &info); assert_ok(info ==  0, "m=0");
        fn( 5,  0, &a, 5, &ip, &info); assert_ok(info ==  0, "n=0");
    }
}

void test_ltri_and_laswp_c_api() {
    std::mt19937 rng(99);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    // Test reclu_ltri_solve directly with NaN-poisoned diag/upper/padding
    for (int t : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 25, 33, 64}) {
        for (int r : {1, 3, 4, 7, 13}) {
            const int lda = t + 3, ldb = t + 5;
            std::vector<double> A(lda * t, qnan);
            for (int j = 0; j < t; ++j)
                for (int i = j + 1; i < t; ++i)
                    A[i + j * lda] = dist(rng);

            std::vector<double> B(ldb * r), Bref(ldb * r);
            for (double &v : B) v = dist(rng);
            Bref = B;

            for (int j = 0; j < r; ++j)
                for (int k = 0; k < t - 1; ++k)
                    for (int i = k + 1; i < t; ++i)
                        Bref[i + j * ldb] -= A[i + k * lda] * Bref[k + j * ldb];

            reclu_ltri_solve(t, r, A.data(), lda, B.data(), ldb);

            double max_err = 0.0, scale = 1.0;
            for (int j = 0; j < r; ++j)
                for (int i = 0; i < t; ++i) {
                    scale = std::max(scale, std::fabs(Bref[i + j * ldb]));
                    max_err = std::max(max_err, std::fabs(B[i + j * ldb] - Bref[i + j * ldb]));
                }
            const double tol = 100.0 * std::numeric_limits<double>::epsilon() * std::max(t, 8) * scale;
            assert_ok(std::isfinite(max_err) && max_err <= tol, "reclu_ltri_solve");
        }
    }

    // Test reclu_laswp across the 32-column cache-blocking boundary
    for (int ncol : {0, 1, 7, 31, 32, 33, 64, 65, 97}) {
        const int m = 19, lda = 23, np = 12;
        std::vector<double> A(static_cast<std::size_t>(lda) * std::max(ncol, 1));
        for (std::size_t idx = 0; idx < A.size(); ++idx) A[idx] = static_cast<double>(idx + 1);
        std::vector<double> Aref = A;
        std::vector<int> ipiv(np);
        for (int i = 0; i < np; ++i) ipiv[i] = i + 1 + ((i * 5) % (m - i));

        reclu_laswp(np, ipiv.data(), A.data(), lda, ncol);
        for (int i = 0; i < np; ++i) {
            const int ip = ipiv[i] - 1;
            for (int j = 0; j < ncol; ++j) std::swap(Aref[i + j * lda], Aref[ip + j * lda]);
        }
        assert_ok(A == Aref, "reclu_laswp");
    }
}

void test_dgetrs_c_api() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    const double sentinel = -7.25e30;
    const double eps = std::numeric_limits<double>::epsilon();

    // 1. Illegal argument checks (LAPACK DGETRS info codes)
    {
        double a = 1.0, b = 1.0;
        int ipiv = 1, info = 0;
        reclu_dgetrs('X', 1, 1, &a, 1, &ipiv, &b, 1, &info); assert_ok(info == -1, "dgetrs bad trans");
        reclu_dgetrs('N', -1, 1, &a, 1, &ipiv, &b, 1, &info); assert_ok(info == -2, "dgetrs n<0");
        reclu_dgetrs('N', 1, -1, &a, 1, &ipiv, &b, 1, &info); assert_ok(info == -3, "dgetrs nrhs<0");
        reclu_dgetrs('N', 2, 1, &a, 1, &ipiv, &b, 2, &info); assert_ok(info == -5, "dgetrs lda<n");
        reclu_dgetrs('N', 2, 1, &a, 2, &ipiv, &b, 1, &info); assert_ok(info == -8, "dgetrs ldb<n");
        reclu_dgetrs('N', 0, 1, &a, 1, &ipiv, &b, 1, &info); assert_ok(info == 0,  "dgetrs n=0");
        reclu_dgetrs('N', 1, 0, &a, 1, &ipiv, &b, 1, &info); assert_ok(info == 0,  "dgetrs nrhs=0");
    }

    // 2. Comprehensive (n, nrhs, trans, stride) residual + padding checks
    //    Includes stack-vs-heap boundary (n=260 > 256) and BLAS DTRSM crossover.
    const int sizes[]  = {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 24, 31, 32, 33, 48, 65, 96, 128, 260};
    const int nrhss[]  = {1, 2, 3, 4, 5, 7, 8, 9, 16, 33};
    const char trs[]   = {'N', 'n', 'T', 't', 'C'};

    for (int n : sizes) {
        const int lda = n + 3;
        std::vector<double> Aorig(static_cast<std::size_t>(lda) * n, sentinel);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                Aorig[i + static_cast<std::size_t>(j) * lda] = dist(rng);
        for (int i = 0; i < n; ++i)
            Aorig[i + static_cast<std::size_t>(i) * lda] += 2.0;

        std::vector<double> LU = Aorig;
        std::vector<int> ipiv(n);
        int info = 0;
        reclu_rlu(n, n, LU.data(), lda, ipiv.data(), &info);
        assert_ok(info == 0, "dgetrs setup lu");

        // Infinity norm of A (and A^T = 1-norm of A)
        double normA_inf = 0.0, normA_1 = 0.0;
        for (int i = 0; i < n; ++i) {
            double rsum = 0.0, csum = 0.0;
            for (int j = 0; j < n; ++j) {
                rsum += std::fabs(Aorig[i + static_cast<std::size_t>(j) * lda]);
                csum += std::fabs(Aorig[j + static_cast<std::size_t>(i) * lda]);
            }
            normA_inf = std::max(normA_inf, rsum);
            normA_1   = std::max(normA_1, csum);
        }

        for (int nrhs : nrhss) {
            // Keep runtime snappy on n=260 while still hitting both SIMD and BLAS paths
            if (n >= 128 && (nrhs == 3 || nrhs == 5 || nrhs == 7 || nrhs == 9)) continue;
            const int ldb = n + 5;
            std::vector<double> B0(static_cast<std::size_t>(ldb) * nrhs, sentinel);
            for (int r = 0; r < nrhs; ++r)
                for (int i = 0; i < n; ++i)
                    B0[i + static_cast<std::size_t>(r) * ldb] = dist(rng);

            for (char tr : trs) {
                if (n >= 65 && (tr == 'n' || tr == 't' || tr == 'C')) continue;
                std::vector<double> X = B0;
                reclu_dgetrs(tr, n, nrhs, LU.data(), lda, ipiv.data(), X.data(), ldb, &info);
                assert_ok(info == 0, "dgetrs info");

                // Padding untouched
                bool pad_ok = true;
                for (int r = 0; r < nrhs && pad_ok; ++r)
                    for (int i = n; i < ldb; ++i)
                        if (X[i + static_cast<std::size_t>(r) * ldb] != sentinel) pad_ok = false;
                assert_ok(pad_ok, "dgetrs padding");

                // Compute max column-wise backward residual ||op(A)*x - b||_inf
                const bool is_n = (tr == 'N' || tr == 'n');
                const double nA = is_n ? normA_inf : normA_1;
                double worst = 0.0;
                for (int r = 0; r < nrhs; ++r) {
                    double nx = 0.0, nb = 0.0, nr_err = 0.0;
                    for (int i = 0; i < n; ++i) {
                        nx = std::max(nx, std::fabs(X[i + static_cast<std::size_t>(r) * ldb]));
                        nb = std::max(nb, std::fabs(B0[i + static_cast<std::size_t>(r) * ldb]));
                        double ax = 0.0;
                        if (is_n) {
                            for (int j = 0; j < n; ++j)
                                ax += Aorig[i + static_cast<std::size_t>(j) * lda]
                                    * X[j + static_cast<std::size_t>(r) * ldb];
                        } else {
                            for (int j = 0; j < n; ++j)
                                ax += Aorig[j + static_cast<std::size_t>(i) * lda]
                                    * X[j + static_cast<std::size_t>(r) * ldb];
                        }
                        nr_err = std::max(nr_err, std::fabs(ax - B0[i + static_cast<std::size_t>(r) * ldb]));
                    }
                    const double denom = (nA * nx + nb) * static_cast<double>(std::max(n, 4)) * eps;
                    worst = std::max(worst, nr_err / std::max(denom, 1e-300));
                }
                assert_ok(std::isfinite(worst) && worst <= 50.0, "dgetrs residual");
            }
        }
    }

    // 3. Subnormal diagonal (exercises sfmin scalar IEEE fallback)
    {
        const int n = 8, nrhs = 4;
        const double tiny = 1e-310;
        std::vector<double> A(n * n, 0.0), B(n * nrhs);
        for (int i = 0; i < n; ++i) A[i + i * n] = tiny;
        for (int r = 0; r < nrhs; ++r)
            for (int i = 0; i < n; ++i)
                B[i + r * n] = tiny * static_cast<double>(i + 1 + r);
        std::vector<double> LU = A;
        std::vector<int> ipiv(n);
        int info = 0;
        reclu_lu(n, n, LU.data(), n, ipiv.data(), &info);
        assert_ok(info == 0, "dgetrs subnormal lu");

        for (char tr : {'N', 'T'}) {
            std::vector<double> X = B;
            reclu_dgetrs(tr, n, nrhs, LU.data(), n, ipiv.data(), X.data(), n, &info);
            assert_ok(info == 0, "dgetrs subnormal info");
            double max_err = 0.0;
            for (int r = 0; r < nrhs; ++r)
                for (int i = 0; i < n; ++i)
                    max_err = std::max(max_err, std::fabs(X[i + r * n] - static_cast<double>(i + 1 + r)));
            assert_ok(std::isfinite(max_err) && max_err <= 1e-12, "dgetrs subnormal accuracy");
        }
    }

    // 4. NaN-diagonal pivot tie-breaking (diagonal row wins when diag is NaN)
    {
        const int n = 10;
        std::vector<double> A(n * n, 0.0);
        for (int i = 0; i < n; ++i) A[i + i * n] = 2.0;
        A[4 + 4 * n] = std::numeric_limits<double>::quiet_NaN();
        A[7 + 4 * n] = 5.0; // finite subdiagonal entry must NOT beat NaN diagonal
        std::vector<int> ipiv(n);
        int info = 0;
        reclu_lu(n, n, A.data(), n, ipiv.data(), &info);
        assert_ok(ipiv[4] == 5, "lu NaN diagonal keeps row k");
    }
}

void test_find_pivot_edge_cases() {
    auto scalar_ref = [](const double *a, std::int32_t n) -> std::int32_t {
        if (n < 1) return 0;
        std::int32_t best_idx = 0;
        double best_val = std::fabs(a[0]);
        for (std::int32_t i = 1; i < n; ++i) {
            const double av = std::fabs(a[i]);
            if (av > best_val) {
                best_val = av;
                best_idx = i;
            }
        }
        return best_idx + 1;
    };

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf  = std::numeric_limits<double>::infinity();
    const double tiny = 1e-310;

    assert_ok(find_pivot_c(nullptr, 0) == 0, "find_pivot_c n=0");
    assert_ok(find_pivot_c(nullptr, -5) == 0, "find_pivot_c n<0");

    // Exhaustive sizes across all 8-byte alignment offsets mod 64B
    std::mt19937 rng(2026);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    bool rand_ok = true;
    bool tie_ok  = true;
    bool nan_ok  = true;
    bool inf_ok  = true;

    std::vector<double> buf(640);
    const std::int32_t check_sizes[] = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 18, 20, 24, 30, 31, 32, 33, 47, 48, 49, 63, 64, 65,
        100, 127, 128, 129, 255, 256, 257, 300, 511, 512, 513, 577, 600
    };
    for (std::int32_t off = 0; off < 8; ++off) {
        double *v = buf.data() + off;
        for (std::int32_t n : check_sizes) {
            for (std::int32_t i = 0; i < n; ++i) v[i] = dist(rng);
            if (find_pivot_c(v, n) != scalar_ref(v, n)) rand_ok = false;

            // Tie across block/alignment boundaries (earliest index must win)
            if (n >= 20) {
                std::fill(v, v + n, 1.0);
                const std::int32_t p = (n >= 520) ? 511 : (n >= 70 ? 63 : 15);
                v[p - 1] = -9.0;
                v[p]     =  9.0;
                v[p + 1] = -9.0;
                if (find_pivot_c(v, n) != p) tie_ok = false;
            }

            // Same-lane NaN must not poison a larger finite maximum in the same SIMD block
            if (n >= 16) {
                std::fill(v, v + n, 5.0);
                v[0] = 10.0;
                const std::int32_t pos = (n >= 520) ? 512 : (n >= 80 ? 64 : 0);
                if (pos == 0) {
                    v[0] = 20.0;
                    v[4] = qnan;
                    v[8] = 5.0;
                    v[12] = 5.0;
                    if (find_pivot_c(v, n) != 1) nan_ok = false;
                } else {
                    v[pos]      = 20.0;
                    v[pos + 4]  = qnan;
                    v[pos + 8]  = 5.0;
                    v[pos + 12] = 5.0;
                    if (find_pivot_c(v, n) != pos + 1) nan_ok = false;
                }
            }

            // All-NaN returns 1
            std::fill(v, v + n, qnan);
            if (find_pivot_c(v, n) != 1) nan_ok = false;

            // Subnormal and -Inf
            std::fill(v, v + n, -0.0);
            v[n - 1] = -tiny;
            if (find_pivot_c(v, n) != n) inf_ok = false;
            v[n / 2] = -inf;
            if (find_pivot_c(v, n) != n / 2 + 1) inf_ok = false;
        }
    }
    assert_ok(rand_ok, "find_pivot_c random sizes & alignments");
    assert_ok(tie_ok,  "find_pivot_c boundary ties");
    assert_ok(nan_ok,  "find_pivot_c same-lane & all-NaN");
    assert_ok(inf_ok,  "find_pivot_c subnormal & inf");

#if !defined(__aarch64__) && !defined(__ARM_NEON)
    // Netlib IDAMAX / scalar parity: NaN at a[0] keeps index 1 even if finite values follow
    bool nan0_ok = true;
    for (std::int32_t n : {4, 7, 8, 12, 16, 20, 32, 64, 256, 512}) {
        std::vector<double> v(n, 5.0);
        v[0] = qnan;
        v[n - 1] = 100.0;
        if (find_pivot_c(v.data(), n) != 1) nan0_ok = false;
    }
    assert_ok(nan0_ok, "find_pivot_c NaN at a[0] returns 1");
#endif
}

} // namespace

int main() {
    test_variant("reclu_lu",        reclu_lu);
    test_variant("reclu_rlu",       reclu_rlu);
    test_variant("reclu_rlu_bs4",   rlu_bs4);
    test_ltri_and_laswp_c_api();
    test_dgetrs_c_api();
    test_find_pivot_edge_cases();

    if (g_failures == 0) {
        std::printf("ALL C++ API INVARIANT TESTS PASSED (%d checks).\n", g_checks);
        return 0;
    }
    std::printf("%d of %d C++ API checks FAILED.\n", g_failures, g_checks);
    return 1;
}
