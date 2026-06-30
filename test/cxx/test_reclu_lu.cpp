/* Basic correctness tests for reclu_lu.
 *
 * Each factorization is checked by reconstructing P*A from the computed L, U
 * and pivots and comparing against the original matrix. Singular detection and
 * the argument-checking paths are exercised too. Exit code 0 means all passed.
 *
 * Matrices are stored in std::array (fixed size) and passed around as
 * std::span, so the helpers are decoupled from the underlying storage. */

#include "reclu.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <span>

static int failures = 0;

static void check(bool ok, const char *name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

/* Test matrices are tiny; bound the permutation scratch accordingly. */
constexpr int kMaxDim = 16;

/* Max |P*Aorig - L*U| for a column-major m-by-n factorization. L and U are
 * read straight from the packed result and their product is formed on the
 * fly, so no scratch matrices are allocated. */
static double recon_err(int m, int n, int lda,
                        std::span<const double> Aorig,
                        std::span<const double> packed,
                        std::span<const int> ipiv) {
    assert(m <= kMaxDim);
    const int mn = std::min(m, n);

    /* Reproduce the row permutation P from the recorded swaps: perm[i] is the
     * original row that ends up in row i. */
    std::array<int, kMaxDim> perm{};
    for (int r = 0; r < m; r++) perm[r] = r;
    for (int k = 0; k < mn; k++) std::swap(perm[k], perm[ipiv[k] - 1]);

    double e = 0.0;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double lu = 0.0;
            for (int k = 0; k < mn; k++) {
                const double lik = (i == k) ? 1.0
                                 : (i > k)  ? packed[i + k * lda]
                                            : 0.0;
                const double ukj = (k <= j) ? packed[k + j * lda] : 0.0;
                lu += lik * ukj;
            }
            const double pa = Aorig[perm[i] + j * lda];
            e = std::max(e, std::fabs(pa - lu));
        }
    }
    return e;
}

/* Factor a copy of Aorig (into `work`) and check P*A = L*U with info == 0.
 * When lda > m the rows m..lda-1 of each column are outside the factored block
 * and must be left untouched -- a kernel that writes past row m of its leading
 * dimension would corrupt them. */
static void check_factor(const char *name, int m, int n, int lda,
                         std::span<const double> Aorig,
                         std::span<double> work,
                         std::span<int> ipiv) {
    std::copy(Aorig.begin(), Aorig.end(), work.begin());
    int info = -99;
    reclu_lu(m, n, work.data(), lda, ipiv.data(), &info);
    const double err = recon_err(m, n, lda, Aorig,
                                 std::span<const double>(work), ipiv);
    bool pad_ok = true;
    for (int j = 0; j < n && pad_ok; j++)
        for (int i = m; i < lda; i++)
            if (work[i + j * lda] != Aorig[i + j * lda]) { pad_ok = false; break; }
    std::printf("    %s: info=%d  max|P*A - L*U|=%.2e\n", name, info, err);
    check(info == 0 && err < 1e-12 && pad_ok, name);
}

int main() {
    /* Square matrix that requires pivoting. */
    {
        constexpr int m = 3, n = 3, lda = 3;
        std::array<double, 9> Aorig{2, 4, -2,  1, -6, 7,  1, 0, 2};
        std::array<double, 9> work{};
        std::array<int, 3> ipiv{};
        check_factor("3x3", m, n, lda, Aorig, work, ipiv);
    }
    /* Tall (more rows than columns). */
    {
        constexpr int m = 4, n = 2, lda = 4;
        std::array<double, 8> Aorig{4, 3, 2, 1,  1, 5, 9, 2};
        std::array<double, 8> work{};
        std::array<int, 2> ipiv{};
        check_factor("4x2 tall", m, n, lda, Aorig, work, ipiv);
    }
    /* Wide (more columns than rows). */
    {
        constexpr int m = 2, n = 5, lda = 2;
        std::array<double, 10> Aorig{1, 6, 2, 7, 3, 8, 4, 9, 5, 10};
        std::array<double, 10> work{};
        std::array<int, 2> ipiv{};
        check_factor("2x5 wide", m, n, lda, Aorig, work, ipiv);
    }
    /* Identity should factor with no interchanges and info = 0. */
    {
        constexpr int m = 3, n = 3, lda = 3;
        std::array<double, 9> Aorig{1, 0, 0,  0, 1, 0,  0, 0, 1};
        std::array<double, 9> work{};
        std::array<int, 3> ipiv{};
        check_factor("3x3 identity", m, n, lda, Aorig, work, ipiv);
    }

    /* Odd extents (not a multiple of any SIMD lane width) with a contiguous
     * leading dimension, so the kernels run a non-trivial scalar remainder. */
    {
        constexpr int m = 7, n = 5, lda = 7;
        std::array<double, lda * n> Aorig{};
        for (int j = 0; j < n; j++)
            for (int i = 0; i < lda; i++)
                Aorig[i + j * lda] = (i == j ? 10.0 : 0.0) + ((3 * i + 5 * j) % 11) + 1;
        std::array<double, lda * n> work{};
        std::array<int, std::min(m, n)> ipiv{};
        check_factor("7x5 odd", m, n, lda, Aorig, work, ipiv);
    }

    /* Padded leading dimension (lda > m): the sub-block layout a blocked driver
     * or a caller factoring a leading sub-matrix would pass. The tail rows
     * m..lda-1 carry a sentinel that check_factor verifies stays untouched. */
    {
        constexpr int m = 5, n = 4, lda = 8;
        std::array<double, lda * n> Aorig{};
        for (auto &v : Aorig) v = -7e30;            /* sentinel for padding rows */
        for (int j = 0; j < n; j++)
            for (int i = 0; i < m; i++)
                Aorig[i + j * lda] = (i == j ? 8.0 : 0.0) + ((2 * i + 7 * j) % 13) + 1;
        std::array<double, lda * n> work{};
        std::array<int, std::min(m, n)> ipiv{};
        check_factor("5x4 lda=8", m, n, lda, Aorig, work, ipiv);
    }

    /* Singular: column 1 is entirely zero, so the step-2 pivot is exactly zero
     * regardless of how the trailing update rounds. (A cancellation case such
     * as col1 == col0 only cancels to an exact zero without FMA contraction;
     * the FMA-based ISPC kernel leaves a ~1e-16 residual, which is correct but
     * would not be flagged as a zero pivot.) */
    {
        constexpr int m = 3, n = 3, lda = 3;
        std::array<double, 9> A{1, 2, 3,  0, 0, 0,  4, 5, 6};
        std::array<int, 3> ipiv{};
        int info = -99;
        reclu_lu(m, n, A.data(), lda, ipiv.data(), &info);
        check(info == 2, "singular info=2");
    }

    /* Argument checking. */
    {
        std::array<double, 1> A{1.0};
        std::array<int, 1> ipiv{};
        int info = -99;
        reclu_lu(-1, 1, A.data(), 1, ipiv.data(), &info); check(info == -1, "m<0 -> info=-1");
        reclu_lu(1, -1, A.data(), 1, ipiv.data(), &info); check(info == -2, "n<0 -> info=-2");
        reclu_lu(3,  3, A.data(), 2, ipiv.data(), &info); check(info == -4, "lda<m -> info=-4");
        reclu_lu(0,  5, A.data(), 1, ipiv.data(), &info); check(info ==  0, "m=0 quick return");
        reclu_lu(5,  0, A.data(), 5, ipiv.data(), &info); check(info ==  0, "n=0 quick return");
    }

    if (failures == 0) {
        std::printf("\nAll tests passed.\n");
        return 0;
    }
    std::printf("\n%d test(s) FAILED.\n", failures);
    return 1;
}
