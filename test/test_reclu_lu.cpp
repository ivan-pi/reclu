/* Basic correctness tests for reclu_lu.
 *
 * Each factorization is checked by reconstructing P*A from the computed L, U
 * and pivots and comparing against the original matrix. Singular detection and
 * the argument-checking paths are exercised too. Exit code 0 means all passed. */

#include "reclu.h"

#include <cmath>
#include <cstdio>
#include <vector>
#include <algorithm>

static int failures = 0;

static void check(bool ok, const char *name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

/* Max |P*A_orig - L*U| for a column-major m-by-n factorization in `A`. */
static double recon_err(int m, int n, int lda,
                        const std::vector<double> &Aorig,
                        const std::vector<double> &A,
                        const std::vector<int> &ipiv) {
    const int mn = std::min(m, n);
    std::vector<double> L(m * mn, 0.0), U(mn * n, 0.0);
    for (int j = 0; j < n; j++)
        for (int i = 0; i < m; i++) {
            const double v = A[i + j * lda];
            if (i > j) { if (j < mn) L[i + j * m] = v; }
            else       { if (i < mn) U[i + j * mn] = v; }
        }
    for (int i = 0; i < mn; i++) L[i + i * m] = 1.0;

    std::vector<double> LU(m * n, 0.0);
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < mn; k++) s += L[i + k * m] * U[k + j * mn];
            LU[i + j * m] = s;
        }

    /* Apply the recorded row interchanges to a copy of the original. */
    std::vector<double> PA = Aorig;
    for (int k = 0; k < mn; k++) {
        const int p = ipiv[k] - 1;
        if (p != k)
            for (int j = 0; j < n; j++)
                std::swap(PA[k + j * lda], PA[p + j * lda]);
    }

    double e = 0.0;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
            e = std::max(e, std::fabs(PA[i + j * lda] - LU[i + j * m]));
    return e;
}

static void test_factor(const char *name, int m, int n, int lda,
                        std::vector<double> Aorig) {
    std::vector<double> A = Aorig;
    std::vector<int> ipiv(std::max(1, std::min(m, n)));
    int info = -99;
    reclu_lu(m, n, A.data(), lda, ipiv.data(), &info);
    const double err = recon_err(m, n, lda, Aorig, A, ipiv);
    std::printf("    %s: info=%d  max|P*A - L*U|=%.2e\n", name, info, err);
    check(info == 0 && err < 1e-12, name);
}

int main() {
    /* Square matrix that requires pivoting. */
    test_factor("3x3", 3, 3, 3, {2, 4, -2,  1, -6, 7,  1, 0, 2});
    /* Tall (more rows than columns). */
    test_factor("4x2 tall", 4, 2, 4, {4, 3, 2, 1,  1, 5, 9, 2});
    /* Wide (more columns than rows). */
    test_factor("2x5 wide", 2, 5, 2, {1, 6, 2, 7, 3, 8, 4, 9, 5, 10});
    /* Identity should factor with no interchanges and info=0. */
    test_factor("3x3 identity", 3, 3, 3, {1, 0, 0,  0, 1, 0,  0, 0, 1});

    /* Singular: column 1 equals column 0 -> zero pivot at step 2. */
    {
        int m = 3, n = 3, lda = 3, info = -99;
        std::vector<double> A = {1, 2, 3,  1, 2, 3,  0, 1, 0};
        std::vector<int> ipiv(3);
        reclu_lu(m, n, A.data(), lda, ipiv.data(), &info);
        check(info == 2, "singular info=2");
    }

    /* Argument checking. */
    {
        int ipiv = 0, info = -99; double a = 1.0;
        reclu_lu(-1, 1, &a, 1, &ipiv, &info); check(info == -1, "m<0 -> info=-1");
        reclu_lu(1, -1, &a, 1, &ipiv, &info); check(info == -2, "n<0 -> info=-2");
        reclu_lu(3,  3, &a, 2, &ipiv, &info); check(info == -4, "lda<m -> info=-4");
        reclu_lu(0,  5, &a, 1, &ipiv, &info); check(info ==  0, "m=0 quick return");
        reclu_lu(5,  0, &a, 5, &ipiv, &info); check(info ==  0, "n=0 quick return");
    }

    if (failures == 0) {
        std::printf("\nAll tests passed.\n");
        return 0;
    }
    std::printf("\n%d test(s) FAILED.\n", failures);
    return 1;
}
