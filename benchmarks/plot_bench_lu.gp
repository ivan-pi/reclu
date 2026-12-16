# Plot bench_lu results: GFLOP/s versus matrix size n (column 3 = kernel, 4 = GFLOP/s).
# Pass `large=1` (via -e) to plot the large-scale Level-3 subset (reclu_rlu vs dgetrf/dgemm).
# Usage: GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_lu.gp lu.dat

if (!exists("ARGC") || ARGC < 1) { print "usage: gnuplot -c " . ARG0 . " <results-file>"; exit }
datafile = ARG1

if (!exists("large")) { large = 0 }
if (!exists("strategies")) {
    if (large) {
        strategies = "reclu_rlu reclu_rlu_f dgetrf dgemm"
    } else {
        strategies = "reclu_rlu reclu reclu_rlu_f reclu_f reclu_f4 naive_cxx dgetrf dgemm dtrsm LinearAlgebra RF_generic_lufact RecursiveFactorization"
    }
}
kcol    = 3
ycol    = 4
if (!exists("logx"))    { logx = 2 }
if (!exists("ptitle"))  { ptitle = (large ? "Large-scale LU factorization throughput" : "LU factorization throughput") }
pxlabel = "n (matrix size)"
pylabel = "throughput (GFLOP/s)"

load "plot_lines.gp"
