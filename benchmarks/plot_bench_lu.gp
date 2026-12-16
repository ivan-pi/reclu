# Plot bench_lu results: GFLOP/s versus matrix size n (column 3 = kernel, 4 = GFLOP/s).
# Usage: GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_lu.gp lu.dat

if (!exists("ARGC") || ARGC < 1) { print "usage: gnuplot -c " . ARG0 . " <results-file>"; exit }
datafile = ARG1
if (!exists("strategies")) {
    strategies = "naive_cxx reclu_f reclu_f4 reclu_rlu_f reclu reclu_rlu dgetrf dgemm dtrsm LinearAlgebra RF_generic_lufact RecursiveFactorization"
}
kcol    = 3
ycol    = 4
logx    = 0
ptitle  = "LU factorization throughput"
pxlabel = "n (matrix size)"
pylabel = "throughput (GFLOP/s)"

load "plot_lines.gp"
