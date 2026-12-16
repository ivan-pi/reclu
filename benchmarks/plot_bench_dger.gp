# Plot bench_dger results: GFLOP/s versus panel size n (column 2 = kernel, 3 = GFLOP/s).
# Usage: GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_dger.gp dger.dat

if (!exists("ARGC") || ARGC < 1) { print "usage: gnuplot -c " . ARG0 . " <results-file>"; exit }
datafile = ARG1
if (!exists("strategies")) {
    strategies = "dger_blas dger_c dger_nested dger_col dger_dc dger_forall"
}
ptitle  = "Rank-1 update: A = A + alpha*x*y^T strategies"
pxlabel = "n (panel size)"
pylabel = "throughput (GFLOP/s)"

load "plot_lines.gp"
