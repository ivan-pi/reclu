# Plot bench_ltri_solve results: GFLOP/s versus triangle order n (column 2 = kernel, 3 = GFLOP/s).
# Usage: GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_ltri_solve.gp ltri.dat

if (!exists("ARGC") || ARGC < 1) { print "usage: gnuplot -c " . ARG0 . " <results-file>"; exit }
datafile = ARG1
if (!exists("strategies")) {
    strategies = "dtrsm ltri_solve ltri_solve_c ltri_solve_f ltri_solve_blk ltri_solve_rank1 ltri_solve_dot"
}
ptitle  = "Unit-lower triangular solve: L X = B strategies"
pxlabel = "n (triangle order, r = n RHS)"
pylabel = "throughput (GFLOP/s)"

load "plot_lines.gp"
