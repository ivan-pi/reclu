# Plot bench_idamax results: Gelem/s versus vector length n (column 2 = kernel, 3 = Gelem/s).
# Usage: GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_idamax.gp idamax.dat

if (!exists("ARGC") || ARGC < 1) { print "usage: gnuplot -c " . ARG0 . " <results-file>"; exit }
datafile = ARG1
if (!exists("strategies")) {
    strategies = "idamax maxloc loop_runmax reclu loop_cmp chunk8 chunk16 chunk32 find_pivot_c"
}
ptitle  = "Pivot search: maxloc(abs(a)) strategies"
pxlabel = "n (elements)"
pylabel = "throughput (Gelem/s)"

load "plot_lines.gp"
