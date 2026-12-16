# Plot bench_crossover results: throughput (GFLOP/s) versus matrix size n, one
# line per swept crossover/blocksize value, for a single kernel.
#
# Usage:
#   ./benchmarks/bench_crossover > cross.dat
#   GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_crossover.gp cross.dat
#   GNUPLOT_LIB=benchmarks gnuplot -e "cvals='8 16 24 32'; kindex=1; refindex=2" \
#       -c benchmarks/plot_bench_crossover.gp cross.dat

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot -c benchmarks/plot_bench_crossover.gp <results-file>"
    exit
}
datafile = ARG1

if (!exists("outfile")) {
    dot = 0
    do for [i=1:strlen(datafile)] { if (datafile[i:i] eq '.') { dot = i } }
    outfile = (dot > 0 ? datafile[1:dot-1] : datafile) . '.png'
}

if (!exists("cvals"))    { cvals = "8 12 16 20 24 32 48" }
if (!exists("kindex"))   { kindex = 0 }
if (!exists("refindex")) { refindex = -1 }

ncols = words(cvals)

set terminal pngcairo size 900,580 enhanced font "Helvetica,11"
set output outfile

load "palette.gp"

set title "LU throughput vs. crossover / blocksize" noenhanced font "Helvetica-Bold,13"
set xlabel "n (matrix size)"
set ylabel "throughput (GFLOP/s)"
set logscale x 2
set format x "%g"
set offsets 0, 0, graph 0.22, 0
set key top left noenhanced font "Helvetica,10"

if (refindex >= 0) {
    plot for [j=1:ncols] datafile index kindex \
        using 1:(column(j+1)) with linespoints lw 2.0 ps 1.0 \
        title "crossover ".word(cvals, j), \
        datafile index refindex using 1:2 with linespoints \
        lw 2.0 lc rgb "#222222" dt 2 pt 4 ps 1.0 title "dgetrf (LAPACK)"
} else {
    plot for [j=1:ncols] datafile index kindex \
        using 1:(column(j+1)) with linespoints lw 2.0 ps 1.0 \
        title "crossover ".word(cvals, j)
}
