# Plot bench_crossover results: throughput (GFLOP/s) versus matrix size n, one
# line per swept crossover/blocksize value, for a single kernel.
#
# The benchmark writes one gnuplot "index" block per kernel (separated by two
# blank lines), each a wide table: column 1 is the matrix size n, and the
# remaining columns are GFLOP/s, one per crossover value. A commented header
# names the columns, e.g.:
#
#   # kernel: reclu_rlu
#   #       n            c8           c16           c24           c32
#         128         8.339         8.262         8.486         7.215
#
# Pick the kernel block with `kindex` (0 = first block emitted, 1 = second).
# The crossover values used as line titles default to the benchmark's own
# default sweep; override them (and kindex) to match your run, e.g.
#
#   gnuplot -e "cvals='8 16 24 32'; kindex=1" \
#           -c benchmarks/plot_bench_crossover.gp cross.dat
#
# The data file is a positional argument; the image name is that file with its
# extension replaced by .png (cross.dat -> cross.png).
#
# Usage:
#   ./benchmarks/bench_crossover > cross.dat
#   gnuplot -c benchmarks/plot_bench_crossover.gp cross.dat        # -> cross.png

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot -c benchmarks/plot_bench_crossover.gp <results-file>"
    exit
}
datafile = ARG1

# Output image: strip the extension (last '.') and append .png.
if (!exists("outfile")) {
    dot = 0
    do for [i=1:strlen(datafile)] { if (datafile[i:i] eq '.') { dot = i } }
    outfile = (dot > 0 ? datafile[1:dot-1] : datafile) . '.png'
}

# Crossover values (line titles), in the same order as the data columns.
# Must match the --crossover list passed to the benchmark.
if (!exists("cvals")) {
    cvals = "8 12 16 20 24 32 48"
}
# Which kernel block to plot (0-based index, matching the emission order:
# reclu_rlu then reclu_relapack_dgetrf when both are run).
if (!exists("kindex")) {
    kindex = 0
}

ncols = words(cvals)

set terminal pngcairo size 800,600 enhanced font "Helvetica,12"
set output outfile

set title "LU throughput vs. crossover/blocksize"
set xlabel "n (matrix size)"
set ylabel "throughput (GFLOP/s)"
set grid xtics ytics
set key top left noenhanced
set yrange [0:*]

# Column j+1 holds GFLOP/s for the j-th crossover value; title it accordingly.
plot for [j=1:ncols] datafile index kindex \
    using 1:(column(j+1)) with linespoints lw 2 pt 7 ps 1.1 \
    title "crossover ".word(cvals, j)
