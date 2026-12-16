# Plot bench_lu results: throughput (GFLOP/s) versus matrix size n, one line
# per kernel, with a logarithmic size axis.
#
# The benchmark table has the kernel name in column 3 and GFLOP/s in column 4:
#
#      n    lda  kernel                 GFLOP/s         iters       time(s)
#     10     10  reclu                    0.123      67108864     7.415E-01
#     10     10  dgetrf                   0.456      33554432     5.991E-01
#
# We let gnuplot shell out to awk once per kernel, keeping only the rows whose
# third field equals the wanted kernel name (this also drops the header, the
# dashed rule, and the blank separator lines). No pre-processing step needed.
#
# The data file is a positional argument; the image name is that file with its
# extension (.dat, .txt, .out) replaced by .png (lu.dat -> lu.png).
#
# Usage:
#   ./benchmarks/bench_lu > lu.dat
#   gnuplot -c benchmarks/plot_bench_lu.gp lu.dat              # -> lu.png

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot -c benchmarks/plot_bench_lu.gp <results-file>"
    exit
}
datafile = ARG1

# Output image: strip the extension (last '.') and append .png.
if (!exists("outfile")) {
    dot = 0
    do for [i=1:strlen(datafile)] { if (datafile[i:i] eq '.') { dot = i } }
    outfile = (dot > 0 ? datafile[1:dot-1] : datafile) . '.png'
}

# Kernels in plotting order. Override on the command line to match your data,
# e.g. gnuplot -e "strategies='reclu dgetrf'" -c plot_bench_lu.gp lu.dat
# dgemm/dtrsm are the level-3 BLAS upper bounds (cf. plot them as ceilings).
if (!exists("strategies")) {
    strategies = "naive_cxx reclu_f reclu_f4 reclu_rlu_f reclu reclu_cxx reclu_rlu dgetrf dgemm dtrsm LinearAlgebra RF_generic_lufact RecursiveFactorization"
}

load "palette.gp"   # per-strategy line colors (set GNUPLOT_LIB=benchmarks; see README)

ycol   = 4
ylabel = "throughput (GFLOP/s)"

set terminal pngcairo size 800,600 enhanced font "Helvetica,12"
set output outfile

set title "LU factorization throughput"
set xlabel "n (matrix size)"
set ylabel ylabel
# linear x axis: the size sweep here is short, so a log axis adds no clarity
set grid xtics ytics
# kernel names contain underscores; noenhanced stops them becoming subscripts
set key top left noenhanced
set yrange [0:*]

plot for [s in strategies] \
    "< awk -v k=".s." '$3==k' ".datafile \
    using 1:ycol with linespoints lw 2 pt 7 ps 1.2 title s
