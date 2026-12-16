# Plot bench_ltri_solve results: throughput (GFLOP/s) versus triangle order n,
# one line per solve variant, with a logarithmic size axis.
#
# The benchmark table has the variant name in column 2 and GFLOP/s in column 3:
#
#         n  kernel               GFLOP/s        solves       time(s)
#         8  dtrsm                   0.94       1064960     5.059E-01
#         8  ltri_solve              2.87       3211264     5.018E-01
#
# As in plot_bench_dger.gp we shell out to awk once per variant, keeping only
# the rows whose second field equals the wanted name (this also drops the
# header, the dashed rule, the blank separators, the "All correctness checks
# passed." line, and any leading "# Accelerate threading = ..." comment).
#
# The data file is a positional argument; the image name is that file with its
# extension (.dat, .txt, .out) replaced by .png (ltri.dat -> ltri.png).
#
# Usage:
#   ./benchmarks/bench_ltri_solve 8 256 8 > ltri.dat
#   gnuplot -c benchmarks/plot_bench_ltri_solve.gp ltri.dat     # -> ltri.png

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot -c benchmarks/plot_bench_ltri_solve.gp <results-file>"
    exit
}
datafile = ARG1

# Output image: strip the extension (last '.') and append .png.
if (!exists("outfile")) {
    dot = 0
    do for [i=1:strlen(datafile)] { if (datafile[i:i] eq '.') { dot = i } }
    outfile = (dot > 0 ? datafile[1:dot-1] : datafile) . '.png'
}

# Variants in plotting order (vendor DTRSM first as the reference ceiling).
# Override from the command line, e.g.
#   gnuplot -e "strategies='dtrsm ltri_solve'" -c plot_bench_ltri_solve.gp ...
if (!exists("strategies")) {
    strategies = "dtrsm ltri_solve ltri_solve_c ltri_solve_f ltri_solve_blk ltri_solve_rank1 ltri_solve_dot"
}

load "palette.gp"   # per-strategy line colors (set GNUPLOT_LIB=benchmarks; see README)

ycol   = 3
ylabel = "throughput (GFLOP/s)"

set terminal pngcairo size 800,600 enhanced font "Helvetica,12"
set output outfile

set title "Unit-lower triangular solve: L X = B strategies"
set xlabel "n (triangle order, r = n RHS)"
set ylabel ylabel
set logscale x 10
#set logscale y
set grid xtics ytics
# variant names contain underscores; noenhanced stops them becoming subscripts
set key top left noenhanced
set yrange [0:*]

plot for [s in strategies] \
    "< awk -v k=".s." '$2==k' ".datafile \
    using 1:ycol with linespoints lw 2 pt 7 ps 1.2 title s
