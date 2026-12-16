# Shared gnuplot driver for single-panel throughput line plots (plot_bench_*.gp).
#
# Caller sets `datafile` (or passes it as ARG1) and defaults before loading:
#   strategies  space-separated list of kernel/strategy names to plot
#   kcol        1-based column holding the kernel name (default: 2)
#   ycol        1-based column holding the y-value     (default: 3)
#   ptitle      plot title
#   pxlabel     x-axis label
#   pylabel     y-axis label                           (default: "throughput (GFLOP/s)")
#   logx        1 for log10 x-axis, 0 for linear       (default: 1)
#
# Usage from any wrapper script:
#   GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_<name>.gp <file>
# Override strategies or output path via -e, e.g.:
#   GNUPLOT_LIB=benchmarks gnuplot -e "strategies='reclu dgetrf'; outfile='out.png'" \
#       -c benchmarks/plot_bench_lu.gp lu.dat

if (!exists("datafile")) {
    if (!exists("ARGC") || ARGC < 1) {
        print "usage: gnuplot -c " . ARG0 . " <results-file>"
        exit
    }
    datafile = ARG1
}

if (!exists("outfile")) {
    dot = 0
    do for [i=1:strlen(datafile)] { if (datafile[i:i] eq '.') { dot = i } }
    outfile = (dot > 0 ? datafile[1:dot-1] : datafile) . '.png'
}

if (!exists("kcol"))    { kcol = 2 }
if (!exists("ycol"))    { ycol = 3 }
if (!exists("pylabel")) { pylabel = "throughput (GFLOP/s)" }
if (!exists("logx"))    { logx = 1 }

load "palette.gp"   # Set1 9-color cycle (resolved via GNUPLOT_LIB=benchmarks)

set terminal pngcairo size 800,600 enhanced font "Helvetica,12"
set output outfile

set title ptitle
set xlabel pxlabel
set ylabel pylabel
if (logx) { set logscale x 10 }
set grid xtics ytics
set key top left noenhanced
set yrange [0:*]

plot for [s in strategies] \
    "< awk -v k=".s." '$".kcol."==k' ".datafile \
    using 1:ycol with linespoints lw 2 pt 7 ps 1.2 title s
