# Shared gnuplot driver for single-panel throughput line plots (plot_bench_*.gp).
#
# Caller sets `datafile` (or passes it as ARG1) and defaults before loading:
#   strategies  space-separated list of kernel/strategy names to plot
#   kcol        1-based column holding the kernel name (default: 2)
#   ycol        1-based column holding the y-value     (default: 3)
#   ptitle      plot title
#   pxlabel     x-axis label
#   pylabel     y-axis label                           (default: "throughput (GFLOP/s)")
#   logx        log base for x-axis (default: 2; 0 for linear)
#
# Usage:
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
if (!exists("logx"))    { logx = 2 }

set terminal pngcairo size 900,580 enhanced font "Helvetica,11"
set output outfile

load "palette.gp"   # unified colors, markers, border, grid, yrange, key

set title ptitle noenhanced font "Helvetica-Bold,13"
set xlabel pxlabel
set ylabel pylabel
if (logx > 0) {
    set logscale x logx
    set format x "%g"
}
set offsets 0, 0, graph 0.22, 0
set key top left noenhanced font "Helvetica,10"

plot for [s in strategies] \
    "< awk -v k=".s." '$".kcol."==k' ".datafile \
    using 1:ycol with linespoints lw 2.0 ps 1.0 title s
