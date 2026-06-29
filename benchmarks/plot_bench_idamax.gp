# Plot bench_idamax results: throughput (Gelem/s) versus panel size n, one line
# per pivot-search strategy, with a logarithmic size axis.
#
# The benchmark table has the strategy name in column 2 and Gelem/s in column 3:
#
#         n  kernel              Gelem/s         iters       time(s)
#         5  idamax                0.453      67108864     7.415E-01
#         5  maxloc                0.280      33554432     5.991E-01
#
# We let gnuplot shell out to awk once per strategy, keeping only the rows whose
# second field equals the wanted kernel name (this also drops the header, the
# dashed rule, and the blank separator lines). No pre-processing step needed.
#
# The data file is a positional argument; the image name is that file with its
# extension (.dat, .txt, .out) replaced by .png (idamax.dat -> idamax.png).
#
# Usage:
#   ./benchmarks/bench_idamax > idamax.dat
#   gnuplot -c benchmarks/plot_bench_idamax.gp idamax.dat      # -> idamax.png

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot -c benchmarks/plot_bench_idamax.gp <results-file>"
    exit
}
datafile = ARG1

# Output image: strip the extension (last '.') and append .png.
if (!exists("outfile")) {
    dot = 0
    do for [i=1:strlen(datafile)] { if (datafile[i:i] eq '.') { dot = i } }
    outfile = (dot > 0 ? datafile[1:dot-1] : datafile) . '.png'
}

# Strategies in plotting order. Edit this list to add/remove strategies, or
# override it on the command line with
#   gnuplot -e 'strategies="findmax blas turbo neon"' -c plot_bench_idamax.gp ...
if (!exists("strategies")) {
    strategies = "idamax maxloc loop_runmax reclu loop_cmp chunk8 chunk16 chunk32 find_pivot_c"
}

# Line colors come from the shared palette next to this script, which redefines
# linetypes 1-9 (ColorBrewer Set1) and extends the linetype cycle to nine. The
# plot loop below uses the automatic linetype cycle, which otherwise wraps after
# eight colors: with 9 strategies the 9th (find_pivot_c) reused color 1 (idamax)
# and the two were indistinguishable. Resolved relative to this script's
# directory (ARG0) so the caller's working directory is irrelevant.
slash = 0
do for [i=1:strlen(ARG0)] { if (ARG0[i:i] eq '/') { slash = i } }
load (slash > 0 ? ARG0[1:slash] : "") . "palette.gp"

ycol   = 3
ylabel = "throughput (Gelem/s)"

set terminal pngcairo size 800,600 enhanced font "Helvetica,12"
set output outfile

set title "Pivot search: maxloc(abs(a)) strategies"
set xlabel "n (elements)"
set ylabel ylabel
set logscale x 10
set grid xtics ytics
# strategy names contain underscores; noenhanced stops them becoming subscripts
set key top left noenhanced
set yrange [0:*]

plot for [s in strategies] \
    "< awk -v k=".s." '$2==k' ".datafile \
    using 1:ycol with linespoints lw 2 pt 7 ps 1.2 title s
