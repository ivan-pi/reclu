# Plot rank1_update benchmark results: throughput (GFLOP/s) versus panel size n,
# one line per kernel, with a logarithmic size axis.
#
# The benchmark table has the kernel name in column 2 and GFLOP/s in column 3:
#
#         n  kernel              GFLOP/s         iters       time(s)
#         5  dger_nested           0.123      67108864     7.415E-01
#         5  dger_col              0.456      33554432     5.991E-01
#
# We let gnuplot shell out to awk once per kernel, keeping only the rows whose
# second field equals the wanted kernel name (this also drops the header, the
# dashed rule, and the blank separator lines). No pre-processing step needed.
#
# The data file is a positional argument; the image name is that file with its
# extension replaced by .png (rank1.dat -> rank1.png).
#
# Usage:
#   ./benchmarks/rank1_update_bench > rank1.dat
#   gnuplot -c benchmarks/plot_rank1_update.gp rank1.dat       # -> rank1.png
#
#   # interactive window instead of a PNG:
#   gnuplot -p -e "interactive=1" -c benchmarks/plot_rank1_update.gp rank1.dat

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot [-p -e \"interactive=1\"] -c \\"
    print "           benchmarks/plot_rank1_update.gp <results-file>"
    exit
}
datafile = ARG1

# Output image = input name with its extension swapped for .png. Scan back to
# the last '.', but stop at a '/' so an extensionless path with a dotted parent
# directory is left intact.
if (!exists("outfile")) {
    i = strlen(datafile)
    while (i > 0 && datafile[i:i] ne '.' && datafile[i:i] ne '/') { i = i - 1 }
    if (i > 0 && datafile[i:i] eq '.') {
        outfile = datafile[1:i-1] . '.png'
    } else {
        outfile = datafile . '.png'
    }
}

# Kernels in plotting order. Edit this list to add/remove kernels.
strategies = "dger dger_c dger_nested dger_col dger_dc dger_forall dger_arr dger_elem dger_pack dger_ptr_matmul dger_reshape"
ycol   = 3
ylabel = "throughput (GFLOP/s)"

if (!exists("interactive")) {
    set terminal pngcairo size 800,600 enhanced font "Helvetica,12"
    set output outfile
}

set title "Rank-1 update: A = A + alpha*x*y^T strategies"
set xlabel "n (panel size)"
set ylabel ylabel
set logscale x 10
set xtics (5, 10, 20, 50, 100, 200, 500)
set grid xtics ytics
# kernel names contain underscores; noenhanced stops them becoming subscripts
set key top left noenhanced
set yrange [0:*]

plot for [s in strategies] \
    "< awk -v k=".s." '$2==k' ".datafile \
    using 1:ycol with linespoints lw 2 pt 7 ps 1.2 title s
