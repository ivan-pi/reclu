# Plot idamax_bench results: throughput (Gelem/s) versus panel size n, one line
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
# extension replaced by .png (idamax.dat -> idamax.png).
#
# Usage:
#   ./benchmarks/idamax_bench > idamax.dat
#   gnuplot -c benchmarks/plot_idamax.gp idamax.dat            # -> idamax.png
#
#   # interactive window instead of a PNG:
#   gnuplot -p -e "interactive=1" -c benchmarks/plot_idamax.gp idamax.dat

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot [-p -e \"interactive=1\"] -c \\"
    print "           benchmarks/plot_idamax.gp <results-file>"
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

# Strategies in plotting order. Edit this list (and ycol/ylabel below) to reuse
# the script for another driver, e.g. rank1_update's GFLOP/s table.
strategies = "idamax maxloc loop_runmax reclu loop_cmp chunk8 chunk16 chunk32"
ycol   = 3
ylabel = "throughput (Gelem/s)"

if (!exists("interactive")) {
    set terminal pngcairo size 800,600 enhanced font "Helvetica,12"
    set output outfile
}

set title "Pivot search: maxloc(abs(a)) strategies"
set xlabel "n (elements)"
set ylabel ylabel
set logscale x 10
set xtics (5, 10, 20, 50, 100, 200, 500, 1000)
set grid xtics ytics
# strategy names contain underscores; noenhanced stops them becoming subscripts
set key top left noenhanced
set yrange [0:*]

plot for [s in strategies] \
    "< awk -v k=".s." '$2==k' ".datafile \
    using 1:ycol with linespoints lw 2 pt 7 ps 1.2 title s
