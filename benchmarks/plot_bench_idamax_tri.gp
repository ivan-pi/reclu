# Plot bench_idamax_tri results: throughput (Gelem/s) versus matrix order N, one
# line per pivot-search strategy, with a logarithmic size axis.
#
# Identical table layout to bench_idamax (strategy name in column 2, Gelem/s in
# column 3), so the same awk-per-strategy trick applies -- only the size axis and
# title differ. Here N is the matrix order and each pass scans the full lower
# triangle (N(N+1)/2 elements), the pivot pass of a right-looking factorization:
#
#         n  kernel              Gelem/s         iters       time(s)
#         5  idamax                0.311      16777216     8.087E-01
#         5  maxloc                0.453      16777216     5.551E-01
#
# The data file is a positional argument; the image name is that file with its
# extension (.dat, .txt, .out) replaced by .png (idamax_tri.dat -> idamax_tri.png).
#
# Usage:
#   ./benchmarks/bench_idamax_tri > idamax_tri.dat
#   gnuplot -c benchmarks/plot_bench_idamax_tri.gp idamax_tri.dat  # -> idamax_tri.png

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot -c benchmarks/plot_bench_idamax_tri.gp <results-file>"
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
#   gnuplot -e 'strategies="findmax blas turbo find_pivot_c"' -c plot_bench_idamax_tri.gp ...
if (!exists("strategies")) {
    strategies = "idamax maxloc loop_runmax reclu loop_cmp chunk8 chunk16 chunk32 find_pivot_c"
}

# Explicit, stable colors -- one per strategy, in the same order as `strategies`.
# Without this, gnuplot auto-assigns colors from its default linetype cycle in
# plotting order, and that cycle wraps after 8 colors: with 9 strategies the 9th
# (find_pivot_c) wrapped back onto color 1 (idamax) and the two were
# indistinguishable. Pinning colors keeps each strategy's color fixed regardless
# of how many are plotted. Colorblind-friendly (Okabe-Ito) palette, extended;
# override with -e 'colors="#... #..."' to match a custom `strategies` list.
if (!exists("colors")) {
    colors = "#9400D3 #009E73 #56B4E9 #E69F00 #B8860B #0072B2 #D55E00 #000000 #CC79A7"
}
ycol   = 3
ylabel = "throughput (Gelem/s)"

set terminal pngcairo size 800,600 enhanced font "Helvetica,12"
set output outfile

set title "Pivot search over the lower triangle (right-looking LU pass)"
set xlabel "N (matrix order)"
set ylabel ylabel
set logscale x 10
set grid xtics ytics
# strategy names contain underscores; noenhanced stops them becoming subscripts
set key top left noenhanced
set yrange [0:*]

# Iterate by index so each strategy can be paired with its color in `colors`
# (gnuplot has no zip over two string lists). The modulo lets `colors` be shorter
# than `strategies` without error -- it just recycles, but the default lists match.
plot for [i=1:words(strategies)] \
    "< awk -v k=".word(strategies,i)." '$2==k' ".datafile \
    using 1:ycol with linespoints lw 2 pt 7 ps 1.2 \
    lc rgb word(colors, 1 + (i-1) % words(colors)) \
    title word(strategies,i)
