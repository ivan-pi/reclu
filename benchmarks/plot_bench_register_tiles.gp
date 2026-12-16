# Plot register-tiling sweep results from bench_register_tiles:
# Grouped bar chart comparing (RB x NB) register tiles across n = 40, 48, 120
# for both rank-1 DGER and production rank-4 DGER4 (* marks shipped default).
#
# Usage:
#   ./build-bench/benchmarks/bench_register_tiles > tiles.dat
#   GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_register_tiles.gp tiles.dat

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot -c benchmarks/plot_bench_register_tiles.gp <results-file>"
    exit
}
datafile = ARG1

if (!exists("outfile")) {
    dot = 0
    do for [i=1:strlen(datafile)] { if (datafile[i:i] eq '.') { dot = i } }
    outfile = (dot > 0 ? datafile[1:dot-1] : datafile) . '.png'
}

set terminal pngcairo size 1200,540 enhanced font "Helvetica,11"
set output outfile

load "palette.gp"

set multiplot layout 1,2 title "Register-Tiling Sweep (RB rows x NB cols, LU walk; * = shipped default)" noenhanced font "Helvetica-Bold,13" \
    margins 0.06, 0.98, 0.14, 0.87 spacing 0.08, 0.10

set style data histogram
set style histogram cluster gap 1.2
set style fill solid 0.85 border lc rgb '#333333'
set boxwidth 0.9
set grid ytics back lc rgb '#e0e0e0' lt 1 lw 0.8
unset xtics
set xtics nomirror out scale 0.6 rotate by -30 left noenhanced
set offsets 0, 0, graph 0.18, 0
set key top left noenhanced font "Helvetica,10"

cmd1 = sprintf("< awk '/=== SECTION:/{on=($3==\"DGER1_TILES\"); next} on && NF==5 && $1!=\"tile\" {print}' %s", datafile)
cmd4 = sprintf("< awk '/=== SECTION:/{on=($3==\"DGER4_TILES\"); next} on && NF==5 && $1!=\"tile\" {print}' %s", datafile)

set title "Rank-1 DGER (dger_kernel<RB, NB>)" noenhanced font "Helvetica-Bold,11"
set xlabel "register tile (RB x NB)"
set ylabel "throughput (GFLOP/s)"
plot cmd1 using 2:xtic(1) lt 1 title "n = 40", \
     cmd1 using 3         lt 3 title "n = 48", \
     cmd1 using 4         lt 2 title "n = 120"

set title "Rank-4 DGER4 (production panel_lu update)" noenhanced font "Helvetica-Bold,11"
set xlabel "register tile (RB x NB)"
set ylabel "throughput (GFLOP/s)"
plot cmd4 using 2:xtic(1) lt 1 title "n = 40", \
     cmd4 using 3         lt 3 title "n = 48", \
     cmd4 using 4         lt 2 title "n = 120"

unset multiplot
