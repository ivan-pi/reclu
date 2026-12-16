# Plot bench_dgetrs results: throughput (GFLOP/s) versus matrix order n,
# arranged as a 2x3 multiplot over nrhs = 1, 2, 4, 8, 16, 32.
#
# Expected table columns from bench_dgetrs:
#      n   nrhs   reclu(GF/s)    fort(GF/s)  scalar(GF/s)  lapack(GF/s)     vs_lap    vs_fort
#
# Sections are delimited by "=== TRANS='N' ..." and "=== TRANS='T' ...".
# Set `trans='T'` on the command line to plot the transpose section (default 'N').
#
# Usage:
#   ./build-bench/benchmarks/bench_dgetrs > dgetrs.dat
#   GNUPLOT_LIB=benchmarks gnuplot -c benchmarks/plot_bench_dgetrs.gp dgetrs.dat
#   GNUPLOT_LIB=benchmarks gnuplot -e "trans='T'; outfile='dgetrs_T.png'" \
#       -c benchmarks/plot_bench_dgetrs.gp dgetrs.dat

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot -c benchmarks/plot_bench_dgetrs.gp <results-file>"
    exit
}
datafile = ARG1

if (!exists("trans")) {
    trans = "N"
}

if (!exists("outfile")) {
    dot = 0
    do for [i=1:strlen(datafile)] { if (datafile[i:i] eq '.') { dot = i } }
    base = (dot > 0 ? datafile[1:dot-1] : datafile)
    outfile = base . "_" . trans . ".png"
}

if (!exists("nrhs_list")) {
    nrhs_list = "1 2 4 8 16 32"
}

load "palette.gp"

set terminal pngcairo size 1200,760 enhanced font "Helvetica,11"
set output outfile

if (trans eq "N") {
    maintitle = "LU triangular solve: A X = B  (TRANS='N', single-threaded)"
} else {
    maintitle = "LU triangular solve: A^T X = B  (TRANS='T', single-threaded)"
}

set multiplot layout 2,3 title maintitle font "Helvetica-Bold,14" \
    margins 0.06, 0.98, 0.08, 0.90 spacing 0.06, 0.11

set grid xtics ytics
set yrange [0:*]
set offsets 0, 0, graph 0.24, 0
set key top left noenhanced font "Helvetica,10"

idx = 0
do for [r in nrhs_list] {
    idx = idx + 1
    set title sprintf("nrhs = %s", r) font "Helvetica-Bold,11"
    if (idx > 3) {
        set xlabel "n (matrix order)"
    } else {
        unset xlabel
    }
    if (idx == 1 || idx == 4) {
        set ylabel "throughput (GFLOP/s)"
    } else {
        unset ylabel
    }

    cmd = sprintf("< awk -v tr=%s -v r=%s '/=== TRANS=/{on = (index($0, sprintf(\"\\047%%s\\047\", tr)) > 0); next} on && $1 ~ /^[0-9]+$/ && $2 == r {print $1, $3, $4, $5, $6}' %s", trans, r, datafile)

    plot cmd using 1:2 with linespoints lt 1 lw 2.2 pt 7 ps 1.0 title "reclu_dgetrs (C++ SIMD)", \
         cmd using 1:3 with linespoints lt 4 lw 2.0 pt 11 ps 1.0 title "reclu_dgetrs_f (Fortran)", \
         cmd using 1:5 with linespoints lt 2 lw 2.0 pt 5 ps 0.9 title "lapack dgetrs", \
         cmd using 1:4 with linespoints lt 3 lw 1.5 pt 9 ps 0.8 title "scalar Fortran"
}

unset multiplot
