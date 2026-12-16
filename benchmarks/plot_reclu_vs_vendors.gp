# Side-by-side 1x2 comparison of reclu vs Apple Accelerate vs ArmPL 26.01
# (Single-threaded left, Multi-threaded OpenMP Lookahead right), n = 16..2048.
#
# Usage:
#   gnuplot -c benchmarks/plot_reclu_vs_vendors.gp bench_results/latest/reclu_accelerate_armpl.dat

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot -c benchmarks/plot_reclu_vs_vendors.gp <datafile>"
    exit
}
datafile = ARG1

if (!exists("outfile")) {
    outfile = "bench_results/latest/reclu_vs_accelerate_vs_armpl.png"
}

cmd_for(k) = sprintf("< awk -v k=%s '$2==k {print $1, $3}' %s | sort -n -k1,1", k, datafile)

set terminal pngcairo size 1440,620 enhanced font "Helvetica,11"
set output outfile

set multiplot layout 1,2 \
    title "LU Factorization (DGETRF): reclu vs. Apple Accelerate vs. ArmPL 26.01  (Apple M2 Pro, lda = n+8)" noenhanced font "Helvetica-Bold,14" \
    margins 0.06, 0.98, 0.11, 0.87 spacing 0.07, 0.0

set grid xtics ytics
set logscale x 2
set xrange [14:9200]
set xtics (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
set xlabel "Matrix order n (log2 scale)" font "Helvetica,11"
set key top left noenhanced spacing 1.15 font "Helvetica,10" box opaque

# --- Panel 1: Single-Threaded ---
set title "Single-Threaded (1T)" noenhanced font "Helvetica-Bold,12"
set ylabel "Throughput (GFLOP/s)" font "Helvetica,11"
set yrange [0:270]

plot \
    cmd_for("reclu_acc_1T")   using 1:2 with linespoints lc rgb "#0072B2" lw 2.6 pt 7  ps 1.1 title "reclu_rlu + Accelerate (1T)", \
    cmd_for("acc_1T")         using 1:2 with linespoints lc rgb "#56B4E9" lw 2.0 dt 2 pt 6  ps 1.0 title "Apple Accelerate DGETRF (1T)", \
    cmd_for("reclu_armpl_1T") using 1:2 with linespoints lc rgb "#D55E00" lw 2.6 pt 5  ps 1.0 title "reclu_rlu + ArmPL (1T, NEON)", \
    cmd_for("armpl_1T")       using 1:2 with linespoints lc rgb "#E69F00" lw 2.0 dt 2 pt 4  ps 1.0 title "ArmPL 26.01 DGETRF (1T, NEON)", \
    cmd_for("reclu_panel_1T") using 1:2 with linespoints lc rgb "#009E73" lw 1.8 dt 4 pt 9  ps 0.9 title "reclu_lu unblocked NEON (1T)"

# --- Panel 2: Multi-Threaded ---
set title "Multi-Threaded (OpenMP Lookahead DAG vs. Vendor MT)" noenhanced font "Helvetica-Bold,12"
unset ylabel
set yrange [0:565]

plot \
    cmd_for("reclu_acc_6T")   using 1:2 with linespoints lc rgb "#6A0DAD" lw 2.6 pt 11 ps 1.1 title "reclu_rlu + Accelerate (OMP 6T, large n)", \
    cmd_for("reclu_acc_4T")   using 1:2 with linespoints lc rgb "#0072B2" lw 2.6 pt 7  ps 1.0 title "reclu_rlu + Accelerate (OMP 4T)", \
    cmd_for("reclu_acc_2T")   using 1:2 with linespoints lc rgb "#009E73" lw 2.0 pt 9  ps 0.9 title "reclu_rlu + Accelerate (OMP 2T)", \
    cmd_for("acc_MT")         using 1:2 with linespoints lc rgb "#56B4E9" lw 2.2 dt 2 pt 6  ps 1.0 title "Apple Accelerate DGETRF (MT)", \
    cmd_for("reclu_armpl_6T") using 1:2 with linespoints lc rgb "#D55E00" lw 2.6 pt 5  ps 1.0 title "reclu_rlu + ArmPL (OMP 6T, NEON)", \
    cmd_for("armpl_6T")       using 1:2 with linespoints lc rgb "#E69F00" lw 2.2 dt 2 pt 4  ps 1.0 title "ArmPL 26.01 DGETRF (6T, NEON)"

unset multiplot
