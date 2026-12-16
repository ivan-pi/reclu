# Plot all 6 production dgetrf (reclu_rlu + panel_lu) micro-kernel steps from
# bench_microkernels:
#   section = 'ALL'         -> 2x3 overview dashboard of all 6 dgetrf steps
#   section = 'PIVOT_TRI'   -> lower-triangle pivot & fused update+pivot walk
#   section = 'LASWP'       -> batched row interchanges vs LAPACK DLASWP
#   section = 'UPDATE_WALK' -> shrinking LU trailing-update walk vs BLAS
#   section = 'LTRI'        -> unit-lower triangular solve & panel4 walk vs DTRSM
#   section = 'PANEL'       -> tall leaf panel LU (m x 24) vs LAPACK dgetf2/dgetrf
#   section = 'SCHUR_GEMM'  -> recursive LU Schur-complement DGEMM
#
# Usage:
#   ./build-bench/benchmarks/bench_microkernels > micro.dat
#   GNUPLOT_LIB=benchmarks gnuplot -e "section='ALL'" \
#       -c benchmarks/plot_bench_microkernels.gp micro.dat

if (!exists("ARGC") || ARGC < 1) {
    print "usage: gnuplot -e \"section='ALL|PIVOT_TRI|LASWP|UPDATE_WALK|LTRI|PANEL|SCHUR_GEMM'\" -c benchmarks/plot_bench_microkernels.gp <file>"
    exit
}
datafile = ARG1

if (!exists("section")) { section = "ALL" }

if (!exists("outfile")) {
    dot = 0
    do for [i=1:strlen(datafile)] { if (datafile[i:i] eq '.') { dot = i } }
    base = (dot > 0 ? datafile[1:dot-1] : datafile)
    outfile = base . "_" . section . ".png"
}

cmd_for(sec, k) = sprintf("< awk -v sec=%s -v k=%s '/=== SECTION:/{on=($3==sec); next} on && $1 ~ /^[0-9]+$/ && $2==k {print $1, $3}' %s", sec, k, datafile)

if (section eq "ALL") {
    set terminal pngcairo size 1280,760 enhanced font "Helvetica,10"
    set output outfile
    load "palette.gp"

    set multiplot layout 2,3 title "Production dgetrf (reclu_rlu + panel_lu) Micro-Kernel Steps" noenhanced font "Helvetica-Bold,14" \
        margins 0.06, 0.98, 0.08, 0.90 spacing 0.07, 0.13

    set logscale x 2
    set format x "%g"
    set offsets 0, 0, graph 0.25, 0
    set key top left noenhanced font "Helvetica,9"

    # 1. PIVOT_TRI
    set title "1. Lower-Triangle Pivot Walk" noenhanced font "Helvetica-Bold,11"
    set xlabel "n (matrix order)"
    set ylabel "Gelem/s"
    s1 = "find_pivot_c idamax fused_panel_walk"
    plot for [s in s1] cmd_for("PIVOT_TRI", s) using 1:2 with linespoints lw 2.0 ps 0.9 title s

    # 2. LASWP
    set title "2. Row Interchanges (LASWP)" noenhanced font "Helvetica-Bold,11"
    set xlabel "n (matrix order)"
    set ylabel "GB/s"
    s2 = "reclu_laswp_p4 reclu_laswp_half dlaswp_p4 dlaswp_half"
    plot for [s in s2] cmd_for("LASWP", s) using 1:2 with linespoints lw 2.0 ps 0.9 title s

    # 3. UPDATE_WALK
    set title "3. Trailing-Update Walk (panel_lu)" noenhanced font "Helvetica-Bold,11"
    set xlabel "n (matrix order)"
    set ylabel "GFLOP/s"
    s3 = "dger4_fused_piv dger4_c dger_c dgemm_k4 dger_blas"
    plot for [s in s3] cmd_for("UPDATE_WALK", s) using 1:2 with linespoints lw 2.0 ps 0.9 title s

    # 4. LTRI
    set title "4. Unit-Lower Triangular Solve" noenhanced font "Helvetica-Bold,11"
    set xlabel "n (triangle order)"
    set ylabel "GFLOP/s"
    s4 = "ltri_solve ltri_solve_c ltri_panel4_walk dtrsm"
    plot for [s in s4] cmd_for("LTRI", s) using 1:2 with linespoints lw 2.0 ps 0.9 title s

    # 5. PANEL
    set title "5. Tall Leaf Panel LU (m x 24)" noenhanced font "Helvetica-Bold,11"
    set xlabel "m (panel height)"
    set ylabel "GFLOP/s"
    s5 = "reclu_panel_24 dgetf2 dgetrf"
    plot for [s in s5] cmd_for("PANEL", s) using 1:2 with linespoints lw 2.0 ps 0.9 title s

    # 6. SCHUR_GEMM
    set title "6. Recursive Schur DGEMM" noenhanced font "Helvetica-Bold,11"
    set xlabel "n (matrix order)"
    set ylabel "GFLOP/s"
    s6 = "dgemm_schur_half dgemm_schur_k24"
    plot for [s in s6] cmd_for("SCHUR_GEMM", s) using 1:2 with linespoints lw 2.0 ps 0.9 title s

    unset multiplot
} else {
    set terminal pngcairo size 900,580 enhanced font "Helvetica,11"
    set output outfile
    load "palette.gp"

    set logscale x 2
    set format x "%g"
    set offsets 0, 0, graph 0.22, 0
    set key top left noenhanced font "Helvetica,10"

    if (section eq "PIVOT_TRI") {
        set title "Lower-Triangle Pivot & Fused Panel Walk" noenhanced font "Helvetica-Bold,13"
        set xlabel "n (matrix order, n(n+1)/2 elements)"
        set ylabel "throughput (Gelem/s)"
        strategies = "find_pivot_c idamax fused_panel_walk"
    }
    if (section eq "LASWP") {
        set title "Batched Row Interchanges: reclu_laswp vs LAPACK DLASWP" noenhanced font "Helvetica-Bold,13"
        set xlabel "n (matrix order)"
        set ylabel "effective bandwidth (GB/s)"
        strategies = "reclu_laswp_p4 reclu_laswp_half dlaswp_p4 dlaswp_half"
    }
    if (section eq "UPDATE_WALK") {
        set title "Shrinking LU Trailing-Update Walk: dger4 / dger vs BLAS" noenhanced font "Helvetica-Bold,13"
        set xlabel "n (matrix order)"
        set ylabel "throughput (GFLOP/s)"
        strategies = "dger4_fused_piv dger4_c dger_c dgemm_k4 dger_blas"
    }
    if (section eq "LTRI") {
        set title "Unit-Lower Triangular Solve & Panel-4 Walk vs BLAS DTRSM" noenhanced font "Helvetica-Bold,13"
        set xlabel "n (triangle order)"
        set ylabel "throughput (GFLOP/s)"
        strategies = "ltri_solve ltri_solve_c ltri_panel4_walk dtrsm"
    }
    if (section eq "PANEL") {
        set title "Tall Leaf Panel LU (m x 24): reclu_panel_lu vs LAPACK" noenhanced font "Helvetica-Bold,13"
        set xlabel "m (panel height, n = 24)"
        set ylabel "throughput (GFLOP/s)"
        strategies = "reclu_panel_24 dgetf2 dgetrf"
    }
    if (section eq "SCHUR_GEMM") {
        set title "Recursive LU Schur-Complement DGEMM (reclu_dgemm_nn_f)" noenhanced font "Helvetica-Bold,13"
        set xlabel "n (matrix order)"
        set ylabel "throughput (GFLOP/s)"
        strategies = "dgemm_schur_half dgemm_schur_k24"
    }

    plot for [s in strategies] cmd_for(section, s) using 1:2 with linespoints lw 2.0 ps 1.0 title s
}
