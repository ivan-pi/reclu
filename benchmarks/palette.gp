# Shared line-color palette for the benchmark plot scripts (plot_bench_*.gp).
#
# This redefines gnuplot's first nine linetypes to ColorBrewer's "Set1" (nine
# qualitative colors) and extends the linetype cycle to nine. The plot scripts
# draw one line per strategy with the automatic linetype cycle, which by default
# wraps after eight colors -- so a ninth strategy reused color 1 and two lines
# became indistinguishable. Defining nine linetypes and `set linetype cycle 9`
# fixes that without any per-line color bookkeeping in the scripts.
#
# The plot scripts pull this in with `load "palette.gp"`, relying on gnuplot's
# load path to find it. When plotting from the project root, point GNUPLOT_LIB at
# this directory so the bare filename resolves:
#   export GNUPLOT_LIB=benchmarks
# To use a different palette for one run, load this and then override afterwards
# (e.g. `set linetype 4 lc rgb '#000000'`), or skip it and define your own.

set linetype 1 lc rgb '#e41a1c'   # red
set linetype 2 lc rgb '#377eb8'   # blue
set linetype 3 lc rgb '#4daf4a'   # green
set linetype 4 lc rgb '#984ea3'   # purple
set linetype 5 lc rgb '#ff7f00'   # orange
set linetype 6 lc rgb '#ffff33'   # yellow
set linetype 7 lc rgb '#a65628'   # brown
set linetype 8 lc rgb '#f781bf'   # pink
set linetype 9 lc rgb '#999999'   # grey
set linetype cycle 9
