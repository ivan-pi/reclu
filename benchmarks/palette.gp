# Shared visual theme and color palette for all benchmark plot scripts.
#
# Loaded via `load "palette.gp"` (set GNUPLOT_LIB=benchmarks when invoking from
# the repository root). Provides:
#   - 10 high-contrast, colorblind-friendly linetypes (no unreadable yellow on
#     white) paired with distinct point shapes so curves remain separable.
#   - Consistent axes, borders, subtle grid, and legend formatting across all
#     single-panel and multiplot charts.

set linetype 1  lc rgb '#1f77b4' pt 7    # blue,   filled circle
set linetype 2  lc rgb '#d62728' pt 5    # red,    filled square
set linetype 3  lc rgb '#2ca02c' pt 9    # green,  filled triangle-up
set linetype 4  lc rgb '#9467bd' pt 11   # purple, filled triangle-down
set linetype 5  lc rgb '#ff7f0e' pt 13   # orange, filled diamond
set linetype 6  lc rgb '#17becf' pt 6    # teal,   open circle
set linetype 7  lc rgb '#8c564b' pt 4    # brown,  open square
set linetype 8  lc rgb '#e377c2' pt 8    # pink,   open triangle-up
set linetype 9  lc rgb '#7f7f7f' pt 10   # grey,   open triangle-down
set linetype 10 lc rgb '#222222' pt 12   # black,  open diamond
set linetype cycle 10

# Clean publication-style framing: bottom/left axes only, outward tics, subtle grid
set border 3 back lw 1.2 lc rgb '#333333'
set tics nomirror out scale 0.6 textcolor rgb '#222222'
set grid xtics ytics back lc rgb '#e0e0e0' lt 1 lw 0.8
set yrange [0:*]
set key top left noenhanced spacing 1.15
