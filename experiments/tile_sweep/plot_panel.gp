# Panel of heat-maps over the DGER RB x JBS tile grid, plus the IDAMAX unroll
# story, from the CSVs produced by sweep_registers.sh and sweep_perf.sh. Lays
# the metrics side by side so register pressure, throughput and (where perf ran)
# cache/branch behaviour can be compared at a glance across tile sizes.
#
# Inputs are the rasterized *.dat grids (index coordinates; see rasterize.py) in
# `dir`, produced by the Makefile's `plots` target. Each heat-map cell is the
# metric for that tile; the axis tics are relabeled with the real RB/JBS values.
#
# Invoke via the Makefile (`make plots`), or directly:
#   gnuplot -e "dir='results'; out='results/tile_panel.png'; have_perf=0; \
#               rb_list='2 4 6 8 10 12 16 20 24'; jbs_list='1 2 3 4 6 8 10 12'" \
#           plot_panel.gp
#
# Variables (all optional; defaults below):
#   dir        directory holding the *.dat grids and registers_idamax.csv
#   out        output image path
#   have_perf  1 if the perf counter grids hold data, else 0 (blank those panels)
#   rb_list    RB axis values, space separated (must match the sweep)
#   jbs_list   JBS axis values, space separated

if (!exists("dir"))       dir = 'results'
if (!exists("out"))       out = dir.'/tile_panel.png'
if (!exists("have_perf")) have_perf = 0
if (!exists("rb_list"))   rb_list  = '2 4 6 8 10 12 16 20 24'
if (!exists("jbs_list"))  jbs_list = '1 2 3 4 6 8 10 12'

set terminal pngcairo size 1500,900 font "Helvetica,11"
set output out

# RdYlGn stops. "bad" = high is worse (registers, miss rates): green->red.
# "good" = high is better (GFLOP/s, IPC): red->green.
pal_bad  = "set palette defined (0 '#1a9850', 0.5 '#fee08b', 1 '#d73027')"
pal_good = "set palette defined (0 '#d73027', 0.5 '#fee08b', 1 '#1a9850')"

nx = words(jbs_list)
ny = words(rb_list)

# Shared heat-map styling; relabel the categorical index axes with real values.
set_axes = "\
  unset arrow; unset label; set colorbox; \
  set xtics (); set ytics (); \
  do for [i=1:nx] { set xtics add (word(jbs_list,i) i-1) }; \
  do for [i=1:ny] { set ytics add (word(rb_list,i)  i-1) }; \
  set xrange [-0.5:nx-0.5]; set yrange [-0.5:ny-0.5]; \
  set xlabel 'JBS (jammed columns)'; set ylabel 'RB (rows / pass)'; \
  set tics scale 0; set tics out nomirror"

# One heat-map: file `f`, label text color `lc` (readable on the palette).
hmap(f,lc) = sprintf( \
  "plot '%s' using 1:2:3 with image notitle, \
        '%s' using 1:2:4 with labels font ',8' textcolor rgb '%s' notitle", f, f, lc)

# Placeholder for a perf panel when no counters were collected. `plot -1` draws a
# constant line below the panel's y-range (clipped, invisible) so the cell still
# advances without a "no valid points" warning.
blank_perf = "unset colorbox; \
  set label 99 \"no perf data\\n(make perf on Linux with perf,\\n or via Instruments/xctrace)\" \
      center at graph 0.5,0.5 font ',10' tc rgb 'gray40'; \
  plot -1 notitle; unset label 99"

set title font "Helvetica,12"

set multiplot layout 2,3 title \
  "reclu tile sweep: register pressure vs. runtime behaviour  (DGER RB x JBS tile;  IDAMAX unroll)" \
  font "Helvetica,13"

# --- (1) live vector registers (static): fixed 0..32 shows headroom to spill --
eval set_axes
eval pal_bad
set cbrange [0:32]
set title "live vector registers  (of 32)"
eval hmap(dir.'/reg_registers.dat', 'black')

# --- (2) throughput (runtime) -------------------------------------------------
eval set_axes
eval pal_good
set autoscale cb
set title "throughput  (GFLOP/s)"
eval hmap(dir.'/perf_gflops.dat', 'black')

# --- (3) instructions per cycle (perf) ----------------------------------------
eval set_axes
eval pal_good
set autoscale cb
set title "IPC  (instructions / cycle)"
if (have_perf) { eval hmap(dir.'/perf_ipc.dat', 'black') } else { eval blank_perf }

# --- (4) cache miss rate (perf) ----------------------------------------------
eval set_axes
eval pal_bad
set autoscale cb
set title "cache miss rate  (misses / ref)"
if (have_perf) { eval hmap(dir.'/perf_missrate.dat', 'black') } else { eval blank_perf }

# --- (5) branch miss rate (perf) ---------------------------------------------
eval set_axes
eval pal_bad
set autoscale cb
set title "branch miss rate  (misses / branch)"
if (have_perf) { eval hmap(dir.'/perf_brmiss.dat', 'black') } else { eval blank_perf }

# --- (6) IDAMAX: registers vs unroll width, with guideline + file-size lines ---
# registers_idamax.csv is comma-separated with a header row, unlike the
# space-separated rasterized grids; switch the separator (the numeric-only header
# row is auto-skipped) and let the data autoscale x, padded by offsets.
unset arrow; unset label
unset colorbox
set autoscale cb
set datafile separator comma
set tics in nomirror; set tics scale 1
unset x2tics; unset y2tics
set xtics auto; set ytics auto
set autoscale x
set offsets graph 0.06, graph 0.06, 0, 0
set yrange [0:34]
idacsv = dir.'/registers_idamax.csv'
set title "IDAMAX: registers vs unroll width"
set xlabel "unroll width NW"; set ylabel "vector registers"
set key bottom right box opaque samplen 1
set arrow 1 from graph 0, first 32 to graph 1, first 32 nohead dt 2 lw 2 lc rgb '#d73027'
set arrow 2 from graph 0, first 25 to graph 1, first 25 nohead dt 3 lw 2 lc rgb '#f46d43'
set label 1 "register file (32)"       at graph 0.03, first 33.0 font ",8" tc rgb '#d73027'
set label 2 "25 live (guide target)"   at graph 0.03, first 24.0 font ",8" tc rgb '#f46d43'
# regs vs NW (line), then callee-saved / spilling widths overplotted as markers.
plot idacsv using 1:2 with linespoints lw 2 pt 7 ps 1.2 lc rgb '#2166ac' title 'live registers', \
     idacsv using 1:($5>0 ? $2 : 1/0) with points pt 6 ps 2.4 lw 2 lc rgb '#f46d43' title 'callee-saved', \
     idacsv using 1:($3>0 ? $2 : 1/0) with points pt 7 ps 1.8 lc rgb '#d73027' title 'stack spills'
set datafile separator whitespace
unset offsets

unset multiplot
unset output
print "wrote ".out
