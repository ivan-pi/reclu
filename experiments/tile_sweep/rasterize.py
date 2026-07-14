#!/usr/bin/env python3
"""Rasterize a scattered (rb, jbs, value) CSV into a dense grid for gnuplot.

gnuplot's `with image` wants a complete, ordered, *uniform* MxN grid; the sweep
CSVs are scattered rows, may have gaps (tiles invalid for the ISA, or perf
columns absent), and the RB/JBS axes are unevenly spaced (..., 12, 16, 20, 24).
This fills a full RB x JBS grid over the requested axes and emits it on **index
coordinates** (column/row position, 0-based) so `with image` renders uniform
cells regardless of axis spacing; plot_panel.gp relabels the tics with the real
RB/JBS values. Missing cells are NaN (gnuplot leaves them blank); a preformatted
label column prints integer counts and fractional rates each sensibly.

Output columns (one blank line between rows, as `with image` expects):

    xi  yi  value  "label"        # xi = JBS index, yi = RB index

If the source CSV is missing or empty, an all-NaN grid is still emitted, so a
perf-less run renders the perf panels blank (with their titles) instead of
failing the whole plot.

Usage:
    rasterize.py --csv perf_dger.csv --value gflops \
                 --rb "2 4 6 8" --jbs "1 2 4 8" --fmt '%.1f' \
                 --filter size=200 -o gflops.dat
"""

import argparse
import csv
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--value', required=True, help='value column name')
    ap.add_argument('--rb', required=True, help='space-separated RB axis (y)')
    ap.add_argument('--jbs', required=True, help='space-separated JBS axis (x)')
    ap.add_argument('--fmt', default='%.3g', help='printf format for cell labels')
    ap.add_argument('--filter', default=None,
                    help='col=val row filter (e.g. size=200); '
                         'if col given without =val, the max value of col is used')
    ap.add_argument('--rowkey', default='rb')
    ap.add_argument('--colkey', default='jbs')
    ap.add_argument('-o', '--out', default='-')
    args = ap.parse_args()

    rbs = [int(x) for x in args.rb.split()]
    jbss = [int(x) for x in args.jbs.split()]

    # Load rows (tolerant of a missing/empty file -> all-NaN grid).
    rows = []
    try:
        with open(args.csv, newline='') as f:
            rows = list(csv.DictReader(f))
    except (FileNotFoundError, OSError):
        rows = []

    have = args.value in rows[0] if rows else False

    # Resolve the filter (e.g. one panel size out of several).
    if args.filter and rows and have:
        if '=' in args.filter:
            col, val = args.filter.split('=', 1)
            rows = [r for r in rows if r.get(col) == val]
        else:
            col = args.filter
            vals = [float(r[col]) for r in rows if r.get(col) not in (None, '', 'NA')]
            if vals:
                mx = str(int(max(vals)))
                rows = [r for r in rows if r.get(col) == mx]

    cell = {}
    if have:
        for r in rows:
            try:
                rk, ck = int(r[args.rowkey]), int(r[args.colkey])
            except (KeyError, ValueError):
                continue
            v = r.get(args.value, 'NA')
            if v in ('', 'NA', 'NaN', None):
                continue
            try:
                cell[(rk, ck)] = float(v)
            except ValueError:
                continue

    out = sys.stdout if args.out == '-' else open(args.out, 'w')
    for yi, rb in enumerate(rbs):
        for xi, jbs in enumerate(jbss):
            v = cell.get((rb, jbs))
            if v is None:
                out.write('%d %d NaN ""\n' % (xi, yi))
            else:
                out.write('%d %d %g "%s"\n' % (xi, yi, v, args.fmt % v))
        out.write('\n')   # blank line separates image rows
    if out is not sys.stdout:
        out.close()


if __name__ == '__main__':
    main()
