#!/usr/bin/env python3
"""Render unified PNG plots for reclu benchmark outputs using matplotlib.

Pure-Python parser + matplotlib renderer (no gnuplot, awk, or SciPy). Works
identically across Linux, macOS, and Windows (including cmd.exe and Intel
oneAPI prompts).

Usage:
  # Plot every .dat file in a collect.py results directory into <dir>/plots/
  python3 benchmarks/plot.py reclu-results/

  # Plot a single .dat file (benchmark kind inferred from filename or --kind)
  python3 benchmarks/plot.py lu.dat
  python3 benchmarks/plot.py lu_large.dat --kind bench_lu_large -o lu_large.png
  python3 benchmarks/plot.py micro.dat --kind bench_microkernels --section PANEL
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

# Unified high-contrast, colorblind-friendly palette (matching former palette.gp)
PALETTE = [
    ("#1f77b4", "o", True),   # blue,   filled circle
    ("#d62728", "s", True),   # red,    filled square
    ("#2ca02c", "^", True),   # green,  filled triangle-up
    ("#9467bd", "v", True),   # purple, filled triangle-down
    ("#ff7f0e", "D", True),   # orange, filled diamond
    ("#17becf", "o", False),  # teal,   open circle
    ("#8c564b", "s", False),  # brown,  open square
    ("#e377c2", "^", False),  # pink,   open triangle-up
    ("#7f7f7f", "v", False),  # grey,   open triangle-down
    ("#222222", "D", False),  # black,  open diamond
]

SINGLE_PANEL_SPECS = {
    "bench_lu": {
        "kcol": 2,
        "ycol": 3,
        "title": "LU factorization throughput",
        "xlabel": "n (matrix size)",
        "ylabel": "throughput (GFLOP/s)",
        "strategies": [
            "reclu_rlu",
            "reclu",
            "reclu_rlu_f",
            "reclu_f",
            "reclu_f4",
            "reclu_cxx",
            "naive_cxx",
            "dgetrf",
            "LinearAlgebra",
            "RF_generic_lufact",
            "RecursiveFactorization",
        ],
    },
    "bench_lu_blas": {
        "kcol": 2,
        "ycol": 3,
        "title": "Level-3 BLAS ceilings & triangular solve",
        "xlabel": "n (matrix size)",
        "ylabel": "throughput (GFLOP/s)",
        "strategies": [
            "dgemm",
            "dtrsm",
            "ltri_solve",
        ],
    },
    "bench_lu_large": {
        "kcol": 2,
        "ycol": 3,
        "title": "Large-scale LU factorization throughput",
        "xlabel": "n (matrix size)",
        "ylabel": "throughput (GFLOP/s)",
        "strategies": [
            "reclu_rlu",
            "reclu_rlu_f",
            "dgetrf",
            "dgemm",
        ],
    },
    "bench_ltri_solve": {
        "kcol": 1,
        "ycol": 2,
        "title": "Unit-lower triangular solve: L X = B strategies",
        "xlabel": "n (triangle order, r = n RHS)",
        "ylabel": "throughput (GFLOP/s)",
        "strategies": [
            "dtrsm",
            "ltri_solve",
            "ltri_solve_c",
            "ltri_solve_f",
            "ltri_solve_blk",
            "ltri_solve_rank1",
            "ltri_solve_dot",
        ],
    },
    "bench_dger": {
        "kcol": 1,
        "ycol": 2,
        "title": "Rank-1 update: A = A + alpha*x*y^T strategies",
        "xlabel": "n (panel size)",
        "ylabel": "throughput (GFLOP/s)",
        "strategies": [
            "dger_blas",
            "dger_c",
            "dger_nested",
            "dger_col",
            "dger_dc",
            "dger_forall",
            "dger_ispc",
        ],
    },
    "bench_idamax": {
        "kcol": 1,
        "ycol": 2,
        "title": "Pivot search: maxloc(abs(a)) strategies",
        "xlabel": "n (elements)",
        "ylabel": "throughput (Gelem/s)",
        "strategies": [
            "idamax",
            "maxloc",
            "loop_runmax",
            "reclu",
            "loop_cmp",
            "chunk8",
            "chunk16",
            "chunk32",
            "find_pivot_c",
            "findmax",
            "blas",
            "turbo",
        ],
    },
    "bench_idamax_tri": {
        "kcol": 1,
        "ycol": 2,
        "title": "Pivot search over the lower triangle (right-looking LU pass)",
        "xlabel": "N (matrix order)",
        "ylabel": "throughput (Gelem/s)",
        "strategies": [
            "idamax",
            "maxloc",
            "loop_runmax",
            "reclu",
            "loop_cmp",
            "chunk8",
            "chunk16",
            "chunk32",
            "find_pivot_c",
            "findmax",
            "blas",
            "turbo",
        ],
    },
}

MICROKERNEL_SECTIONS = [
    (
        "PIVOT_TRI",
        "1. Lower-Triangle Pivot Walk",
        "n (matrix order)",
        "Gelem/s",
        ["find_pivot_c", "idamax", "fused_panel_walk"],
    ),
    (
        "LASWP",
        "2. Row Interchanges (LASWP)",
        "n (matrix order)",
        "GB/s",
        ["reclu_laswp_p4", "reclu_laswp_half", "dlaswp_p4", "dlaswp_half"],
    ),
    (
        "UPDATE_WALK",
        "3. Trailing-Update Walk (panel_lu)",
        "n (matrix order)",
        "GFLOP/s",
        ["dger4_fused_piv", "dger4_c", "dger_c", "dgemm_k4", "dger_blas"],
    ),
    (
        "LTRI",
        "4. Unit-Lower Triangular Solve",
        "n (triangle order)",
        "GFLOP/s",
        ["ltri_solve", "ltri_solve_c", "ltri_panel4_walk", "dtrsm"],
    ),
    (
        "PANEL",
        "5. Tall Leaf Panel LU (m x 24)",
        "m (panel height)",
        "GFLOP/s",
        ["reclu_panel_24", "dgetf2", "dgetrf"],
    ),
    (
        "SCHUR_GEMM",
        "6. Recursive Schur DGEMM",
        "n (matrix order)",
        "GFLOP/s",
        ["dgemm_schur_half", "dgemm_schur_k24"],
    ),
]


def _import_pyplot():
    """Import matplotlib in headless Agg mode, returning (matplotlib, pyplot)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for plotting (install with: pip install matplotlib)"
        ) from exc
    return plt, FixedLocator, FuncFormatter, NullLocator


def _is_pow2_grid(xs):
    """True when plotted x-values are all 2^a or 3*2^a (pow2 / half-octave grid)."""
    vals = [int(round(x)) for x in xs if x > 0 and abs(x - round(x)) < 1e-6]
    if not vals:
        return False
    for v in vals:
        while v % 2 == 0:
            v //= 2
        if v not in (1, 3):
            return False
    return True


def _decimal_log_ticks(xmin, xmax):
    """Build clean 1-2-5 major ticks covering [xmin, xmax] on a log10 x-axis."""
    if xmin <= 0 or xmax <= xmin:
        return []
    ticks = []
    decade = 1
    while decade <= xmax * 10:
        for mult in (1, 2, 5):
            val = mult * decade
            if xmin * 0.99 <= val <= xmax * 1.01:
                ticks.append(val)
        decade *= 10
    # Include xmax (e.g. 4000) if it has enough room after the last 1-2-5 tick
    if ticks and xmax / ticks[-1] >= 1.45 and abs(xmax - round(xmax)) < 1e-6:
        ticks.append(int(round(xmax)))
    return ticks


def _style_axes(ax, logx=True, headroom=0.22):
    """Apply clean publication-style framing matching all reclu figures."""
    _, FixedLocator, FuncFormatter, NullLocator = _import_pyplot()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.spines["left"].set_linewidth(1.1)
    ax.spines["bottom"].set_linewidth(1.1)
    ax.tick_params(direction="out", colors="#222222", labelsize=9.5)
    ax.grid(True, which="major", color="#e0e0e0", linewidth=0.8)
    ax.set_axisbelow(True)
    if logx:
        all_xs = [x for line in ax.get_lines() for x in line.get_xdata()]
        if _is_pow2_grid(all_xs):
            ax.set_xscale("log", base=2)
        else:
            ax.set_xscale("log", base=10)
            if all_xs:
                ticks = _decimal_log_ticks(min(all_xs), max(all_xs))
                if ticks:
                    ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
    ymin, ymax = ax.get_ylim()
    if ymax > 0:
        ax.set_ylim(0.0, ymax * (1.0 + headroom))
    else:
        ax.set_ylim(bottom=0.0)


VENDOR_BLAS_KEYS = {
    "dgemm",
    "dtrsm",
    "dger_blas",
    "dgemm_k4",
    "idamax",
    "blas",
}
VENDOR_LAPACK_KEYS = {
    "dgetrf",
    "dgetf2",
    "dgetrs",
    "dlaswp_p4",
    "dlaswp_half",
    "LinearAlgebra",
}
BASELINE_KEYS = {
    "naive_cxx",
}


def _plot_series(ax, idx, xs, ys, label, lw=1.9, ms=5.0, linestyle="-", filled=None):
    """Plot one (x, y) line series with deterministic palette color and marker."""
    color, marker, pal_filled = PALETTE[idx % len(PALETTE)]
    is_filled = pal_filled if filled is None else filled
    ax.plot(
        xs,
        ys,
        label=label,
        color=color,
        marker=marker,
        markersize=ms,
        markerfacecolor=color if is_filled else "white",
        markeredgecolor=color,
        markeredgewidth=1.3,
        linewidth=lw,
        linestyle=linestyle,
    )


def _series_presentation(key, meta=None, compact=False):
    """Return (label, linestyle, filled) distinguishing reclu vs. vendor routines.

    - reclu kernels        : solid line ('-'), filled marker
    - vendor BLAS / LAPACK : dashed line ('--'), hollow marker, library tag
    - naive baselines      : dotted line (':'), hollow marker
    """
    meta = meta or {}
    if key in VENDOR_BLAS_KEYS:
        vendor = _short_lib_name(meta.get("blas_libraries", ""), prefer_lapack=False)
        tag = "BLAS" if (compact or not vendor) else vendor
        label = key if (tag == "BLAS" and "blas" in key.lower()) else f"{key} ({tag})"
        return label, "--", False
    if key in VENDOR_LAPACK_KEYS:
        vendor = _short_lib_name(meta.get("lapack_libraries", ""), prefer_lapack=True)
        tag = "LAPACK" if (compact or not vendor) else vendor
        return f"{key} ({tag})", "--", False
    if key in BASELINE_KEYS:
        return key, ":", False
    return key, "-", True


def _short_lib_name(spec, prefer_lapack=False):
    """Condense a CMake BLAS/LAPACK library list into a short vendor name."""
    if not spec:
        return ""
    low_spec = spec.strip().lower()
    if not low_spec or low_spec in ("unknown", "(not found)"):
        return ""

    noise = {"-lm", "-ldl", "-lpthread", "-lrt", "-lgomp", "-liomp5", "m", "dl", "pthread"}
    # CMake separates library lists with ';'; only split on whitespace when no
    # ';' is present and the string does not look like a path containing spaces.
    raw = spec.strip()
    if ";" in raw:
        parts = raw.split(";")
    elif re.search(r"[\\/]", raw) and re.search(r"\.(framework|lib|dll|so|dylib|a|tbd)\b", raw, re.I):
        parts = [raw]
    else:
        parts = raw.split()
    tokens = [t.strip() for t in parts if t.strip() and t.strip().lower() not in noise]
    if not tokens:
        return ""

    def _basename(tok):
        return re.split(r"[/\\]", tok)[-1]

    # Check the primary (first) library token first so e.g. "liblapack.so;libblis.so"
    # identifies LAPACK as Netlib LAPACK rather than BLIS.
    first_low = _basename(tokens[0]).lower()
    joined_low = " ".join(_basename(t).lower() for t in tokens)

    if prefer_lapack:
        if "flame" in first_low:
            return "libFLAME"
        if re.search(r"(^|lib)lapack", first_low):
            return "Netlib LAPACK"

    vendor_rules = [
        ("accelerate", "Accelerate"),
        ("mkl", "Intel MKL"),
        ("openblas", "OpenBLAS"),
        ("armpl", "ArmPL"),
        ("flexiblas", "FlexiBLAS"),
        ("blis", "BLIS"),
        ("flame", "libFLAME"),
        ("nvpl", "NVPL"),
        ("atlas", "ATLAS"),
    ]
    for needle, label in vendor_rules:
        if needle in joined_low:
            return label

    if re.search(r"(^|lib)lapack", joined_low):
        return "Netlib LAPACK"
    if re.search(r"(^|lib)blas", joined_low):
        return "Netlib BLAS"

    stem = _basename(tokens[0])
    stem = re.sub(r"\.(so(\.\d+)*|dylib|framework|a|lib|dll|tbd)$", "", stem, flags=re.I)
    if stem.startswith("lib") and len(stem) > 3:
        stem = stem[3:]
    return stem


def _format_blas_lapack(meta):
    """Format a compact BLAS/LAPACK label from metadata.txt fields."""
    blas = _short_lib_name(meta.get("blas_libraries", ""), prefer_lapack=False)
    lapack = _short_lib_name(meta.get("lapack_libraries", ""), prefer_lapack=True)
    if blas and lapack:
        if blas == lapack:
            return f"BLAS/LAPACK: {blas}"
        return f"BLAS: {blas}, LAPACK: {lapack}"
    if blas:
        return f"BLAS: {blas}"
    if lapack:
        return f"LAPACK: {lapack}"
    return ""


def _apply_titles_and_layout(fig, title, subtitle="", title_size=13.0):
    """Place figure title + optional subtitle with uniform inch-based spacing."""
    fig_h = fig.get_figheight()
    top_pad_in = 0.16
    title_to_sub_in = 0.30 if title_size >= 13.0 else 0.27
    sub_to_axes_in = 0.24
    title_to_axes_in = 0.32

    y_title = 1.0 - top_pad_in / fig_h
    fig.suptitle(title, fontsize=title_size, fontweight="bold", y=y_title, va="top")
    if subtitle:
        y_sub = y_title - title_to_sub_in / fig_h
        fig.text(
            0.5,
            y_sub,
            subtitle,
            ha="center",
            va="top",
            fontsize=9.0,
            color="#555555",
        )
        rect_top = y_sub - sub_to_axes_in / fig_h
    else:
        rect_top = y_title - title_to_axes_in / fig_h
    fig.tight_layout(rect=(0.0, 0.0, 1.0, rect_top))


def _format_subtitle(meta):
    """Build a compact one-line machine/toolchain/BLAS subtitle from metadata dict."""
    if not meta:
        return ""
    parts = []
    cpu = meta.get("cpu")
    if cpu:
        parts.append(cpu)
    fc = meta.get("fortran_compiler")
    cxx = meta.get("cxx_compiler")
    if fc and cxx:
        parts.append(f"{fc} + {cxx}")
    elif fc:
        parts.append(fc)
    blas_label = _format_blas_lapack(meta)
    if blas_label:
        parts.append(blas_label)
    return "  |  ".join(parts)


def read_metadata(path):
    """Parse key: value lines from a collect.py metadata.txt file."""
    meta = {}
    if not path or not path.is_file():
        return meta
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta


def parse_keyed_table(dat_path, kcol, ycol, xcol=0):
    """Parse whitespace tables with numeric xcol, string kcol, numeric ycol."""
    series = defaultdict(list)
    for raw in dat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "-", "=")):
            continue
        cols = line.split()
        if len(cols) <= max(xcol, kcol, ycol):
            continue
        try:
            x = float(cols[xcol])
            y = float(cols[ycol])
        except ValueError:
            continue
        series[cols[kcol]].append((x, y))
    for k in series:
        series[k].sort(key=lambda p: p[0])
    return series


def plot_single_panel(
    dat_path,
    out_png,
    kind,
    title=None,
    strategies=None,
    subtitle="",
    meta=None,
    allow_fallback=True,
):
    """Render a single-panel throughput line plot (bench_lu, dger, idamax, ltri)."""
    plt, _, _, _ = _import_pyplot()
    spec = SINGLE_PANEL_SPECS[kind]
    series = parse_keyed_table(dat_path, spec["kcol"], spec["ycol"])
    if not series:
        return False

    order = strategies if strategies is not None else spec["strategies"]
    plotted = [k for k in order if k in series]
    if not plotted and allow_fallback:
        # Fallback if a file uses custom kernel names not in the default list
        plotted = list(series.keys())
    if not plotted:
        return False

    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=150)
    for idx, key in enumerate(plotted):
        xs = [p[0] for p in series[key]]
        ys = [p[1] for p in series[key]]
        label, ls, filled = _series_presentation(key, meta=meta, compact=False)
        _plot_series(ax, idx, xs, ys, label=label, linestyle=ls, filled=filled)

    ax.set_xlabel(spec["xlabel"], fontsize=10.5)
    ax.set_ylabel(spec["ylabel"], fontsize=10.5)
    main_title = title or spec["title"]

    _style_axes(ax, logx=True, headroom=0.24)
    ncol = 2 if len(plotted) > 6 else 1
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=9, ncol=ncol)

    _apply_titles_and_layout(fig, main_title, subtitle, title_size=13.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def parse_dgetrs(dat_path):
    """Parse bench_dgetrs.dat -> {trans: {nrhs: [(n, reclu, fort, scalar, lapack)]}}."""
    data = defaultdict(lambda: defaultdict(list))
    cur_trans = None
    trans_re = re.compile(r"=== TRANS='([^']+)'")
    for raw in dat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        m = trans_re.search(line)
        if m:
            cur_trans = m.group(1)
            continue
        if not cur_trans or not line or line.startswith(("#", "-", "=")):
            continue
        cols = line.split()
        if len(cols) < 6:
            continue
        try:
            n = int(cols[0])
            nrhs = int(cols[1])
            vals = tuple(float(cols[i]) for i in (2, 3, 4, 5))
        except ValueError:
            continue
        data[cur_trans][nrhs].append((n, *vals))
    return data


def plot_dgetrs(dat_path, out_png, trans="N", subtitle="", meta=None, title_prefix=None):
    """Render 2x3 multi-panel bench_dgetrs plot for TRANS='N' or 'T'."""
    plt, _, _, _ = _import_pyplot()
    parsed = parse_dgetrs(dat_path)
    sec = parsed.get(trans)
    if not sec:
        return False

    nrhs_list = sorted(sec.keys())[:6]
    nrows, ncols = 2, 3
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.0, 7.6), dpi=150)
    axes_flat = list(axes.flat)

    lapack_vendor = _short_lib_name(
        (meta or {}).get("lapack_libraries", ""), prefer_lapack=True
    )
    lapack_label = f"dgetrs ({lapack_vendor or 'LAPACK'})"

    # (column_idx, palette_idx, label, lw, linestyle, filled)
    curves = [
        (1, 0, "reclu_dgetrs (C++ SIMD)", 2.0, "-", True),
        (2, 3, "reclu_dgetrs_f (Fortran)", 2.0, "-", True),
        (4, 1, lapack_label, 2.0, "--", False),
        (3, 2, "scalar Fortran", 1.6, ":", False),
    ]

    for idx, ax in enumerate(axes_flat):
        if idx >= len(nrhs_list):
            ax.set_visible(False)
            continue
        r = nrhs_list[idx]
        rows = sorted(sec[r], key=lambda row: row[0])
        xs = [row[0] for row in rows]
        for col_i, pal_i, label, lw, ls, filled in curves:
            ys = [row[col_i] for row in rows]
            if any(y > 0.0 for y in ys):
                _plot_series(
                    ax, pal_i, xs, ys, label=label, lw=lw, ms=4.5, linestyle=ls, filled=filled
                )
        ax.set_title(f"nrhs = {r}", fontsize=11, fontweight="bold")
        if idx >= 3:
            ax.set_xlabel("n (matrix order)", fontsize=9.5)
        if idx in (0, 3):
            ax.set_ylabel("throughput (GFLOP/s)", fontsize=9.5)
        _style_axes(ax, logx=True, headroom=0.26)
        ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8.2)

    prefix = title_prefix or "LU triangular solve"
    if trans == "N":
        maintitle = f"{prefix}: A X = B  (TRANS='N')"
    else:
        maintitle = f"{prefix}: A^T X = B  (TRANS='T')"
    _apply_titles_and_layout(fig, maintitle, subtitle, title_size=14.0)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def parse_microkernels(dat_path):
    """Parse bench_microkernels.dat -> {section: {kernel: [(n, rate)]}}."""
    data = defaultdict(lambda: defaultdict(list))
    cur_sec = None
    sec_re = re.compile(r"=== SECTION:\s*(\S+)")
    for raw in dat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        m = sec_re.search(line)
        if m:
            cur_sec = m.group(1)
            continue
        if not cur_sec or not line or line.startswith(("#", "-", "=")):
            continue
        cols = line.split()
        if len(cols) < 3:
            continue
        try:
            n = float(cols[0])
            rate = float(cols[2])
        except ValueError:
            continue
        data[cur_sec][cols[1]].append((n, rate))
    for sec in data.values():
        for k in sec:
            sec[k].sort(key=lambda p: p[0])
    return data


def plot_microkernels(dat_path, out_png, section="ALL", subtitle="", meta=None):
    """Render the 2x3 micro-kernel dashboard (or a single section)."""
    plt, _, _, _ = _import_pyplot()
    parsed = parse_microkernels(dat_path)
    if not parsed:
        return False

    if section == "ALL":
        fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.8), dpi=150)
        any_plotted = False
        for ax, (sec_key, title, xlabel, ylabel, kernels) in zip(
            axes.flat, MICROKERNEL_SECTIONS
        ):
            sec = parsed.get(sec_key, {})
            plotted = [k for k in kernels if k in sec]
            for idx, k in enumerate(plotted):
                xs = [p[0] for p in sec[k]]
                ys = [p[1] for p in sec[k]]
                label, ls, filled = _series_presentation(k, meta=meta, compact=True)
                _plot_series(
                    ax, idx, xs, ys, label=label, lw=1.8, ms=4.5, linestyle=ls, filled=filled
                )
                any_plotted = True
            ax.set_title(title, fontsize=10.8, fontweight="bold")
            ax.set_xlabel(xlabel, fontsize=9.2)
            ax.set_ylabel(ylabel, fontsize=9.2)
            _style_axes(ax, logx=True, headroom=0.28)
            if plotted:
                ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8.2)

        if not any_plotted:
            plt.close(fig)
            return False

        _apply_titles_and_layout(
            fig,
            "Production dgetrf (reclu_rlu + panel_lu) Micro-Kernel Steps",
            subtitle,
            title_size=14.0,
        )
    else:
        spec = next((s for s in MICROKERNEL_SECTIONS if s[0] == section), None)
        if spec is None or section not in parsed:
            return False
        sec_key, title, xlabel, ylabel, kernels = spec
        sec = parsed[sec_key]
        plotted = [k for k in kernels if k in sec]
        if not plotted:
            return False
        fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=150)
        for idx, k in enumerate(plotted):
            xs = [p[0] for p in sec[k]]
            ys = [p[1] for p in sec[k]]
            label, ls, filled = _series_presentation(k, meta=meta, compact=False)
            _plot_series(ax, idx, xs, ys, label=label, linestyle=ls, filled=filled)
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        _style_axes(ax, logx=True, headroom=0.24)
        ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=9.2)
        _apply_titles_and_layout(fig, title, subtitle, title_size=13.0)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def parse_crossover(dat_path):
    """Parse bench_crossover.dat into blocks: [(kernel_name, col_names, rows)]."""
    blocks = []
    cur_name = ""
    cur_cols = []
    cur_rows = []

    def flush():
        nonlocal cur_name, cur_cols, cur_rows
        if cur_rows:
            blocks.append((cur_name, cur_cols, cur_rows))
        cur_name = ""
        cur_cols = []
        cur_rows = []

    for raw in dat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            if cur_rows:
                flush()
            continue
        if line.startswith("#"):
            if line.lower().startswith("# kernel:"):
                cur_name = line.split(":", 1)[1].strip()
            else:
                tokens = line.lstrip("#").split()
                if tokens and tokens[0] == "n":
                    cur_cols = tokens[1:]
            continue
        cols = line.split()
        try:
            vals = [float(c) for c in cols]
        except ValueError:
            continue
        cur_rows.append(vals)
    flush()
    return blocks


def plot_crossover(dat_path, out_png, kindex=0, subtitle="", meta=None):
    """Render bench_crossover throughput vs. crossover/blocksize plot."""
    plt, _, _, _ = _import_pyplot()
    blocks = parse_crossover(dat_path)
    if not blocks or kindex >= len(blocks):
        return False

    name, col_names, rows = blocks[kindex]
    xs = [r[0] for r in rows]
    ncols = min(len(r) for r in rows) - 1
    if ncols < 1:
        return False

    fig, ax = plt.subplots(figsize=(9.2, 5.8), dpi=150)
    for j in range(ncols):
        lbl = col_names[j] if j < len(col_names) else f"c{j + 1}"
        if lbl.startswith("c") and lbl[1:].isdigit():
            lbl = f"crossover {lbl[1:]}"
        ys = [r[j + 1] for r in rows]
        _plot_series(ax, j, xs, ys, label=lbl, filled=True)

    # Overlay LAPACK dgetrf reference block if present
    lapack_vendor = _short_lib_name(
        (meta or {}).get("lapack_libraries", ""), prefer_lapack=True
    )
    for bname, _, brows in blocks:
        if "dgetrf" in bname.lower() and brows and len(brows[0]) >= 2:
            rxs = [r[0] for r in brows]
            rys = [r[1] for r in brows]
            ax.plot(
                rxs,
                rys,
                label=f"dgetrf ({lapack_vendor or 'LAPACK'})",
                color="#222222",
                linestyle="--",
                marker="s",
                markersize=4.8,
                markerfacecolor="white",
                markeredgewidth=1.3,
                linewidth=1.9,
            )
            break

    title = "LU throughput vs. crossover / blocksize"
    if name:
        title += f" ({name})"
    ax.set_xlabel("n (matrix size)", fontsize=10.5)
    ax.set_ylabel("throughput (GFLOP/s)", fontsize=10.5)
    _style_axes(ax, logx=True, headroom=0.24)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=9)

    _apply_titles_and_layout(fig, title, subtitle, title_size=13.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def parse_register_tiles(dat_path):
    """Parse bench_register_tiles.dat -> {section: [(tile, n40, n48, n120, regs)]}."""
    sections = defaultdict(list)
    cur_sec = None
    sec_re = re.compile(r"=== SECTION:\s*(\S+)")
    for raw in dat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        m = sec_re.search(line)
        if m:
            cur_sec = m.group(1)
            continue
        if not cur_sec or not line or line.startswith(("#", "-", "=", "tile")):
            continue
        cols = line.split()
        if len(cols) != 5:
            continue
        try:
            vals = (cols[0], float(cols[1]), float(cols[2]), float(cols[3]), int(cols[4]))
        except ValueError:
            continue
        sections[cur_sec].append(vals)
    return sections


def parse_microkernels_parity(dat_path):
    """Parse SECTION: PARITY -> [(kernel, even_aln, odd_size, even_mis8, odd_mis8)]."""
    rows = []
    in_sec = False
    sec_re = re.compile(r"=== SECTION:\s*(\S+)")
    for raw in dat_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        m = sec_re.search(line)
        if m:
            in_sec = m.group(1) == "PARITY"
            continue
        if not in_sec or not line or line.startswith(("#", "-", "=", "kernel")):
            continue
        cols = line.split()
        if len(cols) != 5:
            continue
        try:
            rows.append(
                (
                    cols[0],
                    float(cols[1]),
                    float(cols[2]),
                    float(cols[3]),
                    float(cols[4]),
                )
            )
        except ValueError:
            continue
    return rows


def plot_microkernels_parity(dat_path, out_png, subtitle=""):
    """Render relative throughput (% of even_aln) grouped bar chart for SECTION: PARITY."""
    plt, _, _, _ = _import_pyplot()
    rows = parse_microkernels_parity(dat_path)
    if not rows:
        return False

    labels = [r[0] for r in rows]
    xs = list(range(len(labels)))
    variants = [
        (2, "#1f77b4", "odd size (lda=m+1, off=0)"),
        (3, "#ff7f0e", "even size, 8B misaligned (off=1)"),
        (4, "#d62728", "odd size, 8B misaligned (off=1)"),
    ]
    width = 0.25

    fig, ax = plt.subplots(figsize=(11.2, 5.4), dpi=150)
    ax.axhline(100.0, color="#333333", linestyle="--", linewidth=1.2, label="even aligned baseline (100%)")
    for offset_i, (col_i, color, lbl) in enumerate(variants):
        pos = [x + (offset_i - 1) * width for x in xs]
        pcts = [100.0 * r[col_i] / r[1] if r[1] > 0 else 0.0 for r in rows]
        bars = ax.bar(
            pos,
            pcts,
            width=width,
            color=color,
            edgecolor="#333333",
            linewidth=0.6,
            alpha=0.88,
            label=lbl,
        )
        for bar, p in zip(bars, pcts):
            if p < 92.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    p + 1.2,
                    f"{p:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#222222",
                )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=-20, ha="left", fontsize=9.5)
    ax.set_xlabel("micro-kernel", fontsize=10.2)
    ax.set_ylabel("throughput relative to even aligned (%)", fontsize=10.2)
    _style_axes(ax, logx=False, headroom=0.16)
    ax.set_ylim(0.0, max(130.0, ax.get_ylim()[1]))
    ax.xaxis.grid(False)
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=8.8)

    _apply_titles_and_layout(
        fig,
        "SIMD Micro-Kernel Parity & 8-Byte Alignment Sensitivity",
        subtitle,
        title_size=13.0,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def plot_register_tiles(dat_path, out_png, subtitle=""):
    """Render 1x2 2D (RB x NB) heatmaps for DGER1 and DGER4 register-tiling sweeps."""
    import numpy as np

    plt, _, _, _ = _import_pyplot()
    sections = parse_register_tiles(dat_path)
    panels = [
        ("DGER1_TILES", "Rank-1 DGER (n = 120, GFLOP/s)"),
        ("DGER4_TILES", "Rank-4 DGER4 (n = 120, GFLOP/s)"),
    ]
    if not any(sections.get(k) for k, _ in panels):
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.3), dpi=150)

    for ax, (sec_key, title) in zip(axes, panels):
        rows = sections.get(sec_key, [])
        if not rows:
            ax.set_visible(False)
            continue
        parsed = []
        for tile, _n40, _n48, n120, regs in rows:
            is_def = tile.endswith("*")
            parts = tile.rstrip("*").lower().split("x")
            if len(parts) != 2:
                continue
            parsed.append((int(parts[0]), int(parts[1]), n120, regs, is_def))
        if not parsed:
            ax.set_visible(False)
            continue

        rbs = sorted({p[0] for p in parsed})
        nbs = sorted({p[1] for p in parsed})
        grid = np.full((len(rbs), len(nbs)), np.nan)
        reg_grid = np.full((len(rbs), len(nbs)), -1, dtype=int)
        def_pos = None
        for rb, nb, val, regs, is_def in parsed:
            ri, ci = rbs.index(rb), nbs.index(nb)
            grid[ri, ci] = val
            reg_grid[ri, ci] = regs
            if is_def:
                def_pos = (ri, ci)

        cmap = plt.cm.viridis.copy()
        cmap.set_bad(color="#f0f0f0")
        vmin, vmax = float(np.nanmin(grid)), float(np.nanmax(grid))
        lo = vmin * 0.92
        im = ax.imshow(grid, cmap=cmap, aspect="auto", vmin=lo, vmax=vmax)
        ax.set_xticks(range(len(nbs)))
        ax.set_xticklabels([f"NB={c}" for c in nbs], fontsize=9.5)
        ax.set_yticks(range(len(rbs)))
        ax.set_yticklabels([f"RB={r}" for r in rbs], fontsize=9.5)
        ax.set_title(title, fontsize=11.2, fontweight="bold")
        ax.set_xlabel("column unroll (NB)", fontsize=9.8)
        ax.set_ylabel("row unroll (RB)", fontsize=9.8)

        mid = 0.5 * (lo + vmax)
        for ri in range(len(rbs)):
            for ci in range(len(nbs)):
                val = grid[ri, ci]
                if np.isnan(val):
                    ax.text(ci, ri, "—", ha="center", va="center", color="#aaaaaa", fontsize=10)
                else:
                    txt_col = "black" if val > mid else "white"
                    star = "*" if def_pos == (ri, ci) else ""
                    ax.text(
                        ci,
                        ri,
                        f"{val:.1f}{star}\n({reg_grid[ri, ci]}r)",
                        ha="center",
                        va="center",
                        color=txt_col,
                        fontsize=9.2,
                        fontweight="bold" if star else "normal",
                    )
        if def_pos is not None:
            ri, ci = def_pos
            rect = plt.Rectangle(
                (ci - 0.48, ri - 0.48),
                0.96,
                0.96,
                fill=False,
                edgecolor="#ff3b30",
                linewidth=2.4,
            )
            ax.add_patch(rect)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("GFLOP/s", fontsize=9)

    _apply_titles_and_layout(
        fig,
        "Register-Tiling 2D Heatmap (RB x NB; * = shipped default, r = vector regs)",
        subtitle,
        title_size=12.5,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def infer_kind(dat_path):
    """Guess benchmark kind from a .dat filename."""
    stem = dat_path.stem.lower()
    if stem in SINGLE_PANEL_SPECS:
        return stem
    if "lu_large" in stem:
        return "bench_lu_large"
    if "dgetrs_large" in stem:
        return "bench_dgetrs_large"
    if "dgetrs" in stem:
        return "bench_dgetrs"
    if "microkernel" in stem:
        return "bench_microkernels"
    if "crossover" in stem:
        return "bench_crossover"
    if "register_tile" in stem:
        return "bench_register_tiles"
    if "idamax_tri" in stem:
        return "bench_idamax_tri"
    if "idamax" in stem:
        return "bench_idamax"
    if "ltri" in stem:
        return "bench_ltri_solve"
    if "dger" in stem:
        return "bench_dger"
    if "lu" in stem:
        return "bench_lu"
    return None


def render_benchmark(
    name,
    dat_path,
    plot_dir,
    openmp=False,
    threads=1,
    subtitle="",
    out_png=None,
    section="ALL",
    strategies=None,
    meta=None,
):
    """Render plot(s) for a single benchmark; returns list of generated PNG paths."""
    if not dat_path.is_file() or dat_path.stat().st_size == 0:
        return []
    generated = []

    if name == "bench_dgetrs":
        for tr in ("N", "T"):
            if out_png is not None:
                dst = out_png.with_name(f"{out_png.stem}_{tr}{out_png.suffix}")
            else:
                dst = plot_dir / f"bench_dgetrs_{tr}.png"
            if plot_dgetrs(dat_path, dst, trans=tr, subtitle=subtitle, meta=meta):
                generated.append(dst)
    elif name == "bench_dgetrs_large":
        mode = f"OpenMP, {threads} threads" if openmp else "single-threaded"
        prefix = f"Large-scale LU triangular solve ({mode})"
        for tr in ("N", "T"):
            if out_png is not None:
                dst = out_png.with_name(f"{out_png.stem}_{tr}{out_png.suffix}")
            else:
                dst = plot_dir / f"bench_dgetrs_large_{tr}.png"
            if plot_dgetrs(
                dat_path, dst, trans=tr, subtitle=subtitle, meta=meta, title_prefix=prefix
            ):
                generated.append(dst)
    elif name == "bench_microkernels":
        if section == "PARITY":
            dst = out_png or plot_dir / "bench_microkernels_PARITY.png"
            if plot_microkernels_parity(dat_path, dst, subtitle=subtitle):
                generated.append(dst)
        else:
            dst = out_png or plot_dir / f"bench_microkernels_{section}.png"
            if plot_microkernels(dat_path, dst, section=section, subtitle=subtitle, meta=meta):
                generated.append(dst)
            if section == "ALL":
                par_dst = (
                    out_png.with_name(f"{out_png.stem}_PARITY{out_png.suffix}")
                    if out_png is not None
                    else plot_dir / "bench_microkernels_PARITY.png"
                )
                if plot_microkernels_parity(dat_path, par_dst, subtitle=subtitle):
                    generated.append(par_dst)
    elif name == "bench_crossover":
        dst = out_png or plot_dir / "bench_crossover.png"
        if plot_crossover(dat_path, dst, subtitle=subtitle, meta=meta):
            generated.append(dst)
    elif name == "bench_register_tiles":
        dst = out_png or plot_dir / "bench_register_tiles.png"
        if plot_register_tiles(dat_path, dst, subtitle=subtitle):
            generated.append(dst)
    elif name == "bench_lu_large":
        mode = f"OpenMP, {threads} threads" if openmp else "single-threaded"
        title = f"Large-scale LU factorization throughput ({mode})"
        dst = out_png or plot_dir / "bench_lu_large.png"
        if plot_single_panel(
            dat_path,
            dst,
            "bench_lu_large",
            title=title,
            strategies=strategies,
            subtitle=subtitle,
            meta=meta,
        ):
            generated.append(dst)
        if strategies is None:
            blas_dst = (
                out_png.with_name(f"{out_png.stem}_blas{out_png.suffix}")
                if out_png is not None
                else plot_dir / "bench_lu_large_blas.png"
            )
            blas_title = f"Large-scale Level-3 BLAS throughput ({mode})"
            if plot_single_panel(
                dat_path,
                blas_dst,
                "bench_lu_blas",
                title=blas_title,
                subtitle=subtitle,
                meta=meta,
                allow_fallback=False,
            ):
                generated.append(blas_dst)
    elif name == "bench_lu":
        dst = out_png or plot_dir / "bench_lu.png"
        if plot_single_panel(
            dat_path, dst, "bench_lu", strategies=strategies, subtitle=subtitle, meta=meta
        ):
            generated.append(dst)
        if strategies is None:
            blas_dst = (
                out_png.with_name(f"{out_png.stem}_blas{out_png.suffix}")
                if out_png is not None
                else plot_dir / "bench_lu_blas.png"
            )
            if plot_single_panel(
                dat_path,
                blas_dst,
                "bench_lu_blas",
                subtitle=subtitle,
                meta=meta,
                allow_fallback=False,
            ):
                generated.append(blas_dst)
    elif name in SINGLE_PANEL_SPECS:
        dst = out_png or plot_dir / f"{name}.png"
        if plot_single_panel(
            dat_path, dst, name, strategies=strategies, subtitle=subtitle, meta=meta
        ):
            generated.append(dst)
    return generated


def plot_vendor_summary(
    data_dir, out_png, openmp=False, threads=1, subtitle="", meta=None
):
    """Render a clean vendor-comparison overview (reclu_rlu, dgetrf, dgemm, dgetrs).

    Shows only the headline production routines without study variants:
      - Small/mid LU (1T) from bench_lu.dat (if present)
      - Large-scale LU (OpenMP / 1T) with DGEMM ceiling from bench_lu_large.dat (if present)
      - Small/mid DGETRS (1T, TRANS='N', nrhs=1 and 8) from bench_dgetrs.dat (if present)
      - Large-scale DGETRS (OpenMP / 1T, TRANS='N', nrhs=1 and 32) from bench_dgetrs_large.dat (if present)
    Uses a 2x2 grid when all four are present, else a single row.
    """
    plt, _, _, _ = _import_pyplot()
    lu_dat = data_dir / "bench_lu.dat"
    large_dat = data_dir / "bench_lu_large.dat"
    dgetrs_dat = data_dir / "bench_dgetrs.dat"
    dgetrs_large_dat = data_dir / "bench_dgetrs_large.dat"

    has_lu = lu_dat.is_file() and lu_dat.stat().st_size > 0
    has_large = large_dat.is_file() and large_dat.stat().st_size > 0
    has_dgetrs = dgetrs_dat.is_file() and dgetrs_dat.stat().st_size > 0
    has_dgetrs_large = dgetrs_large_dat.is_file() and dgetrs_large_dat.stat().st_size > 0

    panels = []
    if has_lu:
        panels.append("lu")
    if has_large:
        panels.append("lu_large")
    if has_dgetrs:
        panels.append("dgetrs")
    if has_dgetrs_large:
        panels.append("dgetrs_large")
    if not panels:
        return False

    n_panels = len(panels)
    if n_panels == 4:
        nrows, ncols = 2, 2
        fig, axes_arr = plt.subplots(nrows, ncols, figsize=(12.6, 8.6), dpi=150)
        axes = list(axes_arr.flat)
    else:
        nrows, ncols = 1, n_panels
        width = 6.2 if ncols == 1 else (11.8 if ncols == 2 else 14.8)
        fig, axes_arr = plt.subplots(nrows, ncols, figsize=(width, 5.4), dpi=150)
        axes = [axes_arr] if ncols == 1 else list(axes_arr.flat)

    lapack_vendor = _short_lib_name(
        (meta or {}).get("lapack_libraries", ""), prefer_lapack=True
    )

    def _draw_dgetrs_panel(ax, dat, pref_nrhs, title_text, show_ylabel):
        parsed = parse_dgetrs(dat)
        sec = parsed.get("N", {})
        chosen = [r for r in pref_nrhs if r in sec]
        if not chosen:
            chosen = sorted(sec.keys())[:2]
        vtag = lapack_vendor or "LAPACK"
        drawn = False
        for r_idx, r in enumerate(chosen):
            rows = sorted(sec[r], key=lambda row: row[0])
            xs = [row[0] for row in rows]
            ys_reclu = [row[1] for row in rows]
            ys_lap = [row[4] for row in rows]
            pal_i = 0 if r_idx == 0 else 1
            _plot_series(
                ax,
                pal_i,
                xs,
                ys_reclu,
                label=f"reclu_dgetrs (nrhs={r})",
                linestyle="-",
                filled=True,
            )
            drawn = True
            if any(y > 0.0 for y in ys_lap):
                _plot_series(
                    ax,
                    pal_i,
                    xs,
                    ys_lap,
                    label=f"dgetrs {vtag} (nrhs={r})",
                    linestyle="--",
                    filled=False,
                )
        ax.set_title(title_text, fontsize=11.2, fontweight="bold")
        ax.set_xlabel("n (matrix order)", fontsize=10.0)
        if show_ylabel:
            ax.set_ylabel("throughput (GFLOP/s)", fontsize=10.0)
        _style_axes(ax, logx=True, headroom=0.28)
        ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8.5)
        return drawn

    any_plotted = False
    for idx, (ax, pkind) in enumerate(zip(axes, panels)):
        is_left_col = (idx % ncols) == 0
        if pkind == "lu":
            series = parse_keyed_table(lu_dat, kcol=2, ycol=3)
            keys = ["reclu_rlu", "dgetrf"] if has_large else ["reclu_rlu", "dgetrf", "dgemm"]
            pal_map = {"reclu_rlu": 0, "dgetrf": 1, "dgemm": 3}
            for key in keys:
                if key not in series:
                    continue
                xs = [p[0] for p in series[key]]
                ys = [p[1] for p in series[key]]
                label, ls, filled = _series_presentation(key, meta=meta, compact=False)
                _plot_series(
                    ax, pal_map[key], xs, ys, label=label, linestyle=ls, filled=filled
                )
                any_plotted = True
            ax.set_title("LU Factorization (1T)", fontsize=11.2, fontweight="bold")
            ax.set_xlabel("n (matrix size)", fontsize=10.0)
            if is_left_col:
                ax.set_ylabel("throughput (GFLOP/s)", fontsize=10.0)
            _style_axes(ax, logx=True, headroom=0.26)
            ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8.8)

        elif pkind == "lu_large":
            series = parse_keyed_table(large_dat, kcol=2, ycol=3)
            pal_map = {"reclu_rlu": 0, "dgetrf": 1, "dgemm": 3}
            for key in ("reclu_rlu", "dgetrf", "dgemm"):
                if key not in series:
                    continue
                xs = [p[0] for p in series[key]]
                ys = [p[1] for p in series[key]]
                label, ls, filled = _series_presentation(key, meta=meta, compact=False)
                _plot_series(
                    ax, pal_map[key], xs, ys, label=label, linestyle=ls, filled=filled
                )
                any_plotted = True
            mode = f"OpenMP {threads}T" if openmp else "1T"
            ax.set_title(f"Large-Scale LU ({mode})", fontsize=11.2, fontweight="bold")
            ax.set_xlabel("n (matrix size)", fontsize=10.0)
            if is_left_col:
                ax.set_ylabel("throughput (GFLOP/s)", fontsize=10.0)
            _style_axes(ax, logx=True, headroom=0.26)
            ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8.8)

        elif pkind == "dgetrs":
            if _draw_dgetrs_panel(
                ax, dgetrs_dat, (1, 8), "LU Solve — DGETRS (1T, TRANS='N')", is_left_col
            ):
                any_plotted = True

        elif pkind == "dgetrs_large":
            mode = f"OpenMP {threads}T" if openmp else "1T"
            if _draw_dgetrs_panel(
                ax,
                dgetrs_large_dat,
                (1, 32),
                f"Large-Scale DGETRS ({mode}, TRANS='N')",
                is_left_col,
            ):
                any_plotted = True

    if not any_plotted:
        plt.close(fig)
        return False

    _apply_titles_and_layout(
        fig,
        "reclu vs. Vendor BLAS/LAPACK — Main Kernels",
        subtitle,
        title_size=13.5,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def render_all(selected, data_dir, plot_dir, openmp=False, threads=1, meta=None):
    """Render plots for every selected benchmark in data_dir into plot_dir."""
    _import_pyplot()  # fail fast if matplotlib is missing
    plot_dir.mkdir(parents=True, exist_ok=True)
    subtitle = _format_subtitle(meta)
    generated = []
    warnings = []
    for name in selected:
        dat = data_dir / f"{name}.dat"
        if not dat.is_file() or dat.stat().st_size == 0:
            continue
        try:
            outs = render_benchmark(
                name,
                dat,
                plot_dir,
                openmp=openmp,
                threads=threads,
                subtitle=subtitle,
                meta=meta,
            )
            if not outs:
                warnings.append(f"{dat.name}: no plottable data found")
            generated.extend(outs)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"{dat.name}: {exc}")
    if any(
        n in selected
        for n in ("bench_lu", "bench_lu_large", "bench_dgetrs", "bench_dgetrs_large")
    ):
        vendor_png = plot_dir / "bench_vendor.png"
        try:
            if plot_vendor_summary(
                data_dir,
                vendor_png,
                openmp=openmp,
                threads=threads,
                subtitle=subtitle,
                meta=meta,
            ):
                generated.append(vendor_png)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"bench_vendor.png: {exc}")
    return generated, warnings


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "target",
        type=Path,
        help="results directory (from collect.py) or a single .dat file",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output PNG path (for a single .dat file) or plot directory (for a folder)",
    )
    parser.add_argument(
        "--kind",
        choices=sorted(
            list(SINGLE_PANEL_SPECS.keys())
            + [
                "bench_dgetrs",
                "bench_dgetrs_large",
                "bench_microkernels",
                "bench_crossover",
                "bench_register_tiles",
            ]
        ),
        help="benchmark table format (default: inferred from filename)",
    )
    parser.add_argument(
        "--section",
        default="ALL",
        help="section for bench_microkernels (default: ALL)",
    )
    parser.add_argument(
        "--strategies",
        help="comma-separated kernel subset to plot for single-panel tables",
    )
    parser.add_argument(
        "--threads",
        type=int,
        help="thread count label for standalone bench_lu_large .dat plots (>1 shows OpenMP)",
    )
    args = parser.parse_args(argv)

    target = args.target.resolve()
    if not target.exists():
        sys.exit(f"plot.py: not found: {target}")

    if target.is_dir():
        data_dir = target / "data" if (target / "data").is_dir() else target
        plot_dir = (args.output or (target / "plots")).resolve()
        meta = read_metadata(target / "metadata.txt")
        openmp = meta.get("openmp") == "1"
        try:
            threads = int(meta.get("omp_threads", "1"))
        except ValueError:
            threads = 1
        if args.threads is not None:
            threads = args.threads
            openmp = threads > 1
        dats = sorted(data_dir.glob("*.dat"))
        selected = []
        for d in dats:
            kind = infer_kind(d)
            if kind:
                selected.append((kind, d))
        if not selected:
            sys.exit(f"plot.py: no recognized .dat files in {data_dir}")
        try:
            _import_pyplot()
        except RuntimeError as exc:
            sys.exit(f"plot.py: {exc}")
        subtitle = _format_subtitle(meta)
        plot_dir.mkdir(parents=True, exist_ok=True)
        for kind, d in selected:
            outs = render_benchmark(
                kind,
                d,
                plot_dir,
                openmp=openmp,
                threads=threads,
                subtitle=subtitle,
                meta=meta,
            )
            for p in outs:
                print(p)
        vendor_png = plot_dir / "bench_vendor.png"
        if plot_vendor_summary(
            data_dir,
            vendor_png,
            openmp=openmp,
            threads=threads,
            subtitle=subtitle,
            meta=meta,
        ):
            print(vendor_png)
        return 0

    kind = args.kind or infer_kind(target)
    if not kind:
        sys.exit(
            f"plot.py: could not infer benchmark kind from {target.name}; pass --kind"
        )
    try:
        _import_pyplot()
    except RuntimeError as exc:
        sys.exit(f"plot.py: {exc}")

    # Auto-discover metadata.txt next to or one level above a bare .dat file
    meta = read_metadata(target.parent / "metadata.txt") or read_metadata(
        target.parent.parent / "metadata.txt"
    )
    openmp = meta.get("openmp") == "1"
    try:
        threads = int(meta.get("omp_threads", "1"))
    except ValueError:
        threads = 1
    if args.threads is not None:
        threads = args.threads
        openmp = threads > 1

    strat = (
        [s.strip() for s in args.strategies.split(",") if s.strip()]
        if args.strategies
        else None
    )
    out_png = args.output.resolve() if args.output else None
    plot_dir = out_png.parent if out_png else target.parent
    outs = render_benchmark(
        kind,
        target,
        plot_dir,
        openmp=openmp,
        threads=threads,
        subtitle=_format_subtitle(meta),
        out_png=out_png,
        section=args.section,
        strategies=strat,
        meta=meta,
    )
    if not outs:
        sys.exit(f"plot.py: no plottable data found in {target}")
    for p in outs:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
