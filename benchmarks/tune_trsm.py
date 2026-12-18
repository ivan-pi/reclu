#!/usr/bin/env python3
"""Measure or diagnose optimal vendor DTRSM crossover thresholds for reclu.

reclu has two Level-3 BLAS DTRSM delegation thresholds whose sweet spots depend
strongly on the linked BLAS implementation (e.g. Apple Accelerate AMX vs.
OpenBLAS vs. Intel MKL vs. ArmPL):

  1. RECLU_LTRI_XOVER       (src/kernels/ltri.cpp)
       Triangle order t at/above which ltri_solve delegates multi-RHS solves
       (r >= 16, t * r >= 768) to vendor DTRSM. Setting 0 disables delegation
       so ltri_solve uses recursive ltri_base + DGEMM everywhere.

  2. RECLU_DGETRS_BLAS_WORK (src/kernels/dgetrs.cpp)
       Work product (n * nrhs) at/above which reclu_dgetrs delegates nrhs >= 8
       solves to vendor DTRSM. Setting 0 keeps the SIMD kernel everywhere.

Two modes are supported:

  Live probe (default, ~10-15 s, no rebuild needed):
      python3 benchmarks/tune_trsm.py -b build-bench
      python3 benchmarks/tune_trsm.py -b build-bench --min-time 0.04

  Offline diagnosis of an existing collect.py results directory:
      python3 benchmarks/tune_trsm.py reclu-results/
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

BLAS_THREAD_VARS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ARMPL_NUM_THREADS",
)

DEFAULT_LTRI_SIZES = [16, 24, 32, 40, 48, 60, 75, 100, 128, 160, 200, 256]
DEFAULT_DGETRS_SIZES = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]


def find_benchmark(build_dir: Path, name: str):
    """Locate a built benchmark executable under build_dir (single- or multi-config)."""
    suffixes = ("", ".exe") if os.name == "nt" else ("",)
    candidates = []
    for sub in ("benchmarks", "benchmarks/Release", "benchmarks/RelWithDebInfo", "benchmarks/Debug", ""):
        base = build_dir / sub if sub else build_dir
        for ext in suffixes:
            candidates.append(base / f"{name}{ext}")
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


def make_env(threads: int = 1, extra=None):
    """Build a clean environment for probing TRSM crossovers."""
    env = os.environ.copy()
    if threads <= 1:
        for var in BLAS_THREAD_VARS:
            env[var] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["OMP_MAX_ACTIVE_LEVELS"] = "1"
        env["RECLU_BENCH_BLAS_THREADING"] = "single"
    else:
        for var in BLAS_THREAD_VARS:
            env[var] = str(threads)
        env.pop("VECLIB_MAXIMUM_THREADS", None)
        env["OMP_NUM_THREADS"] = str(threads)
        env["OMP_MAX_ACTIVE_LEVELS"] = "1"
        env["RECLU_BENCH_BLAS_THREADING"] = "multi"
    if extra:
        env.update(extra)
    return env


def read_metadata(path: Path):
    meta = {}
    if not path.is_file():
        return meta
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta


def parse_ltri_text(text: str):
    """Parse bench_ltri_solve output -> {n: {kernel: gflops}}."""
    rows = defaultdict(dict)
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-") or line.startswith("All "):
            continue
        cols = line.split()
        if len(cols) < 3:
            continue
        try:
            n = int(cols[0])
            kernel = cols[1]
            gf = float(cols[2])
        except ValueError:
            continue
        rows[n][kernel] = gf
    return dict(sorted(rows.items()))


def parse_dgetrs_text(text: str):
    """Parse bench_dgetrs output -> {'N': [(n, nrhs, reclu, fort, scalar, lapack)], 'T': [...]}."""
    data = {"N": [], "T": []}
    cur = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = re.search(r"TRANS\s*=\s*'([NT])'", line)
        if m:
            cur = m.group(1)
            continue
        if cur is None or line.startswith("#") or line.startswith("-") or line.startswith("n "):
            continue
        cols = line.split()
        if len(cols) < 6:
            continue
        try:
            n = int(cols[0])
            nrhs = int(cols[1])
            reclu = float(cols[2])
            fort = float(cols[3])
            scalar = float(cols[4])
            lapack = float(cols[5])
        except ValueError:
            continue
        data[cur].append((n, nrhs, reclu, fort, scalar, lapack))
    return data


def find_ltri_crossover(rows, baseline_key, margin=0.03, sustain=0.98):
    """Find smallest n >= 16 where dtrsm beats baseline_key consistently.

    Returns (xover, summary_rows):
      xover = 0 if vendor dtrsm never sustainably beats baseline_key,
              else the smallest n where dtrsm >= (1 + margin) * base and
              dtrsm >= sustain * base for all larger measured sizes.
    """
    ns = sorted(rows.keys())
    eligible = []
    for n in ns:
        r = rows[n]
        if "dtrsm" not in r:
            continue
        if baseline_key == "best_reclu":
            cands = [r[k] for k in ("ltri_solve_c", "ltri_solve_blk") if k in r]
            if not cands:
                continue
            base = max(cands)
        else:
            if baseline_key not in r:
                continue
            base = r[baseline_key]
        if base <= 0.0:
            continue
        eligible.append((n, base, r["dtrsm"], r["dtrsm"] / base))

    xover = 0
    for idx, (n, _base, _dtrsm, ratio) in enumerate(eligible):
        if n < 16:
            continue
        if ratio >= 1.0 + margin:
            tail = [r for (_n, _b, _d, r) in eligible[idx:]]
            if all(r >= sustain for r in tail):
                xover = n
                break
    return xover, eligible


def find_dgetrs_crossover(entries, margin=0.03, sustain=0.95):
    """Find smallest work W = n * nrhs (nrhs >= 8) where vendor beats SIMD reclu.

    Returns (work_xover, grouped_rows) where grouped_rows is a list of
    (work, [(n, nrhs, reclu, lapack, ratio), ...], median_ratio).
    """
    by_work = defaultdict(list)
    for n, nrhs, reclu, _fort, _scalar, lapack in entries:
        if nrhs < 8 or reclu <= 0.0:
            continue
        w = n * nrhs
        by_work[w].append((n, nrhs, reclu, lapack, lapack / reclu))

    grouped = []
    for w in sorted(by_work.keys()):
        pts = sorted(by_work[w])
        med_ratio = statistics.median(p[4] for p in pts)
        grouped.append((w, pts, med_ratio))

    work_xover = 0
    for idx, (w, _pts, med_ratio) in enumerate(grouped):
        if med_ratio >= 1.0 + margin:
            tail = [m for (_w, _p, m) in grouped[idx:]]
            if all(m >= sustain for m in tail):
                work_xover = w
                break
    return work_xover, grouped


def detect_offline_dgetrs_cliffs(entries):
    """Detect premature BLAS delegation cliffs in an already-collected bench_dgetrs.dat."""
    by_nrhs = defaultdict(list)
    for n, nrhs, reclu, fort, _scalar, lapack in entries:
        if nrhs >= 8:
            by_nrhs[nrhs].append((n, reclu, fort, lapack))

    cliffs = []
    for nrhs in sorted(by_nrhs.keys()):
        pts = sorted(by_nrhs[nrhs])
        for i in range(1, len(pts)):
            n_prev, r_prev, _f_prev, _l_prev = pts[i - 1]
            n_cur, r_cur, f_cur, l_cur = pts[i]
            # Signature of premature BLAS handoff: reclu drops sharply (>20%)
            # right onto the vendor LAPACK curve while staying well below its
            # own smaller-n rate (or even below Fortran).
            if (
                r_prev > 0
                and r_cur < 0.80 * r_prev
                and l_cur > 0
                and abs(r_cur - l_cur) / l_cur < 0.12
            ):
                cliffs.append((nrhs, n_prev, r_prev, n_cur, r_cur, l_cur, f_cur))
                break
    return cliffs


def round_work(w: int) -> int:
    """Round a positive work threshold down to a clean multiple of 256 (or 128)."""
    if w <= 0:
        return 0
    if w >= 1024:
        return max(256, (w // 256) * 256)
    return max(128, (w // 128) * 128)


def print_ltri_report(rows, xover, mode_label, check_cliffs=False):
    print(f"=== 1. ltri_solve vs. vendor DTRSM ({mode_label}) ===")
    if check_cliffs:
        print(
            f"{'n':>6}  {'ltri_solve':>11}  {'ltri_c':>10}  {'ltri_blk':>10}  "
            f"{'dtrsm':>10}  {'dtrsm/best':>10}  winner"
        )
        print("-" * 78)
    else:
        print(
            f"{'n':>6}  {'ltri_rec(0)':>11}  {'ltri_c':>10}  {'ltri_blk':>10}  "
            f"{'dtrsm':>10}  {'dtrsm/rec':>10}  winner"
        )
        print("-" * 78)

    cliffs = []
    for n in sorted(rows.keys()):
        r = rows[n]
        ltri = r.get("ltri_solve")
        ltri_c = r.get("ltri_solve_c")
        ltri_blk = r.get("ltri_solve_blk")
        dtrsm = r.get("dtrsm")
        if dtrsm is None:
            continue
        if check_cliffs:
            cands = [v for v in (ltri_c, ltri_blk) if v is not None]
            base = max(cands) if cands else (ltri or 0.0)
            if ltri is not None and base > 0 and ltri < 0.85 * base:
                cliffs.append((n, ltri, base, dtrsm))
        else:
            base = ltri if ltri is not None else 0.0

        ratio = (dtrsm / base) if base > 0 else 0.0
        winner = "dtrsm" if ratio >= 1.03 else ("tie" if ratio >= 0.97 else "reclu")
        fmt = lambda v: f"{v:10.2f}" if v is not None else f"{'-':>10}"
        fmt11 = lambda v: f"{v:11.2f}" if v is not None else f"{'-':>11}"
        print(
            f"{n:6d}  {fmt11(ltri)}  {fmt(ltri_c)}  {fmt(ltri_blk)}  "
            f"{fmt(dtrsm)}  {ratio:9.2f}x  {winner}"
        )

    if cliffs:
        worst = max(cliffs, key=lambda c: c[2] / max(c[1], 1e-9))
        print(
            f"\n  [!] Delegation cliff detected: at n={worst[0]}, ltri_solve={worst[1]:.1f} GF/s "
            f"(delegated to dtrsm={worst[3]:.1f}) vs reclu={worst[2]:.1f} GF/s "
            f"({worst[2]/max(worst[1], 1e-9):.1f}x slower)."
        )

    if xover == 0:
        print(
            "\n  -> Vendor dtrsm did NOT sustainably beat reclu across the sweep.\n"
            "     Recommend: RECLU_LTRI_XOVER=0 (use recursive ltri_base + dgemm everywhere)."
        )
    else:
        print(
            f"\n  -> Vendor dtrsm sustainably beats reclu starting at n = {xover}.\n"
            f"     Recommend: RECLU_LTRI_XOVER={xover}"
        )
    print()


def print_dgetrs_live_report(data, margin):
    print("=== 2. reclu_dgetrs (RECLU_DGETRS_BLAS_WORK=0, pure SIMD) vs. vendor DGETRS ===")
    rec_by_trans = {}
    for tr in ("N", "T"):
        entries = data.get(tr, [])
        if not entries:
            continue
        w_xover, grouped = find_dgetrs_crossover(entries, margin=margin)
        rec_by_trans[tr] = w_xover
        print(f"\n  TRANS='{tr}' (nrhs >= 8, ordered by work W = n * nrhs):")
        print(f"  {'W=n*nrhs':>9}  {'(n, nrhs)':>14}  {'reclu_simd':>11}  {'vendor':>10}  {'vend/simd':>9}  winner")
        print("  " + "-" * 68)
        for w, pts, med_ratio in grouped:
            # Show representative (largest nrhs) or every point when compact
            for idx, (n, nrhs, r_gf, l_gf, ratio) in enumerate(pts):
                winner = "vendor" if ratio >= 1.03 else ("tie" if ratio >= 0.97 else "reclu")
                w_str = f"{w:9d}" if idx == 0 else f"{'':9}"
                print(
                    f"  {w_str}  {f'({n}, {nrhs})':>14}  {r_gf:11.2f}  {l_gf:10.2f}  "
                    f"{ratio:8.2f}x  {winner}"
                )
        if w_xover == 0:
            max_w = grouped[-1][0] if grouped else 0
            print(
                f"  -> TRANS='{tr}': vendor dgetrs never sustainably beat SIMD reclu up to W={max_w}.\n"
                f"     Recommend: RECLU_DGETRS_BLAS_WORK=0 for TRANS='{tr}'."
            )
        else:
            print(
                f"  -> TRANS='{tr}': vendor dgetrs overtakes SIMD reclu at W >= {w_xover} "
                f"(rounded: {round_work(w_xover)})."
            )

    wn = rec_by_trans.get("N", 0)
    wt = rec_by_trans.get("T", 0)
    if wn == 0 and wt == 0:
        final_w = 0
    elif wn == 0:
        # Never force a cliff on TRANS='N' just because TRANS='T' crossed earlier.
        final_w = 0
        print(
            f"\n  Note: TRANS='T' crosses at W={wt}, but TRANS='N' SIMD remains faster up to the\n"
            f"  tested maximum. Keeping RECLU_DGETRS_BLAS_WORK=0 avoids a TRANS='N' cliff."
        )
    elif wt == 0:
        final_w = round_work(wn)
    else:
        # Pick the larger of the two so neither N nor T suffers a premature cliff.
        final_w = round_work(max(wn, wt))
    print()
    return final_w, rec_by_trans


def analyze_offline_dgetrs(data, large_data=None):
    """Analyze offline bench_dgetrs(.dat) + optional bench_dgetrs_large.dat."""
    combined = {"N": list(data.get("N", [])), "T": list(data.get("T", []))}
    if large_data:
        for tr in ("N", "T"):
            seen = {(r[0], r[1]) for r in combined[tr]}
            for row in large_data.get(tr, []):
                if (row[0], row[1]) not in seen:
                    combined[tr].append(row)

    cliffs_by_trans = {tr: detect_offline_dgetrs_cliffs(combined[tr]) for tr in ("N", "T")}
    any_cliff = any(cliffs_by_trans.values())
    simd_peak = 0.0
    catchup_w = None

    if any_cliff:
        n_entries = [r for r in combined["N"] if r[1] >= 8]
        simd_peak = max((r[2] for r in n_entries if r[0] * r[1] < 1536), default=0.0)
        catchup = sorted(
            r[0] * r[1] for r in n_entries if r[5] >= 0.95 * simd_peak and r[0] * r[1] >= 1536
        )
        if catchup:
            catchup_w = catchup[0]
            rec_work = round_work(catchup_w)
        else:
            rec_work = 0
    else:
        rec_work = 1536

    return rec_work, cliffs_by_trans, simd_peak, catchup_w


def print_dgetrs_offline_report(data, large_data=None):
    print("=== 2. dgetrs offline diagnosis (existing collect.py data) ===")
    rec_work, cliffs_by_trans, simd_peak, catchup_w = analyze_offline_dgetrs(data, large_data)
    any_cliff = any(cliffs_by_trans.values())

    for tr in ("N", "T"):
        cliffs = cliffs_by_trans[tr]
        if cliffs:
            print(f"  [!] TRANS='{tr}': premature BLAS DTRSM handoff cliffs detected:")
            for nrhs, n0, r0, n1, r1, l1, f1 in cliffs:
                drop = r0 / max(r1, 1e-9)
                print(
                    f"      nrhs={nrhs:2d}: n={n0:3d} ({r0:5.1f} GF/s) -> n={n1:3d} ({r1:5.1f} GF/s, "
                    f"{drop:.1f}x drop onto vendor={l1:5.1f}; fort={f1:5.1f}, W={n1*nrhs})"
                )
        elif data.get(tr) or (large_data and large_data.get(tr)):
            print(f"  [ok] TRANS='{tr}': no premature delegation cliff detected in nrhs >= 8.")

    if any_cliff:
        if catchup_w is not None:
            print(
                f"\n  -> Vendor dgetrs only catches the SIMD peak ({simd_peak:.1f} GF/s) around "
                f"W >= {catchup_w}.\n"
                f"     Suggest testing RECLU_DGETRS_BLAS_WORK={rec_work} (or 0), or run live probe:\n"
                f"     python3 benchmarks/tune_trsm.py -b <build-dir>"
            )
        else:
            print(
                f"\n  -> Vendor dgetrs never reached the pre-cliff SIMD peak ({simd_peak:.1f} GF/s) "
                f"in this dataset.\n"
                f"     Suggest RECLU_DGETRS_BLAS_WORK=0 (or run live probe with -b <build-dir>)."
            )
    else:
        print(
            "\n  -> Current RECLU_DGETRS_BLAS_WORK (1536) looks well-matched to this BLAS."
        )
    print()
    return rec_work


def run_cmd(cmd, env):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    if proc.returncode != 0:
        sys.stderr.write(f"ERROR: {' '.join(str(c) for c in cmd)} failed (exit {proc.returncode})\n")
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        sys.exit(proc.returncode)
    return proc.stdout


def main():
    parser = argparse.ArgumentParser(
        description="Measure or diagnose optimal vendor DTRSM crossover thresholds for reclu.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python3 benchmarks/tune_trsm.py -b build-bench\n"
            "  python3 benchmarks/tune_trsm.py -b build-bench --min-time 0.04\n"
            "  python3 benchmarks/tune_trsm.py reclu-results/\n"
        ),
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        type=Path,
        help="existing collect.py results directory for offline diagnosis (omit for live probe)",
    )
    parser.add_argument(
        "-b",
        "--build-dir",
        type=Path,
        default=REPO_ROOT / "build-bench",
        help="CMake build directory containing bench_ltri_solve and bench_dgetrs (default: build-bench)",
    )
    parser.add_argument(
        "--min-time",
        type=float,
        default=0.03,
        help="per-point timing budget in seconds for live probes (default: 0.03)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="BLAS/OpenMP thread count for live probes (default: 1)",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.03,
        help="minimum relative speedup (e.g. 0.03 = 3%%) required for vendor DTRSM to win",
    )
    parser.add_argument(
        "--ltri-sizes",
        type=str,
        default=",".join(str(x) for x in DEFAULT_LTRI_SIZES),
        help="comma-separated sizes for bench_ltri_solve live probe",
    )
    parser.add_argument(
        "--dgetrs-sizes",
        type=str,
        default=",".join(str(x) for x in DEFAULT_DGETRS_SIZES),
        help="comma-separated sizes for bench_dgetrs live probe",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON recommendation only",
    )
    args = parser.parse_args()

    # --- Offline diagnosis mode ----------------------------------------------
    if args.results_dir is not None:
        rdir = args.results_dir.resolve()
        data_dir = rdir / "data" if (rdir / "data").is_dir() else rdir
        meta = read_metadata(rdir / "metadata.txt")
        if not args.json and meta:
            cpu = meta.get("cpu", "unknown CPU")
            blas = meta.get("blas_libraries", "unknown BLAS")
            print(f"Offline TRSM crossover diagnosis: {rdir}")
            print(f"  CPU:  {cpu}")
            print(f"  BLAS: {blas}\n")

        ltri_xover = None
        ltri_dat = data_dir / "bench_ltri_solve.dat"
        if ltri_dat.is_file():
            ltri_rows = parse_ltri_text(ltri_dat.read_text(encoding="utf-8", errors="replace"))
            ltri_xover, _ = find_ltri_crossover(ltri_rows, "best_reclu", margin=args.margin)
            if not args.json:
                print_ltri_report(ltri_rows, ltri_xover, "offline: best non-dtrsm vs dtrsm", check_cliffs=True)

        dgetrs_work = None
        dgetrs_dat = data_dir / "bench_dgetrs.dat"
        dgetrs_large_dat = data_dir / "bench_dgetrs_large.dat"
        if dgetrs_dat.is_file():
            ddata = parse_dgetrs_text(dgetrs_dat.read_text(encoding="utf-8", errors="replace"))
            ldata = (
                parse_dgetrs_text(dgetrs_large_dat.read_text(encoding="utf-8", errors="replace"))
                if dgetrs_large_dat.is_file()
                else None
            )
            if not args.json:
                dgetrs_work = print_dgetrs_offline_report(ddata, ldata)
            else:
                dgetrs_work, _, _, _ = analyze_offline_dgetrs(ddata, ldata)

        if ltri_xover is None and dgetrs_work is None:
            sys.exit(f"tune_trsm.py: no bench_ltri_solve.dat or bench_dgetrs.dat found in {data_dir}")

        if args.json:
            print(
                json.dumps(
                    {
                        "mode": "offline",
                        "RECLU_LTRI_XOVER": ltri_xover,
                        "RECLU_DGETRS_BLAS_WORK": dgetrs_work,
                    },
                    indent=2,
                )
            )
            return 0

        flags = []
        envs = []
        if ltri_xover is not None:
            flags.append(f"-DRECLU_LTRI_XOVER={ltri_xover}")
            envs.append(f"RECLU_LTRI_XOVER={ltri_xover}")
        if dgetrs_work is not None:
            flags.append(f"-DRECLU_DGETRS_BLAS_WORK={dgetrs_work}")
            envs.append(f"RECLU_DGETRS_BLAS_WORK={dgetrs_work}")
        print("=== Recommended Configuration ===")
        print(f"  CMake:   {' '.join(flags)}")
        print(f"  Runtime: {' '.join(envs)}")
        return 0

    # --- Live probe mode -----------------------------------------------------
    build_dir = args.build_dir.resolve()
    ltri_bin = find_benchmark(build_dir, "bench_ltri_solve")
    dgetrs_bin = find_benchmark(build_dir, "bench_dgetrs")
    if ltri_bin is None or dgetrs_bin is None:
        sys.exit(
            f"tune_trsm.py: could not find bench_ltri_solve and bench_dgetrs in {build_dir}.\n"
            f"Build with: cmake -B {build_dir} -DCMAKE_BUILD_TYPE=Release "
            f"-DRECLU_BUILD_BENCHMARKS=ON && cmake --build {build_dir}"
        )

    if not args.json:
        print(
            f"Live TRSM crossover probe (build={build_dir}, threads={args.threads}, "
            f"min_time={args.min_time}s)...\n",
            flush=True,
        )

    ltri_env = make_env(args.threads, {"RECLU_LTRI_XOVER": "0"})
    ltri_out = run_cmd(
        [str(ltri_bin), "--min-time", str(args.min_time), "--sizes", args.ltri_sizes],
        ltri_env,
    )
    ltri_rows = parse_ltri_text(ltri_out)
    ltri_xover, _ = find_ltri_crossover(ltri_rows, "ltri_solve", margin=args.margin)

    dgetrs_env = make_env(args.threads, {"RECLU_DGETRS_BLAS_WORK": "0"})
    dgetrs_out = run_cmd(
        [str(dgetrs_bin), "--min-time", str(args.min_time), "--sizes", args.dgetrs_sizes],
        dgetrs_env,
    )
    dgetrs_data = parse_dgetrs_text(dgetrs_out)

    if args.json:
        wn, _ = find_dgetrs_crossover(dgetrs_data.get("N", []), margin=args.margin)
        wt, _ = find_dgetrs_crossover(dgetrs_data.get("T", []), margin=args.margin)
        if wn == 0:
            dgetrs_work = 0
        elif wt == 0:
            dgetrs_work = round_work(wn)
        else:
            dgetrs_work = round_work(max(wn, wt))
        print(
            json.dumps(
                {
                    "mode": "live",
                    "threads": args.threads,
                    "RECLU_LTRI_XOVER": ltri_xover,
                    "RECLU_DGETRS_BLAS_WORK": dgetrs_work,
                    "dgetrs_work_N": wn,
                    "dgetrs_work_T": wt,
                },
                indent=2,
            )
        )
        return 0

    print_ltri_report(ltri_rows, ltri_xover, "live: RECLU_LTRI_XOVER=0 vs vendor dtrsm", check_cliffs=False)
    dgetrs_work, _ = print_dgetrs_live_report(dgetrs_data, margin=args.margin)

    print("=== Recommended Configuration ===")
    print(f"  CMake:   -DRECLU_LTRI_XOVER={ltri_xover} -DRECLU_DGETRS_BLAS_WORK={dgetrs_work}")
    print(f"  Runtime: RECLU_LTRI_XOVER={ltri_xover} RECLU_DGETRS_BLAS_WORK={dgetrs_work}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
