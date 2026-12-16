#!/usr/bin/env python3
"""Build reclu, run its benchmarks, and optionally plot & archive the results.

One-shot cross-platform benchmark harness: configures and builds reclu with
CMake, pins BLAS threading for fair single-core comparisons, runs the selected
benchmarks, records machine/toolchain metadata, optionally renders PNG plots
with gnuplot (`--plot`), and bundles everything into a tar.gz archive.

Prerequisites: Python 3, CMake (>= 3.15), a Fortran compiler, a C++17 compiler,
and BLAS. gnuplot is optional (only needed with `--plot`).

Examples:
  python3 benchmarks/collect.py --quick --plot
  python3 benchmarks/collect.py --only bench_lu,bench_dgetrs --plot
  python3 benchmarks/collect.py --openmp --threads 4 --only bench_lu
"""

import argparse
import datetime as dt
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent

FORTRAN_CANDIDATES = (
    "gfortran",
    "ifx",
    "ifort",
    "flang-new",
    "flang",
    "nvfortran",
    "lfortran",
)
CXX_CANDIDATES = ("c++", "g++", "clang++", "icpx", "clang-cl")

DEFAULT_BENCHMARKS = (
    "bench_lu",
    "bench_dgetrs",
    "bench_ltri_solve",
    "bench_dger",
    "bench_idamax",
    "bench_idamax_tri",
    "bench_microkernels",
)
EXTRA_BENCHMARKS = (
    "bench_crossover",
    "bench_register_tiles",
)
ALL_BENCHMARKS = DEFAULT_BENCHMARKS + EXTRA_BENCHMARKS

# Positional START STOP STRIDE range per Fortran benchmark (empty -> built-in).
QUICK_RANGES = {
    "bench_lu": ("8", "384", "32"),
    "bench_dgetrs": ("16", "128", "32"),
    "bench_ltri_solve": ("8", "128", "16"),
    "bench_dger": ("32", "512", "96"),
    "bench_idamax": ("32", "512", "96"),
    "bench_idamax_tri": ("32", "512", "96"),
    "bench_crossover": ("64", "512", "128"),
}
FULL_RANGES = {
    "bench_lu": ("8", "512", "16"),
    "bench_ltri_solve": ("8", "256", "8"),
}

BLAS_THREAD_VARS = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "ARMPL_NUM_THREADS",
)


def log(message):
    """Print a progress line to stderr."""
    print(f"==> {message}", file=sys.stderr)


def have(command):
    """True if command is on PATH."""
    return shutil.which(command) is not None


def pick_compiler(explicit, env_name, candidates):
    """First of: explicit choice, env var, or an available candidate."""
    return (
        explicit
        or os.environ.get(env_name)
        or next((c for c in candidates if have(c)), None)
    )


def capture(command):
    """Run a command and return its CompletedProcess with text output captured."""
    return subprocess.run(command, capture_output=True, text=True, errors="replace")


def git(*args):
    """Run git in the repo; return stripped stdout, or None if it fails."""
    out = capture(["git", "-C", str(REPO_ROOT), *args])
    return out.stdout.strip() if out.returncode == 0 else None


def version_line(command):
    """First non-empty line of `command --version`."""
    try:
        out = capture([command, "--version"])
    except OSError:
        return "unknown"
    return next(
        (s for line in (out.stdout + out.stderr).splitlines() if (s := line.strip())),
        "unknown",
    )


def cpu_model(system):
    """Human-readable CPU name for the current platform."""
    if system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(errors="replace").splitlines():
                if line.startswith(("model name", "Hardware", "Model")):
                    return line.split(":", 1)[1].strip()
    elif system == "Darwin":
        out = capture(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    elif system == "Windows":
        return (
            os.environ.get("PROCESSOR_IDENTIFIER", "").strip() or platform.processor()
        )
    return platform.processor() or "unknown"


def run(command, log_path=None, env=None):
    """Run a command, streaming output to the console and optionally a log."""
    log("Running: " + subprocess.list2cmdline(command))
    if log_path is None:
        subprocess.run(command, check=True, env=env)
        return
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env=env,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            handle.write(line)
        if process.wait() != 0:
            raise subprocess.CalledProcessError(process.returncode, command)


def detect_blas_lapack(configure_log, build_dir):
    """Read the BLAS/LAPACK CMake resolved, preferring the configure log lines."""
    blas = lapack = ""
    if configure_log.is_file():
        for line in configure_log.read_text(errors="replace").splitlines():
            if line.startswith("-- Found BLAS:"):
                blas = line.split(":", 1)[1].strip()
            elif line.startswith("-- Found LAPACK:"):
                lapack = line.split(":", 1)[1].strip()
    if not blas:
        cache = build_dir / "CMakeCache.txt"
        if cache.is_file():
            pattern = re.compile(r"^BLAS_[A-Za-z0-9_]+_LIBRARY:FILEPATH=(.+)$")
            libs = [
                m.group(1)
                for line in cache.read_text(errors="replace").splitlines()
                if (m := pattern.match(line)) and "NOTFOUND" not in line
            ]
            blas = " ".join(libs)
    return blas or "unknown", lapack or "(not found)"


def find_benchmark(build_dir, name):
    """Locate a built benchmark executable under the build dir."""
    exe = name + (".exe" if os.name == "nt" else "")
    direct = [
        build_dir / "benchmarks" / exe,
        build_dir / "benchmarks" / "Release" / exe,
    ]
    for candidate in direct:
        if candidate.is_file():
            return candidate
    return next((p for p in build_dir.rglob(exe) if p.is_file()), None)


def build_benchmark_cmd(name, binary, args, ranges):
    """Build the argv for a single benchmark executable."""
    if name == "bench_register_tiles":
        return [str(binary)]
    if name == "bench_microkernels":
        mt = min(args.min_time, 0.04 if args.quick else 0.08)
        return [str(binary), "--min-time", str(mt)]
    extra = ["--tri"] if name == "bench_idamax_tri" else []
    return [str(binary), *extra, "--min-time", str(args.min_time), *ranges.get(name, ())]


def render_plots(selected, data_dir, plot_dir):
    """Render gnuplot PNGs for each collected .dat file."""
    if not have("gnuplot"):
        log("WARNING: --plot requested but gnuplot was not found on PATH; skipping plots")
        return
    plot_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["GNUPLOT_LIB"] = str(BENCH_DIR)

    def invoke(script, dat, extra_expr=None, out_png=None):
        gp = BENCH_DIR / script
        if not gp.is_file() or not dat.is_file() or dat.stat().st_size == 0:
            return
        exprs = []
        if extra_expr:
            exprs.append(extra_expr)
        if out_png is not None:
            exprs.append(f"outfile='{out_png.as_posix()}'")
        cmd = ["gnuplot"]
        if exprs:
            cmd += ["-e", "; ".join(exprs)]
        cmd += ["-c", str(gp), str(dat)]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
        if res.returncode != 0:
            log(f"WARNING: gnuplot failed for {dat.name}: {res.stderr.strip()}")
        elif out_png is not None and not out_png.is_file():
            detail = (res.stderr or res.stdout).strip()
            log(f"WARNING: gnuplot did not produce {out_png.name}: {detail}")

    log(f"Rendering plots into {plot_dir}")
    for name in selected:
        dat = data_dir / f"{name}.dat"
        if name == "bench_dgetrs":
            invoke("plot_bench_dgetrs.gp", dat, "trans='N'", plot_dir / "bench_dgetrs_N.png")
            invoke("plot_bench_dgetrs.gp", dat, "trans='T'", plot_dir / "bench_dgetrs_T.png")
        elif name == "bench_microkernels":
            invoke(
                "plot_bench_microkernels.gp",
                dat,
                "section='ALL'",
                plot_dir / "bench_microkernels_ALL.png",
            )
        elif name == "bench_crossover":
            invoke(
                "plot_bench_crossover.gp",
                dat,
                "cvals='8 12 16 20 24 32 48'; kindex=0",
                plot_dir / "bench_crossover.png",
            )
        else:
            invoke(f"plot_{name}.gp", dat, out_png=plot_dir / f"{name}.png")


def parse_args(argv=None):
    """Parse the command-line options (argv defaults to sys.argv[1:])."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=REPO_ROOT / "reclu-results",
        help="directory to write results into (default: %(default)s)",
    )
    parser.add_argument(
        "-b",
        "--build-dir",
        type=Path,
        default=REPO_ROOT / "build-bench",
        help="CMake build directory (default: %(default)s)",
    )
    parser.add_argument(
        "-j", "--jobs", type=int, help="parallel build jobs (default: all CPUs)"
    )
    parser.add_argument(
        "--quick", action="store_true", help="smaller/faster sweeps for a smoke test"
    )
    parser.add_argument(
        "--min-time",
        type=float,
        help="per-point timing budget in seconds (default: 0.5, or 0.15 with --quick)",
    )
    parser.add_argument(
        "--only",
        help="comma-separated subset of benchmarks to run; choices: "
        + ",".join(ALL_BENCHMARKS),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="run all benchmarks, including bench_crossover and bench_register_tiles",
    )
    parser.add_argument(
        "--arch",
        choices=("native", "portable", "neon", "avx2"),
        default="native",
        help="RECLU_ARCH ISA flag preset (default: native)",
    )
    parser.add_argument(
        "--openmp",
        action="store_true",
        help="enable OpenMP task-DAG parallelism (-DRECLU_ENABLE_OPENMP=ON)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        help="set OMP_NUM_THREADS for benchmark runs (implies --openmp when > 1)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="render PNG plots into <output>/plots/ via gnuplot",
    )
    parser.add_argument(
        "--fflags",
        help="custom Fortran flags (replaces CMAKE_BUILD_TYPE)",
    )
    parser.add_argument("--cxxflags", help="custom C++ flags (see --fflags)")
    parser.add_argument("--bla-vendor", help="passed through as -DBLA_VENDOR=...")
    parser.add_argument(
        "--blas-libraries", help="passed through as -DBLAS_LIBRARIES=..."
    )
    parser.add_argument(
        "--use-ispc",
        action="store_true",
        help="build the experimental ISPC update kernels (-DRECLU_USE_ISPC=ON)",
    )
    parser.add_argument(
        "--ispc-jbs",
        type=int,
        help="column block width for the ISPC kernel (-DRECLU_ISPC_JBS=..., with --use-ispc)",
    )
    parser.add_argument(
        "--rank1-kernel",
        help=argparse.SUPPRESS,  # deprecated no-op kept for workflow compatibility
    )
    parser.add_argument("--fc", help="Fortran compiler (overrides FC)")
    parser.add_argument("--cxx", help="C++ compiler (overrides CXX)")
    parser.add_argument(
        "--generator", help="CMake generator, e.g. Ninja (default: Ninja when available)"
    )
    parser.add_argument(
        "--run-tests", action="store_true", help="build with tests and run ctest"
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="leave results in place, skip the tar.gz archive",
    )
    args = parser.parse_args(argv)
    if args.min_time is None:
        args.min_time = 0.15 if args.quick else 0.5
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be a positive integer")
        if args.threads > 1:
            args.openmp = True
    if args.ispc_jbs is not None and not args.use_ispc:
        parser.error("--ispc-jbs has no effect without --use-ispc")
    if args.ispc_jbs is not None and args.ispc_jbs < 1:
        parser.error("--ispc-jbs must be a positive integer")

    if args.only:
        selected = [s.strip() for s in args.only.split(",") if s.strip()]
        bad = [s for s in selected if s not in ALL_BENCHMARKS]
        if bad:
            parser.error(
                f"unknown benchmark(s) in --only: {', '.join(bad)}; "
                f"valid: {', '.join(ALL_BENCHMARKS)}"
            )
        args.selected = tuple(selected)
    elif args.all:
        args.selected = ALL_BENCHMARKS
    else:
        args.selected = DEFAULT_BENCHMARKS
    return args


def main(argv=None):
    """Configure, build, benchmark, plot, and archive; return exit code."""
    args = parse_args(argv)
    output_dir = args.output.resolve()
    build_dir = args.build_dir.resolve()
    data_dir = output_dir / "data"
    generator = args.generator or ("Ninja" if have("ninja") else None)

    if not have("cmake"):
        sys.exit("collect.py: cmake not found on PATH -- install CMake >= 3.15")
    if args.run_tests and not have("ctest"):
        sys.exit("collect.py: ctest not found on PATH -- required with --run-tests")
    if args.use_ispc and not (have("ispc") or os.environ.get("CMAKE_ISPC_COMPILER")):
        sys.exit(
            "collect.py: --use-ispc given but the ispc compiler was not found on "
            "PATH (install ispc or set CMAKE_ISPC_COMPILER)."
        )
    if args.rank1_kernel:
        log(
            f"NOTE: --rank1-kernel={args.rank1_kernel} is deprecated and ignored "
            "(reclu_lu always uses the SIMD panel kernel; bench_dger tests all rank-1 kernels)."
        )

    fc = pick_compiler(args.fc, "FC", FORTRAN_CANDIDATES)
    if not fc:
        sys.exit("collect.py: no Fortran compiler found (set FC=... or pass --fc)")
    cxx = pick_compiler(args.cxx, "CXX", CXX_CANDIDATES)
    if not cxx:
        sys.exit("collect.py: no C++ compiler found (set CXX=... or pass --cxx)")

    for stale in (output_dir, build_dir):
        if stale.exists():
            shutil.rmtree(stale)
    data_dir.mkdir(parents=True)

    now = dt.datetime.now(dt.timezone.utc)
    system = platform.system() or "unknown"
    arch = platform.machine() or "unknown"
    os_tag = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}.get(
        system, system.lower()
    )
    tag = f"{arch}-{os_tag}-{now:%Y%m%d}"

    meta = {
        "collected": f"{now:%Y%m%d-%H%M%S} UTC",
        "os": system,
        "arch": arch,
        "cpu": cpu_model(system),
        "logical_cpus": str(os.cpu_count() or "unknown"),
        "fortran_compiler": Path(fc).name,
        "fortran_version": version_line(fc),
        "cxx_compiler": Path(cxx).name,
        "cxx_version": version_line(cxx),
        "reclu_arch": args.arch,
        "openmp": "1" if args.openmp else "0",
        "omp_threads": str(args.threads or (os.cpu_count() if args.openmp else 1)),
        "bench_min_time": str(args.min_time),
        "quick_mode": "1" if args.quick else "0",
        "benchmarks": ",".join(args.selected),
    }
    if have("git") and git("rev-parse", "--git-dir") is not None:
        meta["git_commit"] = git("rev-parse", "HEAD") or "unknown"

    custom_flags = bool(args.fflags or args.cxxflags)
    fflags = args.fflags or "-O3"
    cxxflags = args.cxxflags or "-O3"
    if custom_flags:
        meta["fortran_flags"] = fflags
        meta["cxx_flags"] = cxxflags
    else:
        meta["build_type"] = "Release"

    meta["ispc_kernels"] = "1" if args.use_ispc else "0"
    if args.use_ispc and args.ispc_jbs is not None:
        meta["ispc_jbs"] = str(args.ispc_jbs)

    configure = [
        "cmake",
        "-S",
        str(REPO_ROOT),
        "-B",
        str(build_dir),
        "-DRECLU_BUILD_BENCHMARKS=ON",
        f"-DRECLU_BUILD_TESTS={'ON' if args.run_tests else 'OFF'}",
        f"-DRECLU_ARCH={'portable' if custom_flags else args.arch}",
        f"-DRECLU_ENABLE_OPENMP={'ON' if args.openmp else 'OFF'}",
        f"-DCMAKE_Fortran_COMPILER={fc}",
        f"-DCMAKE_CXX_COMPILER={cxx}",
    ]
    if generator:
        configure += ["-G", generator]
    if args.bla_vendor:
        configure.append(f"-DBLA_VENDOR={args.bla_vendor}")
    if args.blas_libraries:
        configure.append(f"-DBLAS_LIBRARIES={args.blas_libraries}")
    if args.use_ispc:
        configure.append("-DRECLU_USE_ISPC=ON")
        if args.ispc_jbs is not None:
            configure.append(f"-DRECLU_ISPC_JBS={args.ispc_jbs}")
    if custom_flags:
        configure += [
            f"-DCMAKE_Fortran_FLAGS={fflags}",
            f"-DCMAKE_CXX_FLAGS={cxxflags}",
        ]
    else:
        configure.append("-DCMAKE_BUILD_TYPE=Release")

    configure_log = output_dir / "cmake-configure.log"
    log(f"Configuring (build dir: {build_dir})")
    run(configure, configure_log)

    blas, lapack = detect_blas_lapack(configure_log, build_dir)
    meta["blas_libraries"] = blas
    meta["lapack_libraries"] = lapack

    jobs = args.jobs or os.cpu_count() or 2
    log(f"Building with {jobs} job(s)")
    run(
        [
            "cmake",
            "--build",
            str(build_dir),
            "--config",
            "Release",
            "--parallel",
            str(jobs),
        ],
        output_dir / "cmake-build.log",
    )

    # Pin BLAS threading to 1 so vendor BLAS rows stay comparable to single-core
    # reclu and OpenMP tasks never oversubscribe nested BLAS calls.
    bench_env = os.environ.copy()
    for var in BLAS_THREAD_VARS:
        bench_env.setdefault(var, "1")
    if args.threads is not None:
        bench_env["OMP_NUM_THREADS"] = str(args.threads)
    elif not args.openmp:
        bench_env.setdefault("OMP_NUM_THREADS", "1")

    if args.run_tests:
        log("Running ctest")
        run(
            [
                "ctest",
                "--test-dir",
                str(build_dir),
                "-C",
                "Release",
                "--output-on-failure",
            ],
            output_dir / "ctest.log",
            env=bench_env,
        )

    ranges = QUICK_RANGES if args.quick else FULL_RANGES
    for name in args.selected:
        exe_name = "bench_idamax" if name == "bench_idamax_tri" else name
        binary = find_benchmark(build_dir, exe_name)
        if binary is None:
            log(f"skip {name} (binary not built)")
            continue
        log(f"Running {name}")
        command = build_benchmark_cmd(name, binary, args, ranges)
        with (data_dir / f"{name}.dat").open("w", encoding="utf-8") as out:
            result = subprocess.run(
                command,
                stdout=out,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                env=bench_env,
            )
        if result.returncode != 0:
            (data_dir / f"{name}.err").write_text(result.stderr, encoding="utf-8")
            log(f"WARNING: {name} exited non-zero (see data/{name}.err)")

    if args.plot:
        render_plots(args.selected, data_dir, output_dir / "plots")

    meta_text = "".join(f"{key + ':':<22} {value}\n" for key, value in meta.items())
    (output_dir / "metadata.txt").write_text(meta_text, encoding="utf-8")
    log("Metadata:")
    print(meta_text, file=sys.stderr, end="")

    if args.no_archive:
        log(f"Done. Results in: {output_dir}")
        print(output_dir)
        return 0

    archive = REPO_ROOT / f"reclu-results-{tag}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(output_dir, arcname=f"reclu-results-{tag}")
    log("Done.")
    print(archive)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        sys.exit(
            f"collect.py: command failed (exit {exc.returncode}): {subprocess.list2cmdline(exc.cmd)}"
        )
