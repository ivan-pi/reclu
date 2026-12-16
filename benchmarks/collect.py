#!/usr/bin/env python3
"""Build reclu, run its micro-benchmarks, and bundle the results.

A cross-platform replacement for collect.sh: it configures and builds the
project with CMake, optionally runs ctest, runs the standalone benchmarks,
and archives the numeric tables together with machine/toolchain metadata so
results can be compared across architectures. It needs only the build
prerequisites -- a Fortran compiler, a C++ compiler, CMake (>= 3.15), and
BLAS. gnuplot is not required; plots are made later from the .dat tables.

Run `python3 benchmarks/collect.py --help` to see all available options.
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

BENCHMARKS = ("bench_lu", "bench_dger", "bench_ltri_solve",
              "bench_idamax", "bench_idamax_tri")

# Fortran rank-1 trailing-update kernels selectable for the unblocked reclu_lu
# (the `reclu` line in bench_lu), passed through as -DRECLU_RANK1_KERNEL=...
# Mirrors the RECLU_RANK1_KERNEL cache variable documented in CMakeLists.txt.
RANK1_KERNELS = (
    "dger_c",
    "dger_blas",
    "dger_dc",
    "dger_nested",
    "dger_col",
    "dger_forall",
    "dger_ispc",  # external ISPC kernel; only valid together with --use-ispc
)

# Positional START STOP STRIDE range per benchmark (empty -> built-in default).
QUICK_RANGES = {
    "bench_lu": ("8", "384", "32"),
    "bench_dger": ("32", "512", "96"),
    "bench_ltri_solve": ("8", "128", "16"),
    "bench_idamax": ("32", "512", "96"),
    "bench_idamax_tri": ("32", "512", "96"),
}
# Others use their own default sweep; ltri gets a dense sweep to locate the
# dtrsm crossover.
FULL_RANGES = {"bench_lu": ("8", "500", "16"), "bench_ltri_solve": ("8", "256", "8")}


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


def run(command, log_path=None):
    """Run a command, streaming output to the console and optionally a log."""
    log("Running: " + subprocess.list2cmdline(command))
    if log_path is None:
        subprocess.run(command, check=True)
        return
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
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
        help="per-point timing budget (default: 0.5, or 0.2 with --quick)",
    )
    parser.add_argument(
        "--fflags",
        help="Fortran flags; setting --fflags or --cxxflags replaces CMAKE_BUILD_TYPE",
    )
    parser.add_argument("--cxxflags", help="C++ flags (see --fflags)")
    parser.add_argument(
        "--rank1-kernel",
        choices=RANK1_KERNELS,
        help="Fortran rank-1 update kernel for the unblocked reclu_lu "
        "(-DRECLU_RANK1_KERNEL=..., the `reclu` line in bench_lu; "
        "default: CMake default, dger_c)",
    )
    parser.add_argument("--bla-vendor", help="passed through as -DBLA_VENDOR=...")
    parser.add_argument(
        "--blas-libraries", help="passed through as -DBLAS_LIBRARIES=..."
    )
    parser.add_argument(
        "--use-ispc",
        action="store_true",
        help="build the experimental ISPC update kernels (-DRECLU_USE_ISPC=ON); "
        "ISPC autodetects the most capable target for the runner",
    )
    parser.add_argument(
        "--ispc-jbs",
        type=int,
        help="column block width (JBS) for the blocked ISPC kernel "
        "(-DRECLU_ISPC_JBS=..., only with --use-ispc)",
    )
    parser.add_argument("--fc", help="Fortran compiler (overrides FC)")
    parser.add_argument("--cxx", help="C++ compiler (overrides CXX)")
    parser.add_argument(
        "--generator", help="CMake generator, e.g. Ninja (default: Ninja on Windows)"
    )
    parser.add_argument(
        "--run-tests", action="store_true", help="build with tests and run ctest"
    )
    parser.add_argument(
        "--no-archive",
        action="store_true",
        help="leave results in place, skip the tar.gz",
    )
    args = parser.parse_args(argv)
    if args.min_time is None:
        args.min_time = 0.2 if args.quick else 0.5
    if args.ispc_jbs is not None and not args.use_ispc:
        parser.error("--ispc-jbs has no effect without --use-ispc")
    if args.ispc_jbs is not None and args.ispc_jbs < 1:
        parser.error("--ispc-jbs must be a positive integer")
    if args.rank1_kernel == "dger_ispc" and not args.use_ispc:
        parser.error("--rank1-kernel dger_ispc requires --use-ispc")
    return args


def main(argv=None):
    """Configure, build, benchmark, and archive; return a process exit code."""
    args = parse_args(argv)
    output_dir = args.output.resolve()
    build_dir = args.build_dir.resolve()
    data_dir = output_dir / "data"
    generator = args.generator or (
        "Ninja" if platform.system() == "Windows" and have("ninja") else None
    )

    if not have("cmake"):
        sys.exit("collect.py: cmake not found on PATH -- install CMake >= 3.15")
    if args.run_tests and not have("ctest"):
        sys.exit("collect.py: ctest not found on PATH -- required with --run-tests")
    # The ISPC kernels need the ispc compiler; catch a missing one here with a
    # clear message rather than deep inside CMake's enable_language(ISPC).
    # (CMAKE_ISPC_COMPILER can point elsewhere; honour it before failing.)
    if args.use_ispc and not (have("ispc") or os.environ.get("CMAKE_ISPC_COMPILER")):
        sys.exit(
            "collect.py: --use-ispc given but the ispc compiler was not found on "
            "PATH. ispc is a niche tool and not usually installed by default; "
            "get it from your package manager (e.g. apt-get install ispc, brew "
            "install ispc) or from https://ispc.github.io/ispc.html, then re-run "
            "(or point CMake at it with CMAKE_ISPC_COMPILER=/path/to/ispc)."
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

    # Build the metadata table. (Configure-time fields appended after configure.)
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
        "bench_min_time": str(args.min_time),
        "quick_mode": "1" if args.quick else "0",
    }
    if have("git") and git("rev-parse", "--git-dir") is not None:
        meta["git_commit"] = git("rev-parse", "HEAD") or "unknown"

    # Compiler flags: custom flags become authoritative (no CMAKE_BUILD_TYPE).
    custom_flags = bool(args.fflags or args.cxxflags)
    fflags = args.fflags or "-O2"
    cxxflags = args.cxxflags or "-O2"
    if custom_flags:
        meta["fortran_flags"] = fflags
        meta["cxx_flags"] = cxxflags
    else:
        meta["build_type"] = "Release (CMake defaults)"

    # Fortran rank-1 update kernel for the `reclu` line in bench_lu (blank ->
    # CMake's default, dger_c). Record whatever was requested for comparability.
    if args.rank1_kernel:
        meta["rank1_kernel"] = args.rank1_kernel

    # ISPC update kernels: target ISA is left to ispc's autodetection; only the
    # JBS block width is exposed here (record it so runs remain comparable).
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
        f"-DCMAKE_Fortran_COMPILER={fc}",
        f"-DCMAKE_CXX_COMPILER={cxx}",
    ]
    if generator:
        configure += ["-G", generator]
    if args.bla_vendor:
        configure.append(f"-DBLA_VENDOR={args.bla_vendor}")
    if args.blas_libraries:
        configure.append(f"-DBLAS_LIBRARIES={args.blas_libraries}")
    if args.rank1_kernel:
        configure.append(f"-DRECLU_RANK1_KERNEL={args.rank1_kernel}")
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
        )

    ranges = QUICK_RANGES if args.quick else FULL_RANGES
    for name in BENCHMARKS:
        binary = find_benchmark(build_dir, name)
        if binary is None:
            log(f"skip {name} (binary not built)")
            continue
        log(f"Running {name}")
        command = [str(binary), "--min-time", str(args.min_time), *ranges.get(name, ())]
        with (data_dir / f"{name}.dat").open("w") as out:
            result = subprocess.run(
                command, stdout=out, stderr=subprocess.PIPE, text=True, errors="replace"
            )
        if result.returncode != 0:
            (data_dir / f"{name}.err").write_text(result.stderr)
            log(f"WARNING: {name} exited non-zero (see data/{name}.err)")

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
