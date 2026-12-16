# Plans and Open Design Questions

Deferred design decisions and future work, kept here so rationale is preserved
across revisions.

## Near-Term / API Hygiene

- **XERBLA on invalid arguments.** The checked entry points (`reclu_lu`,
  `reclu_rlu`, `reclu_dgetrs`, drop-ins) validate dimensions and return a
  negative `info` (LAPACK's negated argument position), whereas reference
  LAPACK also calls `XERBLA`. Routing invalid arguments through an opt-in
  `XERBLA` hook (especially under `RECLU_EXPORT_LAPACK_SYMBOLS=ON`) would make
  drop-in behavior 100% compatible without adding a mandatory external symbol.
- **Internal kernel exposure.** `reclu_lu_nocheck` is currently `public` in
  `reclu.F90` for sibling drivers; consider moving it into a submodule or
  documenting it explicitly as an advanced unchecked entry point.
- **Upstream LAPACK test suite.** Run the full LAPACK `xlintstd` double-precision
  linear-equation test suite against `reclu_dgetrf` / `reclu_dgetrs` under
  `RECLU_EXPORT_LAPACK_SYMBOLS=ON`.
- **AVX2 `dgetrs` transpose parity.** Mirror the 4-pivot-blocked
  RHS-in-SIMD-lanes `TRANS='T'` kernel from `dgetrs_neon.hpp` into
  `dgetrs_avx2.hpp` once benchmarked on x86-64 hardware.

## Performance & Portability Roadmap

- **Multithreading (OpenMP tasking).** Single-core peak throughput is the
  current target. Scaling to large matrices (`n >= 512`) requires OpenMP tasking
  across the recursive panel/Schur updates while pinning nested BLAS `DGEMM`
  calls to single-threaded execution (via link-time sequential BLAS or local
  thread-count APIs such as `mkl_set_num_threads_local` / OpenBLAS controls).
- **Runtime ISA dispatch & wider SIMD.** SIMD paths (NEON, AVX2/FMA, scalar)
  are currently selected at compile time (`RECLU_ARCH`). Adding runtime dispatch
  (e.g. AVX2 vs. AVX-512 on x86-64, NEON vs. SVE2 on AArch64) would allow a
  single portable binary to run peak micro-kernels on heterogeneous hosts.
- **Optional verbose / trace mode.** An opt-in, branch-predicted-off diagnostic
  mode (similar to oneMKL Verbose Mode) that logs routine calls, matrix shapes,
  leading dimensions, and pointer alignments for performance debugging.
- **Hardware performance counters.** Add optional cycle/stall instrumentation
  (e.g. LIKWID or `lemire/counters`) to micro-benchmarks for deeper L1/L2/pipeline
  analysis.

## Compiler Notes

- **Intel `ifx` and `maxloc` on zero-sized arrays.** Without
  `-standard-semantics`, `ifx` may return an undefined index from
  `maxloc(abs(a), dim=1)` when `size(a) == 0`. `reclu_pivot_kernels.F90` guards
  this explicitly (`if (n < 1) return`) so `-standard-semantics` is not forced
  globally.
