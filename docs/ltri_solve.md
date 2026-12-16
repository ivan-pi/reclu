# `ltri_solve`: the unit-lower triangular solve

`ltri_solve` (in `src/reclu_blas.F90`) computes the one DTRSM case the recursive
LU issues — `DTRSM('L','L','N','U')`, unit-lower, `alpha = 1`, in place — as
`B := L^{-1} B`, with `L` the unit-lower triangle in the strictly lower part of
`A`. It exists because at the small triangle orders the LU produces (16, 32,
64, …) some vendor DTRSMs are far off their DGEMM speed, so we route the bulk of
the work through DGEMM and keep only the small diagonal solve in a level-2
kernel.

This note collects the algorithm variants and the micro-kernel tiling
strategies, so the shipped code can stay a clear reference while the tuning
ideas (for an eventual hand-vectorized kernel) are preserved here.

## Drivers

Both have the shape `ltri_solve*(t, r, A, lda, B, ldb)` and are complete solves.

- **`ltri_solve`** — recursive. Split `L = [L11 0; L21 L22]`, solve `L11`,
  `B2 -= L21·X1` (DGEMM), solve `L22`. Divide-and-conquer; its GEMMs are
  balanced (M ≈ K ≈ t/2 at the top level). Base case (`t <= LTRI_SOLVE_NB`, 16)
  goes to a level-2 kernel; `RECLU_LTRI_XOVER` optionally delegates large
  triangles straight to vendor DTRSM.
- **`ltri_solve_blk`** — iterative blocked. Sweep `RECLU_LTRI_BLK`-wide block
  rows top to bottom; each is one DGEMM against the already-solved rows plus a
  level-2 solve of the `b×b` diagonal. Left-looking: each `B` block is written
  once and the DGEMM's K grows toward `t`.

## libflame variant taxonomy

The partitioning follows libflame's `lln/trsm` algorithms:
<https://github.com/flame/libflame/tree/master/src/blas/3/trsm/lln/flamec>
(we adopt only the matrix partitioning, not FLAME's `FLA_Obj` machinery.) The
variants split along two orthogonal axes:

- **var1 / var2 — partition the triangle `L` by block rows.** This is the
  family that turns the solve into GEMM + a small diagonal solve.
  - var1 (left-looking): GEMM the already-solved rows into the current block,
    then solve it → `ltri_solve_blk`.
  - var2 (right-looking): solve the block, then GEMM it out of the rows below →
    the recursive `ltri_solve` is the divide-and-conquer form.
- **var3 / var4 — partition `B` by columns (right-hand sides).** Each column
  panel is solved against the whole `L`. Since TRSM columns are independent this
  decomposes nothing and creates no GEMM; it is only an outer RHS cache-blocking,
  useful when `r` is very large. Our `r` is a modest panel width and DGEMM
  already blocks the RHS, so var3/var4 are not ported. Their unblocked forms
  (one column via TRSV) are just the `r = 1` case the level-2 kernels handle in
  their column tail.

The two level-2 (unblocked) reference kernels correspond to the unblocked
libflame variants:

| kernel             | libflame       | form                              |
| ------------------ | -------------- | --------------------------------- |
| `ltri_solve_rank1` | unb_var2 (GER) | right-looking, eager rank-1       |
| `ltri_solve_dot`   | unb_var1 (GEMV)| left-looking, lazy dot-product    |

The shipped kernels are plain reference loops — clarity first, and modern
compilers vectorize the contiguous inner loop. The tiling below is deliberately
*not* in the code yet; it is the plan for a hand-vectorized (NEON/AVX) kernel,
in the same spirit as `dger_c`.

## Micro-kernel tiling strategies (for a future SIMD kernel)

Both level-2 kernels walk a unit-stride column of `A`/`B` in the inner loop, so
that loop is the SIMD axis. The tuning is in how the surrounding work is blocked.

### Right-looking (`ltri_solve_rank1`, eager)

For each pivot row `k`, subtract `A(k+1:t, k) * B(k, :)` from the rows below.

- **Column blocking (JB):** process `JB` RHS columns at once so each `A(i,k)`
  load is reused across `JB` independent FMA chains, and the pivot-row values
  `B(k, j..j+JB-1)` stay in registers. `JB = 4` is a reasonable start.
- **Cost:** eager form — every `B` element is read *and written* once per pivot
  above it (~`t/2` read-modify-write sweeps per element). Simple and
  cache-friendly for small `t`, but memory-heavy.

### Left-looking (`ltri_solve_dot`, lazy) — TriangularSolve.jl style

Produce the solution in `RB`-row blocks held in registers:

1. load the `B` block into `RB×JB` accumulators (its only read);
2. **dot phase:** fold in updates from all previously solved rows,
   `x -= A(rows, k) * B(k, col)` for `k` before the block — `A` columns read
   contiguously, solved `B` rows as scalar broadcasts, accumulators stay in
   registers;
3. substitute within the `RB×RB` diagonal block on the accumulators;
4. store the finished block (its only write).

- **Write-once:** each `B` element makes one load/store round trip instead of
  ~`t/2`; same flops, roughly a third of the memory micro-ops, and the
  substitution recurrence runs through registers instead of store-to-load
  forwarding. This is what TriangularSolve.jl's `ldiv!` kernels do with explicit
  SIMD intrinsics and compile-time-fixed widths.
- **Register budget:** `RB = 8`, `JB = 4` → 4 accumulators of 8 doubles = 4 NEON
  (2 AVX-512) vector registers each. The payoff depends on the compiler keeping
  the accumulators in registers; a portable Fortran version does not guarantee
  it, which is why the shipped kernel is left as a plain reference and the
  register-blocked version is a candidate for hand vectorization.

### Blocked driver block size

`ltri_solve_blk`'s `RECLU_LTRI_BLK` trades the diagonal solve against the DGEMM:
a larger block does fewer, larger DGEMMs but hands a bigger triangle to the
level-2 kernel (which is only tuned for small orders). Tune it against
`bench_ltri_solve` on the target machine.
