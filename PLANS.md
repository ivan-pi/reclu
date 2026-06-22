# Plans and open design questions

Running notes on design decisions that are deliberately deferred. Each entry
records the current behaviour, the open question, and what a future change might
look like, so the rationale is not lost between revisions.

## XERBLA on invalid arguments

**Current behaviour.** The checked entry points (`reclu_lu`, `reclu_rlu`,
`reclu_relapack_dgetrf`, and the C++ `reclu_lu`) validate `m`, `n`, and `lda`
using LAPACK's negative-info convention: a bad value sets `info` to the negated
argument position (`-1`, `-2`, `-4`) and the routine returns. This keeps the
library free of an external error handler.

**Open question.** Reference LAPACK does not just return on a bad argument: it
calls `XERBLA`, which by default prints a message and stops execution. As a
drop-in replacement, reclu currently diverges from that behaviour on the error
path. We may want to think of `XERBLA` as the error-handling hook and route the
invalid-argument case through it, so that:

- the drop-ins (`dgetf2`/`dgetrf`) are fully behaviour-compatible with the
  reference, and
- applications that override `XERBLA` (a documented LAPACK extension point) see
  reclu participate in their error handling.

**Possible direction.** Call `XERBLA('RECLU_LU', -info)` (or the exported name)
after setting a negative `info`, before returning. This adds an external symbol
dependency, so it should be opt-in or guarded so the dependency-free build still
exists. Decide how this interacts with `RECLU_EXPORT_LAPACK_SYMBOLS` (the bare
LAPACK names should likely use the bare `XERBLA`).

## Internal kernel exposure / submodules

**Current behaviour.** `reclu_lu_nocheck` is the unchecked unblocked kernel. It
is the hot base-case path for the recursive drivers, which validate arguments
once at their entry points and then call it directly. It is declared `public` in
the `reclu` module solely so the sibling driver modules (`reclu_recursive`,
`reclu_relapack`) can reach it; it is not part of the supported public API.

**Open question.** Making it `public` exposes an internal symbol to library
users, which we would rather not do.

**Possible direction.** Move the kernel into a submodule (or restructure so the
drivers and the kernel share a private module) so the no-check path can be shared
across the drivers without exporting it from the public interface.
