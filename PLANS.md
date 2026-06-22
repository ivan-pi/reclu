# Plans and open design questions

Deferred design decisions, kept here so the rationale is not lost between
revisions.

- **XERBLA on invalid arguments.** The checked entry points (`reclu_lu`,
  `reclu_rlu`, `reclu_relapack_dgetrf`, C++ `reclu_lu`) validate `m`, `n`, `lda`
  and return a negative `info` (LAPACK's negated argument position). Reference
  LAPACK instead calls `XERBLA`, which prints and stops. We may want to route the
  invalid-argument case through `XERBLA` so the drop-ins are fully behaviour-
  compatible and applications overriding `XERBLA` see reclu participate. This
  adds an external symbol, so make it opt-in / dependency-free-friendly, and
  decide how it interacts with `RECLU_EXPORT_LAPACK_SYMBOLS` (bare names should
  likely use the bare `XERBLA`).

- **Internal kernel exposure / submodules.** `reclu_lu_nocheck` is declared
  `public` only so the sibling drivers (`reclu_recursive`, `reclu_relapack`) can
  reach the hot base-case path; it is not currently advertised as public API.
  Move it into a submodule (or a shared private module) so the no-check path can
  be shared without exporting it from the public interface. Alternatively, keep
  it public as a supported (if unconventional) entry point for callers willing to
  skip argument checking on the hot path.
