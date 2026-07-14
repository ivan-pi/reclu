# Experiment: tile / unroll register-pressure and performance sweep

This folder is the reproducible measurement harness behind the register-pressure
analysis of reclu's hand-vectorized NEON kernels — the rank-1 update **DGER**
(`src/dger_neon.hpp`) and the partial-pivot search **IDAMAX**
(`src/find_pivot.cpp`). It answers, with numbers a paper can cite:

- How many architectural vector registers does each kernel keep live, and when
  does the compiler start spilling them to the stack?
- How do those counts move as the DGER register tile grows (`RB` rows × `JBS`
  jammed columns) or the IDAMAX loop is unrolled wider (`NW`)?
- Does more register pressure actually buy throughput, or just cost spills?

The motivation is the "register allocation" guidance in Apple's CPU optimization
guide: keep the number of live values under ~25 of the 32 NEON vector registers,
because spill/fill traffic on the critical path of a tight SIMD loop is
counterproductive. This harness measures where each kernel sits against that
budget and lays the results out as a panel of heat-maps so the patterns are
obvious at a glance.

> Like the [`vectorclass`](../vectorclass) and [`ispc`](../ispc) experiments,
> this is analysis code, not part of the shipped library. It builds and runs on
> its own (a `Makefile`, not the project CMake) so it can be cloned and rerun
> for a paper without touching the build.

## Two kinds of measurement

**Static (register allocation).** Register allocation is a property of the
target ISA and the compiler, not of the run, so it is measured by compiling each
kernel variant, disassembling it, isolating the innermost SIMD loop, and counting
the distinct vector registers it touches plus any stack spill/fill. This is
deterministic and needs no target hardware — it even cross-compiles to AArch64
from an x86 CI box (register counts come out identical to a native build, since
the NEON register file is the same 32×128-bit either way). See `analyze_asm.py`.

**Runtime (throughput and hardware counters).** Whether a tile is *fast* — and
why (cache misses, branch misprediction, IPC) — can only be measured by running
it on the target. `bench_dger_tiles.cpp` replays the LU trailing-update walk for
every tile and times it; on Linux, `sweep_perf.sh` also wraps each tile in
`perf stat` for cache/branch/IPC counters. This part should run on the machine
you are characterizing (ideally the Apple Silicon / AArch64 target).

## Files

| File | Role |
|------|------|
| `analyze_asm.py` | Parse an `.s` listing, find the innermost SIMD loop, report live vector registers + spills. |
| `probe_dger.cpp` | Compile probe: instantiates the shipped `dger_kernel<RB,JBS>` at one tile. |
| `probe_idamax.hpp` | `idamax_nway<NW>`: unroll-parameterized NEON IDAMAX (the shipped kernel generalized from its fixed 4-wide form). |
| `probe_idamax.cpp` | Compile probe: instantiates `idamax_nway<NW>` at one width. |
| `sweep_registers.sh` | Static sweep → `registers_dger.csv`, `registers_idamax.csv`. |
| `bench_dger_tiles.cpp` | Runtime LU-walk timing over the DGER tile grid (`--grid` / `--tile`). |
| `bench_idamax_nway.cpp` | Runtime IDAMAX throughput vs unroll width (GB/s), NEON-only. |
| `gen_tiles.py` | Emit `tile_table.inc` (the RB×JBS grid) for the runtime bench. |
| `sweep_perf.sh` | Build + run the benches; collect throughput and (Linux) perf counters. |
| `rasterize.py` | Turn a scattered `(rb,jbs,value)` CSV into a gnuplot grid. |
| `plot_panel.gp` | Render the heat-map panel + IDAMAX unroll plot. |
| `Makefile` | One-command reproduction (`make registers` / `perf` / `plots` / `all`). |

## Reproduce

```sh
cd experiments/tile_sweep

make registers   # static register/spill sweep      -> results/registers_*.csv
make perf        # runtime throughput (+ perf counters on Linux)
make plots       # rasterize + render the panel      -> results/tile_panel.png
# or just:
make all
```

Everything lands in `results/` (git-ignored). Override the grid or sizes on the
command line — the same lists flow to the sweep, the rasterizer and the plot:

```sh
make all RB_LIST="4 8 12 16" JBS_LIST="2 4 8" NW_LIST="3 4 5 6" SIZES="120 240"
```

**Toolchain.** `make registers` needs a compiler that can emit AArch64: either a
native AArch64 `c++`, or (on x86) `clang` with an AArch64 sysroot — Ubuntu:
`sudo apt-get install clang gcc-aarch64-linux-gnu libc6-dev-arm64-cross`. Set
`CROSS_CXX` / `AARCH64_SYSROOT` to point elsewhere. `make perf` uses the native
`c++`; `perf` counters need Linux `perf` (`linux-tools-*`). `make plots` needs
`gnuplot` and `python3` (standard library only — no numpy/matplotlib, matching
the rest of the repo's gnuplot plotting).

**Native vs cross tuning.** The static counts default to `-march=armv8-a`. To
match a specific core's *scheduling* (which does not change the register count),
build natively and pass `MARCH`, e.g. `make perf MARCH=-mcpu=apple-m1` on an
M-series Mac.

## Reading the panel

`results/tile_panel.png` is a 2×3 layout over the DGER `RB × JBS` grid (rows =
`RB`, columns = `JBS`), plus the IDAMAX unroll plot:

1. **live vector registers (of 32)** — static; fixed 0–32 color scale, so a cell
   nearing red is nearing the register file and a spill.
2. **throughput (GFLOP/s)** — runtime LU walk.
3. **IPC** — perf (blank if perf did not run).
4. **cache miss rate** — perf.
5. **branch miss rate** — perf.
6. **IDAMAX: registers vs unroll width** — live registers vs `NW`, with the ~25
   guideline and 32-register ceiling marked, and the widths that reach into the
   callee-saved bank / spill to the stack flagged.

Cells are annotated with the value. Blank cells in the runtime panels are tiles
invalid for the running ISA: NEON allows any even `RB` (2 doubles/vector), AVX2
only multiples of 4, so on an x86 box the odd-of-4 rows are empty. On the
AArch64 target every even-`RB` row is populated.

## Reference results

Measured with GCC 13 and Clang 18, `-march=armv8-a` (both compilers agree within
±1–2 registers; Clang shown). These are the tables the plots visualize.

**DGER `dger_strip<RB,JBS>` — live vector registers.** Registers grow roughly as
`JBS + RB` (`JBS` y-broadcasts + `RB/2` x-vectors that stay resident, plus ~`RB/2`
accumulators); the compiler economizes the accumulator set for large `RB`. The
persistent floor `JBS + RB/2` is the rule documented in `dger_neon.hpp`. No tile
below spills; spilling begins as demand approaches 32 (around `JBS + RB ≳ 30`).
The shipped production tile is **`<8,4>` = 12 registers** — deliberately
conservative, because the LU trailing panel shrinks each step so a bigger tile
mostly adds edge overhead, not because registers are scarce.

| RB\JBS | 4 | 6 | 8 | 10 | 12 | 16 |
|-------:|--:|--:|--:|---:|---:|---:|
| **8**  | **12** | 14 | 16 | 18 | 20 | 24 |
| 12     | 16 | 18 | 20 | 22 | 24 | 28 |
| 16     | 19 | 21 | 23 | 25 | 25 | 29✗ |
| 20     | 21 | 23 | 25 | 25 | 27 | 31✗ |
| 24     | 24 | 26 | 25 | 27 | 29 | 32✗ |

(✗ = vector spill in the hot loop.)

**IDAMAX `idamax_nway<NW>` — live vector registers.** Follows `5·NW + 1` exactly
(3 accumulators per lane — max value, argmax index, position — + 1 shared step
constant + 2·NW transients). The shipped kernel is **`NW=4` = 21 registers**: the
widest unroll that stays under ~25 *and* entirely within the caller-saved bank.

| NW | 2 | 3 | **4** | 5 | 6 | 7 | 8 |
|---:|--:|--:|:-----:|--:|--:|--:|--:|
| registers | 11 | 16 | **21** | 26 | 31 | 32 | 32 |
| callee-saved used | – | – | **–** | 3 | 8 | 8 | 8 |
| hot-loop spills | 0 | 0 | **0** | 0 | 0 | 4 | 14 |

Going from `NW=4` to `NW=5` crosses the ~25 line and spills into the
callee-saved registers (extra prologue/epilogue saves on every call); the hot
loop itself does not spill until `NW=7`. Because IDAMAX is memory-bandwidth
bound, four independent chains already hide the compare/select latency, so the
extra width buys no throughput — which the runtime `idamax_nway.csv` /
`bench_idamax_nway` lets you confirm on hardware.

## Caveats

- **Register counts are approximate liveness.** The tool counts distinct vector
  registers appearing in the innermost SIMD loop — an excellent proxy for peak
  live registers (it reproduces the hand counts) but not a full liveness
  analysis. Spill detection (a vector register stored to / loaded from the stack
  inside that loop) is exact.
- **Cross-compiled counts vs native scheduling.** A cross build reproduces the
  register allocation of a native build; instruction *scheduling* under
  `-mcpu=apple-mN` can differ, which is why throughput and counters must be
  collected natively.
- **macOS has no `perf`.** The throughput CSVs still come out; for cache/branch
  counters, wrap the same `bench_dger_tiles --tile RB JBS --size N --reps R`
  invocations under Instruments / `xctrace` (every `--tile` run does identical
  flops, so per-tile counters are directly comparable).
- **`idamax_nway` is a research probe.** The shipped kernel is hand-unrolled
  exactly 4-wide; `idamax_nway<4>` mirrors it so the other widths are honest
  what-if variants.
