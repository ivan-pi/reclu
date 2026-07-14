#!/usr/bin/env python3
"""Static register-pressure analysis of a compiled SIMD kernel.

Given an AArch64 (or x86-64) assembly listing, this finds the *innermost*
vector loop -- the hot micro-kernel tile -- and reports how many architectural
vector registers it keeps live and whether the compiler had to spill any of
them to the stack. It is the tool behind the register-count tables in the
`experiments/tile_sweep` README: run a kernel through the compiler at a given
tile size, disassemble, and read off the pressure.

Why parse assembly rather than trust a model? Register allocation is the
compiler's decision, and the only ground truth is the code it emitted. A tile
that "should" fit can still spill if the scheduler software-pipelines it, and a
tile that looks large can economize if values are short-lived. Counting the
distinct vector registers that actually appear in the hot loop, and grepping
that same loop for stack traffic, measures the real outcome.

Method
------
1. Recover the label -> line map and every backward branch. A backward branch
   whose target precedes it delimits a loop body [target .. branch].
2. Keep only *innermost* loops (those that do not fully contain another loop).
   The peel/drain/tail loops around a register tile are outer loops; the tile
   itself is the innermost one.
3. Score each innermost loop by how much vector arithmetic it contains
   (ISA-portable mnemonic set) and pick the densest -- that is the compute
   tile, not an address-setup or copy loop.
4. In that loop body, count distinct vector registers (v/q/d on AArch64,
   xmm/ymm/zmm on x86-64 -- they alias the same file) and detect vector
   spill/fill (a vector register stored to / loaded from [sp] or [x29]).

Output is a single line of `key=value` fields (easy to parse from shell):

    regs=12 vspills=0 anystack=0 arith=16 callee_saved=[] loop=.LBB2_8

  regs          distinct vector registers live in the hot loop
  vspills       vector store/load to the stack inside the loop (0 == no spill)
  anystack      any [sp]/[x29] reference inside the loop (incl. scalar/int)
  arith         vector-arithmetic instruction count (the density score)
  callee_saved  AArch64 v8-v15 used (their low 64 bits are callee-saved, so
                using them forces prologue/epilogue save/restore)
  loop          label of the chosen loop, for eyeballing against the listing

Usage:
    analyze_asm.py KERNEL.s
    analyze_asm.py KERNEL.s --emit regs   # print just one field's value
"""

import re
import sys
import argparse

# Vector-arithmetic mnemonics used to locate the compute loop. Deliberately
# ISA-portable: NEON (fmla/fabs/fcmgt/bsl/...) and x86 AVX/FMA
# (vfmadd.../vcmp/vblend/...) both appear so the same tool works whether the
# kernel was built for Arm or x86. Pure loads/stores/moves are excluded on
# purpose -- an address-increment or memcpy loop is not the tile.
ARITH = re.compile(
    r'\b('
    r'fmla|fmls|fmul|fadd|fsub|fabs|fneg|fcmgt|fcmge|fcmeq|bsl|bit|bif|'   # NEON
    r'fmax|fmin|umax|umin|smax|smin|'                                       # NEON reductions
    r'vfmadd\w*|vfnmadd\w*|vfmsub\w*|vmul\w*|vadd\w*|vsub\w*|vandn\w*|'      # x86 FMA/AVX
    r'vcmp\w*|vblend\w*|vmax\w*|vmin\w*|vandp\w*'                            # x86 compare/select
    r')\b'
)

# A vector register moved to/from the stack == a spill/fill of live SIMD state.
VSPILL = re.compile(r'\b(str|ldr|stp|ldp)\s+([qdvx]?)([0-9]+)[^\n]*\[(sp|x29)\b')
# Restrict the above to genuine *vector* regs (q/d/v). Scalar int spills (x/w)
# are reported separately via `anystack` and are not the concern here.
VSPILL_VEC = re.compile(r'\b(str|ldr|stp|ldp)\s+[qdv][0-9]+[^\n]*\[(sp|x29)\b')

LABEL = re.compile(r'^(\.?\w[\w\.\$]*):')
BRANCH = re.compile(
    r'^\s*(b|b\.\w+|bne|beq|blo|bls|bhi|bhs|ble|blt|bge|bgt|cbnz|cbz|tbnz|tbz)\b'
    r'.*?(\.?\w[\w\.\$]*)\s*$'
)


def vector_regs(body):
    """Distinct SIMD register numbers touched in `body`.

    On AArch64 v/q/d share one physical file, so v3, q3 and d3 are the same
    register; we key on the number. x86 xmm/ymm/zmm likewise alias.
    """
    regs = set()
    for ln in body:
        for _, num in re.findall(r'\b([qdv])([0-9]+)\b', ln):
            regs.add(int(num))
        for num in re.findall(r'\b(?:xmm|ymm|zmm)([0-9]+)\b', ln):
            regs.add(int(num))
    return regs


def find_loops(lines):
    """Return [(start_idx, end_idx)] for every backward-branch loop."""
    label_at = {}
    for i, ln in enumerate(lines):
        m = LABEL.match(ln)
        if m:
            label_at[m.group(1)] = i
    loops = []
    for i, ln in enumerate(lines):
        m = BRANCH.match(ln)
        if not m:
            continue
        tgt = m.group(2)
        if tgt in label_at and label_at[tgt] <= i:
            loops.append((label_at[tgt], i))
    return loops


def innermost(loops):
    """Loops that do not fully contain a smaller loop (i.e. the tile itself)."""
    out = []
    for L in loops:
        a, b = L
        if not any((a <= a2 and b2 <= b and (b2 - a2) < (b - a))
                   for (a2, b2) in loops if (a2, b2) != L):
            out.append(L)
    return out


def analyze(path):
    lines = open(path).read().splitlines()
    loops = find_loops(lines)
    best = None
    for (a, b) in innermost(loops):
        body = lines[a:b + 1]
        score = len(ARITH.findall('\n'.join(body)))
        if score == 0:
            continue
        if best is None or score > best[0]:
            best = (score, a, b)
    if best is None:
        return dict(regs='NA', vspills='NA', anystack='NA', arith=0,
                    callee_saved=[], loop='none')
    score, a, b = best
    body = lines[a:b + 1]
    text = '\n'.join(body)
    vr = vector_regs(body)
    return dict(
        regs=len(vr),
        vspills=len(VSPILL_VEC.findall(text)),
        anystack=len(re.findall(r'\[(sp|x29)\b', text)),
        arith=score,
        callee_saved=sorted(x for x in vr if 8 <= x <= 15),
        loop=lines[a].split(':')[0].strip(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('asm', help='assembly (.s) file to analyze')
    ap.add_argument('--emit', metavar='FIELD',
                    help='print only this field (regs, vspills, ...) and nothing else')
    args = ap.parse_args()
    r = analyze(args.asm)
    if args.emit:
        print(r.get(args.emit, ''))
    else:
        print('regs={regs} vspills={vspills} anystack={anystack} arith={arith} '
              'callee_saved={callee_saved} loop={loop}'.format(**r))


if __name__ == '__main__':
    main()
