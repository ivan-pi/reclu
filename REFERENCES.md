# References and notes

Background literature, related implementations, and assorted research notes
collected while developing **reclu**.

## Core algorithm

The factorization follows the recursive, locality-of-reference approach of:

> Toledo, S. (1997). *Locality of reference in LU decomposition with partial
> pivoting.* SIAM Journal on Matrix Analysis and Applications, 18(4),
> 1065–1081. https://doi.org/10.1137/S0895479896297744

The implementation is a port of
[RecursiveFactorization.jl](https://github.com/JuliaLinearAlgebra/RecursiveFactorization.jl).
That Julia work is discussed in:

- [Roadmap to Julia BLAS and LinearAlgebra — Chris Elrod, JuliaCon 2021](https://www.youtube.com/watch?v=KQ8nvlURX4M)
- [How Julia ODE Solve Compile Time Was Reduced From 30 Seconds to 0.1](https://sciml.ai/news/2022/09/21/compile_time/)

A recursive factorization in Julia was also published earlier by Jason Riedy,
based on Toledo's work:
<https://groups.google.com/g/julia-users/c/DJRxApmpJmU/m/NqepNaX5ARIJ>

### Relation to Dongarra & Luszczek's globally recursive LU

> Dongarra, J., & Luszczek, P. (2012). *Anatomy of a Globally Recursive
> Embedded LINPACK Benchmark.* In 2012 IEEE Conference on High Performance
> Extreme Computing (HPEC), 1–6.
> https://doi.org/10.1109/HPEC.2012.6408679

- Slides: [Anatomy of a Globally Recursive Embedded LINPACK Benchmark (Luszczek, 2012-10-05)](https://icl.utk.edu/newsletter/presentations/2012/Luszczek-Anatomy-of-a-Globally-Recursive-Embedded-LINPACK-benchmark-2012-10-05.pdf)

The **sequential skeleton** of our `reclu_rlu`/`reckernel`
(`src/reclu_recursive.F90`) matches the recursive `DGETRFR` of this paper
(their Fig. 5) step for step: recurse on the left half, apply the pivots
forward to the right panel (DLASWP), triangular solve (DTRSM), Schur-complement
update (DGEMM), recurse on the right half, then apply the pivots backward to the
already-factored left panel (DLASWP). Both are the same Toledo (1997) /
Gustavson (1997) right-looking recursion cited above.

We deliberately **do not** adopt the paper's actual contribution. Its novelty is
a formulation that is recursive *and parallel in the global scope*, using
lock-free synchronization (`WaitForFlag`/`SignalFlag` over cache-coherency
guarantees) and cyclic assignment of data to threads to remove the
blocking-factor load imbalance. Our `reclu_recursive` is single-threaded;
global-scope parallelism over the recursion is left as future work. Two further
differences from `DGETRFR`: it recurses down to a single column (`N == 1`, then
IDAMAX/DSCAL), whereas we cross over to the unblocked `reclu_lu` kernel at a
`blocksize`/`threshold`; and it splits exactly in half (`N/2`), whereas our
`nsplit` rounds to a SIMD-friendly multiple (matching
RecursiveFactorization.jl). The paper's measured performance also leans on a
hand-written ARM assembly DGEMM, while we delegate DTRSM/DGEMM to an external
BLAS.

## Related recursive LU implementations

- [ReLAPACK](https://github.com/HPAC/ReLAPACK)
- [libflame](https://github.com/flame/libflame)

The `RGETRF` algorithm of Georgiev and Waśniewski — an early example of
recursive LU factorization in Fortran — is a useful reference, and we may
provide an adaptation of it in the future:

> Georgiev, K., & Waśniewski, J. (2001). *Recursive version of LU
> Decomposition.* In Numerical Analysis and Its Applications: Second
> International Conference, NAA 2000, Rousse, Bulgaria, June 11–15, 2000,
> Revised Papers (pp. 325–332). Springer Berlin Heidelberg.
> https://doi.org/10.1007/3-540-45262-1_38

## Vectorization

- [Strategy for evaluating loops (LoopVectorization.jl)](https://juliasimd.github.io/LoopVectorization.jl/latest/devdocs/evaluating_loops/)
- [SSE: mind the gap!](https://fgiesen.wordpress.com/2016/04/03/sse-mind-the-gap/)
- [Intel's Optimizing Compiler](https://www.alcf.anl.gov/files/ken_intel_compiler_optimization.pdf)
- [How-To: SIMD Programming](https://dennisrants.substack.com/p/how-to-simd-programming)
- [User-Directed Loop-Transformations in Clang](https://arxiv.org/pdf/1811.00624)
- [Vectorization in LLVM and GCC for Intel CPUs and GPUs](https://www.intel.com/content/www/us/en/developer/articles/technical/vectorization-llvm-gcc-cpus-gpus.html)
- [Unleash the Power of AVX-512 through Architecture, Compiler and Code Modernization](https://github.com/tpn/pdfs/blob/master/Intel%20-%20Unleash%20the%20Power%20of%20AVX-512%20through%20Architecture%2C%20Compiler%20and%20Code%20Modernization%20-%20Slides%20-%20September%202012%20(2016-PACT-Intel-AVX512-Tutorial-v3.0).pdf)
- [Cornell Virtual Workshop: Vectorization](https://cvw.cac.cornell.edu/vector/intro/index)
- [BLIS #549: discussion on register allocation](https://github.com/flame/blis/issues/539)
- [VCL: C++ vector class library manual](https://www.agner.org/optimize/vcl_manual.pdf)
- [How to Write Fast Code: SIMD Vectorization](https://users.ece.cmu.edu/~franzf/teaching/slides-18-645-simd.pdf)
- [Intel ISPC Performance Guide](https://ispc.github.io/perfguide.html)
- [Efficient use of tiling](https://www.intel.com/content/www/us/en/developer/articles/technical/efficient-use-of-tiling.html)
- [Modern vector programming with masked loads and stores](https://lemire.me/blog/2022/11/08/modern-vector-programming-with-masked-loads-and-stores/)
- [Vectorization of Control Flow with New Masked Vector Intrinsics](https://llvm.org/devmtg/2015-04/slides/MaskedIntrinsics.pdf)
- [Vectorization with Compilers (C/C++)](https://events.prace-ri.eu/event/845/contributions/646/attachments/806/1118/Vectorization_Compilers.pdf)
- [Highway: Efficient and performance-portable vector software](https://google.github.io/highway/en/master/README.html)
- [Introduction to Intel Advanced Vector Extensions](https://hpc.llnl.gov/sites/default/files/intelAVXintro.pdf)
- [x86 and amd64 instruction reference](https://www.felixcloutier.com/x86/)
- [Using OpenMP Loop Transformations with Clang](https://www.openmp.org/wp-content/uploads/OpenMPBoothTalks_Kruse.pdf)
- [OpenMP 5.1: Loop Transformations](https://www.openmp.org/wp-content/uploads/OpenMP_SC20_Loop_Transformations.pdf)
- [Highway: portable vector intrinsics (intro slides)](https://google.github.io/highway/en/master/_downloads/3c4397bf704d554e5c9092d96b30587d/highway_intro.pdf)
- [Evaluation of C++ SIMD Libraries](https://www.mnm-team.org/pub/Fopras/rock23/PDF-Version/rock23.pdf)
