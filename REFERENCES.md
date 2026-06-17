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

## Related recursive LU implementations

- [ReLAPACK](https://github.com/HPAC/ReLAPACK)
- [libflame](https://github.com/flame/libflame)

The `RGETRF` algorithm of Georgiev and Waśniewski is provided here (with
modifications):

> Georgiev, K., & Waśniewski, J. (2001). *Recursive version of LU
> Decomposition.* In Numerical Analysis and Its Applications: Second
> International Conference, NAA 2000, Rousse, Bulgaria, June 11–15, 2000,
> Revised Papers (pp. 325–332). Springer Berlin Heidelberg.
> https://doi.org/10.1007/3-540-45262-1_38

## Historical race (planned benchmark)

As a curiosity, we want to compare the results (sequential only) of some popular
implementations of the Gaussian-elimination algorithm, to gauge how much
performance is left on the table when using "vanilla" implementations versus
established software libraries:

- `decomp` from Forsythe, Malcolm & Moler, *Computer Methods for Mathematical
  Computations*, 1977 (also published as Algorithm 423: Linear Equation Solver)
- LINPACK (the origin of the famous LINPACK benchmark)
- [`dgetrf`](https://netlib.org/lapack/explore-html/db/d04/group__getrf_gaea332d65e208d833716b405ea2a1ab69.html)
  from LAPACK
- `solve` from Metcalf, Reid & Cohen, *Modern Fortran Explained*, 2018
  ("the textbook algorithm")
- [`LU_Fact`](https://people.cs.vt.edu/~asandu/Courses/MTU/CS2911/fortran_notes/node237.html)
  from Adrian Sandu (what an unsuspecting student may find via a naive web search)
- [`Eigen::PartialPivLU`](https://eigen.tuxfamily.org/dox/classEigen_1_1PartialPivLU.html)
- [Armadillo](https://arma.sourceforge.net/)
- [GSL](https://www.gnu.org/software/gsl/)

## Notes on Julia

To install Julia, follow the instructions at
<https://docs.julialang.org/en/v1/manual/installation/#man-installation>.

While developing this factorization we compared results against
RecursiveFactorization.jl and studied the assembly that package generates.

## Reading list: vectorization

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
