# References and Notes

Background literature, related implementations, and vectorization resources
collected while developing **reclu**.

## Core Algorithm & Recursive / Tiled LU

- **Toledo, S. (1997).** *Locality of reference in LU decomposition with partial
  pivoting.* SIAM Journal on Matrix Analysis and Applications, 18(4),
  1065–1081. https://doi.org/10.1137/S0895479896297744
- **Georgiev, K., & Waśniewski, J. (2001).** *Recursive version of LU
  Decomposition (`RGETRF`).* Numerical Analysis and Its Applications (NAA 2000),
  pp. 325–332, Springer. https://doi.org/10.1007/3-540-45262-1_38
- **Husbands, P., & Yelick, K. (2007).** *Multi-Threading and One-Sided
  Communication in Parallel LU Factorization.* SC '07.
  https://upc.lbl.gov/publications/husbands-lu-sc07.pdf
- **Buttari, A., Langou, J., Kurzak, J., & Dongarra, J. (2009).** *A class of
  parallel tiled linear algebra algorithms for multicore architectures.*
  https://dl.acm.org/doi/10.1145/1345206.1345225
- **Dongarra, J., & Luszczek, P. (2012).** *Anatomy of a Globally Recursive
  Embedded LINPACK Benchmark.* IEEE HPEC 2012, pp. 1–6.
  https://doi.org/10.1109/HPEC.2012.6408679
  ([slides](https://icl.utk.edu/newsletter/presentations/2012/Luszczek-Anatomy-of-a-Globally-Recursive-Embedded-LINPACK-benchmark-2012-10-05.pdf))

## Related Implementations & Julia Ecosystem

- [RecursiveFactorization.jl](https://github.com/JuliaLinearAlgebra/RecursiveFactorization.jl)
  — direct inspiration for `reclu` ([Julia Discourse announcement](https://discourse.julialang.org/t/ann-recursivefactorization-jl/39213),
  [HN discussions](https://hn.algolia.com/?dateRange=all&page=0&prefix=true&query=RecursiveFactorization.jl&sort=byPopularity&type=comment))
- [ReLAPACK](https://github.com/HPAC/ReLAPACK) — Recursive LAPACK
- [libflame](https://github.com/flame/libflame) — FLAME dense linear algebra library
- [TriangularSolve.jl](https://github.com/JuliaSIMD/TriangularSolve.jl) — recursive SIMD triangular solver
- [Octavian.jl](https://github.com/JuliaLinearAlgebra/Octavian.jl) — pure-Julia BLAS-3 GEMM
- [Roadmap to Julia BLAS and LinearAlgebra — Chris Elrod, JuliaCon 2021](https://www.youtube.com/watch?v=KQ8nvlURX4M)
- [LinearSolve.jl — JuliaCon 2022](https://pretalx.com/juliacon-2022/talk/RUQAHC/)
  ([slides](https://figshare.com/articles/presentation/LinearSolve_jl_because_A_b_is_not_good_enough/20380809?file=36427764))
- [How Julia ODE Solve Compile Time Was Reduced From 30 Seconds to 0.1](https://sciml.ai/news/2022/09/21/compile_time/)
- [SciML Recent Developments (2025)](https://sciml.ai/news/2025/09/07/recent_developments/)
- [Threading in LinearAlgebra.jl (Issue #671)](https://github.com/JuliaLang/LinearAlgebra.jl/issues/671)
- [Earlier recursive LU in Julia by Jason Riedy](https://groups.google.com/g/julia-users/c/DJRxApmpJmU/m/NqepNaX5ARIJ)

## Vectorization, SIMD & Performance Tooling

- [Strategy for evaluating loops (LoopVectorization.jl)](https://juliasimd.github.io/LoopVectorization.jl/latest/devdocs/evaluating_loops/)
- [SSE: mind the gap!](https://fgiesen.wordpress.com/2016/04/03/sse-mind-the-gap/)
- [How-To: SIMD Programming](https://dennisrants.substack.com/p/how-to-simd-programming)
- [How to Write Fast Code: SIMD Vectorization (CMU 18-645)](https://users.ece.cmu.edu/~franzf/teaching/slides-18-645-simd.pdf)
- [BLIS #539: discussion on register allocation](https://github.com/flame/blis/issues/539)
- [Modern vector programming with masked loads and stores (Daniel Lemire)](https://lemire.me/blog/2022/11/08/modern-vector-programming-with-masked-loads-and-stores/)
- [lemire/counters — lightweight hardware performance counters](https://github.com/lemire/counters)
- [Vectorization of Control Flow with New Masked Vector Intrinsics (LLVM)](https://llvm.org/devmtg/2015-04/slides/MaskedIntrinsics.pdf)
- [User-Directed Loop-Transformations in Clang](https://arxiv.org/pdf/1811.00624)
- [Using OpenMP Loop Transformations with Clang](https://www.openmp.org/wp-content/uploads/OpenMPBoothTalks_Kruse.pdf)
- [OpenMP 5.1: Loop Transformations](https://www.openmp.org/wp-content/uploads/OpenMP_SC20_Loop_Transformations.pdf)
- [Vectorization in LLVM and GCC for Intel CPUs and GPUs](https://www.intel.com/content/www/us/en/developer/articles/technical/vectorization-llvm-gcc-cpus-gpus.html)
- [Efficient use of tiling (Intel)](https://www.intel.com/content/www/us/en/developer/articles/technical/efficient-use-of-tiling.html)
- [Intel's Optimizing Compiler](https://www.alcf.anl.gov/files/ken_intel_compiler_optimization.pdf)
- [Cornell Virtual Workshop: Vectorization](https://cvw.cac.cornell.edu/vector/intro/index)
- [Vectorization with Compilers (PRACE)](https://events.prace-ri.eu/event/845/contributions/646/attachments/806/1118/Vectorization_Compilers.pdf)
- [VCL: C++ Vector Class Library Manual (Agner Fog)](https://www.agner.org/optimize/vcl_manual.pdf)
- [Intel ISPC Performance Guide](https://ispc.github.io/perfguide.html)
- [Google Highway](https://google.github.io/highway/en/master/README.html)
  ([intro slides](https://google.github.io/highway/en/master/_downloads/3c4397bf704d554e5c9092d96b30587d/highway_intro.pdf))
- [Evaluation of C++ SIMD Libraries](https://www.mnm-team.org/pub/Fopras/rock23/PDF-Version/rock23.pdf)
- [Introduction to Intel AVX (LLNL)](https://hpc.llnl.gov/sites/default/files/intelAVXintro.pdf)
- [Unleash the Power of AVX-512 (PACT Tutorial)](https://github.com/tpn/pdfs/blob/master/Intel%20-%20Unleash%20the%20Power%20of%20AVX-512%20through%20Architecture%2C%20Compiler%20and%20Code%20Modernization%20-%20Slides%20-%20September%202012%20(2016-PACT-Intel-AVX512-Tutorial-v3.0).pdf)
- [x86 and amd64 instruction reference](https://www.felixcloutier.com/x86/)

## Vendor Docs & Compiler Notes

- [oneMKL Instruction-Set Specific Dispatch](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-windows/2026-0/instruction-set-specific-dispatch-on-intel-archs.html)
- [oneMKL Verbose Mode](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-windows/2026-0/using-onemkl-verbose-mode.html)
- [oneMKL `mkl_set_num_threads_local`](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-fortran/2025-2/mkl-set-num-threads-local.html)
- [Intel Fortran `ifx` `minloc`/`maxloc` on zero-sized arrays](https://community.intel.com/t5/Intel-Fortran-Compiler/Incorrect-minloc-maxloc-results-with-ifx-2024-0/td-p/1549287)
  ([Compiler Explorer reproducer](https://godbolt.org/z/aWf119h3a))
