# Standalone example drivers demonstrating the C and Fortran public APIs and
# locating the unblocked-to-recursive crossover point on the host machine.

add_executable(crossover_demo crossover_demo.cpp)
target_link_libraries(crossover_demo PRIVATE reclu)
target_compile_features(crossover_demo PRIVATE cxx_std_17)

add_executable(crossover_demo_fortran crossover_demo.F90)
target_link_libraries(crossover_demo_fortran PRIVATE reclu)
