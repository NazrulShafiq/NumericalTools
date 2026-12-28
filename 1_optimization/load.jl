# Loads 1_optimization: local solvers (1a_localsolver) and global solvers built on them (1b_globalsolver).

include(joinpath(@__DIR__, "1a_localsolver", "levenberg_marquardt.jl"))
include(joinpath(@__DIR__, "1b_globalsolver", "tiktak.jl"))
