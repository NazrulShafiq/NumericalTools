# Loads 3_interpolation: piecewise-polynomial interpolation on a fixed, extendable grid of cells.

include(joinpath(@__DIR__, "grid_interpolant.jl"))
include(joinpath(@__DIR__, "piecewise_chebyshev.jl"))
include(joinpath(@__DIR__, "quintic_hermite.jl"))
