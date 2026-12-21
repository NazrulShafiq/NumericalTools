# 2_integration: quadrature rules on a finite interval.

include(joinpath(@__DIR__, "gauss", "gauss_legendre.jl"))
include(joinpath(@__DIR__, "gauss", "gauss_lobatto_radau.jl"))
include(joinpath(@__DIR__, "interpolatory", "weights.jl"))
include(joinpath(@__DIR__, "interpolatory", "chebyshev.jl"))
include(joinpath(@__DIR__, "interpolatory", "newton_cotes.jl"))
include(joinpath(@__DIR__, "quadrature.jl"))
