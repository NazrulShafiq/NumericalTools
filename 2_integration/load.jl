# Loads 2_integration: one self-contained file per method.

include(joinpath(@__DIR__, "2a_quadrature", "gauss_legendre.jl"))
include(joinpath(@__DIR__, "2a_quadrature", "gauss_lobatto.jl"))
include(joinpath(@__DIR__, "2a_quadrature", "gauss_radau.jl"))
include(joinpath(@__DIR__, "2a_quadrature", "clenshaw_curtis.jl"))
include(joinpath(@__DIR__, "2a_quadrature", "fejer1.jl"))
include(joinpath(@__DIR__, "2a_quadrature", "fejer2.jl"))
include(joinpath(@__DIR__, "2a_quadrature", "newton_cotes.jl"))
include(joinpath(@__DIR__, "2a_quadrature", "custom_nodes.jl"))
