"""
    NumericalTools

Numerical methods for empirical IO estimation.

The source lives in the numbered category folders at the repository root
(`1_optimization/`, `2_integration/`, ...). This file only wires them into one module: the
`load.jl` in each folder lists that category's files.
"""
module NumericalTools

using LinearAlgebra
using Printf: @sprintf
using Random: AbstractRNG, Xoshiro
import Random
using Sobol: SobolSeq, next!
import ForwardDiff

export levenberg_marquardt, LMResult
export tiktak, TikTakResult, TikTakSearch, sumsq_objective
export gauss_legendre, gauss_lobatto, gauss_radau, clenshaw_curtis, fejer1, fejer2, newton_cotes, custom_nodes
export ChebyshevGrid, HermiteGrid, GridInterpolant, interpolate, extend!, derivative, value_and_derivative
export interpolation_nodes, interpolation_weights, interpolation_error, chebyshev_tail

const _ROOT = dirname(@__DIR__)

include(joinpath(_ROOT, "1_optimization", "load.jl"))
include(joinpath(_ROOT, "2_integration", "load.jl"))
include(joinpath(_ROOT, "3_interpolation", "load.jl"))

end # module
