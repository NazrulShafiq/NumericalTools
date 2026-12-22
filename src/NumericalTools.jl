"""
    NumericalTools

Numerical methods for empirical IO estimation.

The source lives in the numbered category folders at the repository root
(`1_optimization/`, `2_integration/`, ...). This file only wires them into one module: each
category has a single entry file that includes the rest of that category.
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
export QuadratureRule, quadrature_rule, gauss_legendre, integrate
export ChebyshevGrid, HermiteGrid, GridInterpolant, interpolate, extend!, derivative, value_and_derivative
export interpolation_nodes, interpolation_weights, interpolation_error, chebyshev_tail

const _ROOT = dirname(@__DIR__)

include(joinpath(_ROOT, "1_optimization", "optimization.jl"))
include(joinpath(_ROOT, "2_integration", "integration.jl"))
include(joinpath(_ROOT, "3_interpolation", "interpolation.jl"))

end # module
