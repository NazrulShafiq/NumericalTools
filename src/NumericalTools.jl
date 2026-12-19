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

const _ROOT = dirname(@__DIR__)

include(joinpath(_ROOT, "1_optimization", "optimization.jl"))

end # module
