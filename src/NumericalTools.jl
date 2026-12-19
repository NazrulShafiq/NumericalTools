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
import ForwardDiff

export levenberg_marquardt, LMResult

const _ROOT = dirname(@__DIR__)

include(joinpath(_ROOT, "1_optimization", "optimization.jl"))

end # module
