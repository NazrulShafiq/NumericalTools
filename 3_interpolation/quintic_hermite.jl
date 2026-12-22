# Quintic Hermite interpolation on evenly spaced knots: on each cell the polynomial of degree 5 with the
# value, slope and curvature of f at both ends, so the interpolant is C² and passes through the knots.
#
# derivatives = :estimated is Weatherization's scheme "hermite5" (cvLattice.m, psiA_H.m): slopes and
# curvatures come from 5-point differences of the values at knots j−2 … j+3, for an error of O(width⁵).
# With derivatives = :supplied the function returns (f, f′, f″), for O(width⁶) with a far smaller constant.

# Rows: the quintic Hermite basis for (p(0), p′(0), p″(0), p(1), p′(1), p″(1)), in powers of τ.
const _HERMITE5 = [1  0  0     -10     15     -6
                   0  1  0      -6      8     -3
                   0  0  1//2   -3//2   3//2  -1//2
                   0  0  0      10    -15      6
                   0  0  0      -4      7     -3
                   0  0  0       1//2  -1      1//2]

# (f_{j−2}, …, f_{j+3}) -> (f, h·f′, h²·f″) at knots j and j + 1, by 5-point differences.
const _HERMITE5_DIFF = [0   0   12    0   0   0
                        1  -8    0    8  -1   0
                       -1  16  -30   16  -1   0
                        0   0    0   12   0   0
                        0   1   -8    0   8  -1
                        0  -1   16  -30  16  -1] .// 12

"""
    HermiteGrid(width; derivatives = :estimated, origin = 0, max_cells = 100_000)

Knots `width` apart with a quintic Hermite polynomial between neighbours, for [`interpolate`](@ref).
The interpolant equals the function at the knots `origin + j·width` and has continuous first and second
derivatives. One evaluation of the function per knot.

- `derivatives = :estimated`: slopes and curvatures come from differences of the function's values at
  the three knots on either side, so three knots beyond the points are evaluated as well. The error is
  about that of a cubic spline.
- `derivatives = :supplied`: the function returns `(f, f′, f″)`. Over 100 times more accurate, and it
  only evaluates the knots around the points. In logit models the derivatives reuse the exponentials
  of the value.

For a smooth function a [`ChebyshevGrid`](@ref) is more accurate for the same number of evaluations.
Prefer this grid when the second derivative must be continuous, or when values at the knots must be
exact.
"""
struct HermiteGrid{T,D} <: InterpolationGrid{T}
    width::T
    origin::T
    max_cells::Int
    map::Matrix{T}
end

function HermiteGrid(width::Real; derivatives::Symbol = :estimated, origin::Real = 0, max_cells::Integer = 100_000)
    T = float(typeof(width))
    _check_grid(width, origin, max_cells)
    h = T(width)
    M = if derivatives === :estimated
        T.(_HERMITE5' * _HERMITE5_DIFF)
    elseif derivatives === :supplied
        T.(_HERMITE5') .* [one(T) h h^2 one(T) h h^2]
    else
        throw(ArgumentError("derivatives must be :estimated or :supplied, got :$derivatives"))
    end
    return HermiteGrid{T,derivatives}(h, T(origin), Int(max_cells), M)
end

Base.show(io::IO, g::HermiteGrid{T,D}) where {T,D} =
    print(io, "HermiteGrid(", g.width, "; derivatives = :", D, ", origin = ", g.origin, ")")

_per_node(::HermiteGrid{T,:estimated}) where {T} = 1
_per_node(::HermiteGrid{T,:supplied}) where {T} = 3
_stride(g::HermiteGrid) = _per_node(g)
_node_indices(::HermiteGrid{T,:estimated}, a, b) where {T} = a-2:b+3
_node_indices(::HermiteGrid{T,:supplied}, a, b) where {T} = a:b+1
_node(g::HermiteGrid, j) = _cell_start(g, j)
@inline _local(::HermiteGrid, τ) = τ
_dsdx(g::HermiteGrid) = 1 / g.width

@inline function _eval(::HermiteGrid, C, i, s, ::Val{0})
    @inbounds v = C[6, i] * one(s)
    for k in 5:-1:1
        @inbounds v = muladd(s, v, C[k, i])
    end
    return (v,)
end
@inline function _eval(::HermiteGrid, C, i, s, ::Val{1})
    @inbounds v = C[6, i] * one(s)
    d = zero(v)
    for k in 5:-1:1
        d = muladd(s, d, v)
        @inbounds v = muladd(s, v, C[k, i])
    end
    return v, d
end
@inline function _eval(::HermiteGrid, C, i, s, ::Val{2})
    @inbounds v = C[6, i] * one(s)
    d = e = zero(v)
    for k in 5:-1:1
        e = muladd(s, e, 2d)
        d = muladd(s, d, v)
        @inbounds v = muladd(s, v, C[k, i])
    end
    return v, d, e
end
@inline _weights(g::HermiteGrid, s, order) = ntuple(k -> last(_eval(g, g.map, k, s, order)), Val(6))
