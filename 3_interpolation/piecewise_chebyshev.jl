# Piecewise Chebyshev interpolation: a polynomial of degree p on each cell, through the p + 1
# Chebyshev–Lobatto points of the cell (both ends included, so neighbours share a node and the
# interpolant is continuous).
#
# On a cell, with s ∈ [−1, 1], S = Σⱼ aⱼ Tⱼ(s). The coefficients are the discrete cosine transform of
# the values f₀, …, f_p at sₖ = −cos(πk/p):
#     aⱼ = (2/p) Σₖ″ (−1)ʲ cos(πjk/p) fₖ      (″: halve k = 0 and k = p; halve a₀ and a_p as well),
# and the sum is evaluated by Clenshaw's recurrence. Powers of s in place of Tⱼ would be a little faster,
# but lose digits as p grows: on a logit inclusive value at p = 20, an error of 2e-9 against 7e-15.

"""
    ChebyshevGrid(width; degree = 12, origin = 0, max_cells = 10_000)

Cells of the given `width`, with a polynomial of the given `degree` on each through its
Chebyshev–Lobatto points, for [`interpolate`](@ref). This is the grid to use for a smooth function: for
the same number of function evaluations it is far more accurate than cubic splines or a
[`HermiteGrid`](@ref). It costs `degree` evaluations of the function per cell, plus one.

The interpolant is continuous. Its derivative jumps between cells, by about the error of the
derivative. A kink inside a cell spoils the accuracy in that cell only; put it on a cell boundary with
`origin` if its location is known.

Choosing `width`: start from the scale on which the function changes, then use
[`interpolation_error`](@ref) or [`chebyshev_tail`](@ref) and halve it until the error is small enough.
`max_cells` bounds the memory a wild trial step can ask for (see [`interpolate`](@ref)).
"""
struct ChebyshevGrid{T,K} <: InterpolationGrid{T}
    width::T
    origin::T
    max_cells::Int
    tau::Vector{T}                   # the K = degree + 1 nodes of a cell, in [0, 1]
    map::Matrix{T}
end

function ChebyshevGrid(width::Real; degree::Integer = 12, origin::Real = 0, max_cells::Integer = 10_000)
    T = float(typeof(width))
    _check_grid(width, origin, max_cells)
    1 <= degree <= 100 || throw(ArgumentError("degree must be between 1 and 100, got $degree"))
    p = Int(degree)
    tau = [sinpi(T(k) / 2p)^2 for k in 0:p]                 # (1 − cos(πk/p))/2
    tau[end] = one(T)
    half(k) = k == 0 || k == p ? T(1) / 2 : one(T)
    M = [(iseven(j) ? 2 : -2) * half(j) * half(k) * cospi(T(mod(j * k, 2p)) / p) / p for j in 0:p, k in 0:p]
    return ChebyshevGrid{T,p + 1}(T(width), T(origin), Int(max_cells), tau, M)
end

Base.show(io::IO, g::ChebyshevGrid{T,K}) where {T,K} =
    print(io, "ChebyshevGrid(", g.width, "; degree = ", K - 1, ", origin = ", g.origin, ")")

_per_node(::ChebyshevGrid) = 1
_stride(::ChebyshevGrid{T,K}) where {T,K} = K - 1
_node_indices(::ChebyshevGrid{T,K}, a, b) where {T,K} = (K-1)*a:(K-1)*(b+1)
# A shared node belongs to the cell on its right, so its position does not depend on who asks.
function _node(g::ChebyshevGrid{T,K}, j) where {T,K}
    c, k = fldmod(j, K - 1)
    return _cell_start(g, c + g.tau[k+1])
end
@inline _local(::ChebyshevGrid, τ) = 2τ - 1
_dsdx(g::ChebyshevGrid) = 2 / g.width

# Clenshaw: bₖ = cₖ + 2s·bₖ₊₁ − bₖ₊₂, S = c₀ + s·b₁ − b₂; d and e are db/ds and d²b/ds².
@inline function _eval(::ChebyshevGrid{T,K}, C, i, s, ::Val{0}) where {T,K}
    s2 = 2s
    @inbounds begin
        b1 = C[K, i] * one(s)
        b2 = zero(b1)
        for k in K-1:-1:2
            b1, b2 = muladd(s2, b1, C[k, i] - b2), b1
        end
        return (muladd(s, b1, C[1, i] - b2),)
    end
end
@inline function _eval(::ChebyshevGrid{T,K}, C, i, s, ::Val{1}) where {T,K}
    s2 = 2s
    @inbounds begin
        b1 = C[K, i] * one(s)
        b2 = d1 = d2 = zero(b1)
        for k in K-1:-1:2
            d1, d2 = muladd(s2, d1, 2b1 - d2), d1
            b1, b2 = muladd(s2, b1, C[k, i] - b2), b1
        end
        return muladd(s, b1, C[1, i] - b2), muladd(s, d1, b1 - d2)
    end
end
@inline function _eval(::ChebyshevGrid{T,K}, C, i, s, ::Val{2}) where {T,K}
    s2 = 2s
    @inbounds begin
        b1 = C[K, i] * one(s)
        b2 = d1 = d2 = e1 = e2 = zero(b1)
        for k in K-1:-1:2
            e1, e2 = muladd(s2, e1, 4d1 - e2), e1
            d1, d2 = muladd(s2, d1, 2b1 - d2), d1
            b1, b2 = muladd(s2, b1, C[k, i] - b2), b1
        end
        return muladd(s, b1, C[1, i] - b2), muladd(s, d1, b1 - d2), muladd(s, e1, 2d1 - e2)
    end
end
@inline _weights(g::ChebyshevGrid{T,K}, s, order) where {T,K} = ntuple(k -> last(_eval(g, g.map, k, s, order)), Val(K))

"""
    chebyshev_tail(S)

A free estimate of the error of an interpolant on a [`ChebyshevGrid`](@ref): the largest size, over its
cells, of the last two Chebyshev coefficients together. They fall quickly with the degree when the
function is well resolved, so the error is normally below this. It needs no function evaluations, and
so can guard every evaluation of an objective. [`interpolation_error`](@ref) measures the error instead.
"""
function chebyshev_tail(S::GridInterpolant{<:ChebyshevGrid})
    C = _table(S).coefs
    return maximum(i -> _size(C[end-1, i]) + _size(C[end, i]), axes(C, 2))
end
