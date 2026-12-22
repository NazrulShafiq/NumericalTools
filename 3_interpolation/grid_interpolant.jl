# Interpolation on a fixed, extendable grid: the part shared by every grid type.
#
# Why a fixed grid. In estimation the points where a function is needed often depend on θ (an index
# x'θ, or μ + σν with ν a quadrature node), so their range moves during the search. Knots rescaled to
# the current range move with θ too: an analytic Jacobian then misses a term, and the objective has a
# kink wherever another observation becomes the smallest or largest. Here the real line is cut once and
# for all into the cells
#     [origin + c·width, origin + (c + 1)·width),   c any integer,
# and only the cells that the points reach are computed. The polynomial on a cell uses only nodes in or
# next to that cell, so the interpolant at x does not depend, to the last bit, on which other cells have
# been computed. (A cubic spline cannot do this: each of its coefficients depends on every knot.)
#
# A grid type G <: InterpolationGrid{T} has the fields width, origin, max_cells and
#   map :: Matrix{T}       P × K: K data values of a cell -> its P polynomial coefficients
# and the methods
#   _per_node(g)           data values per node: 1, or 3 for (f, f′, f″)
#   _stride(g)             data values between the start of one cell's data and the next cell's
#   _node_indices(g, a, b) integer indices of the nodes that cells a:b need
#   _node(g, j)            the position of node j
#   _local(g, τ)           the polynomial's variable s, from τ = (x − left end)/width ∈ [0, 1)
#   _dsdx(g)               ds/dx
#   _eval(g, C, i, s, Val(N))   (S, dS/ds, …, dᴺS/dsᴺ) at s, for the coefficients C[:, i]; N = 0, 1, 2
# The cardinal functions of a cell are the polynomials with coefficients map[:, k], so _eval on `map`
# gives the interpolation weights.

abstract type InterpolationGrid{T<:AbstractFloat} end

# The computed window. Its fields never change: extend! replaces the whole table in one atomic step, so
# threads evaluating the interpolant see the old table or the new one, never a mixture.
mutable struct _GridTable{V}
    const first_cell::Int
    const last_cell::Int
    const values::Vector{V}          # data at the nodes, _per_node(g) entries per node
    const coefs::Matrix{V}           # P × number of cells
end

"""
    GridInterpolant

An interpolant returned by [`interpolate`](@ref). Call it, `S(x)`, for the value; see also
[`derivative`](@ref), [`value_and_derivative`](@ref), [`interpolation_weights`](@ref),
[`extend!`](@ref) and [`interpolation_error`](@ref). `S.grid` is the grid and `S.values` the data at
the nodes ([`interpolation_nodes`](@ref)`(S)`).
"""
mutable struct GridInterpolant{G<:InterpolationGrid,V,F}
    const grid::G
    const f::F                       # nothing if built from values
    const lock::ReentrantLock        # held by extend!
    @atomic table::_GridTable{V}
end

_table(S::GridInterpolant) = @atomic :acquire S.table

function Base.getproperty(S::GridInterpolant, name::Symbol)
    name === :table  && return _table(S)
    name === :values && return _table(S).values
    return getfield(S, name)
end
Base.propertynames(::GridInterpolant) = (:grid, :f, :values)

function Base.show(io::IO, S::GridInterpolant)
    t, g = _table(S), S.grid
    print(io, "GridInterpolant(", g, ", ", t.last_cell - t.first_cell + 1, " cells on [",
          _cell_start(g, t.first_cell), ", ", _cell_start(g, t.last_cell + 1), "), ", length(t.values), " values)")
end

_cell_start(g, c) = muladd(g.width, oftype(g.width, c), g.origin)

function _check_grid(width, origin, max_cells)
    isfinite(width) && width > 0 || throw(ArgumentError("the cell width must be positive and finite, got $width"))
    isfinite(origin) || throw(ArgumentError("origin must be finite, got $origin"))
    max_cells >= 1 || throw(ArgumentError("max_cells must be ≥ 1, got $max_cells"))
end

# ---- the window -----------------------------------------------------------------------------------

# First and last cell that the points xs reach. DomainError, not ArgumentError, for points that a wild
# trial step can produce: levenberg_marquardt and tiktak treat it as a failed trial point.
function _cells(g::InterpolationGrid{T}, xs) where {T}
    isempty(xs) && throw(ArgumentError("no points to cover"))
    lo, hi = extrema(xs)                                    # NaN if any point is NaN
    a, b = floor((lo - g.origin) / g.width), floor((hi - g.origin) / g.width)
    isfinite(a) && isfinite(b) || throw(DomainError((lo, hi), "the points to interpolate at must be finite"))
    max(abs(a), abs(b)) < 1 / (1024 * eps(T)) && max(abs(a), abs(b)) < 2.0^62 ||
        throw(DomainError((lo, hi), "the points are too far from the origin for cells of width $(g.width)"))
    c0, c1 = Int(a), Int(b)
    _check_cap(g, c0, c1)
    return c0, c1
end

function _check_cap(g, c0, c1)
    n = c1 - c0 + 1
    n <= g.max_cells ||
        throw(DomainError(n, "the points need $n cells of width $(g.width), above max_cells = $(g.max_cells)"))
end

_data_type(::Type{T}, v) where {T} = typeof(one(T) * v)

# What f returned at each node, as one flat vector of data values
function _flatten(g::InterpolationGrid{T}, raw::AbstractVector) where {T}
    if _per_node(g) == 1
        isempty(raw) && return Vector{T}()
        return convert(Vector{mapreduce(v -> _data_type(T, v), promote_type, raw)}, raw)
    end
    all(v -> v isa Union{Tuple,AbstractVector} && length(v) == _per_node(g), raw) ||
        throw(ArgumentError("with derivatives = :supplied the function must return (f, f′, f″) at each node"))
    isempty(raw) && return Vector{T}()
    V = mapreduce(v -> mapreduce(d -> _data_type(T, d), promote_type, v), promote_type, raw)
    return V[d for v in raw for d in v]
end

_sample(f, g, js) = [f(_node(g, j)) for j in js]

# Coefficients of n consecutive cells, the first of which has its data at data[start], …
function _coefficients(g, data::Vector{V}, start, n) where {V}
    M, st = g.map, _stride(g)
    P, K = size(M)
    C = Matrix{V}(undef, P, n)
    for i in 1:n
        base = start - 1 + (i - 1) * st
        for p in 1:P
            acc = M[p, 1] * data[base+1]
            for k in 2:K
                acc += M[p, k] * data[base+k]
            end
            C[p, i] = acc
        end
    end
    return C
end

function _interpolant(f, g, data::Vector{V}, c0, c1) where {V}
    table = _GridTable{V}(c0, c1, data, _coefficients(g, data, 1, c1 - c0 + 1))
    return GridInterpolant{typeof(g),V,typeof(f)}(g, f, ReentrantLock(), table)
end

"""
    interpolate(f, grid, xs) -> GridInterpolant
    interpolate(values, grid, xs)

Interpolate `f` on a [`ChebyshevGrid`](@ref) or [`HermiteGrid`](@ref), computing only the cells
between the smallest and largest of the points `xs` (any collection, or just a pair `(lo, hi)`).
The result `S` is called like a function, `S(x)`, for any `x` in those cells.

The grid never moves, so the range of `xs` may change with the parameters: `S(x)` does not depend on
which other cells were computed, and the derivatives below are exact derivatives of the interpolant.

`f(x)` returns a number (or anything that can be added and multiplied by a number, such as a vector:
a static vector evaluates without allocating). In place of `f`, pass a vector of its `values` at
[`interpolation_nodes`](@ref)`(grid, xs)`, for instance if they are cheaper to compute all at once.

```julia
const GRID = ChebyshevGrid(1.5)                             # once: cells of width 1.5, degree 12
function residual!(r, θ)
    x = index(θ)                                            # the range of x moves with θ
    S = interpolate(v -> inclusive_value(v, θ), GRID, x)
    ... S.(x) ...
end
```

# Derivatives with respect to θ

`x` and the values of `f` may be ForwardDiff dual numbers, so an automatic Jacobian (the default of
[`levenberg_marquardt`](@ref)) goes through. For an analytic Jacobian,
``d/dθ\\, S(x(θ); θ) = S'(x)·dx/dθ + Σᵣ wᵣ(x)·∂fᵣ/∂θ``: the first term uses [`derivative`](@ref);
the second is the interpolant of ``∂f/∂θ`` on the same grid (see [`interpolation_weights`](@ref)).

# Errors

A `DomainError` if the points are not finite or need more than the grid's `max_cells` cells, which a
wild trial step can cause; the solvers in this package then reject that step. Evaluating outside the
computed cells is an `ArgumentError`, never an extrapolation: use [`extend!`](@ref).
"""
function interpolate(f, g::InterpolationGrid, xs)
    c0, c1 = _cells(g, xs)
    return _interpolant(f, g, _flatten(g, _sample(f, g, _node_indices(g, c0, c1))), c0, c1)
end

function interpolate(values::AbstractVector, g::InterpolationGrid, xs)
    c0, c1 = _cells(g, xs)
    n = length(_node_indices(g, c0, c1))
    length(values) == n ||
        throw(DimensionMismatch("$(length(values)) values for the $n nodes of interpolation_nodes(grid, xs)"))
    return _interpolant(nothing, g, _flatten(g, values), c0, c1)
end

"""
    interpolation_nodes(grid, xs)
    interpolation_nodes(S)

The points where the function is evaluated to interpolate at `xs` ([`interpolate`](@ref)), or those of
the interpolant `S`, in increasing order.
"""
interpolation_nodes(g::InterpolationGrid, xs) = [_node(g, j) for j in _node_indices(g, _cells(g, xs)...)]
function interpolation_nodes(S::GridInterpolant)
    t = _table(S)
    return [_node(S.grid, j) for j in _node_indices(S.grid, t.first_cell, t.last_cell)]
end

"""
    extend!(S, xs) -> S

Add the cells needed to evaluate the interpolant `S` at the points `xs`. Only the new nodes are
evaluated, and values in the old cells do not change. Use it when the function itself does not depend
on the parameters, so that one table serves the whole estimation.

Several threads may call `extend!` and evaluate `S` at the same time (one extension runs at a time).
If the function throws, or the table would exceed `max_cells` (a `DomainError`), `S` is left as it was.
"""
function extend!(S::GridInterpolant, xs)
    c0, c1 = _cells(S.grid, xs)
    t = _table(S)
    t.first_cell <= c0 && c1 <= t.last_cell && return S
    S.f === nothing && throw(ArgumentError("an interpolant built from values has no function to extend it with"))
    lock(() -> _extend_locked!(S, c0, c1), S.lock)
    return S
end

function _extend_locked!(S::GridInterpolant{G,V}, c0, c1) where {G,V}
    g, t = S.grid, _table(S)                                # another thread may have extended it meanwhile
    a, b = min(c0, t.first_cell), max(c1, t.last_cell)
    (a, b) == (t.first_cell, t.last_cell) && return nothing
    _check_cap(g, a, b)
    old, new = _node_indices(g, t.first_cell, t.last_cell), _node_indices(g, a, b)
    left  = convert(Vector{V}, _flatten(g, _sample(S.f, g, first(new):first(old)-1)))
    right = convert(Vector{V}, _flatten(g, _sample(S.f, g, last(old)+1:last(new))))
    data = vcat(left, t.values, right)
    Cl = _coefficients(g, data, 1, t.first_cell - a)
    Cr = _coefficients(g, data, (t.last_cell + 1 - a) * _stride(g) + 1, b - t.last_cell)
    @atomic :release S.table = _GridTable{V}(a, b, data, hcat(Cl, t.coefs, Cr))
    return nothing
end

# ---- evaluation -----------------------------------------------------------------------------------

@noinline function _outside(S, t, x)
    g = S.grid
    throw(ArgumentError("x = $x is outside the computed cells [$(_cell_start(g, t.first_cell)), " *
                        "$(_cell_start(g, t.last_cell + 1))); add it with extend!(S, xs), or include it in " *
                        "the xs passed to interpolate"))
end

# Column of x's cell and the polynomial's variable there. floor of a dual number is a plain number, so
# u − c keeps the derivative.
@inline function _locate(S, t, x)
    g = S.grid
    u = (x - g.origin) / g.width
    c = floor(u)
    t.first_cell <= c <= t.last_cell || _outside(S, t, x)   # also catches NaN
    return unsafe_trunc(Int, c) - t.first_cell + 1, _local(g, u - c)
end

@inline function (S::GridInterpolant)(x::Real)
    t = _table(S)
    i, s = _locate(S, t, x)
    return _eval(S.grid, t.coefs, i, s, Val(0))[1]
end

"""
    value_and_derivative(S, x) -> (S(x), S′(x))

The interpolant and its derivative, computed in one pass.
"""
@inline function value_and_derivative(S::GridInterpolant, x::Real)
    t = _table(S)
    i, s = _locate(S, t, x)
    v, d = _eval(S.grid, t.coefs, i, s, Val(1))
    return v, d * _dsdx(S.grid)
end

"""
    derivative(S, x; order = 1)

The first or second derivative of the interpolant `S` at `x`: the exact derivative of `S`, not a finite
difference. At a cell boundary it is the derivative from the right.
"""
@inline function derivative(S::GridInterpolant, x::Real; order::Integer = 1)
    order == 1 && return value_and_derivative(S, x)[2]
    order == 2 || throw(ArgumentError("order must be 1 or 2, got $order"))
    t = _table(S)
    i, s = _locate(S, t, x)
    return _eval(S.grid, t.coefs, i, s, Val(2))[3] * _dsdx(S.grid)^2
end

"""
    interpolation_weights(S, x; order = 0) -> (r, w)

The interpolant is linear in the data: `S(x) == sum(w .* S.values[r])` up to rounding, with `r` a range
and `w` a tuple. `order = 1` or `2` gives the weights of its derivatives. For the derivative of `S(x)`
with respect to a parameter of `f`, replace the values by their derivatives at the same nodes:

```julia
df = [∂f∂θ(z) for z in interpolation_nodes(S)]
r, w = interpolation_weights(S, x)
sum(w .* df[r])                         # ∂/∂θ of S(x) at fixed x
```

`S.values` has one entry per node, or three, `f, f′, f″`, on a [`HermiteGrid`](@ref) with
`derivatives = :supplied`.
"""
function interpolation_weights(S::GridInterpolant, x::Real; order::Integer = 0)
    0 <= order <= 2 || throw(ArgumentError("order must be 0, 1 or 2, got $order"))
    i, s = _locate(S, _table(S), x)
    g = S.grid
    start = (i - 1) * _stride(g)
    order == 0 && return start .+ (1:size(g.map, 2)), _weights(g, s, Val(0))
    order == 1 && return start .+ (1:size(g.map, 2)), _weights(g, s, Val(1)) .* _dsdx(g)
    return start .+ (1:size(g.map, 2)), _weights(g, s, Val(2)) .* _dsdx(g)^2
end

# ---- accuracy -------------------------------------------------------------------------------------

_size(v::Number) = abs(v)
_size(v) = maximum(abs, v)

"""
    interpolation_error(S; points = 20) -> (error, x)

The largest `|S(x) − f(x)|` found at `points` evenly spaced points in every computed cell, and where.
It evaluates `f` at all of them, so call it when choosing the grid (halve `width` until the error is
small enough) and once at the final estimate, not inside the estimation. An error far larger in one
cell than elsewhere usually means a kink there.

A check of the Jacobian against finite differences does not see this error: both sides use the same
interpolant.
"""
function interpolation_error(S::GridInterpolant; points::Integer = 20)
    S.f === nothing && throw(ArgumentError("an interpolant built from values has no function to compare with"))
    points >= 1 || throw(ArgumentError("points must be ≥ 1"))
    g, t = S.grid, _table(S)
    worst, at = nothing, _cell_start(g, t.first_cell)
    for c in t.first_cell:t.last_cell, i in 1:points
        x = _cell_start(g, c + (2i - 1) / oftype(g.width, 2points))
        fx = S.f(x)
        e = _size(S(x) - (_per_node(g) == 1 ? fx : fx[1]))
        (worst === nothing || !(e <= worst)) && ((worst, at) = (e, x))
        isnan(e) && break
    end
    return (error = worst, x = at)
end
