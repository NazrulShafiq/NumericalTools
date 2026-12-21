# Quadrature rules on a finite interval: front end.
#
# Every rule is built on the reference interval [-1, 1] by a family-specific routine that returns
# ascending nodes and their weights, then mapped affinely to [a, b]. The families:
#
#   nodes =               rule                                  exact for polynomials of degree
#   :legendre (default)   Gauss–Legendre                        2n − 1
#   :lobatto              Gauss–Lobatto–Legendre (±1 included)  2n − 3        (n ≥ 2)
#   :radau                Gauss–Radau (−1 included)              2n − 2
#   :chebyshev            Fejér's first rule (Chebyshev roots)  n − 1, n if n is odd
#   :chebyshev_extrema    Clenshaw–Curtis (Chebyshev extrema)   n − 1, n if n is odd   (n ≥ 2)
#   :chebyshev2           Fejér's second rule (interior extrema) n − 1, n if n is odd
#   :uniform              closed Newton–Cotes (±1 included)     n − 1, n if n is odd   (n ≥ 2)
#   :uniform_open         open Newton–Cotes                     n − 1, n if n is odd
# and quadrature_rule(x) gives the interpolatory weights for a vector x of your own nodes (degree ≥ n − 1).
#
# The reference routines (in gauss/ and interpolatory/, included by integration.jl) have the contract
#   _gauss_legendre(T, n), _gauss_lobatto(T, n), _gauss_radau(T, n), _fejer1(T, n),
#   _clenshaw_curtis(T, n), _fejer2(T, n), _newton_cotes(T, n, closed::Bool)
#       -> (x::Vector{T}, w::Vector{T}) on [-1, 1], x ascending
#   _interpolatory_weights(T, make_nodes, p0[, scale]) -> w::Vector{T}
#       weights on [-1, 1], times scale() if given, that integrate every polynomial of degree ≤ n − 1
#       exactly at the n nodes make_nodes() returns as BigFloats at the working precision (≥ p0 bits)
# All return correctly rounded nodes and weights (see each file's header for how, and at what cost).

"""
    QuadratureRule{T}

Nodes and weights of a quadrature rule on `interval = (a, b)`, from [`quadrature_rule`](@ref):
``∫_a^b f(x) dx ≈ Σᵢ weights[i] · f(nodes[i])``. `family` names the node distribution and `degree`
is the highest polynomial degree the rule integrates exactly; for a `:custom` rule (your own nodes)
it is the guaranteed degree `length(nodes) − 1`, and particular node sets can do better. Apply it
with [`integrate`](@ref)`(f, rule)`.

Every rule, including one built directly with `QuadratureRule(nodes, weights, family, degree, (a, b))`,
has a finite interval with a < b, one weight per node, and ascending nodes in [a, b] (an
`ArgumentError` otherwise).
"""
struct QuadratureRule{T<:AbstractFloat}
    nodes::Vector{T}
    weights::Vector{T}
    family::Symbol
    degree::Int
    interval::Tuple{T,T}
    function QuadratureRule{T}(nodes, weights, family, degree, interval) where {T<:AbstractFloat}
        length(nodes) == length(weights) >= 1 ||
            throw(ArgumentError("a quadrature rule needs as many weights as nodes, at least one; " *
                                "got $(length(nodes)) nodes and $(length(weights)) weights"))
        length(interval) == 2 || throw(ArgumentError("interval must be a pair (a, b), got $interval"))
        # convert, not T(x): BigFloat(::BigFloat) would round a wider interval to the current precision
        a, b = convert(T, interval[1]), convert(T, interval[2])
        isfinite(a) && isfinite(b) && a < b ||
            throw(ArgumentError("a quadrature rule needs a finite interval with a < b, got ($a, $b)"))
        # non-decreasing, not strictly: Float16 and Float32 rules at large n repeat nodes
        issorted(nodes) && all(x -> a <= x <= b, nodes) ||
            throw(ArgumentError("the nodes of a quadrature rule must be ascending and lie in ($a, $b)"))
        return new{T}(nodes, weights, family, degree, (a, b))
    end
end

QuadratureRule(nodes::AbstractVector{T}, weights::AbstractVector{T}, family::Symbol, degree::Integer,
               interval) where {T<:AbstractFloat} = QuadratureRule{T}(nodes, weights, family, degree, interval)

Base.length(q::QuadratureRule) = length(q.nodes)

function Base.show(io::IO, q::QuadratureRule)
    print(io, "QuadratureRule(", q.family, ", n = ", length(q), ", degree = ", q.degree,
          ", interval = ", q.interval, ")")
end

function Base.show(io::IO, ::MIME"text/plain", q::QuadratureRule{T}) where {T}
    println(io, length(q), "-node ", q.family, " rule on ", q.interval, ", exact to degree ", q.degree, " (", T, ")")
    println(io, "  nodes:   ", q.nodes)
    print(io,   "  weights: ", q.weights)
end

const _QUAD_ALIASES = (gauss_legendre = :legendre, gauss_lobatto = :lobatto, gauss_radau = :radau,
                       fejer1 = :chebyshev, clenshaw_curtis = :chebyshev_extrema, fejer2 = :chebyshev2,
                       newton_cotes = :uniform)

_quad_family(s::Symbol) = haskey(_QUAD_ALIASES, s) ? _QUAD_ALIASES[s] : s

const _QUAD_FAMILIES = (:legendre, :lobatto, :radau, :chebyshev, :chebyshev_extrema, :chebyshev2,
                        :uniform, :uniform_open)
const _QUAD_NEEDS_TWO = (lobatto = "Gauss–Lobatto", chebyshev_extrema = "Clenshaw–Curtis",
                         uniform = "closed Newton–Cotes")

# The canonical family for `nodes`, after checking it exists and accepts n nodes.
function _check_family(nodes::Symbol, n::Integer)
    n >= 1 || throw(ArgumentError("the number of nodes must be at least 1, got $n"))
    family = _quad_family(nodes)
    family in _QUAD_FAMILIES ||
        throw(ArgumentError("unknown node distribution :$nodes; use :legendre, :lobatto, :radau, " *
                            ":chebyshev, :chebyshev_extrema, :chebyshev2, :uniform, :uniform_open, " *
                            "or call quadrature_rule(x; interval) with a vector x of nodes"))
    n >= 2 || !haskey(_QUAD_NEEDS_TWO, family) ||
        throw(ArgumentError("a $(_QUAD_NEEDS_TWO[family]) rule needs n ≥ 2 nodes, got $n"))
    return family
end

# (nodes, weights, degree) on [-1, 1] for a family that _check_family accepted
function _reference_rule(::Type{T}, n::Int, family::Symbol) where {T}
    odd = isodd(n) ? 1 : 0
    family === :legendre          && return (_gauss_legendre(T, n)...,      2n - 1)
    family === :lobatto           && return (_gauss_lobatto(T, n)...,       2n - 3)
    family === :radau             && return (_gauss_radau(T, n)...,         2n - 2)
    family === :chebyshev         && return (_fejer1(T, n)...,              n - 1 + odd)
    family === :chebyshev_extrema && return (_clenshaw_curtis(T, n)...,     n - 1 + odd)
    family === :chebyshev2        && return (_fejer2(T, n)...,              n - 1 + odd)
    family === :uniform           && return (_newton_cotes(T, n, true)...,  n - 1 + odd)
    return (_newton_cotes(T, n, false)..., n - 1 + odd)                    # :uniform_open
end

# The Gauss rules need eps(T)·n² small near ±1 (gauss/gauss_legendre.jl), which is why Float16 and
# Float32 are built in Float64. BigFloat at a precision below about 2·log2(n) + 16 bits is built
# the same way: at a wider precision, then rounded once to the current one. Built directly, 16 bits
# gave weights 80–147 ulp off at n = 300 and NaN nodes from n ≈ 540, and 32 bits gave weights 46
# ulp off at n = 10⁴.
function _reference_rule_widened(::Type{T}, n::Int, family::Symbol) where {T}
    if T === BigFloat && family in (:legendre, :lobatto, :radau)
        p, lg = precision(BigFloat), ceil(Int, log2(n))
        if p < 2lg + 16
            x, w, deg = setprecision(() -> _reference_rule(BigFloat, n, family), BigFloat, max(p + 32, 2lg + 40))
            return BigFloat.(x), BigFloat.(w), deg          # BigFloat(::BigFloat) rounds to precision p
        end
    end
    return _reference_rule(T, n, family)
end

_default_quad_type(interval) = float(promote_type(map(typeof, interval)...))

function _check_interval(::Type{T}, interval) where {T}
    length(interval) == 2 || throw(ArgumentError("interval must be a pair (a, b), got $interval"))
    a, b = T(interval[1]), T(interval[2])
    (isfinite(a) && isfinite(b)) ||
        throw(ArgumentError("interval must be finite, got ($a, $b); infinite domains need Gauss–Hermite/Laguerre rules"))
    a < b || throw(ArgumentError("interval must have a < b, got ($a, $b)"))
    return a, b
end

# Half-width and midpoint of (a, b). (b − a)/2 and (a + b)/2 round once, like b/2 − a/2 and a/2 + b/2
# away from underflow, but they overflow when b − a or a + b exceeds floatmax(T); fall back then.
function _half_mid(a::T, b::T) where {T}
    half, mid = (b - a) / 2, (a + b) / 2
    isfinite(half) || (half = b / 2 - a / 2)
    isfinite(mid) || (mid = a / 2 + b / 2)
    return half, mid
end

# Weights finite on [-1, 1] can overflow T once scaled to (a, b).
function _check_finite(::Type{T}, x, w, a, b) where {T}
    all(isfinite, w) || throw(ArgumentError("the quadrature weights overflow $T on ($a, $b); " *
                                            "use fewer nodes, another rule or a wider type"))
    all(isfinite, x) || throw(ArgumentError("the quadrature nodes overflow $T on ($a, $b)"))
    return nothing
end

# exponent(hi − lo) for hi > lo, also when hi − lo overflows T. For IEEE types the difference of
# two distinct floats is never 0 (gradual underflow); BigFloat has none at its minimum exponent.
function _exponent_of_difference(hi::T, lo::T) where {T}
    d = hi - lo
    iszero(d) && throw(ArgumentError("the nodes or interval endpoints $lo and $hi are too close together for $T"))
    return isfinite(d) ? exponent(d) : exponent(hi / 2 - lo / 2) + 1
end

"""
    quadrature_rule(n; nodes = :legendre, interval = (-1, 1), T) -> QuadratureRule
    quadrature_rule(x::AbstractVector; interval = (-1, 1))       -> QuadratureRule

An `n`-node quadrature rule on the finite `interval = (a, b)`, with the nodes distributed as
`nodes` says and the weights chosen so the rule is exact on polynomials. The table gives each rule
and the polynomial degree it integrates exactly:

| `nodes` | rule | exact to degree |
|:--|:--|:--|
| `:legendre` (default) | Gauss–Legendre | 2n − 1 |
| `:lobatto` | Gauss–Lobatto–Legendre, both endpoints included (n ≥ 2) | 2n − 3 |
| `:radau` | Gauss–Radau, left endpoint `a` included | 2n − 2 |
| `:chebyshev` | Fejér's first rule, at the Chebyshev roots | n − 1 (n if n is odd) |
| `:chebyshev_extrema` | Clenshaw–Curtis, at the Chebyshev extrema, endpoints included (n ≥ 2) | n − 1 (n if n is odd) |
| `:chebyshev2` | Fejér's second rule, at the interior Chebyshev extrema | n − 1 (n if n is odd) |
| `:uniform` | closed Newton–Cotes, equally spaced, endpoints included (n ≥ 2) | n − 1 (n if n is odd) |
| `:uniform_open` | open Newton–Cotes, equally spaced, endpoints excluded | n − 1 (n if n is odd) |

The classical names are accepted as aliases: `:gauss_legendre`, `:gauss_lobatto`, `:gauss_radau`,
`:fejer1`, `:clenshaw_curtis`, `:fejer2` and `:newton_cotes`.

Notes on choosing a rule:
- Gauss–Legendre is the most accurate rule per node for smooth integrands.
- Clenshaw–Curtis is about as accurate in practice, and its nodes nest when n − 1 doubles.
- Newton–Cotes weights turn negative from n = 9 for the closed rule (at every n ≥ 11) and from n = 3
  for the open rule (at every n ≥ 5). The rounding error of the sum is then amplified by
  Σ|wᵢ|/(b − a): 3 at n = 11, 544 at n = 21 and 1.4e9 at n = 45 for the closed rule, 96 at n = 11 for
  the open one. Beyond about n = 10 (closed) or n = 5 (open), prefer the Chebyshev or Gauss rules.

Where the weights overflow `T` on `interval`, an `ArgumentError` is thrown instead of returning
`Inf` weights. On [-1, 1] that first happens for Newton–Cotes at n = 1055 (closed) and n = 1041
(open) in Float64, and at n = 33 and 25 in Float16; wider intervals overflow sooner. An interval
whose half-width (b − a)/2 rounds to 0 in `T` (one subnormal ulp wide) is also an `ArgumentError`
for the built-in rules.

Accuracy: on [-1, 1] the nodes and weights of every family are correctly rounded to `T`, and the
weights for your own nodes are their exact interpolatory weights on `interval`, correctly rounded
(an exact zero weight is returned as 0 in the IEEE types, but in BigFloat as rounding noise of
about 2^-(2·precision)·max|w|). "Correctly rounded" has the usual exception for a value within
about n·eps(T)² of a rounding tie, exact ties included: it can come out as either neighbour. On
another interval the affine map adds a rounding or two to the built-in rules: their weights are
then within a few ulp of the exact ones, and their nodes within about eps(T)·max(|a|, |b|) in
absolute terms. Relative to the interval that node error is eps(T)·max(|a|, |b|)/(b − a), and it
limits the accuracy of every integrand: with 20 Gauss–Legendre nodes on (a, a + 1) the relative error of a smooth
integral is 4e-16 at a = 0 but 4e-13 at a = 1e4 and 1e-7 at a = 1e10. When |a| ≫ b − a,
integrate in the shifted variable u = x − a over (0, b − a). A rule with more nodes than `T` can
resolve in (a, b) has repeated nodes.

In Float16 and Float32, correct rounding puts the outermost nodes of the open rules at exactly
±1 from n of about (Float16 / Float32) 72 / 6434 for `:chebyshev`, 109 / 9850 for `:legendre` and
`:radau`'s right end, and 142 / 12867 for `:chebyshev2`. Rules repeat nodes from about 144 /
12869 (`:chebyshev_extrema`), 174 / 15695 (`:lobatto`, `:radau`), 206 / 18574 (`:chebyshev`) and
226–246 / beyond 2·10⁴ (`:legendre`, `:chebyshev2`). Use Float64 for integrands singular at an
endpoint. `BigFloat` rules follow the current `precision(BigFloat)`; at
a low precision and large n the Gauss rules are built wider and rounded once, so they too are
correctly rounded.

Cost: building a rule takes O(n²) work for every family, so build it once and reuse it. The
Gauss–Legendre rule takes about 9 μs at n = 100, 0.7 ms at n = 10³ and 0.08 s at n = 10⁴ (one
core of a laptop). Newton–Cotes weights and the weights for your own nodes are computed in
BigFloat: about 15 ms at n = 100 and 1.5 s at n = 1000.

The second method takes your own distinct nodes in `interval` and returns the interpolatory weights
for them (exact to degree at least `length(x) − 1`). Its type `T` is that of the nodes and the
interval endpoints promoted together to floating point (there is no `T` keyword). The nodes are
first converted to `T` (BigFloat nodes to the current `precision(BigFloat)`) and must remain
distinct and inside `interval` there.

For the first method `T` is the floating-point type of nodes and weights. It defaults to the type
of the interval endpoints, promoted to floating point, so `interval = (big(0), big(1))` gives
`BigFloat` rules. Nodes are ascending.
"""
function quadrature_rule(n::Integer; nodes::Symbol = :legendre, interval = (-1, 1),
                         T::Type{<:AbstractFloat} = _default_quad_type(interval))
    family = _check_family(nodes, n)
    a, b = _check_interval(T, interval)
    half, mid = _half_mid(a, b)
    iszero(half) && throw(ArgumentError("interval ($a, $b) is too narrow for $T: (b − a)/2 rounds to 0"))
    t, w, deg = _reference_rule_widened(T, Int(n), family)
    x = similar(t)
    @inbounds for i in eachindex(t)
        # fl(mid + fl(half·t)) is monotone in t, so the clamp keeps the order. It matters where t
        # repeats ±1 (Float16/Float32 at large n) and on very narrow or subnormal intervals, where
        # the rounding of mid and half could put a node outside [a, b]
        x[i] = clamp(mid + half * t[i], a, b)
    end
    t[1] == -1 && (x[1] = a)                  # endpoints exactly, not up to rounding of the map
    t[end] == 1 && (x[end] = b)
    w .*= half
    _check_finite(T, x, w, a, b)
    return QuadratureRule{T}(x, w, family, deg, (a, b))
end

function quadrature_rule(x::AbstractVector{<:Real}; interval = (-1, 1))
    isempty(x) && throw(ArgumentError("need at least one node"))
    T = float(promote_type(eltype(x), map(typeof, interval)...))
    a, b = _check_interval(T, interval)
    # validate the nodes the rule stores, after rounding to T: a Rational node at b = 2//3 is then
    # at Float64(2//3) = b, not beyond it
    xs = T.(x)
    all(xi -> a <= xi <= b, xs) || throw(ArgumentError("every node must lie in the interval ($a, $b)"))
    sort!(xs)
    if !all(i -> xs[i] < xs[i+1], 1:length(xs)-1)                 # < treats -0.0 and 0.0 as equal
        xo = sort(collect(x))
        given = all(i -> xo[i] < xo[i+1], 1:length(xo)-1)         # distinct as given: rounding merged them
        throw(ArgumentError("nodes must be distinct" * (!given ? "" :
                            " once converted to $T" * (T === BigFloat ? " at $(precision(BigFloat)) bits" : ""))))
    end
    # The reference nodes t = ((x − a) − (b − x))/(b − a) are formed in BigFloat at the weights'
    # working precision, not in T. In T, (x − mid)/half put a node at a or b an ulp outside [-1, 1]
    # for about half of all intervals (an error), and the weights were those of the rounded t. This
    # form keeps every t in [-1, 1], with ±1 exactly at the endpoints. The starting precision also
    # resolves the closest pair of nodes: t's that round to the same value would make the weights
    # fail as "not distinct" (nodes 0 and 1e-80 on (0, 1) need about 270 bits). The weights are
    # scaled by (b − a)/2 at the working precision and rounded to T once, so they are correctly
    # rounded on (a, b), and overflow only if the weights on (a, b) themselves exceed floatmax(T).
    t() = (A = BigFloat(a); B = BigFloat(b); [((BigFloat(xi) - A) - (B - BigFloat(xi))) / (B - A) for xi in xs])
    scale() = (BigFloat(b) - BigFloat(a)) / 2
    eh = _exponent_of_difference(b, a)
    eg = length(xs) == 1 ? eh : minimum(i -> _exponent_of_difference(xs[i+1], xs[i]), 1:length(xs)-1)
    p0 = max(256, 4 * precision(T), 2 * precision(T) + eh - eg + 64)
    w = _interpolatory_weights(T, t, p0, scale)
    _check_finite(T, xs, w, a, b)
    return QuadratureRule{T}(xs, w, :custom, length(x) - 1, (a, b))
end

"""
    gauss_legendre(n; interval = (-1, 1), T) -> QuadratureRule

The `n`-node Gauss–Legendre rule on `interval`; the same as
`quadrature_rule(n; nodes = :legendre, interval, T)`.
"""
gauss_legendre(n::Integer; interval = (-1, 1), T::Type{<:AbstractFloat} = _default_quad_type(interval)) =
    quadrature_rule(n; nodes = :legendre, interval, T)

"""
    integrate(f, rule::QuadratureRule)
    integrate(f, a, b, n; nodes = :legendre)

``Σᵢ wᵢ f(xᵢ) ≈ ∫_a^b f(x) dx``. `f` may return a number or an array (each component is
integrated). The second form builds `quadrature_rule(n; nodes, interval = (a, b))` first; build the
rule once with [`quadrature_rule`](@ref) when integrating many functions with the same nodes. It
accepts finite limits in either order, as limits that depend on parameters need: `b < a` gives
`-integrate(f, b, a, n; nodes)`, and `a == b` gives zero, of the type the sum would have (that of
`one(T) * f(T(a))`, so `f` is evaluated once). Limits that differ but are equal once converted to
`T` (such as `2^53` and `2^53 + 1` in Float64) are an `ArgumentError`, since zero would be wrong,
and so are limits whose half-distance rounds to 0 in `T`. `n` and `nodes` are checked in every
case. A `QuadratureRule` itself always has a < b.
"""
function integrate(f, rule::QuadratureRule)
    x, w = rule.nodes, rule.weights
    s = w[1] * f(x[1])
    for i in 2:length(x)
        s += w[i] * f(x[i])
    end
    return s
end

function integrate(f, a::Real, b::Real, n::Integer; nodes::Symbol = :legendre)
    family = _check_family(nodes, n)
    T = _default_quad_type((a, b))
    A, B = T(a), T(b)
    isfinite(A) && isfinite(B) || throw(ArgumentError("the limits must be finite in $T, got ($a, $b)"))
    a == b && return zero(one(T) * f(A))
    A == B && throw(ArgumentError("the limits $a and $b are distinct but equal in $T; " *
                                  "integrate in a wider type or in a shifted variable"))
    b < a && return -integrate(f, quadrature_rule(n; nodes = family, interval = (B, A)))
    return integrate(f, quadrature_rule(n; nodes = family, interval = (A, B)))
end
