"""
    newton_cotes(n, a = -1, b = 1; endpoints = true) -> x, w
    newton_cotes(f, n, a, b; endpoints = true)

Newton–Cotes quadrature: `n` equally spaced nodes on [a, b], with both endpoints (n ≥ 2; n = 2 is the
trapezoid rule, n = 3 Simpson's) or, with `endpoints = false`, without them. The first form returns the
nodes `x` and weights `w`, the second the integral of `f`, `sum(w .* f.(x))`.

Exact for polynomials up to degree n − 1 (n if n is odd). Use it with few nodes only: beyond about 10 (5
without endpoints) some weights are negative, and they grow like 2ⁿ, so rounding errors do too. More nodes
than 60 are an error. [`gauss_legendre`](@ref) and [`clenshaw_curtis`](@ref) have no such limit.
"""
function newton_cotes(n::Integer, a::Real = -1, b::Real = 1; endpoints::Bool = true)
    n >= (endpoints ? 2 : 1) || throw(ArgumentError("newton_cotes needs n ≥ $(endpoints ? 2 : 1) nodes, got $n"))
    n <= 60 || throw(ArgumentError("newton_cotes is useless beyond 60 nodes, got $n: its weights exceed 1/eps"))
    isfinite(a) && isfinite(b) || throw(ArgumentError("the interval must be finite, got ($a, $b)"))

    # On [-1, 1] node i is (2i − n − 1)/m. The weights solve Σᵢ wᵢ xᵢᵏ = ∫xᵏ dx for k = 0, …, n − 1: exactly,
    # in rational numbers, since the system is badly conditioned.
    m = endpoints ? n - 1 : n + 1
    x = [big(2i - n - 1) // m for i in 1:n]
    powers = [x[i]^k for k in 0:n-1, i in 1:n]
    integrals = [iseven(k) ? big(2) // (k + 1) : big(0) // 1 for k in 0:n-1]
    w = Float64.(powers \ integrals)

    x = (a + b) / 2 .+ (b - a) / 2 .* Float64.(x)
    endpoints && ((x[1], x[n]) = (a, b))                     # exactly, not up to rounding
    return x, (b - a) / 2 .* w
end

function newton_cotes(f, n::Integer, a::Real, b::Real; endpoints::Bool = true)
    x, w = newton_cotes(n, a, b; endpoints)
    return sum(w .* f.(x))
end
