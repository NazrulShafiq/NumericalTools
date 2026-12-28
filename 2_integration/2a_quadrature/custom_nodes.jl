"""
    custom_nodes(x, a = -1, b = 1) -> x, w
    custom_nodes(f, x, a, b)

Quadrature on [a, b] at your own distinct nodes `x`, in any order: the weights `w` integrate the polynomial
through the nodes. The first form returns `x` and `w`, the second the integral of `f`, `sum(w .* f.(x))`.

Exact for polynomials up to degree `length(x) − 1`. Nodes that bunch toward the endpoints give good weights.
With many equally spaced nodes the weights grow large and change sign (see [`newton_cotes`](@ref)).
"""
function custom_nodes(x::AbstractVector{<:Real}, a::Real = -1, b::Real = 1)
    n = length(x)
    n >= 1 || throw(ArgumentError("custom_nodes needs at least one node"))
    isfinite(a) && isfinite(b) && a != b || throw(ArgumentError("the interval must be finite and not empty, got ($a, $b)"))
    all(z -> min(a, b) <= z <= max(a, b), x) || throw(ArgumentError("every node must lie in [$a, $b]"))
    all(>(0), diff(sort(x))) || throw(ArgumentError("the nodes must be distinct"))

    # On [-1, 1] the weights solve Σᵢ wᵢ Pₖ(tᵢ) = ∫Pₖ dt = (2, 0, 0, …) for the Legendre polynomials Pₖ,
    # k = 0, …, n − 1. In 256-bit arithmetic, since some node sets make the system badly conditioned.
    w = setprecision(BigFloat, 256) do
        t = [(2 * big(z) - a - b) / (big(b) - a) for z in x]
        P = ones(BigFloat, n, n)                             # P[k + 1, i] = Pₖ(tᵢ)
        for i in 1:n, k in 1:n-1
            P[k+1, i] = ((2k - 1) * t[i] * P[k, i] - (k > 1 ? (k - 1) * P[k-1, i] : 0)) / k
        end
        Float64.(P \ [2; zeros(BigFloat, n - 1)])
    end
    return x, (b - a) / 2 .* w
end

function custom_nodes(f, x::AbstractVector{<:Real}, a::Real, b::Real)
    x, w = custom_nodes(x, a, b)
    return sum(w .* f.(x))
end
