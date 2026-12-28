"""
    fejer2(n, a = -1, b = 1) -> x, w
    fejer2(f, n, a, b)

Fejér's second rule: quadrature with `n` nodes on [a, b], at the interior Chebyshev extrema (the nodes of
[`clenshaw_curtis`](@ref) without the endpoints). The first form returns the nodes `x` and weights `w`, the
second the integral of `f`, `sum(w .* f.(x))`.

Exact for polynomials up to degree n − 1 (n if n is odd).
"""
function fejer2(n::Integer, a::Real = -1, b::Real = 1)
    n >= 1 || throw(ArgumentError("fejer2 needs n ≥ 1 nodes, got $n"))
    isfinite(a) && isfinite(b) || throw(ArgumentError("the interval must be finite, got ($a, $b)"))

    # On [-1, 1] node i is −cos(πi/m), m = n + 1. Its weight integrates the polynomial through all the nodes
    # (Davis & Rabinowitz 1984, §2.5.5).
    m = n + 1
    x = [sinpi((2i - m) / 2m) for i in 1:n]
    w = zeros(n)
    for i in 1:n
        s = 0.0
        for j in 1:m÷2
            s += sinpi(mod((2j - 1) * i, 2m) / m) / (2j - 1)
        end
        w[i] = 4 * sinpi(i / m) * s / m
    end

    return (a + b) / 2 .+ (b - a) / 2 .* x, (b - a) / 2 .* w
end

function fejer2(f, n::Integer, a::Real, b::Real)
    x, w = fejer2(n, a, b)
    return sum(w .* f.(x))
end
