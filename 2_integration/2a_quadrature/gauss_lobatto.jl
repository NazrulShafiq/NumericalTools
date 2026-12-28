"""
    gauss_lobatto(n, a = -1, b = 1) -> x, w
    gauss_lobatto(f, n, a, b)

Gauss–Lobatto quadrature with `n ≥ 2` nodes on [a, b], both endpoints included. The first form returns the
nodes `x` and weights `w`, the second the integral of `f`, `sum(w .* f.(x))`.

Exact for polynomials up to degree 2n − 3.
"""
function gauss_lobatto(n::Integer, a::Real = -1, b::Real = 1)
    n >= 2 || throw(ArgumentError("gauss_lobatto needs n ≥ 2 nodes, got $n"))
    isfinite(a) && isfinite(b) || throw(ArgumentError("the interval must be finite, got ($a, $b)"))

    # On [-1, 1] the nodes are ±1 and the roots of P′ₘ, the derivative of the Legendre polynomial of degree
    # m = n − 1, and the weights are 2/(m n Pₘ(x)²).
    m = n - 1
    x, w = zeros(n), zeros(n)
    for i in 1:n
        t = -cospi((i - 1) / m)                              # close to the i-th node, exact at ±1
        P = 0.0
        for _ in 1:10                                        # Newton's method on (1 − x²)P′ₘ
            P, Pprev = 1.0, 0.0
            for k in 1:m                                     # recurrence for Pₖ(t)
                P, Pprev = ((2k - 1) * t * P - (k - 1) * Pprev) / k, P
            end
            t -= (t * P - Pprev) / (n * P)
        end
        x[i] = t
        w[i] = 2 / (m * n * P^2)
    end

    x = (a + b) / 2 .+ (b - a) / 2 .* x
    x[1], x[n] = a, b                                        # exactly, not up to rounding
    return x, (b - a) / 2 .* w
end

function gauss_lobatto(f, n::Integer, a::Real, b::Real)
    x, w = gauss_lobatto(n, a, b)
    return sum(w .* f.(x))
end
