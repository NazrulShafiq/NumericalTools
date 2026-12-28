"""
    clenshaw_curtis(n, a = -1, b = 1) -> x, w
    clenshaw_curtis(f, n, a, b)

Clenshaw–Curtis quadrature with `n ≥ 2` nodes on [a, b], at the Chebyshev extrema, both endpoints included.
The first form returns the nodes `x` and weights `w`, the second the integral of `f`, `sum(w .* f.(x))`.

Exact for polynomials up to degree n − 1 (n if n is odd), and in practice about as accurate as
[`gauss_legendre`](@ref). Going from n to 2n − 1 nodes keeps the old ones.
"""
function clenshaw_curtis(n::Integer, a::Real = -1, b::Real = 1)
    n >= 2 || throw(ArgumentError("clenshaw_curtis needs n ≥ 2 nodes, got $n"))
    isfinite(a) && isfinite(b) || throw(ArgumentError("the interval must be finite, got ($a, $b)"))

    # On [-1, 1], with m = n − 1, node i is −cos(πk/m) for k = i − 1. Its weight integrates the polynomial
    # through all the nodes (Trefethen 2008, SIAM Review 50:67), here with every term positive.
    m = n - 1
    x = [sinpi((2k - m) / 2m) for k in 0:m]                  # −cos(πk/m)
    w = zeros(n)
    for k in 1:m-1
        s = isodd(m) ? 1 / m : (m + 1 - (-1)^k) / (m^2 - 1)
        for j in 1:(m-1)÷2
            s += 4 * sinpi(mod(j * k, m) / m)^2 / (4j^2 - 1)
        end
        w[k+1] = 2s / m
    end
    w[1] = w[n] = isodd(m) ? 1 / m^2 : 1 / (m^2 - 1)

    x = (a + b) / 2 .+ (b - a) / 2 .* x
    x[1], x[n] = a, b                                        # exactly, not up to rounding
    return x, (b - a) / 2 .* w
end

function clenshaw_curtis(f, n::Integer, a::Real, b::Real)
    x, w = clenshaw_curtis(n, a, b)
    return sum(w .* f.(x))
end
