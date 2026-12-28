"""
    fejer1(n, a = -1, b = 1) -> x, w
    fejer1(f, n, a, b)

Fejér's first rule: quadrature with `n` nodes on [a, b], at the Chebyshev roots, endpoints excluded. The
first form returns the nodes `x` and weights `w`, the second the integral of `f`, `sum(w .* f.(x))`.

Exact for polynomials up to degree n − 1 (n if n is odd).
"""
function fejer1(n::Integer, a::Real = -1, b::Real = 1)
    n >= 1 || throw(ArgumentError("fejer1 needs n ≥ 1 nodes, got $n"))
    isfinite(a) && isfinite(b) || throw(ArgumentError("the interval must be finite, got ($a, $b)"))

    # On [-1, 1] node i is −cos(π(2i − 1)/(2n)). Its weight integrates the polynomial through all the nodes
    # (Davis & Rabinowitz 1984, §2.5.5), here with every term positive.
    x = [sinpi((2i - 1 - n) / 2n) for i in 1:n]
    w = zeros(n)
    m = n ÷ 2
    for i in 1:n
        s = 1 / (2m + 1)
        for j in 1:m
            s += 4 * sinpi(mod(j * (2i - 1), 2n) / 2n)^2 / (4j^2 - 1)
        end
        w[i] = 2s / n
    end

    return (a + b) / 2 .+ (b - a) / 2 .* x, (b - a) / 2 .* w
end

function fejer1(f, n::Integer, a::Real, b::Real)
    x, w = fejer1(n, a, b)
    return sum(w .* f.(x))
end
