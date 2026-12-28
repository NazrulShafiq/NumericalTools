"""
    gauss_radau(n, a = -1, b = 1) -> x, w
    gauss_radau(f, n, a, b)

Gauss–Radau quadrature with `n` nodes on [a, b], the endpoint `a` included. The first form returns the
nodes `x` and weights `w`, the second the integral of `f`, `sum(w .* f.(x))`.

Exact for polynomials up to degree 2n − 2.
"""
function gauss_radau(n::Integer, a::Real = -1, b::Real = 1)
    n >= 1 || throw(ArgumentError("gauss_radau needs n ≥ 1 nodes, got $n"))
    isfinite(a) && isfinite(b) || throw(ArgumentError("the interval must be finite, got ($a, $b)"))

    # On [-1, 1] the nodes are −1 and the other roots x = cos θ of Pₙ₋₁ + Pₙ (Legendre polynomials), and the
    # weights are 2/n² at −1 and 4(1 − x)/(n(Pₙ − Pₙ₋₁))² at the others.
    x, w = zeros(n), zeros(n)
    x[1], w[1] = -1, 2 / n^2
    for i in 2:n
        θ = π * (2n + 1 - 2i) / (2n - 1)                     # close to the i-th node
        D = 0.0
        for _ in 1:10                                        # Newton's method
            d = 2 * sin(θ / 2)^2                             # 1 − x, accurate near x = 1
            P, D = 1.0, 0.0                                  # Pₖ and Pₖ − Pₖ₋₁, by recurrence in k
            for k in 0:n-1
                D = (k * D - (2k + 1) * d * P) / (k + 1)
                P += D
            end
            θ -= tan(θ / 2) / n * (2P - D) / D
        end
        x[i] = cos(θ)
        w[i] = 8 * (sin(θ / 2) / (n * D))^2
    end

    x = (a + b) / 2 .+ (b - a) / 2 .* x
    x[1] = a                                                 # exactly, not up to rounding
    return x, (b - a) / 2 .* w
end

function gauss_radau(f, n::Integer, a::Real, b::Real)
    x, w = gauss_radau(n, a, b)
    return sum(w .* f.(x))
end
