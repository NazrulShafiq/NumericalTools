"""
    gauss_legendre(n, a = -1, b = 1) -> x, w
    gauss_legendre(f, n, a, b)

Gauss–Legendre quadrature with `n` nodes on [a, b]. The first form returns the nodes `x` and weights `w`,
the second the integral of `f`:

```julia
x, w = gauss_legendre(20, 0, 1)
sum(w .* f.(x))                      # ∫₀¹ f(x) dx
gauss_legendre(f, 20, 0, 1)          # the same in one call
```

Exact for polynomials up to degree 2n − 1, and the most accurate rule per node for smooth functions.
Compute `x, w` once if you integrate many functions. `a` and `b` may depend on parameters: `b < a` flips
the sign, and ForwardDiff derivatives go through.
"""
function gauss_legendre(n::Integer, a::Real = -1, b::Real = 1)
    n >= 1 || throw(ArgumentError("gauss_legendre needs n ≥ 1 nodes, got $n"))
    isfinite(a) && isfinite(b) || throw(ArgumentError("the interval must be finite, got ($a, $b)"))

    # On [-1, 1] the nodes are x = cos θ at the roots of the Legendre polynomial Pₙ(cos θ), and the weights
    # are 2(sin θ / B)² with B = n(Pₙ₋₁ − xPₙ). The rule is symmetric, so half the roots are enough.
    x, w = zeros(n), zeros(n)
    for i in 1:(n+1)÷2
        θ = π * (4i - 1) / (4n + 2)                          # close to the i-th root
        B = 0.0
        for _ in 1:5                                         # Newton's method
            d = 2 * sin(θ / 2)^2                             # 1 − x, accurate near x = 1
            P, D = 1.0, 0.0                                  # Pₖ and Pₖ − Pₖ₋₁, by recurrence in k
            for k in 0:n-1
                D = (k * D - (2k + 1) * d * P) / (k + 1)
                P += D
            end
            B = n * (d * P - D)
            θ += P * sin(θ) / B
        end
        x[i], x[n+1-i] = -cos(θ), cos(θ)
        w[i] = w[n+1-i] = 2 * (sin(θ) / B)^2
    end
    isodd(n) && (x[(n+1)÷2] = 0)

    return (a + b) / 2 .+ (b - a) / 2 .* x, (b - a) / 2 .* w
end

function gauss_legendre(f, n::Integer, a::Real, b::Real)
    x, w = gauss_legendre(n, a, b)
    return sum(w .* f.(x))
end
