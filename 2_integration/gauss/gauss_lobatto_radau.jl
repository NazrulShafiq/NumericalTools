# Gauss–Lobatto and Gauss–Radau nodes and weights on [-1, 1], by Newton's method on the Legendre
# recurrence, finished by one step in double-word arithmetic, as for Gauss–Legendre (the helpers
# are in gauss_legendre.jl, whose header explains the finish).
#
# The free nodes are the roots of Jacobi polynomials, P^(1,1)_{n−2} for Lobatto and P^(0,1)_{n−1} for
# Radau, so the initial guesses are Jacobi asymptotics θ_k = (k + α/2 − 1/4)π / (m + (α + β + 1)/2)
# for the m roots of P^(α,β)_m (Szegő §8.9). Each weight formula is written with a factor that is
# stationary at the root, evaluated at the converged node and carried to the root to second order
# in the last Newton step δ, times a factor in 1 ± x taken at the root y + δ itself.
#
# Without the double-word finish the weights were off by the recurrence's rounding error (Lobatto
# 230 eps at n = 100, 3000 eps at n = 1000; Radau 160 and 6600 eps). With it, nodes and weights
# are correctly rounded: checked in Float64 against 256-bit rules for every node at n ≤ 1000 and
# sampled ones at n = 10⁴ and 10⁵. FastGaussQuadrature's gausslobatto and gaussradau (same
# conventions: Radau's fixed node at −1) agree to 3e-13 relative at n ≤ 200, which is their own
# error. Radau has no symmetry to halve the work, so it costs twice Lobatto: 0.2 s at n = 10⁴.

"""
    _gauss_lobatto(T, n) -> (x, w)

The `n`-node Gauss–Lobatto–Legendre rule on [-1, 1] (n ≥ 2): x ascending with x[1] = −1 and
x[n] = 1, exactly symmetric, exact to degree 2n − 3, nodes and weights correctly rounded.
"""
function _gauss_lobatto(::Type{T}, n::Int) where {T<:AbstractFloat}
    n >= 2 || throw(ArgumentError("a Gauss–Lobatto rule needs n ≥ 2 nodes, got $n"))
    x, w = Vector{T}(undef, n), Vector{T}(undef, n)
    x[1], x[n] = -1, 1
    w[1] = w[n] = T(2) / (T(n) * T(n - 1))
    m = n - 2                                      # interior nodes: the roots of P_N', N = n − 1
    m == 0 && return x, w
    N = n - 1
    h = (m + 1) ÷ 2                                # nonnegative interior nodes, largest first
    y = T[cos((j + T(1) / 4) * T(π) / (N + T(1) / 2)) for j in 1:h]
    isodd(m) && (y[h] = 0)
    p, q, δ = similar(y), similar(y), similar(y)

    # P_N' = N (P_{N−1} − x P_N)/(1 − x²) and P_N'' = (2x P_N' − N(N + 1) P_N)/(1 − x²)
    _newton_roots!(y, δ) do δ, z
        _legendre_pq!(p, q, z, N)
        @inbounds for i in eachindex(z)
            s = (1 - z[i]) * (1 + z[i])
            d1 = N * (q[i] - z[i] * p[i]) / s
            δ[i] = -d1 * s / (2 * z[i] * d1 - N * (N + 1) * p[i])
        end
    end
    isodd(m) && (y[h] = 0)

    # last step and weights in double words: w = 2/(N(N + 1) P_N²), P_N stationary at a root of P_N'
    pl, ql = similar(y), similar(y)
    _legendre_pq_dw!(p, pl, q, ql, y, N)
    wy = similar(y)
    NN = T(N) * T(N + 1)
    @inbounds for i in eachindex(y)
        yi = y[i]
        s = (1 - yi) * (1 + yi)
        B = _dw_add((q[i], ql[i]), _dw_neg(_dw_mul((p[i], pl[i]), yi)))[1] * N   # (1 − y²) P_N', ≈ 0
        δ1 = -B / (2 * yi * B / s - NN * p[i])     # Newton step on P_N'
        δi = δ1 - 2 * yi / s * δ1^2                # plus the second-order term, P_N'''/2P_N'' = 2x/(1 − x²)
        P = _dw_add((p[i], pl[i]), B / s * δ1 / 2) # P_N(y + δ) = P_N(y) + P_N'(y) δ/2 to second order
        y[i] = yi + δi
        wy[i] = _dw_div((T(2), zero(T)), _dw_mul(_dw_mul(P, P), NN))[1]
    end
    isodd(m) && (y[h] = 0)
    return _mirror!(x, w, y, wy, m, 1)
end

"""
    _gauss_radau(T, n) -> (x, w)

The `n`-node Gauss–Radau rule on [-1, 1] with the fixed node at the left end (n ≥ 1): x ascending
with x[1] = −1, exact to degree 2n − 2, nodes and weights correctly rounded. Not symmetric.
"""
function _gauss_radau(::Type{T}, n::Int) where {T<:AbstractFloat}
    n >= 1 || throw(ArgumentError("a Gauss–Radau rule needs n ≥ 1 nodes, got $n"))
    x, w = Vector{T}(undef, n), Vector{T}(undef, n)
    x[1] = -1
    w[1] = T(2) / (T(n) * T(n))
    n == 1 && return x, w
    # the other n − 1 nodes are the roots of F = f/(1 + x), f = P_{n−1} + P_n, ascending
    y = T[cos((k - T(1) / 4) * T(π) / n) for k in n-1:-1:1]
    p, q, δ = similar(y), similar(y), similar(y)

    # f' = g/(1 − x) at every x, with g = n (P_{n−1} − P_n); and F'/F = f'/f − 1/(1 + x)
    _newton_roots!(y, δ) do δ, z
        _legendre_pq!(p, q, z, n)
        @inbounds for i in eachindex(z)
            f = q[i] + p[i]
            d1 = n * (q[i] - p[i]) / (1 - z[i])
            δ[i] = -f / (d1 - f / (1 + z[i]))
        end
    end

    # last step and weights in double words: w = (1 − x)/(n P_{n−1})² = 4(1 − x)/g², and g is
    # stationary at a root (g' = −n² f/(1 + x)), so 1 − x is taken at the root y + δ itself
    pl, ql = similar(y), similar(y)
    _legendre_pq_dw!(p, pl, q, ql, y, n)
    nn = T(n) * T(n)
    @inbounds for i in eachindex(y)
        yi = y[i]
        a = _dw_two_sum(one(T), -yi)               # 1 − y, exact
        f = _dw_add((q[i], ql[i]), (p[i], pl[i]))[1]          # ≈ 0 at a root
        g = _dw_mul(_dw_add((q[i], ql[i]), _dw_neg((p[i], pl[i]))), T(n))
        d1 = g[1] / a[1]                           # f'
        δ1 = -f / (d1 - f / (1 + yi))              # Newton step on F
        δi = δ1 - (1 / a[1] - 2 / (1 + yi)) * δ1^2 / 2        # second order: F''/F' = 1/(1 − x) − 2/(1 + x)
        g = _dw_add(g, -nn * f * δ1 / (2 * (1 + yi)))         # g(y + δ) = g(y) − n² f(y) δ/(2(1 + y))
        x[i+1] = yi + δi
        w[i+1] = _dw_div(_dw_mul(_dw_add(a, -δi), T(4)), _dw_mul(g, g))[1]
    end
    return x, w
end

# Float16 and Float32: the Float64 rule rounded, as for Gauss–Legendre
function _gauss_lobatto(::Type{T}, n::Int) where {T<:Union{Float16,Float32}}
    x, w = _gauss_lobatto(Float64, n)
    return T.(x), T.(w)
end

function _gauss_radau(::Type{T}, n::Int) where {T<:Union{Float16,Float32}}
    x, w = _gauss_radau(Float64, n)
    return T.(x), T.(w)
end
