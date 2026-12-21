# Interpolatory quadrature weights for arbitrary distinct nodes on [-1, 1].
#
# The weights solve the transposed Legendre–Vandermonde system V'w = μ, V[i, j] = P_{j-1}(tᵢ),
# μ = (∫P₀, ∫P₁, …) = (2, 0, …, 0). They are computed in O(n²) rather than by an O(n³) solve, from
# wᵢ = ∫ℓᵢ = ∫ q(x) dx / ω'(tᵢ), with ω(x) = Πⱼ (x − tⱼ) and q = ω/(x − tᵢ):
#   * ω is expanded in Legendre polynomials one factor (x − tⱼ) at a time, using
#     x·P_k = ((k + 1)·P_{k+1} + k·P_{k−1}) / (2k + 1);
#   * the backward sums of the Clenshaw recurrence for ω at tᵢ ARE the Legendre coefficients of the
#     quotient q (synthetic division in the Legendre basis), and ∫q = 2·q₀ because ∫P_k = 0 for k ≥ 1;
#   * ω'(tᵢ) = Π_{j≠i} (tᵢ − tⱼ).
#
# The factors of ω are multiplied in Leja order (each next node maximizes the product of its
# distances to those already taken; Reichel 1990, BIT 30:332), which keeps every partial product
# near the size of ω itself. In ascending order the partial products of the left-hand nodes are
# exponentially larger than ω, so the expansion cancels: 1.7 bits lost per node on Chebyshev points
# (a 256-bit pass held no correct bit at n = 200) and ~1 per node on equally spaced ones. In Leja
# order a 256-bit pass keeps ~230 bits at n = 1000 on both.
#
# Some node sets are intrinsically ill-conditioned: the weights of n equally spaced nodes grow like
# 2ⁿ and alternate in sign. So the computation runs in BigFloat, starting at the caller's p0 bits
# (max(256, 4·precision(T)) for Newton–Cotes; more for custom nodes much closer together than the
# interval is wide), and the precision doubles until two passes agree to well below eps(T). The returned weights
# are then the exact interpolatory weights of the given nodes, correctly rounded to T, whatever the
# conditioning (up to a cap of 64 times the starting precision, which only pathological node sets
# could reach). With the Leja order two passes are enough for every node set tried.

# The weights on [-1, 1], correctly rounded to T, of the distinct nodes in [-1, 1] that make_nodes()
# returns as BigFloats at the current precision (any order; nodes placed symmetrically about 0 get
# bitwise symmetric weights). make_nodes is called again at every precision, so nodes that are not
# exact in T (Newton–Cotes' −1 + 2i/m) are themselves carried at the working precision. The
# weights are multiplied by scale() (a BigFloat at the final working precision) before the one
# rounding to T. The precision is task-local from Julia 1.12 (the compat bound), so threads may
# build rules at once.
function _interpolatory_weights(::Type{T}, make_nodes, p0::Integer, scale = () -> 1) where {T<:AbstractFloat}
    order = _leja_order(setprecision(make_nodes, BigFloat, p0))
    pass() = (t = make_nodes(); _symmetrize!(_interpolatory_weights_big(t, order), t))
    ε = eps(T)
    p = p0
    prev = setprecision(pass, BigFloat, p)
    while true
        p *= 2
        w = setprecision(pass, BigFloat, p)
        # |w − prev| measures the error of prev; that of w is smaller by about 2^(−p/2). Each weight
        # must be resolved to relative ε, or be provably below half the smallest subnormal of T once
        # scaled (it then rounds to 0, so an exact zero weight comes out as 0, not as 2^-p noise).
        # BigFloat has no such floor, so there a weight below ε²·max|w| counts as resolved.
        done = if T === BigFloat
            wmax = maximum(abs, w)
            all(i -> abs(w[i] - prev[i]) <= ε * max(abs(w[i]), ε * wmax), eachindex(w))
        else
            s = setprecision(() -> abs(BigFloat(scale())), BigFloat, p)
            tiny = floatmin(T) * ε / 2
            all(eachindex(w)) do i
                e = abs(w[i] - prev[i])
                e <= ε * abs(w[i]) || s * (abs(w[i]) + e) < tiny
            end
        end
        if done || p >= 64 * p0
            ws = setprecision(() -> w .* scale(), BigFloat, p)
            return T.(ws)                              # T(::BigFloat) rounds correctly, outside setprecision
        end
        prev = w
    end
end

# The interpolatory weights at the current BigFloat precision (see the header), with ω's factors
# multiplied in the order `order`.
function _interpolatory_weights_big(t::Vector{BigFloat}, order::Vector{Int})
    n = length(t)
    # a[k+1] is the coefficient of P_k in ω_j = Π_{l≤j} (x − t[order[l]])
    a = zeros(BigFloat, n + 1)
    b = zeros(BigFloat, n + 1)
    a[1] = 1
    α = [BigFloat(m) / (2m - 1) for m in 1:n]         # x·P_{m−1} = α[m]·P_m + …
    β = [BigFloat(m + 1) / (2m + 3) for m in 0:n]     # x·P_{m+1} = β[m+1]·P_m + …
    for j in 1:n                                       # ω_{j−1} has degree j − 1
        tj = t[order[j]]
        for m in 0:j
            s = m <= j - 1 ? -tj * a[m+1] : zero(BigFloat)
            m >= 1 && (s += α[m] * a[m])
            m + 1 <= j - 1 && (s += β[m+1] * a[m+2])
            b[m+1] = s
        end
        a, b = b, a
    end

    γ = [BigFloat(2k + 1) / (k + 1) for k in 1:n]
    δ = [BigFloat(k + 1) / (k + 2) for k in 1:n]
    w = Vector{BigFloat}(undef, n)
    for i in 1:n
        ti = t[i]
        # Clenshaw: y_k = a_k + γ_k·tᵢ·y_{k+1} − δ_k·y_{k+2}; y₁ is the P₀ coefficient of ω/(x − tᵢ)
        y1, y2 = zero(BigFloat), zero(BigFloat)
        for k in n:-1:1
            y1, y2 = a[k+1] + γ[k] * ti * y1 - δ[k] * y2, y1
        end
        d = one(BigFloat)
        for j in 1:n
            j == i || (d *= ti - t[j])
        end
        iszero(d) && throw(ArgumentError("nodes must be distinct"))
        w[i] = 2 * y1 / d
    end
    return w
end

# Greedy Leja order of the nodes t: the one of largest |t| first, then each next maximizing the sum
# of log-distances to those taken. Float64 resolves the order well enough; nodes that coincide in
# Float64 (score −Inf) are taken last, in any order.
function _leja_order(t::AbstractVector)
    n = length(t)
    x = Float64.(t)
    order = Vector{Int}(undef, n)
    taken = falses(n)
    score = zeros(n)
    order[1] = argmax(i -> abs(x[i]), 1:n)
    taken[order[1]] = true
    for j in 2:n
        last = x[order[j-1]]
        best = 0
        for i in 1:n
            taken[i] && continue
            score[i] += log(abs(x[i] - last))
            (best == 0 || score[i] > score[best]) && (best = i)
        end
        order[j] = best
        taken[best] = true
    end
    return order
end

# Give the nodes ±s of a node set symmetric about 0 the same weight (the mean of the two), so the
# weights are bitwise symmetric once rounded.
function _symmetrize!(w::Vector{BigFloat}, t::Vector{BigFloat})
    n = length(t)
    p = sortperm(t)
    all(i -> t[p[i]] == -t[p[n+1-i]], 1:cld(n, 2)) || return w
    for i in 1:n÷2
        k, l = p[i], p[n+1-i]
        w[k] = w[l] = (w[k] + w[l]) / 2
    end
    return w
end
