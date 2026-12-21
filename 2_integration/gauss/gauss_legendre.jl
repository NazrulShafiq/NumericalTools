# Gauss–Legendre nodes and weights on [-1, 1], by Newton's method on the three-term recurrence,
# finished by one step in double-word arithmetic.
#
#   * Initial guesses are Tricomi's asymptotic roots, (1 − (n − 1)/(8n³)) cos(π(4k − 1)/(4n + 2)).
#     They are within a few percent of the root spacing even at the ends, so Newton converges
#     quadratically from the first step.
#   * Only the nonnegative roots are computed. The negative ones are their mirror images, so the
#     rule is exactly symmetric and the middle node of an odd rule is exactly 0.
#   * Newton runs on all the roots together, with the recurrence looping over the vector of points
#     (k outer, points inner), which vectorizes. Each step evaluates P_n by the O(n) recurrence at
#     each of the n/2 roots, so the cost is O(n²).
#   * The weight is w = 2(1 − x²)/B², B = n (P_{n−1} − x P_n) = (1 − x²) P_n'. B is stationary at a
#     root (B' = −n(n + 1) P_n), so rounding the node to T costs nothing there to first order. Two
#     errors remain when all of it is evaluated in T (measured in Float64 against 256-bit weights):
#       - the recurrence's rounding error, which reaches ~n eps in B (120 eps at n = 100);
#       - 1 − x² near ±1, which needs the root to within eps (1 − x) ≈ 3 eps/n². In T, P_n has a
#         rounding error of at least eps there and a slope of only about n²/5, so the root is known
#         only to ~5 eps/n² (1 − x² was up to 550 eps off at n = 200).
#     Together they put the weights 15 eps off at n = 12 and 300 to 400 eps off at n = 100.
#   * So Newton converges in T, and then the recurrence runs once more at the converged nodes y in
#     double words: unevaluated sums hi + lo of two T's, about twice the precision of T. (Their
#     error-free transformations need correctly rounded arithmetic and a fused fma, as the IEEE
#     types and BigFloat have; without them the finish gains nothing.) The last Newton correction δ
#     is about an ulp, so it is computed in T from the high parts, with its second-order term. The
#     root is the pair y + δ, and 1 − x² at it, B carried to it to second order, and the weight are
#     formed in double words and rounded once. Nodes and weights then come out correctly rounded,
#     except where the exact value lies within about n eps² of a rounding tie. Checked in Float64
#     against 256-bit rules: every node and weight for n ≤ 1000, sampled ones at n = 10⁴ and 10⁵.
#   * The double-word pass costs about 4.4 Newton steps in T, about doubling the total. One call
#     took 9 μs at n = 100, 0.7 ms at 10³, 0.08 s at 10⁴ and 8.6 s at 10⁵ (one core of an Apple M3
#     Pro), against 1.2 μs, 12 μs, 0.11 ms and 1 ms for FastGaussQuadrature's O(n) asymptotic
#     expansion (n > 60). That expansion is not used: it gets the nodes to only 1 or 2 eps
#     absolute, thousands of ulps for the nodes near 0 (7000 ulp at n = 10⁴), and the weights to
#     2 to 3 eps. A rule is built once per QuadratureRule, so the O(n²) cost only matters
#     beyond n ≈ 10⁴.
#   * Float16 and Float32 rules are the Float64 rule rounded. In those types the last correction
#     near ±1 is a sizable fraction of 1 − x (eps n²/12 ≈ 0.01 for Float32 at n = 1000), beyond
#     what a second-order finish corrects.

# Error-free transformations: a + b = s + e and a·b = p + e exactly, generic in T (the BigFloat
# rules use them too).
@inline function _dw_two_sum(a::T, b::T) where {T}
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)
end

@inline function _dw_fast_two_sum(a::T, b::T) where {T}   # needs |a| ≥ |b| (or a = 0)
    s = a + b
    return s, b - (s - a)
end

@inline function _dw_two_prod(a::T, b::T) where {T}
    p = a * b
    return p, fma(a, b, -p)
end

# Double words (hi, lo) with hi = fl(hi + lo); each operation errs by a few eps² relative to the
# size of its operands.
@inline _dw_neg((h, l)) = (-h, -l)

@inline function _dw_add((ah, al)::Tuple, (bh, bl)::Tuple)
    s, e = _dw_two_sum(ah, bh)
    return _dw_fast_two_sum(s, e + (al + bl))
end

@inline function _dw_add((ah, al)::Tuple, b)
    s, e = _dw_two_sum(ah, b)
    return _dw_fast_two_sum(s, e + al)
end

@inline function _dw_mul((ah, al)::Tuple, (bh, bl)::Tuple)
    p, e = _dw_two_prod(ah, bh)
    return _dw_fast_two_sum(p, e + (ah * bl + al * bh))
end

@inline function _dw_mul((ah, al)::Tuple, b)
    p, e = _dw_two_prod(ah, b)
    return _dw_fast_two_sum(p, e + al * b)
end

@inline function _dw_div(a::Tuple, b::Tuple)
    q = a[1] / b[1]
    r = _dw_add(a, _dw_neg(_dw_mul(b, q)))                 # the remainder, nearly exact
    return _dw_fast_two_sum(q, r[1] / b[1])
end

# P_n and P_{n−1} at every point of x, written into p and q (n ≥ 1). The recurrence
# P_{k+1} = ((2k + 1) x P_k − k P_{k−1}) / (k + 1) is forward stable on [-1, 1].
function _legendre_pq!(p::Vector{T}, q::Vector{T}, x::Vector{T}, n::Int) where {T}
    @inbounds for i in eachindex(x)
        q[i] = one(T)
        p[i] = x[i]
    end
    for k in 1:n-1
        a = T(2k + 1) / T(k + 1)
        b = T(k) / T(k + 1)
        @inbounds @simd for i in eachindex(x)
            pk = p[i]
            p[i] = a * x[i] * pk - b * q[i]
            q[i] = pk
        end
    end
    return p, q
end

# The same in double words, P_n = ph + pl and P_{n−1} = qh + ql, at points x that are exact in T.
# The recurrence is written P_{k+1} = x P_k + c (x P_k − P_{k−1}), c = k/(k + 1), so it needs one
# double-word coefficient and one full double-word product per step. The pairs are not normalized
# inside the loop: the high parts then follow the plain recurrence in T and the low parts carry its
# accumulated rounding errors (a compensated recurrence). That is 20% cheaper and as accurate, since
# a forward-stable recurrence only needs absolute errors of order eps², and the low parts, of order
# n eps at most, add only n eps² through their own rounding. (@simd may reorder only reductions,
# and there are none here, so the error-free transformations survive vectorization.)
function _legendre_pq_dw!(ph::Vector{T}, pl::Vector{T}, qh::Vector{T}, ql::Vector{T},
                          x::Vector{T}, n::Int) where {T}
    @inbounds for i in eachindex(x)
        qh[i], ql[i] = one(T), zero(T)
        ph[i], pl[i] = x[i], zero(T)
    end
    for k in 1:n-1
        ch = T(k) / T(k + 1)
        cl = fma(-ch, T(k + 1), T(k)) / T(k + 1)  # the remainder k − ch (k + 1) is exact
        @inbounds @simd for i in eachindex(x)
            xi, pih, pil = x[i], ph[i], pl[i]
            th, te = _dw_two_prod(xi, pih)         # t = x P_k
            tl = te + xi * pil
            uh, ue = _dw_two_sum(th, -qh[i])       # u = t − P_{k−1}
            ul = ue + (tl - ql[i])
            vh, ve = _dw_two_prod(ch, uh)          # v = c u
            vl = ve + (ch * ul + cl * uh)
            nh, ne = _dw_two_sum(th, vh)           # P_{k+1} = t + v
            qh[i], ql[i] = pih, pil
            ph[i], pl[i] = nh, ne + (tl + vl)
        end
    end
    @inbounds for i in eachindex(x)
        ph[i], pl[i] = _dw_two_sum(ph[i], pl[i])
        qh[i], ql[i] = _dw_two_sum(qh[i], ql[i])
    end
    return ph, pl, qh, ql
end

# Newton's method on a vector of roots at once; step!(δ, x) writes the Newton corrections at x.
# For the polynomials here |f''/2f'| ≤ 2/(1 − x²) at a root, so a step δ leaves an error of about
# 2δ²/(1 − x²). Iteration stops once that is below eps/2 at every root; the caller then finishes
# with one more step in double words. Convergence is quadratic, so log2(precision) steps more than
# suffice from the asymptotic guesses; the cap is only a safeguard.
function _newton_roots!(step!, x::Vector{T}, δ::Vector{T}) where {T}
    tol = eps(T) / 4
    for _ in 1:(4 + ceil(Int, log2(precision(T))))
        step!(δ, x)
        done = true
        @inbounds for i in eachindex(x)
            x[i] += δ[i]
            done &= δ[i]^2 <= tol * ((1 - x[i]) * (1 + x[i]))
        end
        done && break
    end
    return x
end

# Mirror the nonnegative half (y largest first, weights wy) into ascending x, w of length n,
# starting at index off + 1; the positive copy goes last, so a middle node is +0.
function _mirror!(x::Vector{T}, w::Vector{T}, y::Vector{T}, wy::Vector{T}, n::Int, off::Int = 0) where {T}
    @inbounds for j in eachindex(y)
        x[off+j], w[off+j] = -y[j], wy[j]
        x[off+n+1-j], w[off+n+1-j] = y[j], wy[j]
    end
    return x, w
end

"""
    _gauss_legendre(T, n) -> (x, w)

The `n`-node Gauss–Legendre rule on [-1, 1] in type `T` (n ≥ 1): x ascending, exactly symmetric,
exact to degree 2n − 1, nodes and weights correctly rounded (see the header). O(n²) work, 0.08 s
at n = 10⁴.
"""
function _gauss_legendre(::Type{T}, n::Int) where {T<:AbstractFloat}
    n >= 1 || throw(ArgumentError("a Gauss–Legendre rule needs n ≥ 1 nodes, got $n"))
    h = (n + 1) ÷ 2                                # nonnegative roots, largest first
    c = 1 - T(n - 1) / (8 * T(n)^3)
    y = T[c * cos(T(π) * (4j - 1) / (4n + 2)) for j in 1:h]
    isodd(n) && (y[h] = 0)
    p, q, δ = similar(y), similar(y), similar(y)

    _newton_roots!(y, δ) do δ, z
        _legendre_pq!(p, q, z, n)
        @inbounds for i in eachindex(z)            # δ = −P_n / P_n',  P_n' = n (P_{n−1} − x P_n) / (1 − x²)
            δ[i] = -p[i] * ((1 - z[i]) * (1 + z[i])) / (n * (q[i] - z[i] * p[i]))
        end
    end
    isodd(n) && (y[h] = 0)

    # the last step and the weights, in double words (see the header)
    pl, ql = similar(y), similar(y)
    _legendre_pq_dw!(p, pl, q, ql, y, n)
    wy = similar(y)
    @inbounds for i in eachindex(y)
        yi = y[i]
        a, b = _dw_two_sum(one(T), -yi), _dw_two_sum(one(T), yi)    # 1 − y and 1 + y, exact
        s = a[1] * b[1]
        B = _dw_mul(_dw_add((q[i], ql[i]), _dw_neg(_dw_mul((p[i], pl[i]), yi))), T(n))
        δ1 = -p[i] * s / B[1]                      # Newton step
        δi = δ1 - yi / s * δ1^2                    # plus the second-order term, f''/2f' = x/(1 − x²)
        # B(y + δ) = B(y) − n(n + 1)(P_n(y) δ + P_n'(y) δ²/2) = B(y) − n(n + 1) P_n(y) δ/2 to second
        # order, as P_n(y) = −P_n'(y) δ
        B = _dw_add(B, -(T(n) * T(n + 1) / 2) * p[i] * δ1)
        s = _dw_mul(_dw_add(a, -δi), _dw_add(b, δi))          # 1 − x² at the root
        y[i] = yi + δi
        wy[i] = _dw_div(_dw_mul(s, T(2)), _dw_mul(B, B))[1]
    end
    isodd(n) && (y[h] = 0)
    return _mirror!(Vector{T}(undef, n), Vector{T}(undef, n), y, wy, n)
end

function _gauss_legendre(::Type{T}, n::Int) where {T<:Union{Float16,Float32}}
    x, w = _gauss_legendre(Float64, n)
    return T.(x), T.(w)
end
