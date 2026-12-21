# Interpolatory rules at Chebyshev points on [-1, 1]: Fejér's first rule (Chebyshev roots),
# Clenshaw–Curtis (Chebyshev extrema) and Fejér's second rule (interior extrema), with the weights
# from their closed-form trigonometric sums (Davis & Rabinowitz 1984, §2.5.5; Waldvogel 2006,
# BIT 46:195; Trefethen 2008, SIAM Rev. 50:67, `clencurt`). O(n²), which is fast enough for the n
# these rules are used at (20 μs at n = 100, 0.13 s at n = 10⁴ in Float64) and needs no FFT.
#
# Accuracy and symmetry:
#   * Node i is −cos(φᵢ) = sin(π(2i − n − 1)/(2m)), m = n, n − 1, n + 1 for the three rules. The sine
#     form keeps full relative accuracy near 0, gives the middle node of an odd rule as exactly 0
#     (cos(π/2) is 6e-17 in Float64) and the Clenshaw–Curtis endpoints as exactly ±1.
#   * The weight sums of Fejér 1 and Clenshaw–Curtis are written with sin² instead of the usual
#     1 − 2Σ cos(2jθ)/(4j² − 1): with 1 − cos 2jθ = 2sin²jθ and 2Σ_{j>J} 1/(4j² − 1) = 1/(2J + 1),
#     every term is positive. The cosine form cancels in the small weights near ±1 and loses a
#     factor ~n of relative accuracy there.
#   * Every sine is sin(πr/d) for integers r, d, reduced to r/d ∈ [0, 1/2] before it is evaluated,
#     so no angle is ever rounded to a large multiple of π. One table of sin(πq/(2m)), q = 0, …, m,
#     serves the nodes and the weights.
#   * Half the rule is computed and mirrored, so x[i] == −x[n+1−i] and w[i] == w[n+1−i] bitwise.
#   * The work is done in a type wider than T and rounded to T at the end: Float64 for Float16 and
#     Float32, double-double (_Float64x2 below) for Float64, and 32 guard bits for BigFloat. In
#     T = Float64 itself the n/2-term sums drift by ~√n ulp (128 ulp at n = 10⁴) and the rounding
#     of the sines and of 4/(4j² − 1) leaves ~2 ulp even when summed exactly; double-double gives
#     nodes and weights correctly rounded to Float64 (every one, for n ≤ 100, 1000 and 10⁴) at
#     five times the cost of the same loops in Float64.

"""
    _fejer1(T, n) -> (x, w)

Fejér's first rule on [-1, 1]: nodes at the Chebyshev roots cos((2k − 1)π/(2n)), ascending; exact to
degree n − 1 (n if n is odd). n = 1 is the midpoint rule.
"""
function _fejer1(::Type{T}, n::Integer) where {T<:AbstractFloat}
    n >= 1 || throw(ArgumentError("Fejér's first rule needs n ≥ 1 nodes, got $n"))
    return _in_wider_type(T) do W
        u = _sinpi_half(W, n)
        x = _chebyshev_nodes(u, n)
        w = Vector{W}(undef, n)
        J = n ÷ 2
        s2 = _sinpi_table(u, 2n, 2n; squared = true)   # sin²(πr/(2n)), r = 0, …, 2n − 1
        c = [4 / W(4j^2 - 1) for j in 1:J]
        tail = 1 / W(2J + 1)
        for k in 1:cld(n, 2)
            # θ_k = (2k − 1)π/(2n);  w_k = (2/n)·(4Σⱼ sin²(jθ_k)/(4j² − 1) + 1/(2J + 1))
            v, r = zero(W), 0
            for j in 1:J
                r += 2k - 1                            # j(2k − 1) mod 2n; sin² has period π
                r >= 2n && (r -= 2n)
                v += c[j] * s2[r+1]
            end
            w[k] = w[n+1-k] = 2 * (v + tail) / n
        end
        x, w
    end
end

"""
    _clenshaw_curtis(T, n) -> (x, w)

The Clenshaw–Curtis rule on [-1, 1]: nodes at the Chebyshev extrema cos((k − 1)π/(n − 1)),
ascending, endpoints exactly ±1; exact to degree n − 1 (n if n is odd). Needs n ≥ 2.
"""
function _clenshaw_curtis(::Type{T}, n::Integer) where {T<:AbstractFloat}
    n >= 2 || throw(ArgumentError("a Clenshaw–Curtis rule needs n ≥ 2 nodes, got $n"))
    return _in_wider_type(T) do W
        N = n - 1                                       # θ_k = kπ/N, k = 0, …, N
        u = _sinpi_half(W, N)
        x = _chebyshev_nodes(u, n)
        w = Vector{W}(undef, n)
        J = isodd(N) ? (N - 1) ÷ 2 : N ÷ 2 - 1
        w[1] = w[n] = isodd(N) ? 1 / W(N^2) : 1 / W(N^2 - 1)
        s2 = _sinpi_table(u, N, N; squared = true)      # sin²(πr/N), r = 0, …, N − 1
        c = [4 / W(4j^2 - 1) for j in 1:J]
        for k in 1:cld(n, 2)-1
            # w_k = (2/N)·(4Σⱼ sin²(jθ_k)/(4j² − 1) + tail_k), the tail collecting 1 − 2Σ_{j≤J} 1/(4j² − 1)
            # and, for N even, the halved last cosine term −cos(Nθ_k)/(N² − 1) = −(−1)^k/(N² − 1)
            tail = isodd(N) ? 1 / W(N) : W(N + 1 - (-1)^k) / W(N^2 - 1)
            v, r = zero(W), 0
            for j in 1:J
                r += k                                  # jk mod N
                r >= N && (r -= N)
                v += c[j] * s2[r+1]
            end
            w[k+1] = w[n-k] = 2 * (v + tail) / N
        end
        x, w
    end
end

"""
    _fejer2(T, n) -> (x, w)

Fejér's second rule on [-1, 1]: nodes at the interior Chebyshev extrema cos(kπ/(n + 1)), k = 1, …, n,
ascending; exact to degree n − 1 (n if n is odd). n = 1 is the midpoint rule.
"""
function _fejer2(::Type{T}, n::Integer) where {T<:AbstractFloat}
    n >= 1 || throw(ArgumentError("Fejér's second rule needs n ≥ 1 nodes, got $n"))
    return _in_wider_type(T) do W
        u = _sinpi_half(W, n + 1)
        x = _chebyshev_nodes(u, n)
        w = Vector{W}(undef, n)
        J = (n + 1) ÷ 2
        s = _sinpi_table(u, n + 1, 2(n + 1))            # sin(πr/(n + 1)), r = 0, …, 2n + 1
        c = [1 / W(2j - 1) for j in 1:J]
        for k in 1:cld(n, 2)
            # θ_k = kπ/(n + 1);  w_k = 4 sin θ_k/(n + 1) · Σⱼ sin((2j − 1)θ_k)/(2j − 1)
            v, r = zero(W), -k
            for j in 1:J
                r += 2k                                 # (2j − 1)k mod 2(n + 1)
                r >= 2(n + 1) && (r -= 2(n + 1))
                v += c[j] * s[r+1]
            end
            w[k] = w[n+1-k] = 4 * s[k+1] * v / (n + 1)
        end
        x, w
    end
end

# u[q+1] = sin(πq/(2m)) for q = 0, …, m: every sine that a rule with nodes at angles πk/(2m) needs.
_sinpi_half(::Type{W}, m::Integer) where {W} = [_sinpi_ratio(W, q, 2m) for q in 0:m]

# x[i] = sin(π(2i − n − 1)/(2m)) from u = _sinpi_half(W, m) (n − 1 ≤ m), ascending, mirrored so the
# set is exactly symmetric.
function _chebyshev_nodes(u::Vector{W}, n::Integer) where {W}
    x = Vector{W}(undef, n)
    for i in 1:n÷2
        x[i] = -u[n+2-2i]
        x[n+1-i] = u[n+2-2i]
    end
    isodd(n) && (x[(n+1)÷2] = 0)                       # +0.0, not the −0.0 that mirroring would give
    return x
end

# s[r+1] = sin(πr/d) (or its square) for r = 0, …, len − 1 (len ≤ 2d), read from
# u = _sinpi_half(W, m) for d = m or 2m.
function _sinpi_table(u::Vector{W}, d::Integer, len::Integer; squared::Bool = false) where {W}
    f = 2(length(u) - 1) ÷ d                            # sin(πr/d) = sin(π·fr/(2m))
    s = Vector{W}(undef, len)
    for r in 0:len-1
        q = r < d ? r : r - d                           # sin(π + φ) = −sin φ
        v = u[f*min(q, d - q)+1]                        # sin(π − φ) = sin φ
        s[r+1] = squared ? v * v : r < d ? v : -v
    end
    return s
end

# sin(πq/d) for integers 0 ≤ q ≤ d/2.
_sinpi_ratio(::Type{W}, q::Integer, d::Integer) where {W} = sinpi(W(q) / W(d))

# Run f(W) → (x, w) in a working type W wider than T, and round to T.
function _in_wider_type(f, ::Type{T}) where {T<:AbstractFloat}
    W = T === Float64 ? _Float64x2 : promote_type(T, Float64)
    x, w = W === BigFloat ? setprecision(() -> f(W), BigFloat, precision(BigFloat) + 32) : f(W)
    return T.(x), T.(w)
end

# ---------------------------------------------------------------------------------------------
# Double-double: the unevaluated sum hi + lo of two Float64s with |lo| ≤ ulp(hi)/2, about 106
# significant bits (Dekker 1971; the "sloppy" add, mul and div of Hida, Li & Bailey's QD library).
# Only what the rules above use is defined.
# ---------------------------------------------------------------------------------------------

struct _Float64x2 <: Real
    hi::Float64
    lo::Float64
end

_Float64x2(x::Integer) = _Float64x2(Float64(x), 0.0)    # exact: the integers here are below 2⁵³
_Float64x2(x::BigFloat) = (h = Float64(x); _Float64x2(h, Float64(x - h)))
Base.promote_rule(::Type{_Float64x2}, ::Type{<:Integer}) = _Float64x2
Base.Float64(a::_Float64x2) = a.hi                     # hi is hi + lo rounded to nearest

@inline function _two_sum(a::Float64, b::Float64)       # s + e == a + b exactly
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)
end

@inline function _quick_two_sum(a::Float64, b::Float64) # the same when |a| ≥ |b|
    s = a + b
    return s, b - (s - a)
end

Base.:-(a::_Float64x2) = _Float64x2(-a.hi, -a.lo)

function Base.:+(a::_Float64x2, b::_Float64x2)
    s, e = _two_sum(a.hi, b.hi)
    return _Float64x2(_quick_two_sum(s, e + (a.lo + b.lo))...)
end

Base.:-(a::_Float64x2, b::_Float64x2) = a + (-b)

function Base.:*(a::_Float64x2, b::_Float64x2)
    p = a.hi * b.hi
    e = fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi)
    return _Float64x2(_quick_two_sum(p, e)...)
end

function Base.:/(a::_Float64x2, b::_Float64x2)
    q = a.hi / b.hi
    r = a - b * _Float64x2(q, 0.0)                      # the remainder, nearly exact
    return _Float64x2(_quick_two_sum(q, (r.hi + r.lo) / b.hi)...)
end

const _PI_F64X2 = _Float64x2(big(π))
# Taylor coefficients (−1)ᵏ/(2k + 1)! and (−1)ᵏ/(2k)!, k = 0, …, 14: the remainder on [0, π/4] is
# below 2⁻¹¹⁵ for both series.
const _SIN_TAYLOR = ntuple(k -> _Float64x2((-1)^(k - 1) / factorial(big(2k - 1))), 15)
const _COS_TAYLOR = ntuple(k -> _Float64x2((-1)^(k - 1) / factorial(big(2k - 2))), 15)

# sin(πq/d) for integers 0 ≤ q ≤ d/2, to ~2⁻¹⁰⁴ relative: reduced to z ∈ [0, π/4], where sin(πq/d)
# is sin z or cos z, and summed by Horner's rule in z².
function _sinpi_ratio(::Type{_Float64x2}, q::Integer, d::Integer)
    c = 4q > d                                          # sin(πq/d) = cos(π(d − 2q)/(2d))
    num, den = c ? (d - 2q, 2d) : (q, d)
    h = num / den
    z = _PI_F64X2 * _Float64x2(h, fma(-h, den, num) / den)   # the exact remainder of num/den
    z2 = z * z
    coef = c ? _COS_TAYLOR : _SIN_TAYLOR
    acc = coef[end]
    for k in length(coef)-1:-1:1
        acc = acc * z2 + coef[k]
    end
    return c ? acc : z * acc
end
