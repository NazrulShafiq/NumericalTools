# Newton–Cotes rules on [-1, 1]: equally spaced nodes, interpolatory weights.
#
# Node i is (2i − n − 1)/m, with m = n − 1 (closed: −1 + 2(i − 1)/(n − 1), endpoints ±1 included)
# or m = n + 1 (open: −1 + 2i/(n + 1)). An integer numerator over an integer denominator makes the
# set exactly symmetric, with an exact 0 middle node and exact ±1 endpoints.
#
# The weights come from _interpolatory_weights with the nodes regenerated at its working precision,
# so they are the true Newton–Cotes weights correctly rounded to T (checked against exact rational
# weights for n ≤ 80 in Float16, Float32, Float64 and 256-bit BigFloat, wherever they fit in T), not
# the weights of the nodes after rounding to T. The two differ by the conditioning, which grows
# like 2ⁿ.
#
# The rules themselves are bad beyond small n. Closed: a negative weight at n = 9, then at every
# n ≥ 11. Open: at n = 3, then at every n ≥ 5. The rounding error of Σwᵢf(xᵢ) is amplified by
# Σ|wᵢ|/2 (1 for positive weights). Closed: 3.1 at n = 11, 20 at 15, 544 at 21, 1.4e9 at 45, first
# beyond 1/eps(Float64) at n = 69. Open: 3.8 at n = 5, 96 at 11, 1068 at 15, beyond 1/eps at 61.
# max|wᵢ| exceeds floatmax(T), so the weights do not exist in T, first at
#   closed: n = 33 (Float16), 151 (Float32), 1055 (Float64);  open: n = 25, 141, 1041,
# and at every n from 35, 155, 1059 (closed) and 27, 143, 1047 (open); the even n lag the odd ones.

"""
    _newton_cotes(T, n, closed::Bool) -> (x, w)

The `n`-node Newton–Cotes rule on [-1, 1], ascending: closed (n ≥ 2, nodes −1 + 2(i − 1)/(n − 1),
including ±1) or open (n ≥ 1, nodes −1 + 2i/(n + 1)). Exact to degree n − 1 (n if n is odd). The
weights are correctly rounded, but grow and alternate in sign with n (see the file header); an
`ArgumentError` is thrown where they overflow `T`.
"""
function _newton_cotes(::Type{T}, n::Integer, closed::Bool) where {T<:AbstractFloat}
    n >= (closed ? 2 : 1) ||
        throw(ArgumentError("a$(closed ? " closed" : "n open") Newton–Cotes rule needs n ≥ $(closed ? 2 : 1) nodes, got $n"))
    overflow() = ArgumentError("the $n-node $(closed ? "closed" : "open") Newton–Cotes weights overflow $T; " *
                               "use a Chebyshev or Gauss rule")
    # known thresholds fail at once, rather than after the BigFloat work (minutes at n = 10⁴)
    n >= _newton_cotes_overflow(T, closed) && throw(overflow())
    m = closed ? n - 1 : n + 1
    p0 = max(256, 4 * precision(T))
    make_nodes() = [BigFloat(2i - n - 1) / m for i in 1:n]
    # rounded once from p0 bits (T(2i − n − 1)/T(m) double-rounds in a BigFloat of a few bits)
    x = T.(setprecision(make_nodes, BigFloat, p0))
    w = _interpolatory_weights(T, make_nodes, p0)
    all(isfinite, w) || throw(overflow())
    return x, w
end

# The n from which every rule has max|wᵢ| > floatmax(T) (see the file header). Below it, and for
# other types, the weights are checked after they are computed.
function _newton_cotes_overflow(::Type{T}, closed::Bool) where {T}
    T === Float16 && return closed ? 35 : 27
    T === Float32 && return closed ? 155 : 143
    T === Float64 && return closed ? 1059 : 1047
    return typemax(Int)
end
