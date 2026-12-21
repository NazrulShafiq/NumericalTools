using NumericalTools
using LinearAlgebra
using Test

const NT = NumericalTools

# Every node distribution with the exactness degree that the table in quadrature.jl states, written
# out here independently so that a wrong `degree` field is caught, plus the smallest n it accepts,
# whether it is symmetric, which endpoints it includes, and whether its weights are all positive
# (a theorem for the Gauss and Chebyshev rules; Newton–Cotes weights turn negative).
const FAMILIES = [
    (name = :legendre,          nmin = 1, degree = n -> 2n - 1,           symmetric = true,  ends = (false, false), positive = true),
    (name = :lobatto,           nmin = 2, degree = n -> 2n - 3,           symmetric = true,  ends = (true, true),   positive = true),
    (name = :radau,             nmin = 1, degree = n -> 2n - 2,           symmetric = false, ends = (true, false),  positive = true),
    (name = :chebyshev,         nmin = 1, degree = n -> n - 1 + isodd(n), symmetric = true,  ends = (false, false), positive = true),
    (name = :chebyshev_extrema, nmin = 2, degree = n -> n - 1 + isodd(n), symmetric = true,  ends = (true, true),   positive = true),
    (name = :chebyshev2,        nmin = 1, degree = n -> n - 1 + isodd(n), symmetric = true,  ends = (false, false), positive = true),
    (name = :uniform,           nmin = 2, degree = n -> n - 1 + isodd(n), symmetric = true,  ends = (true, true),   positive = false),
    (name = :uniform_open,      nmin = 1, degree = n -> n - 1 + isodd(n), symmetric = true,  ends = (false, false), positive = false),
]
const NS = (1, 2, 3, 4, 7, 8, 20)
cases(ns) = [(f, n) for f in FAMILIES for n in ns if n >= f.nmin]

# Distance of x from the correctly rounded value of xe, in ulps of that value: 0 when x is correctly
# rounded, 1 for a neighbor. A node that should be 0 must be exactly 0 (eps(0.0) is tiny).
ulps(x::AbstractFloat, xe) = (r = typeof(x)(xe); Float64(abs(x - r) / eps(r)))
maxulps(x, xe) = maximum(i -> ulps(x[i], xe[i]), eachindex(x, xe))
maxrel(x, xe) = maximum(i -> Float64(abs(x[i] - xe[i]) / abs(xe[i])), eachindex(x, xe))

# Every family computes its nodes and weights correctly rounded to T (to within about n·eps² of a
# rounding tie, where the neighbor can come out). So rules are checked to within 1 ulp of the
# correctly rounded values: that admits the neighbor after a near-tie and nothing else. The contract
# asks less (nodes ~1 ulp, weights a few ulp to n = 100 and 1e-14 relative to n = 10⁴); the tighter
# bound guards the correct rounding the implementation now achieves.
const ULPS = 1

# Error of the rule on xᵏ against the exact moment, relative to Σ|wᵢ xᵢᵏ|. That is the scale of the
# rounding error of the sum (so ill-conditioned Newton–Cotes sums are judged fairly), and it keeps
# the odd moments on [-1, 1], whose integral is 0, testable.
function moment_error(q, k)
    a, b = big.(q.interval)
    exact = (b^(k + 1) - a^(k + 1)) / (k + 1)
    e = abs(integrate(x -> x^k, q) - exact)
    return iszero(e) ? 0.0 : Float64(e / sum(abs, q.weights .* q.nodes .^ k))   # 0/0 at a lone node 0
end

# Pₙ(x) and Pₙ'(x) by the three-term recurrence, and the Gauss–Legendre node near x0 with its weight
# 2/((1 − x²)Pₙ'(x)²) by Newton's method: an independent reference, run in BigFloat, where the
# cancellation in 1 − x² that troubles Float64 costs nothing.
function legendre_and_derivative(n, x)
    p0, p1 = one(x), x
    for k in 1:n-1
        p0, p1 = p1, ((2k + 1) * x * p1 - k * p0) / (k + 1)
    end
    return p1, n * (x * p1 - p0) / (x^2 - 1)
end
function gl_node_weight_big(n, x0)
    x = BigFloat(x0)
    for _ in 1:6                              # quadratic from a Float64-accurate start: 3 steps reach 256 bits
        p, dp = legendre_and_derivative(n, x)
        x -= p / dp
    end
    _, dp = legendre_and_derivative(n, x)
    return x, 2 / ((1 - x^2) * dp^2)
end

# The Gauss–Legendre rules for n ≤ 5 in closed form (they reproduce A&S table 25.4), on [-1, 1] at the
# current precision.
function gl_closed_form(n)
    s = sqrt
    n == 1 && return BigFloat[0], BigFloat[2]
    n == 2 && return [-1 / s(big(3)), 1 / s(big(3))], BigFloat[1, 1]
    n == 3 && return [-s(big(3) / 5), 0, s(big(3) / 5)], [big(5) / 9, big(8) / 9, big(5) / 9]
    if n == 4
        o, i = s((3 + 2s(big(6) / 5)) / 7), s((3 - 2s(big(6) / 5)) / 7)
        wo, wi = (18 - s(big(30))) / 36, (18 + s(big(30))) / 36
        return [-o, -i, i, o], [wo, wi, wi, wo]
    end
    o, i = s(5 + 2s(big(10) / 7)) / 3, s(5 - 2s(big(10) / 7)) / 3
    wo, wi = (322 - 13s(big(70))) / 900, (322 + 13s(big(70))) / 900
    return [-o, -i, 0, i, o], [wo, wi, big(128) / 225, wi, wo]
end

same_rule(p, q) = p.nodes == q.nodes && p.weights == q.weights && p.family === q.family &&
                  p.degree == q.degree && p.interval == q.interval

@testset "quadrature" begin

    @testset "exact to the stated degree and not beyond: $(f.name), n = $n" for (f, n) in cases(NS)
        setprecision(BigFloat, 256) do
            for interval in ((-1, 1), (2, 5))
                q = quadrature_rule(n; nodes = f.name, interval)
                qb = quadrature_rule(n; nodes = f.name, interval = big.(interval))
                d = f.degree(n)
                @test q.degree == qb.degree == d
                # Exact to rounding: (n + k)·eps bounds the rounding of the n-term sum and of xᵏ (a node
                # rounded, or mapped to (2, 5), by an ulp or so moves xᵏ by k ulp); 4× that leaves room for
                # weights a few ulp off. Measured: at most 0.3 (n + k)·eps in both types.
                @test maximum(k -> moment_error(qb, k) / ((n + k) * eps(BigFloat)), 0:d) <= 4
                @test maximum(k -> moment_error(q, k) / ((n + k) * eps(Float64)), 0:d) <= 4
                # Sharp: xᵈ⁺¹ is missed by at least 4e-32 relative (Gauss–Legendre, n = 20 on (2, 5)),
                # against BigFloat rounding of ~1e-75, so a degree claimed too low is caught as well.
                @test moment_error(qb, d + 1) > 1e-50
            end
        end
    end

    @testset "reference values" begin
        setprecision(BigFloat, 256) do
            # Gauss–Legendre, n = 1..5 (A&S 25.4.29), and the other closed forms below: within ULPS of
            # the correctly rounded values. (The first draft's n = 3 weights, 0.5555555555555559 for 5/9,
            # were 3 ulp off.)
            @testset "Gauss–Legendre n = $n" for n in 1:5
                xe, we = gl_closed_form(n)
                q = gauss_legendre(n)
                @test maxulps(q.nodes, xe) <= ULPS
                @test maxulps(q.weights, we) <= ULPS
                isodd(n) && @test q.nodes[(n + 1) ÷ 2] == 0
            end
            @testset "Gauss–Lobatto n = 3, 4, 5 (A&S 25.4.32)" begin
                q = quadrature_rule(3; nodes = :lobatto)
                @test q.nodes == [-1, 0, 1]
                @test maxulps(q.weights, [big(1) / 3, big(4) / 3, big(1) / 3]) <= ULPS
                q = quadrature_rule(4; nodes = :lobatto)
                r = 1 / sqrt(big(5))
                @test maxulps(q.nodes, [-1, -r, r, 1]) <= ULPS
                @test maxulps(q.weights, [big(1) / 6, big(5) / 6, big(5) / 6, big(1) / 6]) <= ULPS
                q = quadrature_rule(5; nodes = :lobatto)
                r = sqrt(big(3) / 7)
                @test maxulps(q.nodes, [-1, -r, 0, r, 1]) <= ULPS
                @test maxulps(q.weights, [big(1) / 10, big(49) / 90, big(32) / 45, big(49) / 90, big(1) / 10]) <= ULPS
            end
            @testset "Gauss–Radau n = 1, 2, 3 (A&S 25.4.31)" begin
                @test quadrature_rule(1; nodes = :radau).nodes == [-1] && quadrature_rule(1; nodes = :radau).weights == [2]
                q = quadrature_rule(2; nodes = :radau)
                @test q.nodes[1] == -1 && ulps(q.nodes[2], big(1) / 3) <= ULPS
                @test maxulps(q.weights, [big(1) / 2, big(3) / 2]) <= ULPS
                q = quadrature_rule(3; nodes = :radau)
                r = sqrt(big(6))
                @test maxulps(q.nodes, [-1, (1 - r) / 5, (1 + r) / 5]) <= ULPS
                @test maxulps(q.weights, [big(2) / 9, (16 + r) / 18, (16 - r) / 18]) <= ULPS
            end
            @testset "Newton–Cotes: trapezoid, Simpson, 3/8, Boole" begin
                # The weights are documented as correctly rounded, and T(p)/T(q) is the correctly
                # rounded p/q, so these hold bitwise. On (0, 2) the map scales by 1 and shifts by 1.
                @test quadrature_rule(2; nodes = :uniform).weights == [1, 1]
                @test quadrature_rule(3; nodes = :uniform).weights == [1, 4, 1] ./ 3
                @test quadrature_rule(4; nodes = :uniform).weights == [1, 3, 3, 1] ./ 4
                q = quadrature_rule(5; nodes = :uniform)
                @test q.nodes == [-1, -0.5, 0, 0.5, 1]
                @test q.weights == [7, 32, 12, 32, 7] ./ 45
                q = quadrature_rule(3; nodes = :uniform, interval = (0, 2))
                @test q.nodes == [0, 1, 2] && q.weights == [1, 4, 1] ./ 3
                q = quadrature_rule(2; nodes = :uniform, interval = (2, 5))
                @test q.nodes == [2, 5] && q.weights == [1.5, 1.5]
                @test quadrature_rule(2; nodes = :uniform_open).nodes == [-1, 1] ./ 3
                @test quadrature_rule(3; nodes = :uniform_open).weights == [4, -2, 4] ./ 3   # Milne
            end
            @testset "midpoint rule" begin
                for nodes in (:uniform_open, :chebyshev, :chebyshev2, :legendre)
                    q = quadrature_rule(1; nodes, interval = (2, 5))
                    @test q.nodes == [3.5] && q.weights == [3.0]
                end
            end
            @testset "Clenshaw–Curtis n = 3, 5 and Fejér n = 2, 3" begin
                q = quadrature_rule(3; nodes = :chebyshev_extrema)
                @test q.nodes == [-1, 0, 1]
                @test maxulps(q.weights, [big(1) / 3, big(4) / 3, big(1) / 3]) <= ULPS
                q = quadrature_rule(5; nodes = :chebyshev_extrema)
                r = 1 / sqrt(big(2))
                @test maxulps(q.nodes, [-1, -r, 0, r, 1]) <= ULPS
                @test maxulps(q.weights, [big(1) / 15, big(8) / 15, big(4) / 5, big(8) / 15, big(1) / 15]) <= ULPS
                q = quadrature_rule(2; nodes = :chebyshev)
                @test maxulps(q.nodes, [-r, r]) <= ULPS && q.weights == [1, 1]
                q = quadrature_rule(3; nodes = :chebyshev)
                h = sqrt(big(3)) / 2
                @test maxulps(q.nodes, [-h, 0, h]) <= ULPS
                @test maxulps(q.weights, [big(4) / 9, big(10) / 9, big(4) / 9]) <= ULPS
                q = quadrature_rule(3; nodes = :chebyshev2)
                @test maxulps(q.nodes, [-r, 0, r]) <= ULPS
                @test maxulps(q.weights, fill(big(2) / 3, 3)) <= ULPS
            end
        end
    end

    @testset "structure: $(f.name), n = $n" for (f, n) in cases((NS..., 51, 100))
        f.name in (:uniform, :uniform_open) && n > 20 && continue    # numerically useless there
        # on [-1, 1] the map to the interval is the identity, so symmetry must survive bitwise
        q = quadrature_rule(n; nodes = f.name)
        x, w = q.nodes, q.weights
        @test length(q) == n && q.family === f.name && q.interval === (-1.0, 1.0)
        @test all(>(0), diff(x))                                     # strictly ascending
        @test -1 <= x[1] && x[end] <= 1
        @test (x[1] == -1, x[end] == 1) == f.ends
        if f.symmetric
            @test x == -reverse(x) && w == reverse(w)
            isodd(n) && @test x[(n + 1) ÷ 2] == 0
        end
        f.positive && @test all(>(0), w)
        # On (0.1, 0.7) the affine map gives mid − half ≠ 0.1 in Float64, so the endpoints are exact only
        # if they are set, not mapped. Nodes stay strictly inside for the open rules, and the weights
        # sum to b − a to the rounding of an n-term sum.
        a, b = 0.1, 0.7
        q = quadrature_rule(n; nodes = f.name, interval = (a, b))
        x, w = q.nodes, q.weights
        @test q.interval === (a, b)
        @test all(>(0), diff(x)) && a <= x[1] && x[end] <= b
        @test (x[1] === a, x[end] === b) == f.ends
        @test abs(sum(w) - (b - a)) <= 2n * eps() * sum(abs, w)
    end

    @testset "precision" begin
        @testset "element types" begin
            @test quadrature_rule(4) isa QuadratureRule{Float64}
            @test quadrature_rule(4; T = Float32) isa QuadratureRule{Float32}
            @test quadrature_rule(4; interval = (0f0, 1f0)) isa QuadratureRule{Float32}
            @test quadrature_rule(4; interval = (0, big(1))) isa QuadratureRule{BigFloat}
            @test quadrature_rule(4; interval = (0.0, 1.0), T = BigFloat) isa QuadratureRule{BigFloat}
            @test quadrature_rule(4; interval = (big(0), big(1)), T = Float64) isa QuadratureRule{Float64}
            @test quadrature_rule(4; interval = (0, 1 // 2)).interval === (0.0, 0.5)
            @test integrate(exp, quadrature_rule(4; T = Float32)) isa Float32
            @test integrate(exp, quadrature_rule(4; T = BigFloat)) isa BigFloat
        end

        # Every family in Float16, Float32 and Float64 against the BigFloat rule (256 bits) rounded to T
        @testset "$T $(f.name), n = $n" for T in (Float16, Float32, Float64), (f, n) in cases((3, 8, 20, 100))
            (f.name in (:uniform, :uniform_open) || T === Float16) && n > 20 && continue
            setprecision(BigFloat, 256) do
                q = quadrature_rule(n; nodes = f.name, T)
                qb = quadrature_rule(n; nodes = f.name, T = BigFloat)
                @test maxulps(q.nodes, qb.nodes) <= ULPS
                @test maxulps(q.weights, qb.weights) <= ULPS
            end
        end

        # Float64 Gauss–Legendre at n = 100 and 1000 against the BigFloat rule at 256 bits, itself
        # checked against an independent Newton solve at a few nodes, the extreme ones included (where
        # 1 − x² cancels). The first draft was 476 ulp (7e-14) off in the weights at n = 100 and
        # 3000 ulp (4e-13) at n = 1000; now all are within ULPS, i.e. ≤ 1.5 eps relative.
        @testset "Gauss–Legendre n = $n against BigFloat" for n in (100, 1000)
            setprecision(BigFloat, 256) do
                xb, wb = NT._gauss_legendre(BigFloat, n)
                for i in (1, 2, n ÷ 4, n ÷ 2, n)
                    x, w = gl_node_weight_big(n, xb[i])
                    @test abs(x - xb[i]) < 1e-70 && abs(w - wb[i]) < 1e-70 * w
                end
                q = gauss_legendre(n)
                @test maxulps(q.nodes, xb) <= ULPS
                @test maxulps(q.weights, wb) <= ULPS
            end
        end
        # n = 10⁴ (BigFloat for the whole rule would take minutes): spot checks at the end, near the end
        # and in the middle, against the independent Newton solve. The contract asks 1e-14 relative
        # here; the rule is correctly rounded, as at small n.
        @testset "Gauss–Legendre n = 10⁴, spot checks" begin
            n = 10_000
            q = gauss_legendre(n)
            setprecision(BigFloat, 256) do
                for i in (1, 2, 10, 2500, 5000)
                    x, w = gl_node_weight_big(n, q.nodes[i])
                    @test ulps(q.nodes[i], x) <= ULPS
                    @test ulps(q.weights[i], w) <= ULPS
                end
            end
        end

        # BigFloat rules follow the current precision (not 256 bits, not Float64 constants)
        @testset "BigFloat at 512 bits" begin
            setprecision(BigFloat, 512) do
                q = gauss_legendre(5; interval = (big(-1), big(1)))
                xe, we = gl_closed_form(5)
                @test precision(q.nodes[1]) == 512
                @test maximum(abs, q.nodes - xe) <= 8eps(BigFloat)
                @test maximum(abs, q.weights - we) <= 8eps(BigFloat)
                # the 50-node Gauss error on exp is ~3e-188, far below eps = 7e-155; the sum's
                # rounding is a few eps
                q = gauss_legendre(50; T = BigFloat)
                @test abs(integrate(exp, q) - (exp(big(1)) - exp(big(-1)))) <= 50eps(BigFloat)
            end
        end
    end

    @testset "accuracy on integrands" begin
        Iexp = exp(1) - exp(-1)
        # Gauss error on exp: ∫ − Q = cₙ e^ξ for some ξ in (−1, 1), cₙ = 2²ⁿ⁺¹(n!)⁴/((2n + 1)((2n)!)³)
        # (A&S 25.4.29). Its size pins down the rule well beyond an exactness check. Up to n = 6, where
        # the error (1.6e-12) is still far above rounding.
        for n in 2:6
            c = Float64(big(2)^(2n + 1) * factorial(big(n))^4 / ((2n + 1) * factorial(big(2n))^3))
            E = Iexp - integrate(exp, gauss_legendre(n))
            @test c / ℯ < E < c * ℯ
        end
        # By n = 20 every rule but Newton–Cotes has reached rounding level on exp (GL by n = 8, CC by 12).
        for nodes in (:legendre, :chebyshev_extrema, :lobatto, :radau, :chebyshev, :chebyshev2)
            @test abs(integrate(exp, quadrature_rule(20; nodes)) - Iexp) <= 1e-14 * Iexp
        end

        # Runge 1/(1 + 25x²): its poles ±i/5 lie on the Bernstein ellipse of parameter
        # ρ = 1/5 + √(1 + 1/25) ≈ 1.22, so the Gauss error falls like ρ^(−2n) (Trefethen, ATAP ch. 19):
        # the observed rate per node between successive doublings must match 2 log ρ to within 10%.
        # Clenshaw–Curtis is guaranteed ρ^(−n) and in practice also tracks ρ^(−2n) at these n
        # (Trefethen 2008, SIAM Rev. 50:67); require the guaranteed rate. Both reach rounding by n = 128.
        runge(x) = 1 / (1 + 25x^2)
        Ir = 2 / 5 * atan(5.0)
        logρ = log(1 / 5 + sqrt(1 + 1 / 25))
        ns = (8, 16, 32, 64)
        for (nodes, lo, hi) in ((:legendre, 0.9 * 2logρ, 1.1 * 2logρ), (:chebyshev_extrema, logρ, Inf))
            err = [abs(integrate(runge, quadrature_rule(n; nodes)) - Ir) for n in ns]
            rate = [log(err[i] / err[i+1]) / (ns[i+1] - ns[i]) for i in 1:length(ns)-1]
            @test all(r -> lo <= r <= hi, rate)
            @test abs(integrate(runge, quadrature_rule(128; nodes)) - Ir) <= 1e-14 * Ir
        end

        # arrays are integrated componentwise
        q = gauss_legendre(12; interval = (0, 2))
        v = integrate(x -> [1, x, x^2, exp(x)], q)
        @test v isa Vector{Float64}
        @test v ≈ [2, 2, 8 / 3, exp(2) - 1] rtol = 1e-14
        @test integrate(x -> [x 1; x^3 0], q) ≈ [2 2; 4 0] rtol = 1e-14

        # the convenience form builds exactly the rule it documents
        @test integrate(cos, 0, π / 2, 12) == integrate(cos, quadrature_rule(12; interval = (0, π / 2)))
        @test integrate(cos, 0, π / 2, 13; nodes = :chebyshev_extrema) ==
              integrate(cos, quadrature_rule(13; nodes = :chebyshev_extrema, interval = (0, π / 2)))
        @test integrate(cos, 0, π / 2, 12) ≈ 1 rtol = 1e-15
        # limits in either order, or equal, as parameter-dependent limits produce
        @test integrate(cos, π / 2, 0, 12) == -integrate(cos, 0, π / 2, 12)
        @test integrate(cos, 1, 1, 12) === 0.0
        @test integrate(x -> [x, 1], 2f0, 2f0, 5) == Float32[0, 0]
        @test integrate(x -> -log(x), 0, 0, 5) === 0.0                  # f(a) = Inf still gives zero
        # the type follows the limits, for a == b too: that of one(T) * f(T(a))
        @test integrate(exp, big(0), big(1), 5) isa BigFloat
        @test integrate(exp, 0f0, 1f0, 5) isa Float32
        @test integrate(x -> [x, 1], 2f0, 2f0, 5) isa Vector{Float32}
        @test integrate(x -> 1, 1, 1, 5) === 0.0
        @test integrate(x -> 1, big(1), big(1), 5) isa BigFloat
        @test integrate((x::Float64) -> 1.0, 1, 1, 5) === 0.0          # f is called at T(a), not a
        # equal limits still check n and nodes, and limits equal only after rounding to T are an error
        @test_throws ArgumentError integrate(cos, 1, 1, 0)
        @test_throws ArgumentError integrate(cos, 1, 1, 5; nodes = :hermite)
        @test_throws ArgumentError integrate(cos, 1, 1, 1; nodes = :lobatto)
        for alias in (:gauss_lobatto, :clenshaw_curtis, :newton_cotes)          # n ≥ 2 checked for aliases too
            @test_throws ArgumentError integrate(cos, 1, 1, 1; nodes = alias)
        end
        @test_throws "distinct but equal" integrate(x -> 1.0, 2^53, 2^53 + 1, 5)
        @test_throws "distinct but equal" integrate(x -> 1.0, 2^53 + 1, 2^53, 5)
        @test_throws "distinct but equal" integrate(x -> 1.0, 1 // 3, 1 / 3, 5)
        @test_throws "(0, -Inf)" integrate(exp, 0, -Inf, 5)            # the limits as given
    end

    @testset "custom nodes" begin
        # Interpolatory weights at the Gauss–Legendre nodes are the Gauss weights. In BigFloat that holds
        # to rounding; in Float64 the nodes are rounded, which moves the exact interpolatory weights by
        # ~2e-15 at n = 10 (measured); 1e-14 leaves room, and an algebra error would be far larger.
        setprecision(BigFloat, 256) do
            g = gauss_legendre(20; T = BigFloat)
            c = quadrature_rule(g.nodes)
            @test c isa QuadratureRule{BigFloat}
            @test maxrel(c.weights, g.weights) < 1e-70
            g = gauss_legendre(20; interval = (big(2), big(5)))
            @test maxrel(quadrature_rule(g.nodes; interval = (2, 5)).weights, g.weights) < 1e-70
        end
        g = gauss_legendre(10)
        c = quadrature_rule(g.nodes)
        @test c.nodes == g.nodes
        @test c.weights ≈ g.weights rtol = 1e-14
        @test c.family === :custom && c.degree == 9

        # The weights are documented as the exact weights of the given nodes, correctly rounded: the
        # same as the weights of those nodes computed in BigFloat and rounded.
        x = [-0.95, -0.6, -0.1, 0.2, 0.55, 0.9, 1.0]
        @test quadrature_rule(x).weights == Float64.(quadrature_rule(big.(x)).weights)
        # symmetric custom nodes get bitwise symmetric weights
        s = [-0.9, -0.3, 0.0, 0.3, 0.9]
        w = quadrature_rule(s).weights
        @test w == reverse(w)
        # integer nodes promote; Simpson's rule on (0, 2)
        q = quadrature_rule([0, 1, 2]; interval = (0, 2))
        @test q isa QuadratureRule{Float64} && q.weights == [1, 4, 1] ./ 3

        # unsorted input: sorted output with each weight still attached to its own node, input untouched
        u = [0.9, -0.5, 0.1, -1.0, 0.4]
        u0 = copy(u)
        q = quadrature_rule(u)
        @test u == u0
        @test q.nodes == sort(u)
        @test q.weights == quadrature_rule(sort(u)).weights
        @test maximum(k -> moment_error(q, k) / ((5 + k) * eps()), 0:4) <= 4
        q = quadrature_rule([4.5, 2.0, 3.0]; interval = (2, 5))
        @test q.nodes == [2.0, 3.0, 4.5]
        @test maximum(k -> moment_error(q, k) / ((3 + k) * eps()), 0:2) <= 4
        # Nodes at both endpoints of intervals where (x − mid)/half is not exact in Float64. That map
        # put a or b an ulp outside [-1, 1] on each of these (and on 44% of random intervals), so the
        # call threw. The nodes must be kept as given and the rule exact to degree n − 1.
        @testset "both endpoints, ($a, $b)" for (a, b) in ((0.1, 0.3), (1 / 3, 2 / 3), (-0.3, 0.9), (1e-3, 1.0), (0.15, 0.25))
            x = collect(range(a, b; length = 5))
            q = quadrature_rule(x; interval = (a, b))
            @test q.nodes == x && (q.nodes[1], q.nodes[end]) === (a, b)
            @test maximum(k -> moment_error(q, k) / ((5 + k) * eps()), 0:4) <= 4
        end

        # Distinct nodes closer than 2^-256·(b − a): the map's t's coincided at the starting precision,
        # and the weights failed with "nodes must be distinct"
        for x in ([0.0, 1e-80, 1.0], [1e-80, 2e-80, 0.5, 1.0], [0.0, 1e-300, 1.0])
            q = quadrature_rule(x; interval = (0, 1))
            @test q.nodes == x && all(isfinite, q.weights)
            @test maximum(k -> moment_error(q, k) / ((length(x) + k) * eps()), 0:length(x)-1) <= 4
        end
        # node gaps beyond floatmax and a subnormal interval: the starting precision is found without
        # overflow (these threw DomainError)
        @test quadrature_rule([-1e308, 1e308]; interval = (-1e308, 1e308)).weights == [1e308, 1e308]
        @test quadrature_rule(Float16[-4e4, 4e4]; interval = (Float16(-4e4), Float16(4e4))).weights == Float16[4e4, 4e4]
        @test quadrature_rule([5e-324]; interval = (0.0, 5e-324)).weights == [5e-324]
        # weights are scaled before the one rounding to T: correctly rounded on (a, b), and the 33
        # Float16 nodes k/64 on (0, 1/2), whose weights fit in Float16 there (max 49156) but not on
        # [-1, 1], are accepted
        y = [2.1, 2.5, 3.3, 4.0, 4.9]
        @test quadrature_rule(y; interval = (2, 5)).weights ==
              Float64.(quadrature_rule(big.(y); interval = (big(2), big(5))).weights)
        for (a, b) in ((0.1, 0.7), (-0.3, 0.9))                        # (b − a)/2 not exact in Float64
            y = collect(range(a, b; length = 5))
            @test quadrature_rule(y; interval = (a, b)).weights ==
                  Float64.(setprecision(() -> quadrature_rule(big.(y); interval = big.((a, b))).weights, BigFloat, 512))
        end
        # an exactly zero weight is 0, not 2^-512 rounding noise (the Lagrange polynomial of -0.5 is odd)
        @test quadrature_rule([-1.0, -0.5, 0.0, 1.0]).weights[2] == 0
        @test quadrature_rule([-3.0, -1.0, 3.0]; interval = (-3, 3)).weights == [0, 4.5, 1.5]
        x4 = [-1.0, -0.5, 0.0, 1.0]
        @test quadrature_rule(x4).weights == Float64.(quadrature_rule(big.(x4)).weights)
        h = quadrature_rule(Float16.((0:32) ./ 64); interval = (Float16(0), Float16(0.5)))
        @test all(isfinite, h.weights) && h.weights isa Vector{Float16}
        # BigFloat nodes are rounded to the current precision; a collision there says so
        setprecision(BigFloat, 256) do
            x512 = setprecision(() -> [big(1) / 3, big(1) / 2, big(1)], BigFloat, 512)
            @test all(z -> precision(z) == 256, quadrature_rule(x512; interval = (big(0), big(1))).nodes)
            x512 = setprecision(() -> [big(1) / 3, big(1) / 3 + big(2)^-400, big(1)], BigFloat, 512)
            @test_throws "once converted to BigFloat at 256 bits" quadrature_rule(x512; interval = (big(0), big(1)))
        end
        # nodes are checked after conversion to T: Float64(2//3) is the endpoint, not beyond it
        q = quadrature_rule([0, 1 // 3, 2 // 3]; interval = (0, 2 // 3))
        @test q.nodes == [0, 1 / 3, 2 / 3] && sum(q.weights) ≈ 2 / 3
        @test quadrature_rule(Real[0, π]; interval = (0, π)).weights ≈ [π / 2, π / 2]
        @test_throws "once converted to Float64" quadrature_rule(Rational{Int128}[1 // 3, 1 // 3 + 1 // Int128(10)^20, 1];
                                                                 interval = (0, 1))         # equal in Float64
        @test_throws ArgumentError quadrature_rule([0.0, 0.5, 0.0])        # duplicate
        @test_throws r"distinct$" quadrature_rule([0, 0, 1]; interval = (0, 1))   # never distinct: no "converted"
        @test_throws ArgumentError quadrature_rule([-0.0, 0.0, 0.5])       # equal, though not isequal
        @test_throws ArgumentError quadrature_rule([0.0, 1.5])             # outside [-1, 1]
        @test_throws ArgumentError quadrature_rule([1.0, 3.0]; interval = (2, 5))
        @test_throws ArgumentError quadrature_rule([0.0, NaN])
        @test_throws ArgumentError quadrature_rule(Float64[])
        @test_throws ArgumentError quadrature_rule([0.0, 0.5]; interval = (1, -1))
    end

    @testset "aliases" begin
        for (alias, name) in ((:gauss_legendre, :legendre), (:gauss_lobatto, :lobatto), (:gauss_radau, :radau),
                              (:fejer1, :chebyshev), (:clenshaw_curtis, :chebyshev_extrema),
                              (:fejer2, :chebyshev2), (:newton_cotes, :uniform))
            p = quadrature_rule(7; nodes = alias, interval = (2, 5))
            @test same_rule(p, quadrature_rule(7; nodes = name, interval = (2, 5)))
            @test p.family === name
        end
        for n in (1, 6, 25)
            @test same_rule(gauss_legendre(n), quadrature_rule(n))
            @test same_rule(gauss_legendre(n; interval = (2, 5), T = Float32),
                            quadrature_rule(n; nodes = :legendre, interval = (2, 5), T = Float32))
        end
    end

    @testset "argument errors" begin
        @test_throws ArgumentError quadrature_rule(0)
        @test_throws ArgumentError quadrature_rule(-3)
        @test_throws ArgumentError gauss_legendre(0)
        @test_throws ArgumentError quadrature_rule(1; nodes = :lobatto)
        @test_throws ArgumentError quadrature_rule(1; nodes = :gauss_lobatto)
        @test_throws ArgumentError quadrature_rule(1; nodes = :chebyshev_extrema)
        @test_throws ArgumentError quadrature_rule(1; nodes = :uniform)
        @test_throws ArgumentError quadrature_rule(5; nodes = :hermite)
        for interval in ((0, Inf), (-Inf, 0), (NaN, 1.0), (1, 0), (1, 1), (0, 1, 2))
            @test_throws ArgumentError quadrature_rule(5; interval)
        end
        # b − a or a + b overflows T: the map used to give ±Inf and NaN nodes, silently
        @testset "wide interval $interval, $T, $nodes" for (interval, T) in
                (((-1e308, 1e308), Float64), ((1e308, 1.7e308), Float64), ((-1.7e308, -1e308), Float64),
                 ((-4e4, 4e4), Float16), ((4e4, 6e4), Float16), ((3f38, 3.3f38), Float32)),
                nodes in (:legendre, :lobatto, :chebyshev_extrema)
            q = quadrature_rule(5; nodes, interval, T)
            @test all(isfinite, q.nodes) && all(isfinite, q.weights)
            @test issorted(q.nodes; lt = <=) && T(interval[1]) <= q.nodes[1] && q.nodes[end] <= T(interval[2])
        end
        @testset "wide custom and floatmax-wide" begin
            c = quadrature_rule([-1e308, 0.0, 1e308]; interval = (-1e308, 1e308))
            @test all(isfinite, c.weights) && c.weights ≈ [1, 4, 1] ./ 3 .* 1e308
            q = quadrature_rule(5; interval = (-floatmax() / 2, floatmax() / 2))     # b − a = floatmax
            @test all(isfinite, q.nodes) && all(isfinite, q.weights)
        end
        @test_throws ArgumentError integrate(exp, 0, Inf, 5)
        @test_throws ArgumentError integrate(exp, Inf, Inf, 5)
        @test_throws ArgumentError integrate(exp, NaN, 1, 5)
        # weights finite on [-1, 1] but not once scaled to (a, b), and custom weights beyond floatmax
        @test_throws ArgumentError quadrature_rule(31; nodes = :uniform, T = Float16, interval = (0, 8))
        @test_throws ArgumentError quadrature_rule(24; nodes = :uniform_open, T = Float16, interval = (0, 16))
        @test_throws ArgumentError quadrature_rule(collect(Float16, range(-1, 1; length = 40)))
        @test_throws ArgumentError quadrature_rule([1 - 2.0^-i for i in 1:52]; interval = (0, 1))
        # a QuadratureRule needs one weight per node: integrate indexes them together
        @test_throws ArgumentError QuadratureRule{Float64}(collect(range(0.0, 1.0; length = 20)), [1.0],
                                                           :custom, 0, (0.0, 1.0))
        @test_throws ArgumentError QuadratureRule(Float64[], Float64[], :custom, 0, (0.0, 1.0))
        @test QuadratureRule([0.0], [1.0], :custom, 0, (-0.5, 0.5)) isa QuadratureRule{Float64}
        @test_throws ArgumentError QuadratureRule([0.5], [1.0], :custom, 0, (1.0, 0.0))      # b < a
        @test_throws ArgumentError QuadratureRule([0.5], [1.0], :custom, 0, (0.0, Inf))
        @test_throws ArgumentError QuadratureRule([2.0], [1.0], :custom, 0, (0.0, 1.0))      # outside
        @test_throws ArgumentError QuadratureRule([0.5, 0.2], [1.0, 1.0], :custom, 1, (0.0, 1.0))  # unsorted
        @test_throws ArgumentError QuadratureRule([NaN], [1.0], :custom, 0, (0.0, 1.0))
        @test_throws ArgumentError QuadratureRule([1.0], [1.0], :custom, 0, (1.0, 1.0))      # a == b
        @test_throws ArgumentError QuadratureRule([0.5], [1.0], :custom, 0, (0.0, 1.0, 2.0)) # not a pair
        @test QuadratureRule([0.1], [1.0], :custom, 0, (0, 1 // 10)).interval === (0.0, 0.1)  # converted to T
        # a rule at a higher BigFloat precision rebuilds from its own fields, interval unrounded
        setprecision(BigFloat, 256) do
            for nodes in (:lobatto, :legendre), p in (300, 512)
                q = setprecision(() -> quadrature_rule(5; nodes, interval = (big(1) / 3, big(2) / 3)), BigFloat, p)
                r = QuadratureRule(q.nodes, q.weights, q.family, q.degree, q.interval)
                @test r.interval === q.interval || r.interval == q.interval && precision(r.interval[1]) == p
            end
        end
        # an interval whose half-width rounds to 0 has no rule; one a few ulp wide keeps ascending
        # nodes inside it (rounding of the map put nodes below a on (1, nextfloat(1)))
        @test_throws ArgumentError quadrature_rule(3; interval = (0.0, 5e-324))
        @testset "one-ulp interval, $nodes" for nodes in (:legendre, :lobatto, :chebyshev_extrema, :radau)
            q = quadrature_rule(5; nodes, interval = (1.0, nextfloat(1.0)))
            @test issorted(q.nodes) && all(z -> 1.0 <= z <= nextfloat(1.0), q.nodes)
        end
        z = nextfloat(BigFloat(0))                                     # BigFloat has no gradual underflow
        @test_throws ArgumentError quadrature_rule([z, nextfloat(z)]; interval = (z, nextfloat(z)))
        @test_throws "finite in Float16" integrate(x -> x, Float16(0), 70000, 3)
        # gauss_legendre is Gauss–Legendre only
        @test_throws MethodError gauss_legendre(5; nodes = :lobatto)
        # Low-precision BigFloat Gauss rules are built wider and rounded once: built directly, 16 bits
        # gave weights 80–147 ulp off at n = 300 and NaN nodes from n ≈ 540. Each must be the
        # 256-bit (or the correctly rounded Float64) rule, correctly rounded to the current precision.
        @testset "low-precision BigFloat, $nodes" for nodes in (:legendre, :lobatto, :radau)
            ref = setprecision(() -> quadrature_rule(300; nodes, T = BigFloat), BigFloat, 256)
            setprecision(BigFloat, 16) do
                q = quadrature_rule(300; nodes, T = BigFloat)
                @test all(z -> precision(z) == 16, q.nodes) && all(z -> precision(z) == 16, q.weights)
                @test issorted(q.nodes) && all(isfinite, q.weights)
                @test maxulps(q.nodes, ref.nodes) <= ULPS && maxulps(q.weights, ref.weights) <= ULPS
            end
        end
        @testset "8-bit BigFloat Gauss–Legendre, n = 1000" begin       # widening by only a few bits overflows here
            ref = gauss_legendre(1000)
            setprecision(BigFloat, 8) do
                q = gauss_legendre(1000; T = BigFloat)
                @test maxulps(q.nodes, ref.nodes) <= ULPS && maxulps(q.weights, ref.weights) <= ULPS
            end
        end
        @testset "3-bit BigFloat Newton–Cotes nodes" begin             # rounded once, not as T(2i − n − 1)/T(m)
            for closed in (true, false)
                n = 10
                m = closed ? n - 1 : n + 1
                exact = setprecision(() -> [BigFloat(2i - n - 1) / m for i in 1:n], BigFloat, 400)
                setprecision(BigFloat, 3) do
                    q = quadrature_rule(n; nodes = closed ? :uniform : :uniform_open, T = BigFloat)
                    @test q.nodes == BigFloat.(exact)
                end
            end
        end
        # Newton–Cotes weights that overflow T are an error, not Inf weights; Float16 overflows first
        @test all(isfinite, quadrature_rule(32; nodes = :uniform, T = Float16).weights)
        @test_throws ArgumentError quadrature_rule(33; nodes = :uniform, T = Float16)
        @test all(isfinite, quadrature_rule(24; nodes = :uniform_open, T = Float16).weights)
        @test_throws ArgumentError quadrature_rule(25; nodes = :uniform_open, T = Float16)
    end

    @testset "threads" begin
        # Custom-node, Newton–Cotes and BigFloat rules do their work under setprecision, which is
        # task-local from Julia 1.12 (the compat bound; a global before). Built from several threads at
        # once they must equal the serial rules (threads_quadrature.jl). On one thread the check could
        # not see a race, so it then runs in a child process with 4 threads.
        if Threads.nthreads() >= 2
            include(joinpath(@__DIR__, "threads_quadrature.jl"))
            @test all(threaded_rules_agree())
        else
            script = joinpath(@__DIR__, "threads_quadrature.jl")
            code = "include($(repr(script))); exit(all(threaded_rules_agree()) ? 0 : 1)"
            cmd = `$(Base.julia_cmd()) --threads=4 --startup-file=no --project=$(Base.active_project()) -e $code`
            @test success(pipeline(cmd; stdout, stderr))
        end
    end

    @testset "display" begin
        q = quadrature_rule(3; nodes = :chebyshev_extrema, interval = (2, 5))
        s = sprint(show, q)
        @test all(p -> occursin(p, s), ("QuadratureRule", "chebyshev_extrema", "n = 3", "degree = 3", "(2.0, 5.0)"))
        s = sprint(show, MIME"text/plain"(), q)
        @test occursin("3-node chebyshev_extrema rule", s) && occursin("nodes:", s) && occursin("weights:", s)
        @test occursin("QuadratureRule", sprint(show, quadrature_rule([0.1, 0.5])))
        @test occursin("BigFloat", sprint(show, MIME"text/plain"(), gauss_legendre(2; T = BigFloat)))
        @test occursin("custom", sprint(show, MIME"text/plain"(), quadrature_rule([0.1, 0.5])))
    end
end
