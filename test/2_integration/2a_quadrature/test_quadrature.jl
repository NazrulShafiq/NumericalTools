using NumericalTools
using ForwardDiff
using Test

# Every rule with n nodes: smallest n, highest degree it integrates exactly, whether a and b are nodes.
const QUAD_RULES = [
    (gauss_legendre,  1, n -> 2n - 1,           (false, false)),
    (gauss_lobatto,   2, n -> 2n - 3,           (true, true)),
    (gauss_radau,     1, n -> 2n - 2,           (true, false)),
    (clenshaw_curtis, 2, n -> n - 1 + isodd(n), (true, true)),
    (fejer1,          1, n -> n - 1 + isodd(n), (false, false)),
    (fejer2,          1, n -> n - 1 + isodd(n), (false, false)),
    (newton_cotes,    2, n -> n - 1 + isodd(n), (true, true)),
]

# The Gauss–Legendre node next to x0 and its weight in 256-bit arithmetic: an independent reference.
function gauss_node_big(n, x0)
    x, dP = big(x0), big(0.0)
    for _ in 1:7
        p0, p1 = big(1.0), x
        for k in 1:n-1
            p0, p1 = p1, ((2k + 1) * x * p1 - k * p0) / (k + 1)
        end
        dP = n * (x * p1 - p0) / (x^2 - 1)
        x -= p1 / dP
    end
    return x, 2 / ((1 - x^2) * dP^2)
end

@testset "quadrature" begin
    @testset "$rule, n = $n" for (rule, nmin, degree, ends) in QUAD_RULES, n in (1, 2, 3, 4, 7, 8, 20)
        n >= nmin || continue
        for (a, b) in ((-1, 1), (2, 5), (0.1, 0.7))
            x, w = rule(n, a, b)
            @test length(x) == length(w) == n
            @test issorted(x) && allunique(x) && a <= x[1] && x[end] <= b
            @test (x[1] == a, x[end] == b) == ends
            # exact to the stated degree: xᵏ against (bᵏ⁺¹ − aᵏ⁺¹)/(k + 1)
            for k in 0:degree(n)
                exact = Float64((big(b)^(k + 1) - big(a)^(k + 1)) / (k + 1))
                @test abs(sum(w .* x .^ k) - exact) <= 1e-14 * sum(abs.(w .* x .^ k))
                @test rule(t -> t^k, n, a, b) ≈ exact atol = 1e-14 * sum(abs.(w .* x .^ k))
            end
        end
        # and no further
        k = degree(n) + 1
        x, w = rule(n)
        n <= 8 && @test abs(sum(w .* x .^ k) - (iseven(k) ? 2 / (k + 1) : 0)) > 1e-10
    end

    @testset "known rules" begin
        @test all(gauss_legendre(2) .≈ ([-1, 1] ./ sqrt(3), [1, 1]))
        @test all(isapprox.(gauss_legendre(3), ([-sqrt(3 / 5), 0, sqrt(3 / 5)], [5, 8, 5] ./ 9); rtol = 1e-15))
        @test all(isapprox.(gauss_lobatto(4), ([-1, -1 / sqrt(5), 1 / sqrt(5), 1], [1, 5, 5, 1] ./ 6); rtol = 1e-15))
        @test all(isapprox.(gauss_radau(2), ([-1, 1 / 3], [1 / 2, 3 / 2]); rtol = 1e-15))
        @test all(isapprox.(clenshaw_curtis(3), ([-1, 0, 1], [1, 4, 1] ./ 3); rtol = 1e-15))
        @test all(isapprox.(fejer1(2), ([-1, 1] ./ sqrt(2), [1, 1]); rtol = 1e-15))
        @test all(isapprox.(fejer2(3), ([-1, 0, 1] ./ sqrt(2), [2, 2, 2] ./ 3); rtol = 1e-15))
        @test all(isapprox.(newton_cotes(5, 0, 4), (0:4, [7, 32, 12, 32, 7] .* 2 ./ 45); rtol = 1e-15))
        @test all(isapprox.(newton_cotes(3; endpoints = false), ([-1, 0, 1] ./ 2, [4, -2, 4] ./ 3); rtol = 1e-15))
        @test newton_cotes(x -> x^2, 3, 0, 3; endpoints = false) ≈ 9
    end

    @testset "Gauss–Legendre with many nodes, n = $n" for n in (50, 100, 1000)
        x, w = gauss_legendre(n)
        for i in (1, 2, n ÷ 4, n ÷ 2, n)
            xe, we = gauss_node_big(n, x[i])
            @test abs(x[i] - xe) < 3e-16
            @test abs(w[i] - we) < 1e-15 * n * we
        end
        @test x == -reverse(x) && w == reverse(w)
        @test sum(w) ≈ 2 rtol = 1e-14
    end

    @testset "positive weights and rounding error with many nodes: $rule" for (rule, _, _, _) in QUAD_RULES[1:6]
        for n in (33, 100, 501)
            x, w = rule(n, 0, 2)
            @test all(>(0), w) && issorted(x) && allunique(x)
            @test sum(w .* exp.(x)) ≈ exp(2) - 1 rtol = 2e-14
        end
    end

    @testset "limits that depend on parameters: $rule" for (rule, _, _, _) in QUAD_RULES
        @test rule(exp, 9, 1, 0) ≈ -rule(exp, 9, 0, 1) rtol = 1e-14
        @test rule(exp, 9, 1, 1) == 0
        # d/dθ ∫ from θ to θ² of exp = 2θ exp(θ²) − exp(θ)
        @test ForwardDiff.derivative(θ -> rule(exp, 13, θ, θ^2), 1.3) ≈ 2.6 * exp(1.69) - exp(1.3) rtol = 1e-7
    end

    @testset "functions that return arrays" begin
        @test gauss_legendre(x -> [1, x, exp(x)], 12, 0, 2) ≈ [2, 2, exp(2) - 1] rtol = 1e-14
    end

    @testset "custom nodes" begin
        for (rule, nmin, _, _) in QUAD_RULES, n in (3, 8, 15)          # the weights of every rule that is
            rule in (gauss_legendre, gauss_lobatto, gauss_radau) && n > 8 && continue
            x, w = rule(n, 2, 5)                                       # exact to degree n − 1
            @test custom_nodes(x, 2, 5)[2] ≈ w rtol = 1e-11
        end
        x = [0.9, 0.1, 0.4]                                            # any order, returned as given
        y, w = custom_nodes(x, 0, 1)
        @test y == x && w ≈ custom_nodes(sort(x), 0, 1)[2][[3, 1, 2]]
        @test custom_nodes(t -> t^2, x, 0, 1) ≈ 1 / 3
        @test custom_nodes([0, 1, 2], 0, 2)[2] ≈ [1, 4, 1] ./ 3
        @test custom_nodes([0.3])[2] == [2]
        @test custom_nodes(exp, clenshaw_curtis(101)[1], -1, 1) ≈ exp(1) - exp(-1) rtol = 1e-14
        @test_throws ArgumentError custom_nodes(Float64[])
        @test_throws ArgumentError custom_nodes([0.0, 0.5, 0.0])
        @test_throws ArgumentError custom_nodes([0.0, -0.0])
        @test_throws ArgumentError custom_nodes([0.0, 1.5])
        @test_throws ArgumentError custom_nodes([0.0, NaN])
        @test_throws ArgumentError custom_nodes([0.0, 0.5], 1, 1)
    end

    @testset "errors: $rule" for (rule, nmin, _, _) in QUAD_RULES
        @test_throws ArgumentError rule(nmin - 1)
        @test_throws ArgumentError rule(-3, 0, 1)
        @test_throws ArgumentError rule(5, 0, Inf)
        @test_throws ArgumentError rule(5, NaN, 1)
        @test_throws ArgumentError rule(exp, 0, 0, 1)
    end
    @test_throws ArgumentError newton_cotes(61)
end
