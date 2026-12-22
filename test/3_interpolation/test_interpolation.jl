using NumericalTools
using ForwardDiff
using LinearAlgebra
using Test

# A logit inclusive value, log(1 + Σⱼ exp(δⱼ + βⱼx)), with its first two derivatives: the smooth
# functions these grids are for. inclusive(δ, x) takes δ as an argument for the θ-derivative tests.
const INT_δ = [-2.0, -1.0, 0.0, 0.5, -3.0]
const INT_β = [2.5, -1.0, 1.5, 0.3, -2.0]
inclusive(δ, x) = log1p(sum(exp(δ[j] + INT_β[j] * x) for j in eachindex(δ)))
inclusive(x) = inclusive(INT_δ, x)
function inclusive_012(x)                                   # (f, f′, f″)
    e = [exp(INT_δ[j] + INT_β[j] * x) for j in eachindex(INT_δ)]
    p = e ./ (1 + sum(e))
    m = dot(p, INT_β)
    return log1p(sum(e)), m, dot(p, INT_β .^ 2) - m^2
end

const ALL_GRIDS = [("chebyshev", w -> ChebyshevGrid(w), inclusive, 1.5),
                   ("chebyshev, degree 5", w -> ChebyshevGrid(w; degree = 5), inclusive, 1.0),
                   ("chebyshev, degree 1", w -> ChebyshevGrid(w; degree = 1), inclusive, 0.1),
                   ("hermite, estimated", w -> HermiteGrid(w), inclusive, 0.25),
                   ("hermite, supplied", w -> HermiteGrid(w; derivatives = :supplied), inclusive_012, 0.5)]

@testset "interpolation" begin
    @testset "polynomials are reproduced, with their derivatives" begin
        # degree p for Chebyshev, 5 for Hermite with exact derivatives, 4 with estimated ones
        poly(c) = x -> evalpoly(x, c)
        d1(c) = Tuple(k * c[k+1] for k in 1:length(c)-1)
        for (grid, deg) in ((ChebyshevGrid(0.7; degree = 1, origin = 0.3), 1), (ChebyshevGrid(0.7; degree = 2), 2),
                            (ChebyshevGrid(1.3; degree = 7, origin = -0.2), 7), (ChebyshevGrid(2; degree = 12), 12),
                            (HermiteGrid(0.7; origin = 0.1), 4), (HermiteGrid(0.7; derivatives = :supplied), 5))
            c = Tuple((-1)^k * (1 + k / 3) / factorial(k) for k in 0:deg)
            c1 = d1(c)
            c2 = deg >= 2 ? d1(c1) : (0.0,)
            f = grid isa HermiteGrid && NumericalTools._per_node(grid) == 3 ?
                x -> (evalpoly(x, c), evalpoly(x, c1), evalpoly(x, c2)) : poly(c)
            S = interpolate(f, grid, (-2, 2))
            xs = range(-2, 2, length = 173)
            @test maximum(x -> abs(S(x) - evalpoly(x, c)), xs) < 1e-13
            @test maximum(x -> abs(derivative(S, x) - evalpoly(x, c1)), xs) < 1e-12
            @test maximum(x -> abs(derivative(S, x; order = 2) - evalpoly(x, c2)), xs) < 1e-10
        end
        # and not one degree higher
        S = interpolate(x -> x^5, HermiteGrid(0.7), (-2, 2))
        @test maximum(x -> abs(S(x) - x^5), range(-2, 2, length = 50)) > 1e-4
    end

    @testset "accuracy and convergence rates" begin
        xs = range(-6, 6, length = 2001)
        err(f, grid) = (S = interpolate(f, grid, xs); maximum(x -> abs(S(x) - inclusive(x)), xs))
        derr(f, grid) = (S = interpolate(f, grid, xs); maximum(x -> abs(derivative(S, x) - inclusive_012(x)[2]), xs))
        @test err(inclusive, ChebyshevGrid(1.5)) < 1e-10
        @test derr(inclusive, ChebyshevGrid(1.5)) < 5e-9
        @test err(inclusive, ChebyshevGrid(1.0; degree = 20)) < 2e-14        # no loss of digits at high degree
        # error ratio per halving of the width: 2^5 (estimated), 2^6 (supplied), 2^(p+1)
        @test 25 < err(inclusive, HermiteGrid(1 / 8)) / err(inclusive, HermiteGrid(1 / 16)) < 40
        sup(w) = HermiteGrid(w; derivatives = :supplied)
        @test 50 < err(inclusive_012, sup(1 / 8)) / err(inclusive_012, sup(1 / 16)) < 80
        @test err(inclusive_012, sup(1 / 4)) < err(inclusive, HermiteGrid(1 / 4)) / 100
        cheb4(w) = ChebyshevGrid(w; degree = 4)
        @test 22 < err(inclusive, cheb4(1 / 4)) / err(inclusive, cheb4(1 / 8)) < 42
    end

    @testset "$name: nodes, weights and derivatives" for (name, make, f, w) in ALL_GRIDS
        S = interpolate(f, make(w), (-3, 4))
        value(x) = first(f(x))
        z = interpolation_nodes(S)
        @test issorted(z) && allunique(z)
        @test z == interpolation_nodes(S.grid, (-3, 4))
        # through the nodes that lie in the computed cells
        inside = filter(x -> -3 <= x <= 4, z)
        @test maximum(x -> abs(S(x) - value(x)), inside) < 5e-15 * maximum(abs ∘ value, inside)
        for x in (-3, -2.99, 0.0, 0.123, 1.75, 4)
            r, wt = interpolation_weights(S, x)
            @test sum(wt .* S.values[r]) ≈ S(x) rtol = 1e-13
            @test value_and_derivative(S, x) == (S(x), derivative(S, x))
            r, wt = interpolation_weights(S, x; order = 1)
            @test sum(wt .* S.values[r]) ≈ derivative(S, x) atol = 1e-12
            r, wt = interpolation_weights(S, x; order = 2)
            @test sum(wt .* S.values[r]) ≈ derivative(S, x; order = 2) atol = 1e-10
            # the derivatives are those of the interpolant itself
            @test ForwardDiff.derivative(S, x) ≈ derivative(S, x) atol = 1e-12
            @test ForwardDiff.derivative(t -> derivative(S, t), x) ≈ derivative(S, x; order = 2) atol = 1e-11
        end
        # from values computed beforehand
        S2 = interpolate([f(x) for x in z], S.grid, (-3, 4))
        @test all(x -> S2(x) === S(x), range(-3, 4, length = 99))
        @test_throws ArgumentError extend!(S2, 9.0)
        @test_throws ArgumentError interpolation_error(S2)
        @test_throws DimensionMismatch interpolate([f(x) for x in z[2:end]], S.grid, (-3, 4))
    end

    @testset "$name: the window does not matter" for (name, make, f, w) in ALL_GRIDS
        grid = make(w)
        xs = range(-1, 1, length = 401)
        S = interpolate(f, grid, xs)
        wide = interpolate(f, grid, (-11, 7.3))
        @test all(x -> S(x) === wide(x) && derivative(S, x) === derivative(wide, x), xs)
        # extend! in steps gives the same table as one build, evaluating each node once
        calls = Ref(0)
        E = interpolate(x -> (calls[] += 1; f(x)), grid, xs)
        for q in (1.2, (-0.5, 0.5), -4.1, [-11, 7.3], 0.0)
            @test extend!(E, q) === E
        end
        @test E.values == wide.values
        @test all(x -> E(x) === wide(x), range(-11, 7.3, length = 500))
        @test calls[] == length(interpolation_nodes(E))
    end

    @testset "continuity across cells" begin
        # Hermite: C². Chebyshev: C⁰, with the derivative continuous up to its error.
        jump(S, x, order) = (v(t) = order == 0 ? S(t) : derivative(S, t; order); abs(v(x) - v(prevfloat(x))))
        for (grid, f) in ((HermiteGrid(0.5), inclusive), (HermiteGrid(0.5; derivatives = :supplied), inclusive_012))
            S = interpolate(f, grid, (-3, 3))
            @test all(x -> S(x) === first(f(x)), -3:0.5:3)
            @test all(jump(S, x, k) < (1e-14, 1e-13, 1e-12)[k+1] for x in -2.5:0.5:3, k in 0:2)
        end
        S = interpolate(inclusive, ChebyshevGrid(1.5), (-3, 3))
        @test all(jump(S, x, 0) < 1e-14 for x in -1.5:1.5:3)
        @test all(jump(S, x, 1) < 1e-8 for x in -1.5:1.5:3)
    end

    @testset "$name: Jacobian when the support moves with θ" for (name, make, f, w) in ALL_GRIDS[[1, 4]]
        # E[f(μ + σν; δ)] for ν ~ N(0,1), as a function of θ = (μ, σ, δ₁): the points move with (μ, σ)
        # and the function changes with δ₁.
        q = gauss_legendre(40; interval = (-6, 6))
        φ = q.weights .* exp.(-q.nodes .^ 2 ./ 2) ./ sqrt(2π)
        grid = make(w)
        δ(θ) = [θ[3]; INT_δ[2:end]]
        points(θ) = θ[1] .+ θ[2] .* q.nodes
        direct(θ) = dot(φ, inclusive.(Ref(δ(θ)), points(θ)))
        function interpolated(θ)
            xs = points(θ)
            S = interpolate(x -> inclusive(δ(θ), x), grid, xs)
            return dot(φ, S.(xs))
        end
        function analytic(θ)                                # both channels by hand
            xs = points(θ)
            S = interpolate(x -> inclusive(δ(θ), x), grid, xs)
            dδ = [exp(θ[3] + INT_β[1] * z - inclusive(δ(θ), z)) for z in interpolation_nodes(S)]
            node(x) = ((r, wt) = interpolation_weights(S, x); sum(wt .* dδ[r]))
            return [dot(φ, derivative.(Ref(S), xs)), dot(φ, derivative.(Ref(S), xs) .* q.nodes), dot(φ, node.(xs))]
        end
        tol = grid isa ChebyshevGrid ? 1e-10 : 1e-5
        for σ in (0.8, 1.5, 3.0)
            θ = [0.3, σ, -2.0]
            @test interpolated(θ) ≈ direct(θ) atol = tol
            ad = ForwardDiff.gradient(interpolated, θ)
            @test ad ≈ analytic(θ) atol = 1e-12
            @test ad ≈ ForwardDiff.gradient(direct, θ) atol = 10tol
            h = 1e-5
            fd = [(interpolated(θ + h * e) - interpolated(θ - h * e)) / 2h for e in eachcol(Matrix(1.0I, 3, 3))]
            @test ad ≈ fd atol = 2e-9
        end
    end

    @testset "in a least-squares estimation" begin
        # recover (μ, σ) of a random coefficient from moments computed without interpolation
        q = gauss_legendre(40; interval = (-6, 6))
        φ = q.weights .* exp.(-q.nodes .^ 2 ./ 2) ./ sqrt(2π)
        shifts = range(-2, 2, length = 8)
        truth = [0.4, 1.7]
        data = [dot(φ, inclusive.(s + truth[1] .+ truth[2] .* q.nodes)) for s in shifts]
        S = interpolate(inclusive, ChebyshevGrid(1.5), (-1, 1))     # one table for the whole search
        function resid!(r, θ)
            for (i, s) in enumerate(shifts)
                xs = s + θ[1] .+ θ[2] .* q.nodes
                extend!(S, xs)
                r[i] = dot(φ, S.(xs)) - data[i]
            end
            return r
        end
        res = levenberg_marquardt(resid!, [0.0, 0.5], length(shifts))
        @test res.converged
        @test res.minimizer ≈ truth atol = 1e-7
        # a start whose points need more cells than allowed is a failed start for TikTak, not a crash
        small = interpolate(inclusive, ChebyshevGrid(1.5; max_cells = 20), (-1, 1))
        obj(θ) = (xs = θ[1] .+ θ[2] .* q.nodes; extend!(small, xs); (dot(φ, small.(xs)) - data[4])^2)
        tt = tiktak(obj, identity, [0.0, 0.5], [1.0, 40.0]; n_sobol = 32, n_local = 2, polish = false)
        @test 0 < tt.n_legitimate < 32
    end

    @testset "vector-valued functions and other number types" begin
        f(x) = [inclusive(x), sin(x)]
        for grid in (ChebyshevGrid(1.5), HermiteGrid(0.25))
            S = interpolate(f, grid, (-2, 2))
            S1, S2 = interpolate(inclusive, grid, (-2, 2)), interpolate(sin, grid, (-2, 2))
            @test S(0.7) ≈ [S1(0.7), S2(0.7)]
            @test derivative(S, 0.7) ≈ [derivative(S1, 0.7), derivative(S2, 0.7)]
            extend!(S, 5)
            @test S(4.9) ≈ [extend!(S1, 5)(4.9), extend!(S2, 5)(4.9)]
            @test interpolation_error(S).error < 1e-4
        end
        S = interpolate(sin, ChebyshevGrid(0.5f0; degree = 8), (0, 2))
        @test S(1.0f0) isa Float32 && S(1.0f0) ≈ sin(1.0f0)
        S = interpolate(sin, ChebyshevGrid(big"0.5"; degree = 30), (0, 2))
        @test abs(S(big"1.1") - sin(big"1.1")) < 1e-50
        S = interpolate(x -> x > 0 ? 1 : 0, HermiteGrid(1), 3)         # integer values, one integer point
        @test S(3) === 1.0
    end

    @testset "accuracy checks" begin
        xs = (-6, 6)
        for (grid, f) in ((ChebyshevGrid(2.0), inclusive), (HermiteGrid(0.5), inclusive),
                          (HermiteGrid(0.5; derivatives = :supplied), inclusive_012))
            S = interpolate(f, grid, xs)
            e = interpolation_error(S)
            dense = maximum(x -> abs(S(x) - inclusive(x)), range(-6, 6, length = 20011))
            @test dense / 2 < e.error < 2dense
            @test abs(S(e.x) - inclusive(e.x)) == e.error
        end
        for w in (3.0, 2.0, 1.5)                                       # the free estimate is an upper bound here
            S = interpolate(inclusive, ChebyshevGrid(w), xs)
            e = interpolation_error(S).error
            @test e < chebyshev_tail(S) < 1e4 * e
        end
        kinked = interpolate(x -> abs(x - 0.7), ChebyshevGrid(1.0), (-3, 3))
        @test 0 < interpolation_error(kinked).x < 1                    # found in the cell with the kink
        @test abs(kinked(2.3) - 1.6) < 1e-14                           # the other cells are unaffected
        aligned = interpolate(x -> abs(x - 0.7), ChebyshevGrid(1.0; origin = 0.7), (-3, 3))
        @test interpolation_error(aligned).error < 1e-14
        @test isnan(interpolation_error(interpolate(x -> x > 1 ? NaN : x, ChebyshevGrid(1.0), (0, 3))).error)
    end

    @testset "errors" begin
        g = ChebyshevGrid(1.0; max_cells = 10)
        S = interpolate(sin, g, (0.5, 2.5))
        @test_throws ArgumentError S(3.5)                              # never an extrapolation
        @test_throws ArgumentError S(-0.01)
        @test_throws ArgumentError S(NaN)
        @test_throws ArgumentError derivative(S, 3.5)
        @test_throws ArgumentError derivative(S, 1.0; order = 3)
        @test_throws ArgumentError interpolation_weights(S, 3.5)
        # failures a trial step can cause are DomainErrors, and leave the table as it was
        before = copy(S.values)
        @test_throws DomainError extend!(S, 1e6)
        @test_throws DomainError extend!(S, NaN)
        @test_throws DomainError extend!(S, (0, Inf))
        @test_throws DomainError interpolate(sin, g, (0, 11))
        @test_throws DomainError interpolate(sin, g, [0.0, NaN, 1.0])
        @test_throws DomainError interpolate(sin, g, 1e300)
        @test S.values == before && S(1.0) ≈ sin(1.0)
        R = interpolate(x -> sqrt(x), g, (1, 2))
        @test_throws DomainError extend!(R, -1.5)                      # f itself fails
        @test R(1.5) ≈ sqrt(1.5) && extend!(R, 4.5)(4.5) ≈ sqrt(4.5)   # and the lock was released
        @test_throws ArgumentError interpolate(sin, g, Float64[])
        @test_throws ArgumentError interpolate(sin, HermiteGrid(1.0; derivatives = :supplied), (0, 1))
        @test_throws ArgumentError ChebyshevGrid(0.0)
        @test_throws ArgumentError ChebyshevGrid(Inf)
        @test_throws ArgumentError ChebyshevGrid(1.0; degree = 0)
        @test_throws ArgumentError ChebyshevGrid(1.0; max_cells = 0)
        @test_throws ArgumentError HermiteGrid(1.0; origin = NaN)
        @test_throws ArgumentError HermiteGrid(1.0; derivatives = :exact)
    end

    @testset "evaluation does not allocate" begin
        allocated(S, x) = (S(x); value_and_derivative(S, x); derivative(S, x; order = 2); extend!(S, (x, x));
                           @allocated((S(x), value_and_derivative(S, x), extend!(S, (x, x)))))
        for (name, make, f, w) in ALL_GRIDS
            S = interpolate(f, make(w), (-3, 3))
            allocated(S, 0.3)
            @test allocated(S, 0.3) == 0
        end
    end

    @testset "threads" begin
        if Threads.nthreads() >= 2
            include(joinpath(@__DIR__, "threads_interpolation.jl"))
            @test all(threaded_extension_agrees())
        else
            script = joinpath(@__DIR__, "threads_interpolation.jl")
            code = "include($(repr(script))); exit(all(threaded_extension_agrees()) ? 0 : 1)"
            cmd = `$(Base.julia_cmd()) --threads=4 --startup-file=no --project=$(Base.active_project()) -e $code`
            @test success(pipeline(cmd; stdout, stderr))
        end
    end

    @testset "display" begin
        s = sprint(show, interpolate(sin, ChebyshevGrid(1.5), (0, 3)))
        @test all(p -> occursin(p, s), ("ChebyshevGrid(1.5", "degree = 12", "3 cells", "37 values"))
        @test occursin("derivatives = :supplied", sprint(show, HermiteGrid(1.0; derivatives = :supplied)))
    end
end
