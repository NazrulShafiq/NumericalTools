using NumericalTools
using LinearAlgebra
using Random: Xoshiro
using Test

# MGH 2, Freudenstein–Roth: global minimum 0 at (5, 4); local minimum 48.98425 at (11.41, −0.8968),
# where LM from MGH's x₀ = (0.5, −2) converges.
fr!(r, x) = (r[1] = -13 + x[1] + ((5 - x[2]) * x[2] - 2) * x[2];
             r[2] = -29 + x[1] + ((x[2] + 1) * x[2] - 14) * x[2]; r)
const FR_BOX = ([-20.0, -20.0], [20.0, 20.0])
fr_tiktak(; kw...) = tiktak(sumsq_objective(fr!, 2), x -> levenberg_marquardt(fr!, x, 2), FR_BOX...; kw...)

# A crude local solver that knows nothing of TikTak: coordinate (compass) search, returning a
# NamedTuple without a `converged` field.
function compass(f, x0; h = 1.0, tol = 1e-10)
    x = copy(x0); fx = f(x)
    while h > tol
        moved = false
        for i in eachindex(x), s in (h, -h)
            y = copy(x); y[i] += s; fy = f(y)
            if fy < fx
                x, fx, moved = y, fy, true
                break
            end
        end
        moved || (h /= 2)
    end
    return (minimizer = x, minimum = fx)
end

@testset "tiktak" begin

    @testset "finds the global minimum where a single local search does not" begin
        lm = levenberg_marquardt(fr!, [0.5, -2.0], 2)
        @test lm.converged
        @test lm.resnorm ≈ 48.98425367924 rtol = 1e-8                     # the local minimum
        res = fr_tiktak(n_sobol = 100, n_local = 20)
        @test res.minimum < 1e-20
        @test res.minimizer ≈ [5.0, 4.0] atol = 1e-8
        @test res.searches[res.best].value == res.minimum
    end

    @testset "any local solver: minimizer, tuple, NamedTuple or LMResult" begin
        g(x) = sin(3x[1]) + 0.1x[1]^2                    # many local minima on [-10, 10]
        grid = minimum(g([t]) for t in -10:1e-5:10)
        res = tiktak(g, x -> compass(g, x), [-10.0], [10.0]; n_sobol = 64, n_local = 10)
        @test res.minimum ≈ grid atol = 1e-9
        @test all(s -> s.converged === missing, res.searches)
        quad(x) = sum(abs2, x .- [1.0, -2.0])
        q! = (r, x) -> (r .= x .- [1.0, -2.0]; r)
        solvers = (x -> compass(quad, x).minimizer,                         # the minimizer itself
                   x -> (compass(quad, x).minimizer, :anything),            # a tuple
                   x -> compass(quad, x),                                   # a NamedTuple
                   x -> levenberg_marquardt(q!, x, 2))                      # an LMResult
        for s in solvers
            r = tiktak(quad, s, [-5.0, -5.0], [5.0, 5.0]; n_sobol = 16, n_local = 3)
            @test r.minimizer ≈ [1.0, -2.0] atol = 1e-8
        end
        @test_throws ArgumentError tiktak(quad, x -> 42, [-5.0, -5.0], [5.0, 5.0]; n_sobol = 4, n_local = 1)
    end

    @testset "starts and blending follow the Fortran reference" begin
        # x0 is one search on top of n_local (Fortran: p_maxpoints = maxpoints + 1), and counts in k/K
        K = 13
        res = fr_tiktak(n_sobol = 50, n_local = 12, x0 = [0.5, -2.0], polish = false)
        S = sort(res.searches; by = s -> s.k)
        @test [s.k for s in S] == 1:K && length(res.searches) == K            # no polish search
        @test S[1].candidate == [0.5, -2.0] && S[1].start == [0.5, -2.0]     # x0 first, unblended
        @test S[1].theta == 0
        # the other candidates are legitimate Sobol points, best first
        v = [res.sobol_values[findfirst(==(s.candidate), res.sobol_points)] for s in S[2:end]]
        @test v == sort(res.sobol_values)[1:12]
        # θₖ = min(max(0.10, √(k/K)), 0.95), and start = θ·(best so far) + (1 − θ)·candidate
        for s in S[2:end]
            θ = min(max(0.10, sqrt(s.k / K)), 0.95)
            @test s.theta ≈ θ
            best = S[argmin([t.value for t in S[1:s.k-1]])].minimizer
            @test s.start ≈ θ .* best .+ (1 - θ) .* s.candidate
        end
    end

    @testset "configurable inputs" begin
        # K* and the blending schedule
        res = fr_tiktak(n_sobol = 40, n_local = 7, theta = (k, K) -> 0.0)
        @test count(s -> s.k > 0, res.searches) == 7
        @test all(s -> s.theta == 0 && s.start == s.candidate, filter(s -> s.k > 0, res.searches))
        res = fr_tiktak(n_sobol = 40, n_local = 8, theta_min = 0.3, theta_max = 0.6, theta_power = 1.0, polish = false)
        @test sort([s.theta for s in res.searches if s.k > 1]) ≈ sort([min(max(0.3, k / 8), 0.6) for k in 2:8])
        # lottery selection is reproducible for a given rng
        a = fr_tiktak(n_sobol = 60, n_local = 15, selection = :lottery, rng = Xoshiro(7))
        b = fr_tiktak(n_sobol = 60, n_local = 15, selection = :lottery, rng = Xoshiro(7))
        @test [s.start for s in a.searches] == [s.start for s in b.searches]
        # polish adds one search (k = 0) from the best minimum
        res = fr_tiktak(n_sobol = 40, n_local = 5)
        @test count(s -> s.k == 0, res.searches) == 1
        # call accounting: pre-test plus one evaluation per local minimizer
        @test res.objective_calls == length(res.sobol_values) + length(res.searches)
    end

    @testset "pre-test: legitimate points and the box" begin
        # undefined for x₁ < 0 (NaN) and for x₂ < −1 (DomainError from sqrt)
        f(x) = x[1] < 0 ? NaN : (x[1] - 1)^2 + sqrt(x[2] + 1)
        local_id = x -> x                                    # "local solver" that stays put
        res = tiktak(f, local_id, [-1.0, -2.0], [2.0, 2.0]; n_sobol = 200, n_legitimate = 25, n_local = 5)
        @test res.n_legitimate == 25                          # stopped as soon as 25 were legitimate
        @test count(isfinite, res.sobol_values) == 25 && length(res.sobol_values) > 25
        @test all(p -> all([-1.0, -2.0] .<= p .<= [2.0, 2.0]), res.sobol_points)
        res = tiktak(f, local_id, [-1.0, -2.0], [2.0, 2.0]; n_sobol = 100, max_objective = 0.5, n_local = 5)
        cand_vals = [res.sobol_values[findfirst(==(s.candidate), res.sobol_points)] for s in res.searches if s.k > 0]
        @test all(<=(0.5), cand_vals)                          # only legitimate candidates start searches
        @test_throws ArgumentError tiktak(x -> Inf, local_id, [0.0], [1.0]; n_sobol = 10)
    end

    @testset "parallel workers" begin
        res = fr_tiktak(n_sobol = 60, n_local = 20, nworkers = 2)
        @test count(s -> s.k > 0, res.searches) == 20
        @test sort([s.k for s in res.searches if s.k > 0]) == 1:20
        @test res.minimum < 1e-20
        # Workers finishing out of order must each record their own search (threads_tiktak.jl). The
        # workers shared one variable for their result once, which dropped a search and duplicated
        # another. On one thread they cannot interleave, so the check then runs in a 4-thread child.
        if Threads.nthreads() >= 2
            include(joinpath(@__DIR__, "threads_tiktak.jl"))
            @test tiktak_workers_agree()
        else
            script = joinpath(@__DIR__, "threads_tiktak.jl")
            code = "include($(repr(script))); exit(tiktak_workers_agree() ? 0 : 1)"
            cmd = `$(Base.julia_cmd()) --threads=4 --startup-file=no --project=$(Base.active_project()) -e $code`
            @test success(pipeline(cmd; stdout, stderr))
        end
    end

    @testset "argument checks and display" begin
        lo, hi = FR_BOX
        o = sumsq_objective(fr!, 2); l = x -> levenberg_marquardt(fr!, x, 2)
        @test_throws ArgumentError tiktak(o, l, [0.0, 0.0], [1.0]; n_sobol = 4)
        @test_throws ArgumentError tiktak(o, l, [1.0, 0.0], [0.0, 1.0]; n_sobol = 4)
        @test_throws ArgumentError tiktak(o, l, lo, hi; selection = :foo)
        @test_throws ArgumentError tiktak(o, l, lo, hi; theta_min = 0.9, theta_max = 0.1)
        @test_throws ArgumentError tiktak(o, l, lo, hi; n_local = 0)
        @test_throws ArgumentError tiktak(o, l, lo, hi; x0 = [1.0])
        @test occursin("TikTakResult", sprint(show, MIME"text/plain"(), fr_tiktak(n_sobol = 20, n_local = 3)))
    end
end
