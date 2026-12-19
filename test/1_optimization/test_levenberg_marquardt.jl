using NumericalTools
using LinearAlgebra
using Test

const NT = NumericalTools

# Rosenbrock as least squares: r = (10(x₂ − x₁²), 1 − x₁), zero residual at (1, 1).
rosen!(r, x) = (r[1] = 10 * (x[2] - x[1]^2); r[2] = 1 - x[1]; r)
rosen(x) = [10 * (x[2] - x[1]^2), 1 - x[1]]
rosen_jac!(J, x) = (J[1, 1] = -20 * x[1]; J[1, 2] = 10; J[2, 1] = -1; J[2, 2] = 0; J)
rosen_jac(x) = [-20*x[1] 10.0; -1.0 0.0]
rosen_avv!(a, x, v) = (a[1] = -20 * v[1]^2; a[2] = 0; a)       # r''(x)[v, v]
rosen_avv(x, v) = [-20 * v[1]^2, 0.0]
const ROSEN_X0 = [-1.2, 1.0]

@testset "levenberg_marquardt" begin

    @testset "Rosenbrock: every derivative option" begin
        for jacobian in (:forwarddiff, :forward, :central, rosen_jac!),
            (geodesic, avv) in ((false, :finite), (true, :finite), (true, :forwarddiff), (true, rosen_avv!))
            res = levenberg_marquardt(rosen!, ROSEN_X0, 2; jacobian, geodesic, avv)
            @test res.converged
            @test res.minimizer ≈ [1.0, 1.0] atol = 1e-6
            @test res.resnorm < 1e-12
            geodesic || @test res.geodesic_used == 0 && res.geodesic_skipped == 0
        end
    end

    @testset "out-of-place form matches in-place" begin
        a = levenberg_marquardt(rosen!, ROSEN_X0, 2; jacobian = rosen_jac!, avv = rosen_avv!)
        b = levenberg_marquardt(rosen, ROSEN_X0; jacobian = rosen_jac, avv = rosen_avv)
        @test a.minimizer == b.minimizer
        @test a.iterations == b.iterations && a.f_calls == b.f_calls
        c = levenberg_marquardt(rosen, ROSEN_X0)
        @test c.converged
        @test c.minimizer ≈ [1.0, 1.0] atol = 1e-8
    end

    @testset "damping rules and scalings" begin
        for rule in (:nielsen, :sign), scaling in (:identity, :jacobian, :floored), geodesic in (false, true)
            res = levenberg_marquardt(rosen!, ROSEN_X0, 2; rule, scaling, geodesic)
            @test res.converged
            @test res.minimizer ≈ [1.0, 1.0] atol = 1e-8
        end
        @test levenberg_marquardt(rosen!, ROSEN_X0, 2; lambda0 = 1.0).converged
    end

    @testset "x0 is not modified; integer x0 is promoted" begin
        x0 = copy(ROSEN_X0)
        levenberg_marquardt(rosen!, x0, 2)
        @test x0 == ROSEN_X0
        res = levenberg_marquardt(r -> [r[1] - 3], [0])
        @test res.minimizer isa Vector{Float64} && res.minimizer ≈ [3.0]
    end

    @testset "linear least squares" begin
        m, n = 40, 5
        A = [sin(i + 2j) + (i == j) for i in 1:m, j in 1:n]
        b = [cos(0.3i) for i in 1:m]
        res = levenberg_marquardt(x -> A * x - b, zeros(n))
        @test res.converged
        r̂ = A * (A \ b) - b
        @test res.resnorm ≈ dot(r̂, r̂) rtol = 1e-14
        # Acceptance is "computed ‖r‖² went down". With a nonzero residual, a step of relative
        # size δ changes ‖r‖² by O(δ²‖J‖²), which drops below the rounding noise of ‖r‖² once
        # δ ≲ √eps; so x is resolved to ~1e-8 relative, not to eps (true of any LM that accepts
        # on computed decrease, MINPACK's included).
        @test res.minimizer ≈ A \ b rtol = 1e-7
    end

    @testset "second directional derivative r''(x)[v, v]" begin
        h!(r, x) = (r[1] = x[1]^2 * x[2]; r[2] = sin(x[1]) + x[2]^3; r[3] = exp(x[1] * x[2]); r)
        x, v = [0.7, -0.4], [0.3, 1.1]
        e = exp(x[1] * x[2])
        exact = [2x[2] * v[1]^2 + 4x[1] * v[1] * v[2],
                 -sin(x[1]) * v[1]^2 + 6x[2] * v[2]^2,
                 e * (x[2]^2 * v[1]^2 + 2(1 + x[1] * x[2]) * v[1] * v[2] + x[1]^2 * v[2]^2)]
        r = h!(zeros(3), x)
        J = zeros(3, 2); NT._jacobian!(J, NT.ForwardDiffJacobian(h!, x, 3), h!, x, r, NT._LMCounters(0, 0))
        a = zeros(3)
        NT._avv!(a, NT.ForwardDiffAvv(h!, x, 3), h!, x, v, r, J, NT._LMCounters(0, 0))
        @test a ≈ exact rtol = 1e-13
        NT._avv!(a, NT.FiniteDiffAvv(1e-4, x, 3), h!, x, v, r, J, NT._LMCounters(0, 0))
        @test a ≈ exact rtol = 1e-3
    end

    @testset "Jacobian options agree" begin
        h!(r, x) = (r[1] = x[1]^2 * x[2]; r[2] = sin(x[1]) + x[2]^3; r[3] = exp(x[1] * x[2]); r)
        x = [0.7, -0.4]; r = h!(zeros(3), x)
        exact = [2x[1]*x[2] x[1]^2; cos(x[1]) 3x[2]^2; x[2]*exp(x[1]*x[2]) x[1]*exp(x[1]*x[2])]
        for (jac, tol) in ((NT.ForwardDiffJacobian(h!, x, 3), 1e-14),
                           (NT.FiniteDiffJacobian(true, x, 3), 1e-9),
                           (NT.FiniteDiffJacobian(false, x, 3), 1e-6))
            J = zeros(3, 2)
            @test NT._jacobian!(J, jac, h!, x, r, NT._LMCounters(0, 0))
            @test J ≈ exact rtol = tol
        end
    end

    @testset "non-finite trial residuals are rejected, not accepted" begin
        # Newton from x = 10 on r = log(x) + 3 jumps to x ≈ −43, where log is undefined.
        nan_log!(r, x) = (r[1] = x[1] > 0 ? log(x[1]) + 3 : NaN; r)
        res = levenberg_marquardt(nan_log!, [10.0], 1)
        @test res.converged
        @test res.minimizer[1] ≈ exp(-3) rtol = 1e-10
        @test res.rejections > 0
        # the same with a DomainError thrown by log itself
        res = levenberg_marquardt((r, x) -> (r[1] = log(x[1]) + 3; r), [10.0], 1)
        @test res.converged
        @test res.minimizer[1] ≈ exp(-3) rtol = 1e-10
        # other exceptions propagate
        @test_throws ErrorException levenberg_marquardt((r, x) -> error("boom"), [1.0], 1)
    end

    @testset "bad start" begin
        res = levenberg_marquardt((r, x) -> (r[1] = NaN; r), [1.0], 1)
        @test res.status === :bad_start && !res.converged && res.iterations == 0
        res = levenberg_marquardt((r, x) -> (r[1] = 1.0; r), [1.0], 1)    # J ≡ 0
        @test res.status === :bad_start
    end

    @testset "Jacobian barrier at a trial point" begin
        # r = x − 2 has its root at 2, but the Jacobian "fails" (returns 0) for x < 3.
        f!(r, x) = (r[1] = x[1] - 2; r)
        j!(J, x) = (J[1, 1] = x[1] < 3 ? 0.0 : 1.0; J)
        res = levenberg_marquardt(f!, [5.0], 1; jacobian = j!, geodesic = false)
        @test res.jacobian_failures > 0
        @test res.minimizer[1] >= 3                         # never committed a barrier point
        # with the check off, the J = 0 at the first trial (x ≈ 2.003) is taken as data and reads as
        # first-order optimality: a false :g_tol away from the root, which is what the check prevents
        res = levenberg_marquardt(f!, [5.0], 1; jacobian = j!, geodesic = false, jacobian_check = false)
        @test res.status === :g_tol
        @test res.iterations == 1 && res.minimizer[1] < 3 && res.minimizer[1] != 2
    end

    @testset "geodesic guard falls back without touching λ" begin
        # From a cold start on Rosenbrock the guard fails at least once; the solve still converges.
        res = levenberg_marquardt(rosen!, ROSEN_X0, 2)
        @test res.geodesic_skipped > 0 && res.geodesic_used > 0
        @test res.converged
    end

    @testset "a damping-limited step is not convergence" begin
        # After the first step fixes x₁, D = I with λ ≈ 1e-3·1e18 damps x₂ by ~1e15: its steps are
        # below x_tol while x₂ ≈ 0. The pre-fix stopping rule declared :x_tol there.
        f!(r, x) = (r[1] = 1e9 * (x[1] - 1); r[2] = x[2] - 1; r)
        res = levenberg_marquardt(f!, [0.0, 0.0], 2)
        @test res.converged
        @test res.minimizer ≈ [1.0, 1.0] atol = 1e-12
    end

    @testset "scaling :max_jacobian, uphill steps, scale-consistent λ₀" begin
        for kw in ((; scaling = :max_jacobian), (; uphill = 1), (; uphill = 2),
                   (; scaling = :max_jacobian, uphill = 1), (; geodesic = false, uphill = 1))
            res = levenberg_marquardt(rosen!, ROSEN_X0, 2; kw...)
            @test res.converged
            @test res.minimizer ≈ [1.0, 1.0] atol = 1e-8
        end
        # D = running max of diag(JᵀJ): never decreases
        D = zeros(2); Dhist = zeros(2)
        NT._scaling!(D, Dhist, :max_jacobian, 0.1, [4.0 0; 0 0])
        @test D == [4.0, 1.0]                       # a never-seen (zero) diagonal falls back to 1
        NT._scaling!(D, Dhist, :max_jacobian, 0.1, [1.0 0; 0 9.0])
        @test D == [4.0, 9.0]
        # with uphill steps the result is the best point visited, not the last
        seen = Float64[]
        res = levenberg_marquardt(rosen!, [-3.0, -4.0], 2; uphill = 2,
                                  callback = i -> (i.phase !== :done && push!(seen, i.resnorm); false))
        @test res.resnorm <= minimum(seen)
        # λ₀ = lambda0_rel · maxᵢ (JᵀJ)ᵢᵢ/Dᵢ: dimensionless for Marquardt D, max diag(JᵀJ) for D = I
        λ0(kw) = (l = Ref(NaN); levenberg_marquardt(rosen!, ROSEN_X0, 2; kw...,
                  callback = i -> (i.phase === :init && (l[] = i.lambda); false)); l[])
        J0 = rosen_jac!(zeros(2, 2), ROSEN_X0)
        @test λ0((; scaling = :jacobian)) ≈ 1e-3
        @test λ0((;)) ≈ 1e-3 * maximum(diag(J0' * J0))
        @test_throws ArgumentError levenberg_marquardt(rosen!, ROSEN_X0, 2; uphill = -1)
    end

    @testset "call accounting" begin
        res = levenberg_marquardt(rosen!, ROSEN_X0, 2; jacobian = rosen_jac!, geodesic = false)
        trials = res.iterations + res.rejections
        @test res.f_calls == 1 + trials                     # start + one per trial
        @test res.jacobian_calls == 1 + res.iterations + res.jacobian_failures
        res = levenberg_marquardt(rosen!, ROSEN_X0, 2; jacobian = rosen_jac!)
        probes = res.f_calls - 1 - (res.iterations + res.rejections)
        @test 0 < probes <= res.iterations + res.rejections # at most one probe per trial
    end

    @testset "stopping: max_iter, max_evals, callback" begin
        res = levenberg_marquardt(rosen!, ROSEN_X0, 2; max_iter = 2)
        @test res.status === :max_iter && res.iterations == 2 && !res.converged
        res = levenberg_marquardt(rosen!, ROSEN_X0, 2; max_evals = 5)
        @test res.status === :max_evals && res.f_calls + res.jacobian_calls >= 5
        phases = Symbol[]
        cb = info -> (push!(phases, info.phase); info.phase === :iter && info.iteration >= 3)
        res = levenberg_marquardt(rosen!, ROSEN_X0, 2; callback = cb)
        @test res.status === :callback && res.iterations == 3
        @test first(phases) === :init && last(phases) === :done && count(==(:iter), phases) == 3
    end

    @testset "generic element types" begin
        res = levenberg_marquardt(rosen!, BigFloat.(ROSEN_X0), 2; g_tol = 1e-40, x_tol = 1e-40, f_tol = 1e-40)
        @test res.minimizer isa Vector{BigFloat}
        @test res.converged && maximum(abs.(res.minimizer .- 1)) < 1e-30
        res = levenberg_marquardt(rosen!, Float32.(ROSEN_X0), 2; g_tol = 1f-6)
        @test res.minimizer isa Vector{Float32}
        @test res.minimizer ≈ [1f0, 1f0] atol = 1f-3
    end

    @testset "argument checks and display" begin
        @test_throws ArgumentError levenberg_marquardt(rosen!, ROSEN_X0, 2; rule = :foo)
        @test_throws ArgumentError levenberg_marquardt(rosen!, ROSEN_X0, 2; scaling = :foo)
        @test_throws ArgumentError levenberg_marquardt(rosen!, ROSEN_X0, 2; jacobian = :foo)
        @test_throws ArgumentError levenberg_marquardt(rosen!, ROSEN_X0, 2; avv = :foo)
        @test_throws ArgumentError levenberg_marquardt(rosen!, Float64[], 2)
        res = levenberg_marquardt(rosen!, ROSEN_X0, 2)
        @test occursin("converged", sprint(show, MIME"text/plain"(), res))
        @test occursin("LMResult", sprint(show, res))
        out = mktemp() do path, io
            redirect_stdout(io) do
                levenberg_marquardt(rosen!, ROSEN_X0, 2; show_trace = true)
            end
            flush(io); read(path, String)
        end
        @test occursin("ACC", out) && occursin("done", out)
    end
end
