using NumericalTools
using LinearAlgebra
using Test

const NT = NumericalTools

isdefined(@__MODULE__, :read_nist) || include("nist_strd.jl")

# MINPACK's scale-free stationarity measure, maxⱼ |Jⱼᵀr| / (‖Jⱼ‖‖r‖) (0 at a zero residual): about
# 1e-8 or less at a genuine minimum, O(1) far from one.
function gradient_cosine(res)
    res.resnorm < 1e-20 && return 0.0
    J, r = res.jacobian, res.residual
    return maximum(abs(dot(view(J, :, j), r)) / max(norm(view(J, :, j)) * norm(r), floatmin()) for j in axes(J, 2))
end

# MGH 18, Biggs EXP6 (m = 13), checked against NLSProblems.jl's mgh18 to rounding
function biggs!(r, x)
    for i in 1:13
        t = 0.1i
        y = exp(-t) - 5exp(-10t) + 3exp(-4t)
        r[i] = x[3] * exp(-t * x[1]) - x[4] * exp(-t * x[2]) + x[6] * exp(-t * x[5]) - y
    end
    return r
end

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

    @testset "λ cannot get stuck at zero; singular solves are rejections, not errors" begin
        @test_throws ArgumentError levenberg_marquardt(rosen!, ROSEN_X0, 2; lambda0 = 0.0)
        @test_throws ArgumentError levenberg_marquardt(rosen!, ROSEN_X0, 2; lambda0 = -1.0)
        @test_throws ArgumentError levenberg_marquardt(rosen!, ROSEN_X0, 2; lambda0_rel = 0.0)
        @test_throws ArgumentError levenberg_marquardt(rosen!, ROSEN_X0, 2; nu0 = 1.0)
        # a duplicated parameter makes JᵀJ singular; with λ₀ = 1e-90 the first trials fail, and λ
        # must reach a useful size within max_reject rejections (it stayed at ~0 before)
        dup!(r, x) = (u = x[1] + x[3]; r[1] = 10 * (x[2] - u^2); r[2] = 1 - u; r)
        res = levenberg_marquardt(dup!, [-1.2, 1.0, 0.5], 2; lambda0 = 1e-90)
        @test res.converged
        @test res.minimizer[1] + res.minimizer[3] ≈ 1 atol = 1e-8
        # the same in BigFloat, where a singular LU used to throw SingularException
        res = levenberg_marquardt(dup!, BigFloat[-1.2, 1, 0.5], 2; lambda0 = 1e-90)
        @test res.converged
        D = NT._factorize!(zeros(BigFloat, 2, 2), BigFloat[1 1; 1 1], ones(BigFloat, 2), BigFloat(1e-90))
        @test all(isnan, NT._solve!(D, BigFloat[1, 2]))
    end

    @testset "bad start" begin
        res = levenberg_marquardt((r, x) -> (r[1] = NaN; r), [1.0], 1)
        @test res.status === :bad_start && !res.converged && res.iterations == 0
        res = levenberg_marquardt((r, x) -> (r[1] = 1.0; r), [1.0], 1)    # J ≡ 0
        @test res.status === :bad_start
        # a DomainError at x0 is a bad start in the out-of-place form too (it used to propagate)
        res = levenberg_marquardt(x -> [log(x[1]) + 3], [-1.0])
        @test res.status === :bad_start && !res.converged
        # the callback still hears :done
        phases = Symbol[]
        levenberg_marquardt((r, x) -> (r[1] = NaN; r), [1.0], 1; callback = i -> (push!(phases, i.phase); false))
        @test phases == [:done]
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
        # From a cold start on Rosenbrock the guard both fails and passes; the solve converges.
        res = levenberg_marquardt(rosen!, ROSEN_X0, 2)
        @test res.geodesic_skipped > 0 && res.geodesic_used > 0
        @test res.converged
        # geo_alpha = 0 makes every guard fail. A fallback takes the plain step and leaves λ alone,
        # so the trajectory must be exactly plain LM's; only the probe calls differ.
        λs(kw) = (l = Float64[]; r = levenberg_marquardt(rosen!, ROSEN_X0, 2; kw...,
                  callback = i -> (i.phase === :iter && push!(l, i.lambda); false)); (r, l))
        guarded, λg = λs((; geo_alpha = 0.0))
        plain, λp = λs((; geodesic = false))
        @test guarded.geodesic_used == 0 && guarded.geodesic_skipped > 0
        @test λg == λp
        @test guarded.minimizer == plain.minimizer && guarded.rejections == plain.rejections
        @test guarded.f_calls > plain.f_calls                       # the failed probes
    end

    @testset "a damping-limited crawl recovers" begin
        # After the first step fixes x₁, D = I with λ ≈ 1e-3·1e18 damps x₂ by ~1e15; the run must
        # keep going while λ shrinks, not stop as converged or stalled with x₂ ≈ 0.
        f!(r, x) = (r[1] = 1e9 * (x[1] - 1); r[2] = x[2] - 1; r)
        res = levenberg_marquardt(f!, [0.0, 0.0], 2)
        @test res.converged
        @test res.minimizer ≈ [1.0, 1.0] atol = 1e-12
    end

    @testset "stopping rules: converged means stationary" begin
        # Each case failed under the rc_lm-style tests (relative step against ‖x‖, realized change of
        # ‖r‖², a damping-limited gate) that the Gauss–Newton tests replaced.
        powell!(r, x) = (r[1] = 1e4 * x[1] * x[2] - 1; r[2] = exp(-x[1]) + exp(-x[2]) - 1.0001; r)
        res = levenberg_marquardt(powell!, [0.0, 10.0], 2)          # MGH 3 from 10·x₀
        @test !res.converged || res.resnorm < 1e-20                  # was :x_tol at resnorm 4e-9
        @test gradient_cosine(res) > 1e-6 || res.resnorm < 1e-20

        # MGH 18 (Biggs EXP6) from 100·x₀ crawls along a flat valley at ‖r‖² = 0.306, although the
        # global minimum 0 is reachable (LsqFit and NonlinearSolve get there): stop early, unconverged
        res = levenberg_marquardt(biggs!, 100 .* [1.0, 2, 1, 1, 1, 1], 13)
        @test res.status === :stalled
        @test res.f_calls + res.jacobian_calls < 300                 # was 1,456 (max_iter)

        # MGH 2 (Freudenstein–Roth) from x₀ converges to its local minimum 48.98, where J has rank 1:
        # the Gauss–Newton step is meaningless there, and the crawl rule used to call it :stalled
        fr!(r, x) = (r[1] = -13 + x[1] + ((5 - x[2]) * x[2] - 2) * x[2]; r[2] = -29 + x[1] + ((x[2] + 1) * x[2] - 14) * x[2]; r)
        res = levenberg_marquardt(fr!, [0.5, -2.0], 2)
        @test res.converged
        @test res.resnorm ≈ 48.98425367924 rtol = 1e-10

        # rank-deficient linear problem (MGH 33 type): ‖r‖² converges although x is not unique
        lin1!(r, x) = (s = sum(j * x[j] for j in 1:4); for i in 1:10; r[i] = i * s - 1; end; r)
        res = levenberg_marquardt(lin1!, ones(4), 10)
        @test res.converged
        @test res.iterations < 20
        @test res.resnorm ≈ 10 * 9 / (2 * 21) rtol = 1e-10           # m(m−1)/(2(2m+1))

        # hard NIST starts, among them Meyer's saturated exponentials (MGH10), with and without
        # uphill steps: they converge, and convergence is claimed only at a stationary point
        for (name, start) in (("MGH10", 1), ("MGH09", 1), ("Eckerle4", 1), ("BoxBOD", 1), ("Bennett5", 1)),
            kw in ((;), (; uphill = 1))
            p = read_nist(name)
            res = levenberg_marquardt(nist_residual!(p), start == 1 ? p.start1 : p.start2, length(p.response);
                                      max_iter = 10_000, kw...)
            @test res.converged
            @test gradient_cosine(res) <= 1e-6
        end
        # MGH 10 from a start where the old x_tol fired at iteration 4 with ‖r‖² = 1e21 still falling.
        # The run ends at a degenerate point (x₁ ≈ 1e-23 switches the model off, so the x₂ and x₃
        # columns of J are numerically zero); "converged" must mean no step improves on it.
        p = read_nist("MGH10")
        f! = nist_residual!(p)
        res = levenberg_marquardt(f!, [-0.008735429633623157, 6331.163858852705, 50.264783155697586], 16)
        more = levenberg_marquardt(f!, res.minimizer, 16; f_tol = 0.0, x_tol = 0.0, g_tol = 0.0, max_iter = 200)
        @test !res.converged || more.resnorm >= res.resnorm * (1 - 1e-6)

        # uphill steps that do not move x are not acceptances (NIST Lanczos2 from start 2 ran to
        # max_iter with λ = 6e135 at the certified minimum)
        p = read_nist("Lanczos2")
        res = levenberg_marquardt(nist_residual!(p), p.start2, length(p.response); uphill = 1)
        @test res.converged
        @test res.iterations < 100
        @test lre(res.resnorm, p.certified_rss) >= 6
    end

    @testset "noisy residuals: fd_step, and no convergence claimed on a noise Jacobian" begin
        # exponential decay, 40 points, true x = (2, 0.7); the noise is redrawn at every call
        t = range(0, 4; length = 40)
        decay(x) = x[1] .* exp.(-x[2] .* t)
        y = decay([2.0, 0.7])
        x0 = [1.0, 0.2]
        fresh(seed, σ) = (rng = NT.Random.Xoshiro(seed); x -> decay(x) .- y .+ σ .* randn(rng, 40))
        for jacobian in (:forward, :central), seed in 1:20
            # J is noise/1.5e-8 at the default step: the solve goes nowhere, and used to say :x_tol
            res = levenberg_marquardt(fresh(seed, 1e-2), x0; jacobian)
            @test !res.converged
            @test res.status in (:noisy_jacobian, :stalled, :max_reject)
            res = levenberg_marquardt(fresh(seed, 1e-2), x0; jacobian, fd_step = 0.1)
            @test maximum(abs.(res.minimizer .- [2.0, 0.7])) < 0.1
        end
        @test any(levenberg_marquardt(fresh(s, 1e-2), x0; jacobian = :forward).status === :noisy_jacobian for s in 1:20)
        # the same function without noise converges at every reasonable step, for one extra Jacobian
        for (jacobian, per) in ((:forward, 1), (:central, 2)), fd_step in (nothing, 1e-6, 1e-4)
            res = levenberg_marquardt(x -> decay(x) .- y .- 0.1 .* sin.(9 .* t), x0; jacobian, fd_step)
            @test res.converged
            r!, xm = (r, x) -> (r .= decay(x) .- y .- 0.1 .* sin.(9 .* t)), res.minimizer
            r = r!(zeros(40), xm)
            jac = NumericalTools.FiniteDiffJacobian(jacobian === :central, xm, 40)
            ctr = NumericalTools._LMCounters(0, 0)
            @test NumericalTools._jacobian_resolved(jac, r!, xm, r, res.jacobian, ctr)
            @test ctr.f == 2per
        end
        # a step function: every column is zero at the default step; a wide one finds the answer
        u = (1:2000) ./ 2001
        share(x) = [count(<(1 / (1 + exp(-x[1] - x[2] * z))), u) / 2000 for z in -2:0.5:2]
        target = share([0.5, 1.0])
        @test levenberg_marquardt(x -> share(x) .- target, [0.0, 0.3]; jacobian = :forward).status === :bad_start
        res = levenberg_marquardt(x -> share(x) .- target, [0.0, 0.3]; jacobian = :central, fd_step = 0.05)
        @test maximum(abs.(res.minimizer .- [0.5, 1.0])) < 0.02
        # a parameter with no effect has a zero column, which is not noise
        res = levenberg_marquardt(x -> decay(x) .- y .- 0.1 .* sin.(9 .* t), [1.0, 0.2, 3.0]; jacobian = :forward)
        @test res.converged && res.minimizer[3] == 3.0
        # argument checks: fd_step would be ignored without finite differences
        @test_throws ArgumentError levenberg_marquardt(decay, x0; fd_step = 0.1)
        @test_throws ArgumentError levenberg_marquardt(decay, x0; jacobian = :forward, fd_step = 0.0)
        @test_throws ArgumentError levenberg_marquardt(decay, x0; jacobian = :forward, fd_step = Inf)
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
        # with uphill steps the result is the best point visited, not the last: stop a run right
        # after its first uphill step (max_iter) and it must return the point before that step
        seen = Float64[]
        levenberg_marquardt(rosen!, [-3.0, -4.0], 2; uphill = 2,
                            callback = i -> (i.phase === :iter && push!(seen, i.resnorm); false))
        k = findfirst(i -> seen[i] > seen[i-1], 2:length(seen))
        @test k !== nothing                                          # the run does take an uphill step
        if k !== nothing
            k += 1                                                   # index into seen of that step
            res = levenberg_marquardt(rosen!, [-3.0, -4.0], 2; uphill = 2, max_iter = k)
            @test res.status === :max_iter
            @test res.resnorm == minimum(seen[1:k]) < seen[k]
        end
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
        # info.x is a copy: iterates kept from the callback stay distinct
        xs = Vector{Float64}[]
        res = levenberg_marquardt(rosen!, ROSEN_X0, 2; callback = i -> (i.phase === :iter && push!(xs, i.x); false))
        @test length(unique(xs)) == length(xs) && xs[end] == res.minimizer && xs[end] !== res.minimizer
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
