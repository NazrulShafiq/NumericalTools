# NumericalTools.levenberg_marquardt vs LsqFit.jl and NonlinearSolve.jl on the 27 NIST StRD
# nonlinear regression problems, both starting values (54 cases).
#
#   julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=benchmark benchmark/lm_vs_packages.jl [csv_path]
#
# Fairness: every solver gets the SAME residual function and the SAME ForwardDiff Jacobian
# function (prebuilt config), passed in explicitly, and every call is counted by the same
# wrappers. Geodesic variants: ours and NonlinearSolve's take r''[v,v] by a finite difference
# of the residual (counted as residual calls); LsqFit's needs it supplied, so it gets the exact
# hyper-dual one, as does our `avv` variant that it is compared with (counted as `avv` calls).
#
# Metrics
#   evals      residual + Jacobian + avv calls until the solver stops
#   evals→6    the same count at the first Jacobian evaluation (= accepted point, for all three
#              packages) whose parameters agree with NIST's certified values to ≥ 6 digits.
#              Independent of each package's stopping rule.
#   digits     min over parameters of the log relative error vs the certified values, at stop
#   time       best of 3 timed runs (after a warm-up run that absorbs compilation)

using NumericalTools, LsqFit, NonlinearSolve, ForwardDiff, LinearAlgebra, Printf, Statistics

include(joinpath(@__DIR__, "..", "test", "1_optimization", "1a_localsolver", "nist_strd.jl"))

const TARGET = 6.0

mutable struct Probe
    f::Int
    j::Int
    a::Int
    reached::Int        # evals at the first accepted point with ≥ TARGET digits; -1 if never
end
evals(p::Probe) = p.f + p.j + p.a
reset!(p::Probe) = (p.f = 0; p.j = 0; p.a = 0; p.reached = -1; p)

function make_case(prob::NISTProblem, start::Int)
    raw! = nist_residual!(prob)
    m    = length(prob.response)
    x0   = start == 1 ? prob.start1 : prob.start2
    pr   = Probe(0, 0, 0, -1)
    rbuf = zeros(m)
    cfg  = ForwardDiff.JacobianConfig(raw!, rbuf, x0)
    hyper = NumericalTools.ForwardDiffAvv(raw!, x0, m)
    dummy = NumericalTools._LMCounters(0, 0)
    f!(r, x) = (pr.f += 1; raw!(r, x))
    function j!(J, x)
        ForwardDiff.jacobian!(J, raw!, rbuf, x, cfg)
        pr.j += 1
        if pr.reached < 0 && min_lre(x, prob.certified) >= TARGET
            pr.reached = evals(pr)
        end
        return J
    end
    avv!(a, x, v) = (pr.a += 1; NumericalTools._avv!(a, hyper, raw!, x, v, nothing, nothing, dummy))
    return (; prob, start, x0, m, f!, j!, avv!, pr)
end

# ---- solvers: (case, tight::Bool) -> (minimizer, reported_converged::Bool) ----------------------

nt(c, kw) = (r = levenberg_marquardt(c.f!, c.x0, c.m; jacobian = c.j!, max_iter = 10_000, kw...);
             (r.minimizer, r.converged))

function lsq(c, kw)
    df = LsqFit.OnceDifferentiable(c.f!, c.j!, copy(c.x0), zeros(c.m); inplace = true)
    r  = LsqFit.levenberg_marquardt(df, copy(c.x0); kw...)
    return (r.minimizer, LsqFit.isconverged(r))
end

function nls(c, alg, kw)
    nf   = NonlinearFunction{true}((du, u, _) -> c.f!(du, u); resid_prototype = zeros(c.m),
                                   jac = (J, u, _) -> c.j!(J, u))
    prob = NonlinearLeastSquaresProblem(nf, copy(c.x0))
    sol  = solve(prob, alg; maxiters = 10_000, kw...)
    return (sol.u, NonlinearSolve.SciMLBase.successful_retcode(sol))
end

const TIGHT_LSQ = (; x_tol = 1e-14, g_tol = 1e-14, maxIter = 100_000)
# Iteration caps are the same in both passes: ours max_iter = 10_000 accepted steps, NonlinearSolve
# maxiters = 10_000, LsqFit maxIter = 100_000 (it counts rejected trials too). LsqFit's own default
# of 1000 made 3 of its default-pass failures pure budget failures.
const LSQ_CAP = (; maxIter = 100_000)
const TIGHT_NLS = (; abstol = 1e-14, reltol = 1e-14)

const SOLVERS = [
    "NT geodesic (FD r'')"     => (c, t) -> nt(c, (;)),
    "NT geodesic (exact r'')"  => (c, t) -> nt(c, (; avv = c.avv!)),
    "NT plain"                 => (c, t) -> nt(c, (; geodesic = false)),
    "NT geodesic, Marquardt D" => (c, t) -> nt(c, (; scaling = :jacobian)),
    "NT geodesic, floored D"   => (c, t) -> nt(c, (; scaling = :floored)),
    "NT plain, Marquardt D"    => (c, t) -> nt(c, (; geodesic = false, scaling = :jacobian)),
    "LsqFit plain"             => (c, t) -> lsq(c, t ? TIGHT_LSQ : LSQ_CAP),
    "LsqFit geodesic (exact r'')" => (c, t) -> lsq(c, t ? (; TIGHT_LSQ..., avv! = c.avv!) : (; LSQ_CAP..., avv! = c.avv!)),
    "NonlinearSolve LM geodesic" => (c, t) -> nls(c, LevenbergMarquardt(), t ? TIGHT_NLS : (;)),
    "NonlinearSolve LM plain"  => (c, t) -> nls(c, LevenbergMarquardt(disable_geodesic = Val(true)),
                                                t ? TIGHT_NLS : (;)),
]

# ---- run --------------------------------------------------------------------------------------

function run_one(solve, c, tight)
    reset!(c.pr)
    x, conv = try
        solve(c, tight)
    catch err
        println("\n  ERROR in ", c.prob.name, " start ", c.start, ": ", first(sprint(showerror, err), 300))
        (fill(NaN, length(c.x0)), false)
    end
    digits = all(isfinite, x) ? min_lre(x, c.prob.certified) : 0.0
    # the final iterate counts too: LsqFit takes no Jacobian at the point its last accepted step
    # reaches, so the j! probe alone missed 13 of its runs that end with ≥ 6 digits
    reached = c.pr.reached < 0 && digits >= TARGET ? evals(c.pr) : c.pr.reached
    return (; digits, conv, evals = evals(c.pr), f = c.pr.f, j = c.pr.j, a = c.pr.a, reached)
end

function bench(solve, c, tight)
    run_one(solve, c, tight)                                   # warm-up / compile
    t = Inf; res = nothing
    for _ in 1:3
        t0 = time_ns(); res = run_one(solve, c, tight); t = min(t, (time_ns() - t0) / 1e6)
    end
    return (; res..., ms = t)
end

problems = [read_nist(n) for n in NIST_NAMES]
cases    = [make_case(p, s) for p in problems for s in (1, 2)]
rows     = NamedTuple[]
for tight in (false, true), (label, solve) in SOLVERS
    print(rpad(label * (tight ? " [tight]" : " [defaults]"), 44)); flush(stdout)
    t0 = time()
    for c in cases
        r = bench(solve, c, tight)
        push!(rows, (; solver = label, tight, name = c.prob.name, difficulty = c.prob.difficulty,
                     start = c.start, r...))
    end
    @printf("%6.1f s\n", time() - t0)
end

# ---- report -----------------------------------------------------------------------------------

sel(label, tight) = filter(r -> r.solver == label && r.tight == tight, rows)
key(r) = (r.name, r.start)

function summary(tight)
    println("\n", tight ? "TIGHT tolerances" : "PACKAGE DEFAULT tolerances",
            "  (ours: 1e-14 throughout; LsqFit tight: x_tol = g_tol = 1e-14; NonlinearSolve tight: abstol = reltol = 1e-14)")
    common = Set(key(r) for r in sel(first(SOLVERS[1]), tight) if r.reached > 0)
    for (label, _) in SOLVERS
        intersect!(common, Set(key(r) for r in sel(label, tight) if r.reached > 0))
    end
    @printf("%-30s %8s %8s %9s %10s %10s %11s %10s %9s\n", "solver", "≥6 dig", "conv'd", "reached6",
            "Σevals→6", "med→6", "Σevals", "Σtime ms", "med dig")
    @printf("%-30s %8s %8s %9s %10s %10s %11s %10s %9s\n", "", "at stop", "(claims)", "ever", "(common)",
            "(common)", "to stop", "", "")
    for (label, _) in SOLVERS
        rs = sel(label, tight)
        cm = [r for r in rs if key(r) in common]
        @printf("%-30s %5d/54 %5d/54 %6d/54 %10d %10.1f %11d %10.1f %9.1f\n", label,
                count(r -> r.digits >= TARGET, rs), count(r -> r.conv, rs), count(r -> r.reached > 0, rs),
                sum(r -> r.reached, cm), median(r.reached for r in cm), sum(r -> r.evals, rs),
                sum(r -> r.ms, rs), median(r.digits for r in rs))
    end
    println("(common = the ", length(common), " cases every solver brought to ≥ 6 digits)")
end

function detail(tight)
    println("\nPer case, ", tight ? "tight" : "default", " tolerances: evals→6 digits (digits at stop); '—' = never reached 6")
    labels = first.(SOLVERS)
    short  = ["NT geo", "NT geo-x", "NT plain", "NT geo-M", "NT geo-fl", "NT plain-M",
              "Lsq plain", "Lsq geo-x", "NLS geo", "NLS plain"]
    @printf("%-14s", ""); foreach(s -> @printf("%14s", s), short); println()
    for c in cases
        @printf("%-9s s%d   ", c.prob.name, c.start)
        for label in labels
            r = only(filter(r -> r.solver == label && r.tight == tight && key(r) == (c.prob.name, c.start), rows))
            cell = (r.reached > 0 ? string(r.reached) : "—") * @sprintf(" (%.1f)", r.digits)
            @printf("%14s", cell)
        end
        println()
    end
end

summary(false); summary(true)
detail(true)

if !isempty(ARGS)
    open(ARGS[1], "w") do io
        println(io, "solver,tight,name,difficulty,start,digits,converged,evals,f,j,avv,evals_to_6,ms")
        for r in rows
            println(io, join((r.solver, r.tight, r.name, r.difficulty, r.start, r.digits, r.conv, r.evals,
                              r.f, r.j, r.a, r.reached, r.ms), ","))
        end
    end
    println("\nwrote ", ARGS[1])
end
