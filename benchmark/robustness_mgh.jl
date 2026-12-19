# Robustness on valley problems: the Moré–Garbow–Hillstrom least-squares test set (1981),
# from the standard start x₀ and from 10·x₀ and 100·x₀ (MGH's own protocol for robustness),
# plus the NIST StRD "higher difficulty" problems from both starts.
#
#   julia --project=benchmark benchmark/robustness_mgh.jl [csv_path]
#
# Problems: NLSProblems.jl (JuliaSmoothOptimizers) reference implementations, mgh01–mgh34.
# Every solver gets the same residual and the same exact Jacobian (JuMP's, through the
# NLPModels API), both counted by the same wrappers.
#
# Success (per case): final ‖r‖² ≤ f_L + 1e-6·f_L + 1e-10, where f_L is the lowest ‖r‖² that any
# solver reached from any start of that problem. So a case counts as solved only if the solver
# found the best known minimum, not merely some stationary point.

using NumericalTools, LsqFit, NonlinearSolve, NLSProblems, ForwardDiff, LinearAlgebra, Printf, Statistics
const NM = NLSProblems.NLPModels

include(joinpath(@__DIR__, "..", "test", "1_optimization", "1a_localsolver", "nist_strd.jl"))

mutable struct Counter
    f::Int
    j::Int
end

# A case: residual f!, Jacobian j!, start x0, and a shared call counter.
struct Case{F,J}
    problem::String
    start::String
    x0::Vector{Float64}
    m::Int
    f!::F
    j!::J
    c::Counter
end

function mgh_cases()
    cases = Case[]
    for i in 1:34
        nls  = getfield(NLSProblems, Symbol("mgh", lpad(i, 2, "0")))()
        n, m = nls.meta.nvar, nls.nls_meta.nequ
        rows, cols = NM.jac_structure_residual(nls)
        vals = zeros(length(rows))
        c    = Counter(0, 0)
        f!   = (r, x) -> (c.f += 1; NM.residual!(nls, x, r); r)
        j!   = function (J, x)
            c.j += 1
            NM.jac_coord_residual!(nls, x, vals)
            fill!(J, 0)
            @inbounds for k in eachindex(vals)
                J[rows[k], cols[k]] += vals[k]
            end
            J
        end
        x0 = copy(nls.meta.x0)
        for (label, s) in (("x0", 1.0), ("10x0", 10.0), ("100x0", 100.0))
            s > 1 && all(iszero, x0) && continue           # 10·0 = 0: same case
            push!(cases, Case(nls.meta.name * " " * mgh_name(i), label, s .* x0, m, f!, j!, c))
        end
    end
    return cases
end

const MGH_NAMES = ["Rosenbrock", "Freudenstein-Roth", "Powell badly scaled", "Brown badly scaled",
    "Beale", "Jennrich-Sampson", "Helical valley", "Bard", "Gaussian", "Meyer", "Gulf", "Box 3D",
    "Powell singular", "Wood", "Kowalik-Osborne", "Brown-Dennis", "Osborne 1", "Biggs EXP6",
    "Osborne 2", "Watson", "Extended Rosenbrock", "Extended Powell", "Penalty I", "Penalty II",
    "Variably dimensioned", "Trigonometric", "Brown almost-linear", "Discrete BVP",
    "Discrete integral", "Broyden tridiagonal", "Broyden banded", "Linear full rank",
    "Linear rank 1", "Linear rank 1, zero cols"]
mgh_name(i) = MGH_NAMES[i]

function nist_cases()
    cases = Case[]
    for name in NIST_NAMES
        p = read_nist(name)
        p.difficulty == "Higher" || continue
        raw! = nist_residual!(p)
        m = length(p.response)
        c = Counter(0, 0)
        rbuf = zeros(m)
        cfg = ForwardDiff.JacobianConfig(raw!, rbuf, p.start1)
        f! = (r, x) -> (c.f += 1; raw!(r, x))
        j! = (J, x) -> (c.j += 1; ForwardDiff.jacobian!(J, raw!, rbuf, x, cfg))
        for (label, x0) in (("start 1", p.start1), ("start 2", p.start2))
            push!(cases, Case("NIST " * name, label, copy(x0), m, f!, j!, c))
        end
    end
    return cases
end

# ---- solvers: case -> minimizer ---------------------------------------------------------------

nt(c, kw) = levenberg_marquardt(c.f!, c.x0, c.m; jacobian = c.j!, max_iter = 10_000, kw...).minimizer

function lsq(c, kw)
    df = LsqFit.OnceDifferentiable(c.f!, c.j!, copy(c.x0), zeros(c.m); inplace = true)
    return LsqFit.levenberg_marquardt(df, copy(c.x0); x_tol = 1e-14, g_tol = 1e-14, maxIter = 100_000, kw...).minimizer
end

function nls(c, alg)
    nf   = NonlinearFunction{true}((du, u, _) -> c.f!(du, u); resid_prototype = zeros(c.m),
                                   jac = (J, u, _) -> c.j!(J, u))
    prob = NonlinearLeastSquaresProblem(nf, copy(c.x0))
    return solve(prob, alg; maxiters = 10_000, abstol = 1e-14, reltol = 1e-14).u
end

SOLVERS = [
    "NT geodesic (default)"   => c -> nt(c, (;)),
    "NT plain"                => c -> nt(c, (; geodesic = false)),
    "NT geo + uphill 1"       => c -> nt(c, (; uphill = 1)),
    "NT geo + uphill 2"       => c -> nt(c, (; uphill = 2)),
    "NT geo, max-Jacobian D"  => c -> nt(c, (; scaling = :max_jacobian)),
    "NT geo, max-J D + uphill 1" => c -> nt(c, (; scaling = :max_jacobian, uphill = 1)),
    "NT geo, Marquardt D"     => c -> nt(c, (; scaling = :jacobian)),
    "LsqFit plain"            => c -> lsq(c, (;)),
    "NonlinearSolve geodesic" => c -> nls(c, LevenbergMarquardt()),
    "NonlinearSolve plain"    => c -> nls(c, LevenbergMarquardt(disable_geodesic = Val(true))),
]

# ---- run ----------------------------------------------------------------------------------------

function sumsq(c::Case, x)
    all(isfinite, x) || return Inf
    r = zeros(c.m)
    c.f!(r, x)
    s = dot(r, r)
    return isfinite(s) ? s : Inf
end

function run_all(cases, solvers)
    rows = NamedTuple[]
    for (label, solve) in solvers
        t0 = time(); nerr = 0
        for c in cases
            c.c.f = 0; c.c.j = 0
            x = try
                solve(c)
            catch err
                nerr += 1
                fill(NaN, length(c.x0))
            end
            ev = c.c.f + c.c.j
            push!(rows, (; solver = label, problem = c.problem, start = c.start, f = sumsq(c, x), evals = ev))
        end
        @printf("%-26s %6.1f s  %d errors\n", label, time() - t0, nerr)
    end
    return rows
end

# Exact minima where rounding can fake a lower ‖r‖² (rank-deficient linear problems, m = 20):
# MGH 33: m(m−1)/(2(2m+1)); MGH 34: (m² + 3m − 6)/(2(2m − 3)).
const EXACT_MIN = Dict("mgh33" => 20 * 19 / (2 * 41), "mgh34" => (400 + 60 - 6) / (2 * 37))

function report(rows, title)
    fL = Dict{String,Float64}()
    for r in rows
        fL[r.problem] = min(get(fL, r.problem, Inf), r.f)
    end
    for (k, v) in fL
        id = first(split(k))
        haskey(EXACT_MIN, id) && (fL[k] = EXACT_MIN[id])
    end
    ok(r) = r.f <= fL[r.problem] * (1 + 1e-6) + 1e-10
    ncase = length(unique((r.problem, r.start) for r in rows))
    println("\n", title, ": ", ncase, " cases")
    @printf("%-26s %10s %14s %16s\n", "solver", "solved", "Σevals solved", "evals/solved")
    for (label, _) in SOLVERS
        rs = filter(r -> r.solver == label, rows)
        sv = filter(ok, rs)
        @printf("%-26s %6d/%-3d %14d %16.1f\n", label, length(sv), length(rs), sum(r -> r.evals, sv; init = 0),
                isempty(sv) ? NaN : mean(r.evals for r in sv))
    end
    println("\nunsolved cases (✗) per solver; f_L = best ‖r‖² found by any solver from any start")
    labels = first.(SOLVERS)
    short = ["NT geo", "NT plain", "up1", "up2", "maxJ", "maxJ+up1", "Marq", "LsqFit", "NLS geo", "NLS plain"]
    @printf("%-36s %-7s %10s", "problem", "start", "f_L"); foreach(l -> @printf(" %9s", l), short); println()
    for key in unique((r.problem, r.start) for r in rows)
        rs = [only(filter(r -> r.solver == l && (r.problem, r.start) == key, rows)) for l in labels]
        all(ok, rs) && continue
        @printf("%-36s %-7s %10.3e", key[1], key[2], fL[key[1]])
        foreach(r -> @printf(" %9s", ok(r) ? "ok" : (isfinite(r.f) ? @sprintf("%.2e", r.f) : "fail")), rs)
        println()
    end
end

mgh  = run_all(mgh_cases(), SOLVERS)
report(mgh, "MGH (x₀, 10x₀, 100x₀)")
nist = run_all(nist_cases(), SOLVERS)
report(nist, "NIST higher difficulty")

if !isempty(ARGS)
    open(ARGS[1], "w") do io
        println(io, "suite,solver,problem,start,f,evals")
        for (suite, rows) in (("MGH", mgh), ("NIST", nist)), r in rows
            println(io, join((suite, r.solver, "\"$(r.problem)\"", r.start, r.f, r.evals), ","))
        end
    end
end
