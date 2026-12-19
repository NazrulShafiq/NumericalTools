# Does the answer survive a tiny change of the starting point?
#
# Each hard case is solved from K starts x0 .* (1 .+ 1e-8 z), z ~ N(0, 1), fixed seed. The
# perturbation is far below anything that matters statistically; it stands in for what a
# different CPU, BLAS or compiler does to a trajectory (NIST MGH17 from start 1 converged to the
# certified point on macOS arm64 but not on Sherlock's AMD EPYC with the pre-fix code).
#
#   julia --project=benchmark benchmark/perturbation_robustness.jl
#
# Per case and solver: solved / K, and "false" = runs that claimed convergence at a point that is
# not stationary, by MINPACK's column cosine  maxⱼ |Jⱼᵀr| / (‖Jⱼ‖ ‖r‖) > 1e-6  (invariant to the
# scaling of each parameter; ‖Jᵀr‖∞ / (‖J‖_F ‖r‖) was not, and missed Powell badly scaled).

using NumericalTools, NonlinearSolve, NLSProblems, ForwardDiff, LinearAlgebra, Printf, Random
const NM = NLSProblems.NLPModels

include(joinpath(@__DIR__, "..", "test", "1_optimization", "1a_localsolver", "nist_strd.jl"))

const K = 30

function nist_case(name, start)
    p = read_nist(name)
    raw! = nist_residual!(p)
    m = length(p.response)
    rbuf = zeros(m)
    cfg = ForwardDiff.JacobianConfig(raw!, rbuf, p.start1)
    j! = (J, x) -> ForwardDiff.jacobian!(J, raw!, rbuf, x, cfg)
    solved = x -> all(isfinite, x) && min_lre(x, p.certified) >= 5
    return (; label = "NIST $name s$start", f! = raw!, j!, m, x0 = start == 1 ? p.start1 : p.start2, solved)
end

function mgh_case(i, scale, fstar)
    nls = getfield(NLSProblems, Symbol("mgh", lpad(i, 2, "0")))()
    rows, cols = NM.jac_structure_residual(nls); vals = zeros(length(rows))
    m = nls.nls_meta.nequ
    f! = (r, x) -> NM.residual!(nls, x, r)
    j! = (J, x) -> (NM.jac_coord_residual!(nls, x, vals); fill!(J, 0);
                    for k in eachindex(vals); J[rows[k], cols[k]] += vals[k]; end; J)
    r = zeros(m)
    solved = x -> all(isfinite, x) && (f!(r, x); dot(r, r) <= fstar * (1 + 1e-6) + 1e-10)
    return (; label = "MGH $i $(scale)x0", f!, j!, m, x0 = scale .* nls.meta.x0, solved)
end

# best known minima (MGH paper; f = ‖r‖²)
CASES = [
    [nist_case(n, s) for n in ("MGH09", "Thurber", "BoxBOD", "Rat42", "MGH10", "Eckerle4", "Rat43", "Bennett5", "MGH17", "Lanczos1") for s in (1, 2)];
    mgh_case(1, 10, 0.0); mgh_case(3, 10, 0.0); mgh_case(7, 10, 0.0); mgh_case(10, 1, 87.9458); mgh_case(12, 10, 0.0);
    mgh_case(14, 10, 0.0); mgh_case(18, 1, 0.0); mgh_case(19, 1, 0.0401377); mgh_case(21, 10, 0.0)
]

function stationarity(c, x)
    all(isfinite, x) || return Inf
    r = zeros(c.m); J = zeros(c.m, length(x))
    c.f!(r, x); c.j!(J, x)
    norm(r) < 1e-10 && return 0.0                    # a zero residual is stationary
    return maximum(abs(dot(view(J, :, j), r)) / max(norm(view(J, :, j)) * norm(r), floatmin()) for j in axes(J, 2))
end

nt(c, x0, kw) = (r = levenberg_marquardt(c.f!, x0, c.m; jacobian = c.j!, max_iter = 10_000, kw...); (r.minimizer, r.converged))
function nls(c, x0, alg)
    nf = NonlinearFunction{true}((du, u, _) -> c.f!(du, u); resid_prototype = zeros(c.m), jac = (J, u, _) -> c.j!(J, u))
    sol = solve(NonlinearLeastSquaresProblem(nf, copy(x0)), alg; maxiters = 10_000, abstol = 1e-14, reltol = 1e-14)
    return (sol.u, NonlinearSolve.SciMLBase.successful_retcode(sol))
end

SOLVERS = [
    "NT default"      => (c, x0) -> nt(c, x0, (;)),
    "NT plain"        => (c, x0) -> nt(c, x0, (; geodesic = false)),
    "NLS geodesic"    => (c, x0) -> nls(c, x0, LevenbergMarquardt()),
    "NLS plain"       => (c, x0) -> nls(c, x0, LevenbergMarquardt(disable_geodesic = Val(true))),
]

@printf("%-20s", "case"); foreach(s -> @printf(" %17s", first(s)), SOLVERS); println()
@printf("%-20s", ""); foreach(_ -> @printf(" %17s", "solved  false"), SOLVERS); println()
totals = zeros(Int, length(SOLVERS), 2)
for c in CASES
    rng = Xoshiro(20261219)
    starts = [c.x0 .* (1 .+ 1e-8 .* randn(rng, length(c.x0))) for _ in 1:K]
    @printf("%-20s", c.label)
    for (k, (_, solve)) in enumerate(SOLVERS)
        ns = 0; nf = 0
        for x0 in starts
            x, conv = try
                solve(c, x0)
            catch
                (fill(NaN, length(x0)), false)
            end
            ok = c.solved(x)
            ns += ok
            nf += (!ok && conv && stationarity(c, x) > 1e-6)
        end
        totals[k, 1] += ns; totals[k, 2] += nf
        @printf(" %10d/%-2d %4d", ns, K, nf)
    end
    println()
end
@printf("%-20s", "TOTAL"); for k in axes(totals, 1); @printf(" %9d/%-3d %4d", totals[k, 1], K * length(CASES), totals[k, 2]); end; println()
