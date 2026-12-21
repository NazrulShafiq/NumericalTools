# TikTak multistart global optimization (Arnoud, Guvenen & Kleineberg, "Benchmarking Global
# Optimizers", NBER WP 26340), ported from the authors' Fortran 90 implementation
# (github.com/serdarozkan/TikTak, MIT licence: TiktakGlobalSearch.f90). It works with ANY local
# solver: a function x0 -> result, where result is the minimizer itself, a tuple whose first entry is
# the minimizer, or anything with a `minimizer` property (LMResult, Optim.jl results, ...).
#
# One run:
#   1. Pre-test. Evaluate the objective at Sobol points in the box [lower, upper] until
#      n_legitimate of them have a legitimate value (finite and ≤ max_objective), or n_sobol have
#      been tried. An objective that is undefined somewhere (NaN, Inf, a DomainError) just makes
#      those points illegitimate.
#   2. Starts. The n_local best legitimate Sobol points, best first. x0, if given, goes before them
#      as one extra start (Fortran: p_maxpoints = maxpoints + 1).
#   3. Local stage, k = 1 … K, with K = n_local, or n_local + 1 with x0. Start k is blended toward
#      the best local minimum so far, x_start = θₖ·x_best + (1 − θₖ)·sₖ with
#      θₖ = min(max(theta_min, (k/K)^theta_power), theta_max) (Fortran: 0.10, 1/2, 0.95), and the local solver runs from x_start. Before any local minimum
#      exists the start is sₖ itself. With selection = :lottery, x_best is instead one of the best
#      lottery_points minima, drawn with probability ∝ 1/rank (Fortran's selectType = 1).
#   4. Polish (Fortran's lastSearch): one more local search from the best minimum.
# The objective is re-evaluated at every local minimizer, as the Fortran code does, so minima from
# any local solver are ranked on the pre-test's scale, whatever value the solver itself reports.
#
# Parallel (nworkers > 1) is asynchronous like the Fortran code: nworkers local searches run at once
# on threads, and each start is blended toward the best minimum known when it is launched. The
# objective and the local solver must then be thread-safe; start Julia with --threads.

"""
    TikTakSearch{T}

One local search of a [`tiktak`](@ref) run. `k` is its place in the local stage (`0` for the
polish); `candidate` the Sobol point (or `x0`) it came from; `start` the blended starting point and
`theta` the weight on the best minimum (0 when unblended); `minimizer` and `value` (the objective
there, `Inf` if the search failed); `converged` the local solver's own flag (`missing` if it has
none); `result` whatever the local solver returned.
"""
struct TikTakSearch{T<:AbstractFloat}
    k::Int
    candidate::Vector{T}
    start::Vector{T}
    theta::T
    minimizer::Vector{T}
    value::T
    converged::Union{Bool,Missing}
    result::Any
end

"""
    TikTakResult{T}

Returned by [`tiktak`](@ref): the best `minimizer` and the objective there (`minimum`); `best`, the
index of that search in `searches`; every local search (`searches`, in completion order); the
pre-test (`sobol_points`, `sobol_values`, `n_legitimate`); and `objective_calls`, the objective
evaluations TikTak made itself (pre-test plus one per local minimizer; the local solver's own
evaluations are not included).
"""
struct TikTakResult{T<:AbstractFloat}
    minimizer::Vector{T}
    minimum::T
    best::Int
    searches::Vector{TikTakSearch{T}}
    sobol_points::Vector{Vector{T}}
    sobol_values::Vector{T}
    n_legitimate::Int
    objective_calls::Int
end

function Base.show(io::IO, ::MIME"text/plain", res::TikTakResult)
    nconv = count(s -> s.converged === true, res.searches)
    println(io, "TikTakResult: best of ", length(res.searches), " local searches (", nconv,
            " report converged), from ", res.n_legitimate, " legitimate of ", length(res.sobol_values), " Sobol points")
    println(io, "  minimum:   ", res.minimum)
    println(io, "  minimizer: ", res.minimizer)
    print(io,   "  found by search k = ", res.searches[res.best].k)
end

# ---- the local-solver protocol --------------------------------------------------------------------

_local_minimizer(r::AbstractVector) = r
_local_minimizer(r::Tuple) = first(r)
function _local_minimizer(r)
    hasproperty(r, :minimizer) && return getproperty(r, :minimizer)
    throw(ArgumentError("the local solver must return the minimizer, a tuple starting with it, or a value " *
                        "with a `minimizer` property; got a $(typeof(r))"))
end
_local_converged(r::Union{AbstractVector,Tuple}) = missing
_local_converged(r) = hasproperty(r, :converged) ? Bool(getproperty(r, :converged)) : missing

# objective value, Inf where it is undefined (non-finite or a DomainError)
function _objective_value(::Type{T}, objective, x) where {T}
    v = try
        objective(x)
    catch err
        err isa DomainError || rethrow()
        return T(Inf)
    end
    v = T(v)
    return isnan(v) ? T(Inf) : v
end

"""
    sumsq_objective(f!, m)

The objective ``‖r(x)‖²`` of an in-place residual `f!(r, x)` with `m` residuals, on the same scale as
[`levenberg_marquardt`](@ref)'s `resnorm`, for use with [`tiktak`](@ref).
"""
sumsq_objective(f!, m::Integer) = x -> (r = Vector{float(eltype(x))}(undef, m); f!(r, x); sum(abs2, r))

# ---- the algorithm ------------------------------------------------------------------------------

"""
    tiktak(objective, local_solver, lower, upper; kwargs...) -> TikTakResult

Global minimization of `objective(x)` over the box `lower ≤ x ≤ upper` by TikTak (Arnoud, Guvenen &
Kleineberg 2019), a multistart method. Sobol points screen the box, and local searches run from the
best of them, each blended toward the best minimum found so far. It is a port of the authors' Fortran
implementation.

`local_solver(x0)` runs any local optimizer from `x0`. It returns the minimizer, a tuple whose first
entry is the minimizer, or a result with a `minimizer` property (and optionally `converged`), such as
[`levenberg_marquardt`](@ref)'s `LMResult`. TikTak evaluates `objective` at every minimizer to rank
them, so the solver's own reported value does not matter. The box is where starts come from; the
local solver itself may leave it.

```julia
f!(r, b) = ...                                         # m residuals
res = tiktak(sumsq_objective(f!, m), x0 -> levenberg_marquardt(f!, x0, m), lower, upper; n_local = 50)
res.minimizer, res.minimum
```

# Keywords (Fortran defaults)

Pre-test
- `n_sobol = 500`: the most Sobol points to evaluate.
- `n_legitimate = n_sobol`: stop the pre-test once this many points are legitimate.
- `max_objective = Inf`: a point is legitimate if its value is finite and at most this. Points
  where the objective is NaN, infinite or raises a `DomainError` never are.

Local stage
- `n_local = min(200, n_sobol)`: the number of local searches from Sobol points (K*), taken from
  best to worst. There are fewer if fewer points are legitimate.
- `x0 = nothing`: an initial guess. If given, it is the first start, as one search on top of
  `n_local`. It counts in the blending schedule, as in the Fortran code: it is k = 1, and the best
  Sobol point is k = 2.
- `theta_min = 0.10`, `theta_max = 0.95`, `theta_power = 0.5`: the blending weight
  `θₖ = min(max(theta_min, (k/K)^theta_power), theta_max)`, where `K` is the number of searches
  before the polish (`n_local`, plus one with `x0`).
- `theta = nothing`: or any function `(k, K) -> θ` instead.
- `selection = :best`: blend toward the best minimum so far. `:lottery` instead blends toward one
  of the best `lottery_points` minima, drawn with probability ∝ 1/rank.
- `lottery_points = n_local`.
- `rng = Random.Xoshiro(0)`: random numbers for the lottery.
- `polish = true`: a last local search from the best minimum.

Other
- `nworkers = 1`: run this many local searches (and pre-test evaluations) at once on threads,
  asynchronously. Each start blends toward the best minimum known when it is launched. The objective
  and the local solver must then be thread-safe, and the result can depend on timing.
- `verbose = false`: print one line per local search.
"""
function tiktak(objective, local_solver, lower::AbstractVector{<:Real}, upper::AbstractVector{<:Real};
                n_sobol::Integer = 500,
                n_legitimate::Integer = n_sobol,
                max_objective::Real = Inf,
                n_local::Integer = min(200, n_sobol),
                x0::Union{Nothing,AbstractVector{<:Real}} = nothing,
                theta_min::Real = 0.10,
                theta_max::Real = 0.95,
                theta_power::Real = 0.5,
                theta = nothing,
                selection::Symbol = :best,
                lottery_points::Integer = n_local,
                rng::AbstractRNG = Random.Xoshiro(0),
                polish::Bool = true,
                nworkers::Integer = 1,
                verbose::Bool = false)
    n = length(lower)
    n >= 1 && length(upper) == n ||
        throw(ArgumentError("lower and upper must be nonempty and of equal length"))
    all(i -> isfinite(lower[i]) && isfinite(upper[i]) && lower[i] < upper[i], 1:n) ||
        throw(ArgumentError("the box must be finite with lower < upper in every coordinate"))
    x0 === nothing || length(x0) == n || throw(ArgumentError("x0 must have length $n"))
    n_sobol >= 1 || throw(ArgumentError("n_sobol must be ≥ 1"))
    n_legitimate >= 1 || throw(ArgumentError("n_legitimate must be ≥ 1"))
    n_local >= 1 || throw(ArgumentError("n_local must be ≥ 1"))
    0 <= theta_min <= theta_max <= 1 || throw(ArgumentError("need 0 ≤ theta_min ≤ theta_max ≤ 1"))
    theta_power > 0 || throw(ArgumentError("theta_power must be > 0"))
    selection in (:best, :lottery) || throw(ArgumentError("selection must be :best or :lottery, got :$selection"))
    lottery_points >= 1 || throw(ArgumentError("lottery_points must be ≥ 1"))
    nworkers >= 1 || throw(ArgumentError("nworkers must be ≥ 1"))

    T = float(promote_type(eltype(lower), eltype(upper), x0 === nothing ? Bool : eltype(x0)))
    θfun = theta === nothing ?
        (k, K) -> T(min(max(theta_min, (k / K)^theta_power), theta_max)) :
        (k, K) -> T(theta(k, K))

    # ---- 1. pre-test on Sobol points, in batches of nworkers ----
    seq = SobolSeq(Float64.(lower), Float64.(upper))
    pts = Vector{T}[]; vals = T[]; nlegit = 0
    legit(v) = isfinite(v) && v <= max_objective
    while length(pts) < n_sobol && nlegit < n_legitimate
        batch = [T.(next!(seq)) for _ in 1:min(nworkers, n_sobol - length(pts))]
        bvals = _parallel_map(p -> _objective_value(T, objective, p), batch, nworkers)
        for (p, v) in zip(batch, bvals)
            (length(pts) < n_sobol && nlegit < n_legitimate) || break
            push!(pts, p); push!(vals, v); nlegit += legit(v)
        end
    end
    calls = length(vals)

    # ---- 2. starts ----
    order = sort(findall(legit, vals); by = i -> vals[i])
    starts = Vector{T}[pts[i] for i in order]
    x0 === nothing || pushfirst!(starts, Vector{T}(x0))
    isempty(starts) && throw(ArgumentError("no Sobol point gave a legitimate objective value " *
                                           "(finite and ≤ max_objective); widen the box, raise max_objective or pass x0"))
    K = min(n_local + (x0 !== nothing), length(starts))      # x0 is a search on top of n_local

    # ---- 3. local stage ----
    lk = ReentrantLock()
    done = TikTakSearch{T}[]                  # completed searches, in completion order
    next_k = Threads.Atomic{Int}(1)

    # The closures below run concurrently on threads. Every variable they assign is declared local:
    # a name also assigned in tiktak's own body would otherwise be one variable shared by all workers
    # (the polish step's search was once called `s`, so workers overwrote each other's results).
    function base_point()                    # under lk; nothing until a minimum exists
        local ok, ranked, L, w, u, i
        ok = filter(s -> isfinite(s.value), done)
        isempty(ok) && return nothing
        if selection === :best
            return ok[argmin([s.value for s in ok])].minimizer
        end
        ranked = sort(ok; by = s -> s.value)
        L = min(length(ranked), lottery_points)
        w = [1 / i for i in 1:L]
        u = rand(rng) * sum(w)
        i = findfirst(>=(u), cumsum(w))
        return ranked[something(i, L)].minimizer
    end

    function run_search(k, cand, θ, xs)
        local res, xm, v, conv
        res = try
            local_solver(copy(xs))
        catch err
            err isa DomainError || rethrow()
            nothing
        end
        xm = res === nothing ? copy(xs) : Vector{T}(_local_minimizer(res))
        v = res === nothing || !all(isfinite, xm) ? T(Inf) : _objective_value(T, objective, xm)
        conv = res === nothing ? false : _local_converged(res)
        return TikTakSearch{T}(k, cand, xs, θ, xm, v, conv, res)
    end

    function worker()
        local k, cand, θ, xs, s
        while true
            k = Threads.atomic_add!(next_k, 1)
            k > K && return
            cand = starts[k]
            θ, xs = lock(lk) do
                b = base_point()
                b === nothing ? (zero(T), copy(cand)) : (θk = θfun(k, K); (θk, θk .* b .+ (1 - θk) .* cand))
            end
            s = run_search(k, cand, θ, xs)
            lock(lk) do
                push!(done, s)
                if verbose
                    best = minimum(t.value for t in done)
                    println(@sprintf("tiktak: search %4d/%d  θ = %.3f  value %.8e  converged %s  best %.8e",
                                     k, K, θ, s.value, s.converged, best))
                end
            end
        end
    end

    if nworkers == 1
        worker()
    else
        @sync for _ in 1:min(nworkers, K)
            Threads.@spawn worker()
        end
    end

    # ---- 4. polish ----
    ib = argmin([s.value for s in done])
    if polish && isfinite(done[ib].value)
        sp = run_search(0, done[ib].minimizer, one(T), copy(done[ib].minimizer))
        push!(done, sp)
        verbose && println(@sprintf("tiktak: polish        value %.8e  converged %s", sp.value, sp.converged))
    end
    calls += length(done)
    ib = argmin([s.value for s in done])
    return TikTakResult{T}(done[ib].minimizer, done[ib].value, ib, done, pts, vals, nlegit, calls)
end

# f over xs, on up to nworkers threads, results in order
function _parallel_map(f, xs, nworkers)
    nworkers == 1 && return map(f, xs)
    tasks = [Threads.@spawn f(x) for x in xs]
    return fetch.(tasks)
end
