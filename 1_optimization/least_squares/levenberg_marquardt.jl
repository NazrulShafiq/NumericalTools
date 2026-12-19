# Levenberg–Marquardt for nonlinear least squares,
#
#     minimize  resnorm(x) = ‖r(x)‖²,     r : ℝⁿ → ℝᵐ,
#
# with Nielsen damping and geodesic acceleration (Transtrum & Sethna 2012, arXiv:1201.5885).
#
# Port of rc_lm.m (Weatherization, model/code/estimation_utils/), keeping its design decisions:
#
#   * A TRIAL point is scored with the residual only. The Jacobian is computed once per accepted
#     step, at the trial point, before the move is committed.
#   * A trial is accepted iff resnorm_trial < resnorm (and finite). The gain ratio ρ only drives λ,
#     and it is measured against the predicted reduction of the plain first-order step d, never of
#     the accelerated step d + d₂/2: the quadratic model at d + d₂/2 goes negative whenever d₂ lies
#     along stiff directions, which once made rc_lm reject accelerated steps that had lowered f.
#   * A failed geodesic guard (2‖d₂‖/‖d‖ > geo_alpha) FALLS BACK to the plain step d, leaves λ
#     untouched, and holds off re-probing for `geo_retry` accepted steps. From a cold start the
#     guard fails on most trials, so the engine is plain Nielsen LM there and turns into the
#     accelerated one by itself once it reaches the valley.
#   * D = I by default. Marquardt scaling D = diag(JᵀJ) leaves weakly determined coordinates nearly
#     undamped, which is unsafe from a cold start.
#   * λ₀ is scale-aware, λ₀ = lambda0_rel · max diag(JᵀJ) at x₀, not an absolute constant.
#   * A Jacobian that is non-finite or identically zero at a trial point is a failed evaluation
#     (a "barrier" return), so that trial is rejected; read as data, J = 0 would look like
#     first-order optimality.
#   * Step and function tolerances are relative.
#
# Additionally:
#   * (from cue_solve_tr.m) if, after a rejection, the plain LM step is already below x_tol before
#     it is evaluated, no representable progress is left and the solve stops with :x_tol.
#   * A DAMPING-LIMITED accepted step (λ dᵀDd > dᵀJᵀJd: the step is small because λ is large, not
#     because the problem has converged) never triggers x_tol or f_tol. Without this, a badly
#     scaled valley (MGH's Powell badly scaled from 10·x₀) "converged" in 3 iterations with the
#     gradient still at 4e-6.
#   * λ₀ = lambda0_rel · maxᵢ (JᵀJ)ᵢᵢ / Dᵢ, the same as rc_lm's for D = I and dimensionless for the
#     Marquardt-type scalings (rc_lm scaled λ₀ by max diag(JᵀJ) for every D).
#   * Options rc_lm does not have, all off by default: `scaling = :max_jacobian` (D = running
#     maximum of diag(JᵀJ), Transtrum & Sethna's and MINPACK's choice) and `uphill`
#     (Transtrum & Sethna's acceptance of uphill steps along the previous direction).

# ---------------------------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------------------------

"""
    LMResult

Returned by [`levenberg_marquardt`](@ref).

| field | meaning |
|:--|:--|
| `minimizer` | final iterate x |
| `resnorm` | ‖r(x)‖², the sum of squared residuals (as `lsqnonlin` reports it) |
| `residual`, `jacobian` | r(x) and J(x) at the final iterate |
| `converged` | `true` iff `status` is `:g_tol`, `:x_tol` or `:f_tol` |
| `status`, `message` | why the solve stopped (see [`levenberg_marquardt`](@ref)) |
| `iterations` | accepted steps |
| `rejections` | rejected trials, in total |
| `f_calls` | calls of the residual function: start, trials, geodesic probes, finite-difference columns |
| `jacobian_calls` | Jacobian evaluations: the start point, then one per trial that lowered `resnorm` |
| `jacobian_failures` | trials rejected because the Jacobian there was non-finite or all zero |
| `geodesic_used` | accepted steps that carried the geodesic correction |
| `geodesic_skipped` | geodesic guard failures (plain step taken instead) |
| `lambda` | final damping λ |
| `firstorderopt` | ‖Jᵀr‖∞ at the final iterate |
"""
struct LMResult{T<:AbstractFloat}
    minimizer::Vector{T}
    resnorm::T
    residual::Vector{T}
    jacobian::Matrix{T}
    converged::Bool
    status::Symbol
    message::String
    iterations::Int
    rejections::Int
    f_calls::Int
    jacobian_calls::Int
    jacobian_failures::Int
    geodesic_used::Int
    geodesic_skipped::Int
    lambda::T
    firstorderopt::T
end

function Base.show(io::IO, res::LMResult)
    print(io, "LMResult(status = :", res.status, ", resnorm = ", res.resnorm,
          ", iterations = ", res.iterations, ")")
end

function Base.show(io::IO, ::MIME"text/plain", res::LMResult)
    println(io, "LMResult (", res.converged ? "converged" : "NOT converged", ": ", res.message, ")")
    println(io, "  minimizer:     ", res.minimizer)
    println(io, "  resnorm:       ", res.resnorm)
    println(io, "  firstorderopt: ", res.firstorderopt)
    println(io, "  iterations:    ", res.iterations, " accepted, ", res.rejections, " rejected (",
            res.jacobian_failures, " at a failed Jacobian)")
    println(io, "  calls:         ", res.f_calls, " residual, ", res.jacobian_calls, " Jacobian")
    println(io, "  geodesic:      ", res.geodesic_used, " used, ", res.geodesic_skipped, " skipped")
    print(io,   "  lambda:        ", res.lambda)
end

# ---------------------------------------------------------------------------------------------
# Options and counters
# ---------------------------------------------------------------------------------------------

struct LMOptions{T<:AbstractFloat}
    rule::Symbol            # :nielsen | :sign
    scaling::Symbol         # :identity | :jacobian | :floored | :max_jacobian
    scaling_floor::T
    lambda0::T              # NaN -> scale-aware lambda0_rel * max_i (JᵀJ)_ii / D_i
    lambda0_rel::T
    nu0::T
    geo_alpha::T
    geo_retry::Int
    max_reject::Int
    uphill::T               # 0 = only downhill steps (rc_lm); b > 0 = Transtrum's uphill rule
    g_tol::T
    x_tol::T
    f_tol::T
    max_iter::Int
    max_evals::Int
    jacobian_check::Bool
    show_trace::Bool
end

mutable struct _LMCounters
    f::Int
    jacobian::Int
end

const _LM_MESSAGES = (
    g_tol      = "first-order optimality ‖Jᵀr‖∞ below g_tol",
    x_tol      = "step below x_tol (relative)",
    x_tol_pre  = "LM step below x_tol before evaluation: no representable progress left",
    f_tol      = "relative change in resnorm below f_tol",
    max_iter   = "max_iter accepted steps reached",
    max_evals  = "max_evals function evaluations reached",
    max_reject = "max_reject consecutive rejections",
    callback   = "stopped by callback",
    bad_start  = "start point has a non-finite residual or a non-finite / all-zero Jacobian",
)

# ---------------------------------------------------------------------------------------------
# Residual evaluation. A DomainError (log or sqrt of a negative number, ...) is a failed
# evaluation: the residual becomes NaN and the point is rejected like any non-finite one.
# Every other exception propagates.
# ---------------------------------------------------------------------------------------------

function _residual!(f!, r, x)
    try
        f!(r, x)
    catch err
        err isa DomainError || rethrow()
        fill!(r, eltype(r)(NaN))
    end
    return r
end

_jacobian_ok(J) = all(isfinite, J) && any(!iszero, J)

# ---------------------------------------------------------------------------------------------
# Jacobian: ForwardDiff, finite differences, or user supplied.
# _jacobian!(J, jac, f!, x, r, ctr) fills J at x (r = r(x), already known) and returns false if
# the evaluation raised a DomainError.
# ---------------------------------------------------------------------------------------------

struct ForwardDiffJacobian{F,V,C}
    f!::F
    rbuf::V
    cfg::C
end

function ForwardDiffJacobian(f!, x::Vector{T}, m::Int) where {T}
    rbuf = Vector{T}(undef, m)
    return ForwardDiffJacobian(f!, rbuf, ForwardDiff.JacobianConfig(f!, rbuf, x))
end

struct FiniteDiffJacobian{T}
    central::Bool
    xh::Vector{T}
    rp::Vector{T}
    rm::Vector{T}
end

FiniteDiffJacobian(central::Bool, x::Vector{T}, m::Int) where {T} =
    FiniteDiffJacobian{T}(central, similar(x), Vector{T}(undef, m), Vector{T}(undef, m))

struct UserJacobian{F}
    j!::F
end

function _jacobian!(J, jac::ForwardDiffJacobian, f!, x, r, ctr)
    ctr.jacobian += 1
    try
        ForwardDiff.jacobian!(J, jac.f!, jac.rbuf, x, jac.cfg)
    catch err
        err isa DomainError || rethrow()
        return false
    end
    return true
end

function _jacobian!(J, jac::UserJacobian, f!, x, r, ctr)
    ctr.jacobian += 1
    try
        jac.j!(J, x)
    catch err
        err isa DomainError || rethrow()
        return false
    end
    return true
end

function _jacobian!(J, jac::FiniteDiffJacobian{T}, f!, x, r, ctr) where {T}
    ctr.jacobian += 1
    xh = jac.xh
    copyto!(xh, x)
    h0 = jac.central ? cbrt(eps(T)) : sqrt(eps(T))
    @inbounds for j in eachindex(x)
        xj = x[j]
        h  = h0 * max(abs(xj), one(T))
        xp = xj + h
        xh[j] = xp
        _residual!(f!, jac.rp, xh)
        ctr.f += 1
        if jac.central
            xm = xj - h
            xh[j] = xm
            _residual!(f!, jac.rm, xh)
            ctr.f += 1
            denom = xp - xm                    # the step actually represented in floating point
            for i in axes(J, 1)
                J[i, j] = (jac.rp[i] - jac.rm[i]) / denom
            end
        else
            denom = xp - xj
            for i in axes(J, 1)
                J[i, j] = (jac.rp[i] - r[i]) / denom
            end
        end
        xh[j] = xj
    end
    return true
end

# ---------------------------------------------------------------------------------------------
# Second directional derivative r''(x)[v, v] for geodesic acceleration.
# _avv!(a, av, f!, x, v, r, J, ctr) fills a; a non-finite a makes the guard fall back.
# ---------------------------------------------------------------------------------------------

# rc_lm's probe: one residual call at x + h v,  a ≈ (2/h) ((r(x + h v) − r(x))/h − J v).
struct FiniteDiffAvv{T}
    h::T
    xh::Vector{T}
    rh::Vector{T}
    Jv::Vector{T}
end

FiniteDiffAvv(h::T, x::Vector{T}, m::Int) where {T} =
    FiniteDiffAvv{T}(h, similar(x), Vector{T}(undef, m), Vector{T}(undef, m))

# Exact, by one residual call on hyper-dual numbers x + ε₁v + ε₂v: the ε₁ε₂ coefficient of
# r(x + ε₁v + ε₂v) is vᵀ∇²r v. Needs f! generic in its element type (as ForwardDiff does).
struct _AvvInnerTag end
struct _AvvOuterTag end

struct ForwardDiffAvv{F,TI,TO,D}
    f!::F
    xd::Vector{D}
    rd::Vector{D}
end

function ForwardDiffAvv(f!, x::Vector{T}, m::Int) where {T}
    TI = typeof(ForwardDiff.Tag(_AvvInnerTag(), T))
    D1 = ForwardDiff.Dual{TI,T,1}
    TO = typeof(ForwardDiff.Tag(_AvvOuterTag(), D1))
    D2 = ForwardDiff.Dual{TO,D1,1}
    return ForwardDiffAvv{typeof(f!),TI,TO,D2}(f!, Vector{D2}(undef, length(x)), Vector{D2}(undef, m))
end

struct UserAvv{F}
    avv!::F
end

function _avv!(a, av::FiniteDiffAvv, f!, x, v, r, J, ctr)
    h = av.h
    @. av.xh = x + h * v
    _residual!(f!, av.rh, av.xh)
    ctr.f += 1
    mul!(av.Jv, J, v)
    @. a = (2 / h) * ((av.rh - r) / h - av.Jv)
    return a
end

function _avv!(a, av::ForwardDiffAvv{F,TI,TO}, f!, x, v, r, J, ctr) where {F,TI,TO}
    z = zero(eltype(x))
    @inbounds for i in eachindex(x, v)
        av.xd[i] = ForwardDiff.Dual{TO}(ForwardDiff.Dual{TI}(x[i], v[i]), ForwardDiff.Dual{TI}(v[i], z))
    end
    ctr.f += 1
    try
        av.f!(av.rd, av.xd)
    catch err
        err isa DomainError || rethrow()
        return fill!(a, eltype(a)(NaN))
    end
    @inbounds for i in eachindex(a)
        a[i] = ForwardDiff.partials(ForwardDiff.partials(av.rd[i], 1), 1)
    end
    return a
end

function _avv!(a, av::UserAvv, f!, x, v, r, J, ctr)
    try
        av.avv!(a, x, v)
    catch err
        err isa DomainError || rethrow()
        fill!(a, eltype(a)(NaN))
    end
    return a
end

# ---------------------------------------------------------------------------------------------
# Linear algebra and damping
# ---------------------------------------------------------------------------------------------

# Factor M = A + λ D: Cholesky, or LU if M is not numerically positive definite.
function _factorize!(M, A, D, λ)
    copyto!(M, A)
    @inbounds for i in eachindex(D)
        M[i, i] += λ * D[i]
    end
    C = cholesky!(Hermitian(M, :U), NoPivot(); check = false)
    issuccess(C) && return C
    copyto!(M, A)
    @inbounds for i in eachindex(D)
        M[i, i] += λ * D[i]
    end
    return lu!(M; check = false)
end

# Dhist holds the running maximum of diag(JᵀJ) for :max_jacobian (zeros at the start).
function _scaling!(D, Dhist, scaling::Symbol, floor, A)
    T = eltype(D)
    if scaling === :identity
        fill!(D, one(T))
    elseif scaling === :max_jacobian           # D = running max of diag(JᵀJ), never-seen -> 1
        @inbounds for i in eachindex(D)
            a = A[i, i]
            (isfinite(a) && a > Dhist[i]) && (Dhist[i] = a)
            D[i] = Dhist[i] > 0 ? Dhist[i] : one(T)
        end
    elseif scaling === :jacobian               # Marquardt: D = diag(JᵀJ), flat columns -> 1
        @inbounds for i in eachindex(D)
            a = A[i, i]
            D[i] = (isfinite(a) && a > 0) ? a : one(T)
        end
    else                                       # :floored: D_j = max(‖J_j‖, floor · max_k ‖J_k‖)²
        cmax = zero(T)
        @inbounds for i in eachindex(D)
            c = sqrt(max(A[i, i], zero(T)))
            c = isfinite(c) ? c : zero(T)
            D[i] = c
            cmax = max(cmax, c)
        end
        @inbounds for i in eachindex(D)
            dj = max(D[i], floor * cmax)
            D[i] = dj > 0 ? dj^2 : one(T)
        end
    end
    return D
end

# max_i A_ii / D_i over finite positive entries: λ₀ / lambda0_rel, scale-consistent for every D
function _max_positive_ratio(A, D)
    T = eltype(A)
    best = floatmin(T)
    @inbounds for i in axes(A, 1)
        q = A[i, i] / D[i]
        (isfinite(q) && q > best) && (best = q)
    end
    return best
end

# Transtrum & Sethna's uphill test: accept ft ≥ f if the step continues the last accepted one,
# β = cos(d, d_prev) > 0, and (1 − β)^b · ft < f.
function _uphill_ok(b, d, dprev, ft, f)
    (b > 0 && isfinite(ft)) || return false
    nd, np = norm(d), norm(dprev)
    (nd > 0 && np > 0) || return false
    β = clamp(dot(d, dprev) / (nd * np), -one(nd), one(nd))
    return β > 0 && (1 - β)^b * ft < f
end

# Raise λ after a rejected trial.
@inline _bump(rule::Symbol, λ, ν) = rule === :nielsen ? (λ * ν, 2ν) : (λ * 10, ν)

# ---------------------------------------------------------------------------------------------
# Tracing and callback
# ---------------------------------------------------------------------------------------------

function _geo_note(state, ratio, alpha, retry, wait)
    state == 1 && return @sprintf("  geo 2|d2|/|d| %.2f", ratio)
    state == 2 && return @sprintf("  geo SKIPPED (2|d2|/|d| %.2f > %.2f; plain step, retry after %d)",
                                  ratio, alpha, retry)
    state == 3 && return @sprintf("  geo held (%d)", wait)
    return ""
end

_callback_stop(::Nothing, info) = false
_callback_stop(cb, info) = cb(info) === true

_cb_info(phase, it, x, resnorm, g, stepsize, λ, ρ, ctr, rejections) =
    (phase = phase, iteration = it, x = x, resnorm = resnorm, firstorderopt = norm(g, Inf),
     stepsize = stepsize, lambda = λ, rho = ρ, f_calls = ctr.f, jacobian_calls = ctr.jacobian,
     rejections = rejections)

# ---------------------------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------------------------

"""
    levenberg_marquardt(f!, x0, m; kwargs...) -> LMResult
    levenberg_marquardt(f, x0; kwargs...)     -> LMResult

Minimise ``‖r(x)‖²`` by Levenberg–Marquardt with Nielsen damping and geodesic acceleration
(Transtrum & Sethna 2012). This is a port of `rc_lm.m` (Weatherization): each iteration solves

    (JᵀJ + λD) d = −Jᵀr,        d₂ = −(JᵀJ + λD)⁻¹ Jᵀ r''(x)[d, d],

and tries the step `d + d₂/2` if `2‖d₂‖/‖d‖ ≤ geo_alpha`, else the plain step `d`. A trial is
accepted iff it lowers ``‖r‖²``. The Jacobian is evaluated only at accepted points.

**In-place form**: `f!(r, x)` writes the `m` residuals at `x` into `r`. Use it when `r(x)` is
expensive or allocation matters. **Out-of-place form**: `f(x)` returns the residual vector. It
is called once at `x0` to find `m`. The vectors passed in as `x` are solver buffers: copy one
if you need to keep it.

For GMM, ``ḡ(θ)ᵀ W ḡ(θ)`` is ``‖U ḡ(θ)‖²`` with `U = cholesky(Symmetric(W)).U`, so pass
`r(θ) = U * gbar(θ)`.

# Keywords

Derivatives
- `jacobian = :forwarddiff`: `:forwarddiff`, `:forward` or `:central` finite differences, or a
  function: `(J, x) -> J` in place for `f!`, `x -> J` for `f`. A user Jacobian is always called
  right after the residual at the same `x` (the start point, then each trial that lowered
  ``‖r‖²``), so state computed in `f!` can be cached and reused there, e.g. the mean utilities δ
  of a BLP contraction.
- `geodesic = true`: turn the geodesic acceleration on or off.
- `avv = :finite`: how to get ``r''(x)[v,v]``. `:finite` uses one residual call at `x + geo_h·v`,
  like rc_lm. `:forwarddiff` gives it exactly from one call on nested dual numbers. Or pass a
  function: `(a, x, v) -> a` for `f!`, `(x, v) -> a` for `f`.

Damping
- `rule = :nielsen`: on accept, `λ ← λ·max(1/3, 1 − (2ρ − 1)³)`, `ν ← nu0`. On reject, `λ ← λν`,
  `ν ← 2ν`. `:sign` is lsqnonlin's rule instead: accept → `λ/10`, only if the previous step was
  also accepted; reject → `10λ`.
- `scaling = :identity`: D = I. `:jacobian` is Marquardt's `D = diag(JᵀJ)`, refreshed at every
  accepted step; it is unsafe from a cold start. `:floored` uses
  `D_j = max(‖J_j‖, scaling_floor·max_k‖J_k‖)²`. `:max_jacobian` uses the running maximum of
  diag(JᵀJ) over all accepted points (Transtrum & Sethna; MINPACK).
- `scaling_floor = 0.1`
- `lambda0 = nothing`: the initial λ, absolute. `nothing` means scale-aware:
  `lambda0_rel · maxᵢ (JᵀJ)ᵢᵢ / Dᵢ` at `x0`, which is `lambda0_rel · max diag(JᵀJ)` for D = I.
- `lambda0_rel = 1e-3`
- `nu0 = 2`
- `max_reject = 20`: consecutive rejections before giving up.
- `uphill = 0`: only steps that lower ``‖r‖²`` are accepted (rc_lm). With `uphill = b > 0`, a
  step that raises it is also accepted if it continues the previous accepted step,
  `β = cos(d, d_prev) > 0`, and `(1 − β)^b ‖r_trial‖² < ‖r‖²` (Transtrum & Sethna 2012, §4;
  `b` = 1 or 2). The result is then the best point visited, not the last.

Geodesic acceleration
- `geo_h = 0.1`: finite-difference fraction of the step (used only with `avv = :finite`).
- `geo_alpha = 0.75`: the guard on `2‖d₂‖/‖d‖`.
- `geo_retry = 3`: accepted steps to wait before probing again after a guard failure.

Stopping
- `g_tol = 1e-14`: stop when ``‖Jᵀr‖∞ ≤`` `g_tol`.
- `x_tol = 1e-14`: stop when an accepted step has `‖step‖ ≤ x_tol·max(‖x‖, 1)`, or when, after a
  rejection, the plain LM step is already that small before it is evaluated.
- `f_tol = 1e-14`: stop when an accepted step changes `resnorm` by at most `f_tol·resnorm`.
- Neither the x_tol nor the f_tol test applies to a damping-limited step (`λ dᵀDd > dᵀJᵀJd`):
  that step is small because λ is large, not because x has converged.
- `max_iter = 400`: accepted steps.
- `max_evals = 100_000`: bound on `f_calls + jacobian_calls`.

Other
- `jacobian_check = true`: reject a trial whose Jacobian is non-finite or all zero.
- `callback = nothing`: a function `info -> Bool`, called with a NamedTuple `info`. Its fields:
  `phase` (`:init`, `:iter` after each accepted step, or `:done`), `iteration`, `x`, `resnorm`,
  `firstorderopt`, `stepsize`, `lambda`, `rho`, `f_calls`, `jacobian_calls` and `rejections`.
  Returning `true` stops the solve with status `:callback`.
- `show_trace = false`: print one line per trial, in the format rc_lm prints.

# Status (rc_lm exitflag in brackets)

`:g_tol` [1], `:x_tol` [2], `:f_tol` [3] mean converged. The others: `:max_iter` and
`:max_evals` [0], `:callback` [-1], `:max_reject` [-4], and `:bad_start` [-5], which means the
residual at `x0` is non-finite or the Jacobian there is non-finite or all zero.

A `DomainError` raised by the residual, the Jacobian or `avv` counts as a failed evaluation, and
that point is rejected. Any other exception propagates.
"""
function levenberg_marquardt(f!, x0::AbstractVector, m::Integer;
                             jacobian = :forwarddiff,
                             geodesic::Bool = true,
                             avv = :finite,
                             rule::Symbol = :nielsen,
                             scaling::Symbol = :identity,
                             scaling_floor::Real = 0.1,
                             lambda0::Union{Nothing,Real} = nothing,
                             lambda0_rel::Real = 1e-3,
                             nu0::Real = 2,
                             geo_h::Real = 0.1,
                             geo_alpha::Real = 0.75,
                             geo_retry::Integer = 3,
                             max_reject::Integer = 20,
                             uphill::Real = 0,
                             g_tol::Real = 1e-14,
                             x_tol::Real = 1e-14,
                             f_tol::Real = 1e-14,
                             max_iter::Integer = 400,
                             max_evals::Integer = 100_000,
                             jacobian_check::Bool = true,
                             callback = nothing,
                             show_trace::Bool = false)
    isempty(x0) && throw(ArgumentError("x0 is empty"))
    m >= 1 || throw(ArgumentError("m must be at least 1, got $m"))
    rule in (:nielsen, :sign) || throw(ArgumentError("rule must be :nielsen or :sign, got :$rule"))
    scaling in (:identity, :jacobian, :floored, :max_jacobian) ||
        throw(ArgumentError("scaling must be :identity, :jacobian, :floored or :max_jacobian, got :$scaling"))
    uphill >= 0 || throw(ArgumentError("uphill must be ≥ 0, got $uphill"))

    T = float(eltype(x0))
    x = Vector{T}(x0)                          # always a copy: x0 is never written
    m = Int(m)

    jac = if jacobian === :forwarddiff
        ForwardDiffJacobian(f!, x, m)
    elseif jacobian === :forward || jacobian === :central
        FiniteDiffJacobian(jacobian === :central, x, m)
    elseif jacobian isa Symbol
        throw(ArgumentError("jacobian must be :forwarddiff, :forward, :central or a function, got :$jacobian"))
    else
        UserJacobian(jacobian)
    end

    av = if !geodesic
        nothing
    elseif avv === :finite
        FiniteDiffAvv(T(geo_h), x, m)
    elseif avv === :forwarddiff
        ForwardDiffAvv(f!, x, m)
    elseif avv isa Symbol
        throw(ArgumentError("avv must be :finite, :forwarddiff or a function, got :$avv"))
    else
        UserAvv(avv)
    end

    opts = LMOptions{T}(rule, scaling, T(scaling_floor), lambda0 === nothing ? T(NaN) : T(lambda0),
                        T(lambda0_rel), T(nu0), T(geo_alpha), Int(geo_retry), Int(max_reject),
                        T(uphill), T(g_tol), T(x_tol), T(f_tol), Int(max_iter), Int(max_evals),
                        jacobian_check, show_trace)
    return _lm_solve!(f!, jac, av, x, m, opts, callback)
end

struct _OutOfPlaceResidual{F}
    f::F
end
(w::_OutOfPlaceResidual)(r, x) = copyto!(r, w.f(x))

struct _OutOfPlaceJacobian{F}
    j::F
end
(w::_OutOfPlaceJacobian)(J, x) = copyto!(J, w.j(x))

struct _OutOfPlaceAvv{F}
    a::F
end
(w::_OutOfPlaceAvv)(a, x, v) = copyto!(a, w.a(x, v))

function levenberg_marquardt(f, x0::AbstractVector; jacobian = :forwarddiff, avv = :finite, kwargs...)
    m   = length(f(x0))
    jac = jacobian isa Symbol ? jacobian : _OutOfPlaceJacobian(jacobian)
    av  = avv isa Symbol ? avv : _OutOfPlaceAvv(avv)
    return levenberg_marquardt(_OutOfPlaceResidual(f), x0, m; jacobian = jac, avv = av, kwargs...)
end

# ---------------------------------------------------------------------------------------------
# The solver
# ---------------------------------------------------------------------------------------------

function _lm_solve!(f!::F, jac::JF, av::AF, x::Vector{T}, m::Int, o::LMOptions{T},
                    callback::CB) where {F,JF,AF,T,CB}
    n   = length(x)
    ctr = _LMCounters(0, 0)
    r   = Vector{T}(undef, m);  rt = similar(r);  rdd = similar(r)
    J   = fill(T(NaN), m, n);   Jt = similar(J)
    A   = Matrix{T}(undef, n, n);  M = similar(A)
    D   = ones(T, n);  Dhist = zeros(T, n)
    g   = Vector{T}(undef, n);  d = similar(g);  d2 = similar(g);  step = similar(g);  Ad = similar(g)
    dprev = zeros(T, n)                       # plain step d of the last accepted iteration (uphill)
    xt  = similar(x)
    track_best = o.uphill > 0                 # uphill steps: return the best point, not the last
    xbest = track_best ? similar(x) : T[];  rbest = track_best ? similar(r) : T[]
    Jbest = track_best ? similar(J) : Matrix{T}(undef, 0, 0)

    iterations = 0; rejections = 0; jac_failures = 0
    geo_used = 0; geo_skipped = 0; geo_wait = 0
    stepsize = zero(T); ρ = T(NaN); λ = T(NaN); ν = o.nu0
    prev_success = true
    status = :running; msg = ""

    # ---- start point ----
    _residual!(f!, r, x); ctr.f += 1
    resnorm = dot(r, r)
    if !(isfinite(resnorm) && _jacobian!(J, jac, f!, x, r, ctr) && _jacobian_ok(J))
        status = :bad_start; msg = _LM_MESSAGES.bad_start
        o.show_trace && println(@sprintf("levenberg_marquardt: start point is a barrier point (resnorm %.3e) -- nothing to optimise", resnorm))
        return LMResult{T}(x, resnorm, r, J, false, status, msg, 0, 0, ctr.f, ctr.jacobian, 0, 0, 0,
                           λ, T(NaN))
    end
    mul!(A, transpose(J), J)
    mul!(g, transpose(J), r)
    _scaling!(D, Dhist, o.scaling, o.scaling_floor, A)
    λ = isnan(o.lambda0) ? o.lambda0_rel * _max_positive_ratio(A, D) : o.lambda0
    fbest = resnorm
    if track_best
        copyto!(xbest, x); copyto!(rbest, r); copyto!(Jbest, J)
    end

    if o.show_trace
        println(@sprintf("levenberg_marquardt: rule=%s scaling=%s lambda0=%.3e geodesic=%s | n=%d m=%d | resnorm0=%.6e",
                         o.rule, o.scaling, λ, AF === Nothing ? "off" : string(nameof(AF)), n, m, resnorm))
    end
    if CB !== Nothing &&
       _callback_stop(callback, _cb_info(:init, 0, x, resnorm, g, stepsize, λ, ρ, ctr, rejections))
        status = :callback; msg = _LM_MESSAGES.callback
    end

    while status === :running
        if norm(g, Inf) <= o.g_tol
            status = :g_tol; msg = _LM_MESSAGES.g_tol; break
        end
        if iterations >= o.max_iter
            status = :max_iter; msg = _LM_MESSAGES.max_iter; break
        end
        if ctr.f + ctr.jacobian >= o.max_evals
            status = :max_evals; msg = _LM_MESSAGES.max_evals; break
        end
        _scaling!(D, Dhist, o.scaling, o.scaling_floor, A)

        nrej = 0; accepted = false; uphill_step = false; damping_limited = false
        geo_state = 0; geo_ratio = T(NaN); ft = T(NaN)
        while !accepted
            fact = _factorize!(M, A, D, λ)
            @. d = -g
            ldiv!(fact, d)
            if !all(isfinite, d)
                λ, ν = _bump(o.rule, λ, ν); nrej += 1; rejections += 1
                o.show_trace && println(@sprintf("  it %4d  REJ  (step not finite)  lambda -> %.3e", iterations + 1, λ))
                if nrej >= o.max_reject
                    status = :max_reject; msg = _LM_MESSAGES.max_reject; break
                end
                continue
            end
            if nrej > 0 && norm(d) <= o.x_tol * max(norm(x), one(T))
                status = :x_tol; msg = _LM_MESSAGES.x_tol_pre; break
            end

            # predicted reduction of ½‖r‖² by the FIRST-ORDER step d: positive by construction
            mul!(Ad, A, d)
            dAd = dot(d, Ad)
            pred1 = -dot(d, g) - dAd / 2
            pred1 > 0 || (pred1 = floatmin(T))
            dDd = zero(T)
            @inbounds for i in eachindex(d)
                dDd += D[i] * d[i]^2
            end
            damping_limited = λ * dDd > dAd        # the step is short because λ is large

            copyto!(step, d)
            geo_state = 0; geo_ratio = T(NaN)
            if AF !== Nothing
                if geo_wait == 0
                    _avv!(rdd, av, f!, x, d, r, J, ctr)
                    mul!(d2, transpose(J), rdd)
                    @. d2 = -d2
                    ldiv!(fact, d2)
                    geo_ratio = 2 * norm(d2) / max(norm(d), floatmin(T))
                    if all(isfinite, d2) && geo_ratio <= o.geo_alpha
                        @. step = d + d2 / 2
                        geo_state = 1
                    else
                        # FALL BACK to the plain LM step: λ is not touched
                        geo_skipped += 1; geo_wait = o.geo_retry; geo_state = 2
                    end
                else
                    geo_state = 3
                end
            end

            @. xt = x + step
            _residual!(f!, rt, xt); ctr.f += 1          # TRIAL: residual only
            ft = dot(rt, rt)
            barrier = false
            downhill = isfinite(ft) && ft < resnorm
            uphill_step = !downhill && iterations > 0 && _uphill_ok(o.uphill, d, dprev, ft, resnorm)
            if downhill || uphill_step
                # take the Jacobian at the trial point BEFORE committing, and check it
                jok = _jacobian!(Jt, jac, f!, xt, rt, ctr)
                if jok && (!o.jacobian_check || _jacobian_ok(Jt))
                    ρ = (resnorm - ft) / (2 * pred1)    # actual / first-order-predicted reduction
                    accepted = true
                else
                    barrier = true
                end
            end
            if !accepted
                λ, ν = _bump(o.rule, λ, ν); nrej += 1; rejections += 1
                barrier && (jac_failures += 1)
                if o.show_trace
                    note = _geo_note(geo_state, geo_ratio, o.geo_alpha, o.geo_retry, geo_wait)
                    if barrier
                        println(@sprintf("  it %4d  REJ  BARRIER at trial: resnorm_trial %.6e but Jacobian failed  step %.3e%s  lambda -> %.3e   [f %d, J %d]",
                                         iterations + 1, ft, norm(step), note, λ, ctr.f, ctr.jacobian))
                    else
                        println(@sprintf("  it %4d  REJ  resnorm_trial %.6e >= resnorm %.6e  step %.3e%s  lambda -> %.3e   [f %d, J %d]",
                                         iterations + 1, ft, resnorm, norm(step), note, λ, ctr.f, ctr.jacobian))
                    end
                end
                if nrej >= o.max_reject
                    status = :max_reject; msg = _LM_MESSAGES.max_reject; break
                end
                if ctr.f + ctr.jacobian >= o.max_evals
                    status = :max_evals; msg = _LM_MESSAGES.max_evals; break
                end
            end
        end
        accepted || break

        # ---- accepted: commit. r and J at the new point were already taken and checked. ----
        x, xt = xt, x
        r, rt = rt, r
        J, Jt = Jt, J
        fprev = resnorm; resnorm = ft
        stepsize = norm(step); iterations += 1
        copyto!(dprev, d)
        mul!(A, transpose(J), J)
        mul!(g, transpose(J), r)
        if track_best && resnorm < fbest
            fbest = resnorm
            copyto!(xbest, x); copyto!(rbest, r); copyto!(Jbest, J)
        end
        if o.rule === :nielsen
            λ = max(λ * max(one(T) / 3, 1 - (2ρ - 1)^3), floatmin(T)); ν = o.nu0
        elseif prev_success                       # lsqnonlin: no decrease after a reject
            λ = max(λ / 10, eps(T))
        end
        prev_success = nrej == 0
        geo_state == 1 && (geo_used += 1)
        geo_wait > 0 && (geo_wait -= 1)

        if o.show_trace
            println(@sprintf("  it %4d  %s  resnorm %.6e  opt %.3e  step %.3e  lambda %.3e  rho %.3f%s  rej-before %d   [f %d, J %d]",
                             iterations, uphill_step ? "ACC (uphill)" : "ACC", resnorm, norm(g, Inf), stepsize, λ, ρ,
                             _geo_note(geo_state, geo_ratio, o.geo_alpha, o.geo_retry, geo_wait),
                             nrej, ctr.f, ctr.jacobian))
        end
        if CB !== Nothing &&
           _callback_stop(callback, _cb_info(:iter, iterations, x, resnorm, g, stepsize, λ, ρ, ctr, rejections))
            status = :callback; msg = _LM_MESSAGES.callback; break
        end
        if !damping_limited && stepsize <= o.x_tol * max(norm(x), one(T))
            status = :x_tol; msg = _LM_MESSAGES.x_tol; break
        end
        if !damping_limited && abs(fprev - resnorm) <= o.f_tol * max(resnorm, floatmin(T))
            status = :f_tol; msg = _LM_MESSAGES.f_tol; break
        end
    end

    if track_best && fbest < resnorm              # an uphill step was the last move: go back
        copyto!(x, xbest); copyto!(r, rbest); copyto!(J, Jbest); resnorm = fbest
        mul!(g, transpose(J), r)
    end

    CB !== Nothing && callback(_cb_info(:done, iterations, x, resnorm, g, stepsize, λ, ρ, ctr, rejections))
    if o.show_trace
        println(@sprintf("levenberg_marquardt: done -- %s (it %d, f calls %d, J calls %d, rejected %d of which Jacobian failures %d, geodesic used %d / skipped %d, resnorm %.6e)",
                         msg, iterations, ctr.f, ctr.jacobian, rejections, jac_failures, geo_used, geo_skipped, resnorm))
    end
    converged = status === :g_tol || status === :x_tol || status === :f_tol
    return LMResult{T}(x, resnorm, r, J, converged, status, msg, iterations, rejections, ctr.f,
                       ctr.jacobian, jac_failures, geo_used, geo_skipped, λ, norm(g, Inf))
end
