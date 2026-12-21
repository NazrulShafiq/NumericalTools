# NumericalTools' quadrature rules (2_integration) vs FastGaussQuadrature.jl and QuadGK.jl: accuracy
# and speed of the Gauss nodes and weights, and convergence of every node family.
#
#   julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'     # once
#   julia --project=benchmark benchmark/quadrature_vs_packages.jl [--full]
#
# Part 1  Gauss–Legendre in Float64: gauss_legendre(n) vs FastGaussQuadrature.gausslegendre(n) and
#         QuadGK.gauss(n).
# Part 2  Gauss–Lobatto and Gauss–Radau in Float64: quadrature_rule(n; nodes = :lobatto / :radau) vs
#         FastGaussQuadrature.gausslobatto / gaussradau. Both Radau rules fix the node −1; that is
#         checked at run time, and a rule fixing +1 would be mirrored before comparing.
# Part 3  Relative error of ∫_{-1}^{1} f for every node family, n = 4 … 64, five integrands.
#
# References: 256-bit BigFloat, from eigenvalue methods, so independent of our Newton iteration on
# the Legendre recurrence.
#   Legendre, n ≤ 1000  QuadGK.gauss(BigFloat, n): Golub–Welsch, each eigenvalue of the Jacobi
#                       matrix polished by Newton's method on its characteristic polynomial.
#   Lobatto, Radau      QuadGK.gauss on Golub's (1973) modified Jacobi matrix, whose eigenvalues are
#                       the nodes of the rule with ±1 (Lobatto) or −1 (Radau) fixed.
#   n = 10⁴             a full BigFloat rule takes minutes here (O(n²) multiprecision work), so the
#                       same eigenvalue Newton (QuadGK's internal eigpolyrat and eigvec1!) runs on
#                       sampled nodes only: the 30 nearest each end, where the weights are smallest,
#                       and 30 spread over the rest. A sample can miss the worst node of a rule.
#                       `--full` instead uses OUR OWN BigFloat rules on every node, labelled as such.
#   Integrals           QuadGK.quadgk in BigFloat to rtol 1e-50, checked against closed forms.
# Our own 256-bit rules are compared with the references wherever both are computed, which checks the
# references and our algorithms at once. The weight differences that grow with n there are QuadGK's:
# at n = 1000 its 256-bit weights are 8e-73 off a 512-bit rule, ours 8e-78. Both are far below
# Float64 rounding.
#
# Metrics (Parts 1 and 2)
#   node ulp   max |x − x*| / ulp(x*), x* the exact node; ≤ 0.5 means correctly rounded. An exact
#              node 0 is measured in units of eps(1.0).
#   node abs   max |x − x*|. What a quadrature sum feels (f(x* + δ) ≈ f(x*) + f'δ); rules accurate
#              only in this absolute sense show a large node ulp at the small nodes near 0.
#   node cr    share of nodes equal to x* correctly rounded to Float64
#   wt rel     max |w − w*| / w*
#   wt cr      share of weights equal to w* correctly rounded
#   sym        x[i] == −x[n+1−i] and w[i] == w[n+1−i] bitwise for every i ('—' for Radau)
#   time       best of up to 7 timed runs, after a warm-up call that absorbs compilation; calls
#              under 1 ms are repeated within each run so the clock resolves them. QuadGK.gauss(10⁴)
#              takes ~10 s, so it is timed once.
#   runs       k or k×r: the best of k timed runs (of r calls each)
#
# Part 3 prints an error below 1e-40 (under the reference's own accuracy) as 0: the Float64 sum
# then equals the integral exactly, as for the logit by symmetry.

using NumericalTools, FastGaussQuadrature, QuadGK, LinearAlgebra, Printf
const NT  = NumericalTools
const FGQ = FastGaussQuadrature

const FULL = "--full" in ARGS
const PREC = 256
const T_START = time()

# ---- references ----------------------------------------------------------------------------------

# Exact nodes and weights for the indices idx of an n-node rule (idx = 1:n for a full rule).
struct Reference
    idx::Vector{Int}
    x::Vector{BigFloat}
    w::Vector{BigFloat}
    label::String
end

# Monic Legendre polynomials: π_{k+1} = x π_k − β_k π_{k−1}, Jacobi matrix off-diagonal √β_k.
legendre_β(k) = big(k)^2 / (4 * big(k)^2 - 1)

function monic_legendre(ξ::Real, m::Int)                  # π_0(ξ), …, π_m(ξ)
    ξ = BigFloat(ξ)
    p = zeros(BigFloat, m + 1)
    p[1] = 1
    m >= 1 && (p[2] = ξ)
    for k in 1:m-1
        p[k+2] = ξ * p[k+1] - legendre_β(k) * p[k]
    end
    return p
end

legendre_jacobi(n) = QuadGK.HollowSymTridiagonal([sqrt(legendre_β(k)) for k in 1:n-1])

# Golub (1973); Gautschi, Orthogonal Polynomials (2004) §3.1.1.2. Lobatto: replace the last row of
# J_n so that its characteristic polynomial vanishes at ±1. By symmetry the new diagonal entry is 0
# and the new β is π_{n−1}(1)/π_{n−2}(1).
function lobatto_jacobi(n)
    p = monic_legendre(big(1), n - 1)
    ev = [sqrt(legendre_β(k)) for k in 1:n-1]
    ev[n-1] = sqrt(p[n] / p[n-1])
    return QuadGK.HollowSymTridiagonal(ev)
end

# Radau with −1 fixed: the last diagonal entry becomes −1 − β_{n−1} π_{n−2}(−1)/π_{n−1}(−1).
function radau_jacobi(n)
    p = monic_legendre(big(-1), n - 1)
    dv = zeros(BigFloat, n)
    dv[n] = -1 - legendre_β(n - 1) * p[n-1] / p[n]
    return SymTridiagonal(dv, [sqrt(legendre_β(k)) for k in 1:n-1])
end

full_reference(J, label) = (n = size(J, 1); (x, w) = QuadGK.gauss(J, 2); Reference(collect(1:n), x, w, label))

# Indices to sample in an n-node rule; a symmetric rule needs only its left half (mirrored later).
function sample_indices(n, symmetric)
    hi = symmetric ? cld(n, 2) : n - 30
    ends = symmetric ? collect(1:30) : vcat(1:30, n-29:n)
    return sort(unique(vcat(ends, round.(Int, range(31, hi, length = 30)))))
end

# Eigenvalues idx of J and their Gauss weights 2v₁², by QuadGK's own Newton step on det(λI − J)
# (the loop of QuadGK.eignewt), started from LAPACK's Float64 eigenvalue.
function sampled_reference(J, idx, symmetric, label)
    J64 = SymTridiagonal{Float64}(J)
    v = Vector{BigFloat}(undef, size(J, 1))
    x, w = BigFloat[], BigFloat[]
    for i in idx
        λ = BigFloat(only(eigvals(J64, i:i)))
        for _ in 1:1000
            δ = QuadGK.eigpolyrat(J, λ)
            isfinite(δ) || break
            λ -= δ
            abs(δ) <= 10 * eps(λ) && break
        end
        push!(x, λ)
        push!(w, 2 * QuadGK.eigvec1!(v, J, λ)[1]^2)
    end
    if symmetric                                           # add the mirror images
        n = size(J, 1)
        keep = [k for k in eachindex(idx) if n + 1 - idx[k] != idx[k]]
        idx, x, w = vcat(idx, n + 1 .- idx[keep]), vcat(x, -x[keep]), vcat(w, w[keep])
    end
    return Reference(idx, x, w, label)
end

own_reference(rule, n, label) = ((x, w) = rule(BigFloat, n); Reference(collect(1:n), x, w, label))

with_prec(f) = setprecision(f, BigFloat, PREC)

# ---- metrics -------------------------------------------------------------------------------------

function errors(x::Vector{Float64}, w::Vector{Float64}, ref::Reference, symmetric::Bool)
    ulp(xr) = iszero(xr) ? eps(1.0) : eps(Float64(xr))
    node = maximum(k -> Float64(abs(x[ref.idx[k]] - ref.x[k]) / ulp(ref.x[k])), eachindex(ref.idx))
    nabs = maximum(k -> Float64(abs(x[ref.idx[k]] - ref.x[k])), eachindex(ref.idx))
    wt   = maximum(k -> Float64(abs(w[ref.idx[k]] - ref.w[k]) / ref.w[k]), eachindex(ref.idx))
    ncr  = count(k -> x[ref.idx[k]] == Float64(ref.x[k]), eachindex(ref.idx)) / length(ref.idx)
    wcr  = count(k -> w[ref.idx[k]] == Float64(ref.w[k]), eachindex(ref.idx)) / length(ref.idx)
    n = length(x)
    sym = symmetric ? (all(i -> x[i] == -x[n+1-i] && w[i] == w[n+1-i], 1:n) ? "yes" : "no") : "—"
    return (; node, nabs, wt, ncr, wcr, sym)
end

# max |Δx| and max |Δw|/w between two BigFloat rules on the reference's indices
function agreement(xb, wb, ref::Reference)
    dx = maximum(k -> abs(xb[ref.idx[k]] - ref.x[k]), eachindex(ref.idx))
    dw = maximum(k -> abs(wb[ref.idx[k]] - ref.w[k]) / ref.w[k], eachindex(ref.idx))
    return Float64(dx), Float64(dw)
end

# ---- timing --------------------------------------------------------------------------------------

# make(n) -> (x, w). Returns the output of the first timed call and the best time per call.
function timed(make, n)
    make(5)                                                # compilation does not depend on n
    t0 = time_ns(); out = make(n); t1 = (time_ns() - t0) / 1e9
    t1 > 2 && return out, t1, "1"
    reps = t1 < 1e-3 ? ceil(Int, 1e-3 / max(t1, 1e-8)) : 1
    k = t1 * reps > 0.2 ? 3 : 7
    best = Inf
    for _ in 1:k
        t0 = time_ns()
        for _ in 1:reps
            make(n)
        end
        best = min(best, (time_ns() - t0) / 1e9 / reps)
    end
    return out, best, reps == 1 ? string(k) : "$k×$reps"
end

fmt_time(t) = t < 1e-6 ? @sprintf("%.0f ns", 1e9t) : t < 1e-3 ? @sprintf("%.1f µs", 1e6t) :
              t < 1 ? @sprintf("%.1f ms", 1e3t) : @sprintf("%.2f s", t)
fmt_share(s) = s == 1 ? "100%" : @sprintf("%.1f%%", 100s)

# Sorted ascending; a Radau rule fixing +1 is mirrored to fix −1 like ours.
function canonical(x, w; radau = false)
    p = sortperm(x)
    x, w = Float64.(x[p]), Float64.(w[p])
    if radau && x[1] != -1 && x[end] == 1
        x, w = -reverse(x), reverse(w)
    end
    return x, w
end

function print_header()
    @printf("%7s  %-16s %9s %9s %8s %9s %7s %4s %10s  %s\n",
            "n", "rule", "node ulp", "node abs", "node cr", "wt rel", "wt cr", "sym", "time", "runs")
end

function print_row(n, label, e, t, runs)
    @printf("%7s  %-16s %9.2f %9.1e %8s %9.1e %7s %4s %10s  %s\n", n, label, e.node, e.nabs,
            fmt_share(e.ncr), e.wt, fmt_share(e.wcr), e.sym, fmt_time(t), runs)
end

# One table: for each n, a reference, then every contender's accuracy and time.
function gauss_table(title, ns, contenders, reference; symmetric, radau = false, own = nothing)
    println("\n", title)
    print_header()
    checks = String[]
    for n in ns
        ref = reference(n)
        for (label, make) in contenders
            (x, w), t, runs = timed(make, n)
            x, w = canonical(x, w; radau)
            radau && x[1] != -1 && println("  WARNING: ", label, " has no node at −1 for n = ", n)
            print_row(label == first(first(contenders)) ? string(n) : "", label, errors(x, w, ref, symmetric), t, runs)
        end
        is_own = occursin("OUR OWN", ref.label)
        (is_own || length(ref.idx) != n) && println("         reference: ", ref.label)
        if own !== nothing && length(ref.idx) == n && !is_own     # the sampled n = 10⁴ is too costly
            dx, dw = agreement(with_prec(() -> own(BigFloat, n))..., ref)
            push!(checks, @sprintf("%d: %.0e / %.0e", n, dx, dw))
        end
    end
    isempty(checks) || println("  check, our $PREC-bit rule vs the reference (n: max |Δx| / max |Δw|/w):\n    ",
                               join(checks, ",  "))
end

# ---- Part 1: Gauss–Legendre ------------------------------------------------------------------------

const LEGENDRE_N = (5, 10, 20, 50, 100, 500, 1000, 10_000)

function legendre_reference(n)
    with_prec() do
        n <= 1000 && return full_reference(legendre_jacobi(n), "QuadGK.gauss(BigFloat, n)")
        FULL && return own_reference(NT._gauss_legendre, n, "OUR OWN BigFloat rule (--full), all $n nodes")
        idx = sample_indices(n, true)
        sampled_reference(legendre_jacobi(n), idx, true,
                          "QuadGK eigenvalue Newton in BigFloat on $(2length(idx)) sampled nodes of $n")
    end
end

gauss_table("Part 1. Gauss–Legendre nodes and weights, Float64 (references at $PREC bits)",
            LEGENDRE_N,
            ["NumericalTools"  => n -> (r = gauss_legendre(n); (r.nodes, r.weights)),
             "FastGaussQuad."  => n -> FGQ.gausslegendre(n),
             "QuadGK.gauss"    => n -> QuadGK.gauss(n)],
            legendre_reference; symmetric = true, own = NT._gauss_legendre)

# ---- Part 2: Gauss–Lobatto and Gauss–Radau ---------------------------------------------------------

const ENDPOINT_N = (5, 10, 20, 50, 100, 1000, 10_000)

function endpoint_reference(n, jacobi, rule, symmetric)
    with_prec() do
        n <= 1000 && return full_reference(jacobi(n), "QuadGK.gauss on the modified Jacobi matrix")
        FULL && return own_reference(rule, n, "OUR OWN BigFloat rule (--full), all $n nodes")
        idx = sample_indices(n, symmetric)
        sampled_reference(jacobi(n), idx, symmetric,
                          "QuadGK eigenvalue Newton on the modified Jacobi matrix, " *
                          "$(symmetric ? 2length(idx) : length(idx)) sampled nodes of $n")
    end
end

gauss_table("Part 2a. Gauss–Lobatto (±1 included), Float64 (references at $PREC bits)",
            ENDPOINT_N,
            ["NumericalTools" => n -> (r = quadrature_rule(n; nodes = :lobatto); (r.nodes, r.weights)),
             "FastGaussQuad." => n -> FGQ.gausslobatto(n)],
            n -> endpoint_reference(n, lobatto_jacobi, NT._gauss_lobatto, true);
            symmetric = true, own = NT._gauss_lobatto)

gauss_table("Part 2b. Gauss–Radau (−1 included), Float64 (references at $PREC bits)",
            ENDPOINT_N,
            ["NumericalTools" => n -> (r = quadrature_rule(n; nodes = :radau); (r.nodes, r.weights)),
             "FastGaussQuad." => n -> FGQ.gaussradau(n)],
            n -> endpoint_reference(n, radau_jacobi, NT._gauss_radau, false);
            symmetric = false, radau = true, own = NT._gauss_radau)

# ---- Part 3: convergence of every node family -------------------------------------------------------

# (name, f, closed form or nothing); the closed forms are thunks, evaluated at PREC bits
const INTEGRANDS = [
    ("exp(x)",                      exp,                              () -> exp(big(1)) - exp(big(-1))),
    ("1/(1 + 25x²)  (Runge)",       x -> 1 / (1 + 25x^2),             () -> 2 * atan(big(5)) / 5),
    ("|x|³",                        x -> abs(x)^3,                    () -> big(1) / 2),
    ("exp(−100(x − 0.3)²)  (peak)", x -> exp(-100 * (x - 3 // 10)^2), nothing),
    ("1/(1 + exp(−10x))  (logit)",  x -> 1 / (1 + exp(-10x)),         () -> big(1)),   # σ(x) + σ(−x) = 1
]

const FAMILIES = [:legendre => "Gauss–Legendre", :lobatto => "Gauss–Lobatto", :radau => "Gauss–Radau",
                  :chebyshev => "Fejér 1", :chebyshev_extrema => "Clenshaw–Curtis",
                  :chebyshev2 => "Fejér 2", :uniform => "closed Newton–Cotes",
                  :uniform_open => "open Newton–Cotes"]
const CONV_N = (4, 8, 16, 32, 64)

println("\nPart 3. Relative error |Q − I| / |I| of the Float64 rule, ∫_{-1}^{1} f; I from QuadGK.quadgk at $PREC bits")
rules = Dict((fam, n) => quadrature_rule(n; nodes = fam) for (fam, _) in FAMILIES for n in CONV_N)
closed_check = Float64[]
for (name, f, closed) in INTEGRANDS
    I, E = with_prec(() -> quadgk(f, big(-1), big(0), big(3) / 10, big(1); rtol = big(10)^-50, order = 15))
    closed === nothing || push!(closed_check, with_prec(() -> (c = closed(); Float64(abs(I - c) / abs(c)))))
    @printf("\n  f(x) = %s,  I = %.17f\n", name, Float64(I))
    @printf("  %-38s", "nodes"); foreach(n -> @printf("%10s", "n = $n"), CONV_N); println()
    for (fam, classical) in FAMILIES
        @printf("  %-38s", ":$fam ($classical)")
        for n in CONV_N
            Q = integrate(f, rules[(fam, n)])
            err = Float64(abs(big(Q) - I) / abs(I))
            err < 1e-40 ? @printf("%10s", "0") : @printf("%10.1e", err)
        end
        println()
    end
end
@printf("\n  reference check: quadgk vs closed forms (exp, Runge, |x|³, logit), max relative difference %.0e\n",
        maximum(closed_check))

@printf("\ntotal %.0f s\n", time() - T_START)
