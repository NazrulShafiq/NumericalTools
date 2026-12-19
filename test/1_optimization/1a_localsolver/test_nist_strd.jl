using NumericalTools
using Test

isdefined(@__MODULE__, :read_nist) || include("nist_strd.jl")

# All 27 NIST StRD nonlinear regression problems, both starting values, in three configurations.
#
# Thresholds, in digits of agreement with the certified values (LRE):
#   * parameters ≥ 5. The lowest seen when this was written (2026-12-19, Julia 1.13.5, macOS
#     arm64) was 5.9, on ENSO's b8 (certified SD 0.51 against a value of 0.21); the default
#     f_tol stops there, and f_tol = 0 gives 6.9. Everything else got ≥ 6.3, most 8–11.
#   * residual sum of squares ≥ 8 (lowest seen 9.6). Lanczos1 is exempt: its certified RSS of
#     1.4e-25 sits at the rounding level of its data, so the RSS reached at the true minimum
#     agrees with it to only 0–3 digits (start 1 even goes slightly below it), and the RSS at the
#     11-digit certified parameters is 4e-21 in any precision. Its parameters are still checked;
#     its RSS only needs ≤ 1e-20.
# MGH17 (MGH's Osborne 1) from start 1 runs along the boundary between the certified basin and a
# competing one: a degenerate valley where two exponentials merge (b₄ → b₅, amplitudes cancelling),
# with its floor near ‖r‖² = 7.977e-5. Runs approach that floor slowly, so where they stop depends on
# rounding (7.97809e-5 on macOS with 1-ulp residual noise, 7.97719e-5 on Sherlock). Which basin wins
# depends on rounding too: on macOS arm64 every configuration reaches the certified point, while on
# Sherlock (AMD EPYC, Julia 1.12, under Pkg.test's --check-bounds=yes) the default lands in the
# other one, and under 1-ulp residual noise plain LM lands there in 7 of 50 runs. That start accepts
# either basin (the other one to within 0.1% of its floor); every other case needs the certified
# point.
const ALTERNATIVE_MINIMA = Dict(("MGH17", 1) => 7.977e-5)

const NIST_CONFIGS = [
    "geodesic, finite-difference r''" => (;),
    "geodesic, ForwardDiff r''"       => (; avv = :forwarddiff),
    "plain Nielsen LM"                => (; geodesic = false),
]

@testset "NIST StRD nonlinear regression" begin
    problems = [read_nist(name) for name in NIST_NAMES]
    @testset "data files parse" begin
        @test length(problems) == 27
        for p in problems
            @test length(p.start1) == length(p.start2) == length(p.certified) >= 2
            @test length(p.response) == size(p.X, 1) > 0
            @test isfinite(p.certified_rss)
        end
    end
    for (label, kw) in NIST_CONFIGS
        @testset "$label" begin
            for p in problems, start in (1, 2)
                @testset "$(p.name) start $start" begin
                    res = solve_nist(p, start; kw...)
                    @test res.converged
                    alt = get(ALTERNATIVE_MINIMA, (p.name, start), nothing)
                    if alt !== nothing && min_lre(res.minimizer, p.certified) < 5
                        @test res.resnorm ≈ alt rtol = 1e-3        # the documented competing basin
                    else
                        @test min_lre(res.minimizer, p.certified) >= 5
                        if p.certified_rss < 1e-20
                            @test res.resnorm <= 1e-20
                        else
                            @test lre(res.resnorm, p.certified_rss) >= 8
                        end
                    end
                end
            end
        end
    end
end
