# NIST StRD nonlinear regression problems: data, certified values and models.
#
# Data files: https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml (US government work,
# public domain), stored unchanged in test/data/nist_strd/ apart from CRLF -> LF.
#
# Accuracy is measured as NIST does, by the log relative error
#     LRE(b, c) = -log10(|b - c| / |c|),
# the number of correct significant digits (capped at 11, the digits NIST certifies).

const NIST_DIR = joinpath(@__DIR__, "..", "..", "data", "nist_strd")

struct NISTProblem
    name::String
    difficulty::String
    response::Vector{Float64}      # y, or log(y) for Nelson
    X::Matrix{Float64}             # observations × predictors
    start1::Vector{Float64}
    start2::Vector{Float64}
    certified::Vector{Float64}
    certified_rss::Float64
end

function read_nist(name::AbstractString)
    lines = readlines(joinpath(NIST_DIR, name * ".dat"))
    start1 = Float64[]; start2 = Float64[]; cert = Float64[]
    rss = NaN; difficulty = ""; data_line = 0
    for (k, line) in enumerate(lines)
        mt = match(r"^\s*b\d+\s*=\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", line)
        if mt !== nothing
            push!(start1, parse(Float64, mt[1])); push!(start2, parse(Float64, mt[2]))
            push!(cert, parse(Float64, mt[3]))
        end
        mr = match(r"Residual Sum of Squares:\s*(\S+)", line)
        mr !== nothing && (rss = parse(Float64, mr[1]))
        md = match(r"(Lower|Average|Higher) Level of Difficulty", line)
        md !== nothing && (difficulty = md[1])
        occursin(r"^\s*Data:\s+y", line) && (data_line = k)
    end
    rows = [parse.(Float64, split(l)) for l in lines[data_line+1:end] if !isempty(strip(l))]
    y = [row[1] for row in rows]
    X = reduce(vcat, (permutedims(row[2:end]) for row in rows))
    response = name == "Nelson" ? log.(y) : y
    return NISTProblem(name, difficulty, response, X, start1, start2, cert, rss)
end

# Model functions μ(b, x), with x one row of X, transcribed from each file's "Model:" section.
const NIST_MODELS = Dict{String,Function}(
    "Misra1a"  => (b, x) -> b[1] * (1 - exp(-b[2] * x[1])),
    "Chwirut2" => (b, x) -> exp(-b[1] * x[1]) / (b[2] + b[3] * x[1]),
    "Chwirut1" => (b, x) -> exp(-b[1] * x[1]) / (b[2] + b[3] * x[1]),
    "Lanczos3" => (b, x) -> b[1] * exp(-b[2] * x[1]) + b[3] * exp(-b[4] * x[1]) + b[5] * exp(-b[6] * x[1]),
    "Gauss1"   => (b, x) -> b[1] * exp(-b[2] * x[1]) + b[3] * exp(-(x[1] - b[4])^2 / b[5]^2) +
                            b[6] * exp(-(x[1] - b[7])^2 / b[8]^2),
    "Gauss2"   => (b, x) -> b[1] * exp(-b[2] * x[1]) + b[3] * exp(-(x[1] - b[4])^2 / b[5]^2) +
                            b[6] * exp(-(x[1] - b[7])^2 / b[8]^2),
    "DanWood"  => (b, x) -> b[1] * x[1]^b[2],
    "Misra1b"  => (b, x) -> b[1] * (1 - (1 + b[2] * x[1] / 2)^(-2)),
    "Kirby2"   => (b, x) -> (b[1] + b[2] * x[1] + b[3] * x[1]^2) / (1 + b[4] * x[1] + b[5] * x[1]^2),
    "Hahn1"    => (b, x) -> (b[1] + b[2] * x[1] + b[3] * x[1]^2 + b[4] * x[1]^3) /
                            (1 + b[5] * x[1] + b[6] * x[1]^2 + b[7] * x[1]^3),
    "Nelson"   => (b, x) -> b[1] - b[2] * x[1] * exp(-b[3] * x[2]),      # response is log(y)
    "MGH17"    => (b, x) -> b[1] + b[2] * exp(-x[1] * b[4]) + b[3] * exp(-x[1] * b[5]),
    "Lanczos1" => (b, x) -> b[1] * exp(-b[2] * x[1]) + b[3] * exp(-b[4] * x[1]) + b[5] * exp(-b[6] * x[1]),
    "Lanczos2" => (b, x) -> b[1] * exp(-b[2] * x[1]) + b[3] * exp(-b[4] * x[1]) + b[5] * exp(-b[6] * x[1]),
    "Gauss3"   => (b, x) -> b[1] * exp(-b[2] * x[1]) + b[3] * exp(-(x[1] - b[4])^2 / b[5]^2) +
                            b[6] * exp(-(x[1] - b[7])^2 / b[8]^2),
    "Misra1c"  => (b, x) -> b[1] * (1 - (1 + 2 * b[2] * x[1])^(-0.5)),
    "Misra1d"  => (b, x) -> b[1] * b[2] * x[1] * ((1 + b[2] * x[1])^(-1)),
    "Roszman1" => (b, x) -> b[1] - b[2] * x[1] - atan(b[3] / (x[1] - b[4])) / π,
    "ENSO"     => (b, x) -> b[1] + b[2] * cos(2π * x[1] / 12) + b[3] * sin(2π * x[1] / 12) +
                            b[5] * cos(2π * x[1] / b[4]) + b[6] * sin(2π * x[1] / b[4]) +
                            b[8] * cos(2π * x[1] / b[7]) + b[9] * sin(2π * x[1] / b[7]),
    "MGH09"    => (b, x) -> b[1] * (x[1]^2 + x[1] * b[2]) / (x[1]^2 + x[1] * b[3] + b[4]),
    "Thurber"  => (b, x) -> (b[1] + b[2] * x[1] + b[3] * x[1]^2 + b[4] * x[1]^3) /
                            (1 + b[5] * x[1] + b[6] * x[1]^2 + b[7] * x[1]^3),
    "BoxBOD"   => (b, x) -> b[1] * (1 - exp(-b[2] * x[1])),
    "Rat42"    => (b, x) -> b[1] / (1 + exp(b[2] - b[3] * x[1])),
    "MGH10"    => (b, x) -> b[1] * exp(b[2] / (x[1] + b[3])),
    "Eckerle4" => (b, x) -> (b[1] / b[2]) * exp(-0.5 * ((x[1] - b[3]) / b[2])^2),
    "Rat43"    => (b, x) -> b[1] / ((1 + exp(b[2] - b[3] * x[1]))^(1 / b[4])),
    "Bennett5" => (b, x) -> b[1] * (b[2] + x[1])^(-1 / b[3]),
)

# In NIST's order: lower, average, then higher difficulty.
const NIST_NAMES = ["Misra1a", "Chwirut2", "Chwirut1", "Lanczos3", "Gauss1", "Gauss2", "DanWood",
                    "Misra1b", "Kirby2", "Hahn1", "Nelson", "MGH17", "Lanczos1", "Lanczos2",
                    "Gauss3", "Misra1c", "Misra1d", "Roszman1", "ENSO", "MGH09", "Thurber",
                    "BoxBOD", "Rat42", "MGH10", "Eckerle4", "Rat43", "Bennett5"]

function nist_residual!(p::NISTProblem)
    model = NIST_MODELS[p.name]
    y, X = p.response, p.X
    return function (r, b)
        @inbounds for i in eachindex(y)
            r[i] = y[i] - model(b, view(X, i, :))
        end
        return r
    end
end

lre(b, c) = b == c ? 11.0 : clamp(-log10(abs(b - c) / abs(c)), 0.0, 11.0)
min_lre(b::AbstractVector, c::AbstractVector) = minimum(lre.(b, c))

# Solve problem p from start 1 or 2. Tolerances are tightened from the defaults only through
# max_iter: NIST's harder problems (MGH10, Bennett5) need thousands of steps from start 1.
function solve_nist(p::NISTProblem, start::Int; kwargs...)
    x0 = start == 1 ? p.start1 : p.start2
    return levenberg_marquardt(nist_residual!(p), x0, length(p.response); max_iter = 10_000, kwargs...)
end
