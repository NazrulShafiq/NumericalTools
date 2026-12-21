# Rules that do their work under setprecision, built from several threads at once and serially.
# Included by test_quadrature.jl, in its own process when that has several threads, else in a child
# process started with 4. Returns (the threaded rules equal the serial ones, the default BigFloat
# precision is unchanged).
using NumericalTools

function threaded_rules_agree(; rounds = 3)
    p_default = precision(BigFloat)
    makers = Function[]
    for n in 5:16
        push!(makers, () -> quadrature_rule(n; nodes = :uniform, interval = (0, 3)))
        push!(makers, () -> quadrature_rule(n; nodes = :uniform_open, T = Float32))
        push!(makers, () -> quadrature_rule([-1 + 2 * (k / (n - 1))^2 for k in 0:n-1]))
        push!(makers, () -> quadrature_rule(n; nodes = :chebyshev_extrema, T = BigFloat))
    end
    same(p, q) = p.nodes == q.nodes && p.weights == q.weights && p.interval == q.interval
    serial = [m() for m in makers]
    agree = true
    for _ in 1:rounds
        par = Vector{Any}(undef, length(makers))
        Threads.@threads for i in eachindex(makers)
            par[i] = makers[i]()
        end
        agree &= all(i -> same(par[i], serial[i]), eachindex(makers))
    end
    return agree, precision(BigFloat) == p_default
end
