# TikTak's local stage run by several workers at once: every search k = 1 … K must appear exactly
# once, starting from its own candidate (the k-th best legitimate Sobol point). Included by
# test_tiktak.jl, in its own process when that has several threads, else in a child process
# started with 4, since on one thread the workers cannot interleave. Returns true when all agree.
using NumericalTools

function tiktak_workers_agree(; rounds = 5, nworkers = 4, n_local = 40)
    f(x) = sum(abs2, x .- 0.3)
    # a local solver that takes a variable time, so that workers finish out of order
    slow_step(x0) = (sleep(1e-3 * rand()); (minimizer = x0 .+ 0.5 .* (0.3 .- x0),))
    ok = true
    for _ in 1:rounds
        res = tiktak(f, slow_step, [-1.0, -1.0], [1.0, 1.0]; n_sobol = 100, n_local, nworkers, polish = false)
        order = sort(findall(isfinite, res.sobol_values); by = i -> res.sobol_values[i])
        starts = res.sobol_points[order]
        ks = [s.k for s in res.searches]
        ok &= sort(ks) == 1:n_local
        ok &= all(s -> s.candidate == starts[s.k], res.searches)
        ok &= res.objective_calls == length(res.sobol_values) + length(res.searches)
    end
    return ok
end
