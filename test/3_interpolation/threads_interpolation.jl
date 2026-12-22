# One interpolant extended and evaluated from several threads at once. Included by
# test_interpolation.jl, in its own process when that has several threads, else in a child process
# started with 4. Returns (every value equals the serial one, the final tables are identical, no node
# was evaluated twice).
using NumericalTools

function threaded_extension_agrees(; rounds = 20, tasks = 32)
    f(x) = log1p(exp(x)) + sin(x)
    values_ok = tables_ok = once_ok = true
    for grid in (ChebyshevGrid(1.0; degree = 8), HermiteGrid(0.25)), _ in 1:rounds
        calls = Threads.Atomic{Int}(0)
        S = interpolate(x -> (Threads.atomic_add!(calls, 1); f(x)), grid, (0.0, 0.5))
        serial = interpolate(f, grid, (-0.7tasks, 0.9tasks))
        ok = fill(false, tasks)
        Threads.@threads :dynamic for i in 1:tasks
            xs = range(-0.7i, 0.9i, length = 50)
            extend!(S, xs)
            ok[i] = all(x -> S(x) === serial(x), xs)
        end
        values_ok &= all(ok)
        tables_ok &= S.values == serial.values
        once_ok &= calls[] == length(S.values)
    end
    return values_ok, tables_ok, once_ok
end
