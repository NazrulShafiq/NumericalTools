This repository is built on the [GentzkowLabTemplate](https://github.com/gentzkowlab/GentzkowLabTemplate), © 2024 by Matthew Gentzkow and distributed under the [MIT license](https://github.com/gentzkow/GentzkowLabTemplate/blob/main/LICENSE.txt). 

## NumericalTools.jl

A Julia package of numerical methods for empirical IO estimation.

### Layout

| Path | Contents |
|---|---|
| `src/NumericalTools.jl` | module entry point: includes one entry file per category |
| `0_seeding/` … `4_differentiation/` | source, by category; each has an entry file (e.g. `1_optimization/optimization.jl`) |
| `1_optimization/1a_localsolver/levenberg_marquardt.jl` | local solver: LM with Nielsen damping and geodesic acceleration (port of Weatherization's `rc_lm.m`) |
| `1_optimization/1b_globalsolver/tiktak.jl` | global solver: TikTak multistart (port of the authors' Fortran code), works with any local solver |
| `2_integration/quadrature.jl` | quadrature on a finite interval: Gauss–Legendre/Lobatto/Radau, Chebyshev (Fejér, Clenshaw–Curtis), Newton–Cotes and custom nodes (rules in `gauss/` and `interpolatory/`) |
| `3_interpolation/` | interpolation on a fixed, extendable grid: piecewise Chebyshev and quintic Hermite (the scheme of Weatherization's `cvLattice.m`) |
| `test/` | `runtests.jl`, plus tests mirroring the category folders; NIST StRD data in `test/data/nist_strd/` |

### Setup and tests

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

To use it from another project (e.g. an estimation repo): `pkg> dev /path/to/NumericalTools`.

### Levenberg–Marquardt

```julia
using NumericalTools

# residual r(x) in place, m = number of residuals
f!(r, x) = (r[1] = 10 * (x[2] - x[1]^2); r[2] = 1 - x[1]; r)
res = levenberg_marquardt(f!, [-1.2, 1.0], 2)                 # ForwardDiff Jacobian
res = levenberg_marquardt(f!, [-1.2, 1.0], 2; jacobian = j!)  # analytic: j!(J, x) fills J
res = levenberg_marquardt(f!, [-1.2, 1.0], 2; jacobian = :central, show_trace = true)
res.minimizer, res.resnorm, res.converged
```

For GMM, pass `r(θ) = U * gbar(θ)` with `U = cholesky(Symmetric(W)).U`, so that ‖r‖² = ḡᵀWḡ.
If r is simulated (0/1 choices, few draws) or comes from a loosely solved inner loop, the default
finite-difference step only sees noise: use `jacobian = :central, fd_step = 0.1` to `0.3`. A solve that
"converges" on such a Jacobian returns `status = :noisy_jacobian` and `converged = false`.
All options are documented in the docstring (`?levenberg_marquardt`).

### TikTak (global search around any local solver)

```julia
# Sobol pre-test on the box, then n_local local searches, each blended toward the best minimum so far
res = tiktak(sumsq_objective(f!, m), x0 -> levenberg_marquardt(f!, x0, m), lower, upper;
             n_sobol = 500, n_local = 50)
res.minimizer, res.minimum, res.searches   # every local search, with start, minimizer and value
```

The local solver can be any function `x0 -> result`, where `result` is the minimizer itself, a tuple
starting with it, or a value with a `minimizer` field. All inputs (Sobol points, legitimacy
threshold, K*, the blending schedule, best/lottery selection, polish, threads) are keywords: see
`?tiktak`.

### Quadrature (Gauss–Legendre and other node distributions)

```julia
q = gauss_legendre(20; interval = (0, 1))                           # nodes q.nodes, weights q.weights
q = quadrature_rule(33; nodes = :chebyshev_extrema, interval = (a, b))  # Clenshaw–Curtis
integrate(f, q)                                                     # Σ wᵢ f(xᵢ); f may return an array
integrate(f, a, b, 20; nodes = :lobatto)                            # build the rule and apply it
quadrature_rule(x; interval = (a, b))                               # weights for your own nodes x
```

`nodes` is `:legendre` (default), `:lobatto`, `:radau`, `:chebyshev`, `:chebyshev_extrema`,
`:chebyshev2`, `:uniform` or `:uniform_open`. On [-1, 1] nodes and weights are correctly rounded in
Float16, Float32, Float64 and BigFloat; mapped to (a, b) they are within a rounding or two (see
`?quadrature_rule`, Accuracy). Building a rule costs O(n²), so build it once outside the estimation
loop.

### Interpolation (when the support moves with the parameters)

```julia
const GRID = ChebyshevGrid(1.5)                       # cells of width 1.5, degree 12; or HermiteGrid(0.25)

# f depends on θ: interpolate at every θ, on the cells the points x reach
S = interpolate(v -> f(v, θ), GRID, x)
S(x[1]), derivative(S, x[1])                          # value and exact derivative of the interpolant

# f does not depend on θ: build one table, and extend it when the points leave it
S = interpolate(f, GRID, (-6, 6))
extend!(S, x)                                         # evaluates f at the new nodes only

interpolation_error(S)                                # largest error against f, and where
```

The cells never move, so the objective stays smooth and its Jacobian exact while the range of `x`
changes. Use `ChebyshevGrid` for smooth functions (most accurate per evaluation of `f`), and
`HermiteGrid` for a continuous second derivative or exact values at the knots;
`derivatives = :supplied` lets `f` return `(f, f′, f″)`. ForwardDiff Jacobians work through both, and
`interpolation_weights` gives the pieces of an analytic one. Points outside the computed cells are an
error, never an extrapolation.

## External links

Use this section to document resources external to this repository that are part of the project.

## Running the repository

To get started, follow the steps below. For complete documentation, see the [GentzkowLabTemplate Docs](https://gentzkowlab.github.io/GentzkowLabTemplate/).

### Getting started

1. Clone the repository and move into its directory:

    ```sh
    git clone https://github.com/YourUsername/YourRepoName.git
    cd YourRepoName
    ```

2. Run the setup script to create the local settings file (`local_env.sh`), verify that local executables are correctly installed, and populate input files:

    ```sh
    bash setup.sh
    ```

3. Run the `run_all.sh` script to check that the template runs without error:
    ```
    bash run_all.sh
    ```

### Running modules

This repository is organized into modules, each located in a subdirectory like `1_data/`, `2_analysis/`, etc. Each module contains a `make.sh` script that runs the code in that module from beginning to end.

To run a module, navigate into its folder and run:  

```sh
bash make.sh
```

Each module:
- Reads inputs from its `/input/` directory (populated automatically via `get_inputs.sh`)
- Runs code from its `/source/` directory
- Writes outputs to its `/output/` directory

## Notes

Use this section for additional information.
