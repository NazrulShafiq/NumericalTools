using Test

@testset "NumericalTools" begin
    @testset "1_optimization" begin
        include(joinpath("1_optimization", "1a_localsolver", "test_levenberg_marquardt.jl"))
        include(joinpath("1_optimization", "1a_localsolver", "test_nist_strd.jl"))
        include(joinpath("1_optimization", "1b_globalsolver", "test_tiktak.jl"))
    end
    @testset "2_integration" begin
        include(joinpath("2_integration", "2a_quadrature", "test_quadrature.jl"))
    end
    @testset "3_interpolation" begin
        include(joinpath("3_interpolation", "test_interpolation.jl"))
    end
end
