using Test

@testset "NumericalTools" begin
    @testset "1_optimization" begin
        include(joinpath("1_optimization", "1a_localsolver", "test_levenberg_marquardt.jl"))
        include(joinpath("1_optimization", "1a_localsolver", "test_nist_strd.jl"))
    end
end
