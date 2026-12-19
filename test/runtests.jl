using Test

@testset "NumericalTools" begin
    @testset "1_optimization" begin
        include(joinpath("1_optimization", "test_levenberg_marquardt.jl"))
        include(joinpath("1_optimization", "test_nist_strd.jl"))
    end
end
