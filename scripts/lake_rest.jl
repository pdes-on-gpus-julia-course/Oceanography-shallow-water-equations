include(joinpath(@__DIR__, "run_case.jl"))

function run_lake_at_rest()
    run_case(initialize_lake_at_rest!; output="lake_at_rest.mp4")
end

run_lake_at_rest()
