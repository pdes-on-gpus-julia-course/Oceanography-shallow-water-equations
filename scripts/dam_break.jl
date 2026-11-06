include(joinpath(@__DIR__, "run_case.jl"))

function run_circular_dam_break()
    run_case(initialize_circular_dam_break!; output="circular_dam_break.mp4")
end

run_circular_dam_break()
