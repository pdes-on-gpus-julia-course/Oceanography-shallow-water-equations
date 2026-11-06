include(joinpath(@__DIR__, "run_case.jl"))

function run_planar_dam_break()
    run_case(initialize_planar_dam_break!; output="planar_dam_break.mp4")
end

run_planar_dam_break()
