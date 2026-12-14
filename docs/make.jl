using Literate
using Markdown

output = joinpath(@__DIR__, "build")
source = joinpath(@__DIR__, "planar_dam_break.jl")
page = Literate.markdown(source, output; flavor=Literate.CommonMarkFlavor(),
                         execute=true, credit=false)
cp(joinpath(@__DIR__, "Oceanography.pdf"), joinpath(output, "Oceanography.pdf"); force=true)
open(joinpath(output, "index.html"), "w") do io
    println(io, """<!doctype html>
    <html lang="en"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>A planar dam break in Julia</title>
    <style>html{color-scheme:light dark}body{font:1.05rem/1.65 system-ui;max-width:48rem;margin:3rem auto;padding:0 1rem}pre{overflow:auto;padding:1rem;background:#8882}h1{line-height:1.2}</style>
    </head><body><main>""")
    Markdown.html(io, Markdown.parse(read(page, String)))
    println(io, "</main></body></html>")
end
