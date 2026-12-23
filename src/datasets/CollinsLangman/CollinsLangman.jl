export CollinsLangman

"""
    CollinsLangman

25 randomized trials of histamine H2 antagonists for acute upper gastrointestinal hemorrhage. Each trial had
`XT` events among `NT` treated patients, and `XC` events among `NC` controls.

Reference:

> Collins, R. and Langman, M. (1985). Treatment with histamine H2 antagonists in acute upper gastrointestinal
> hemorrhage: implications of randomized trials. *New England Journal of Medicine*, 313(11), 660–666.
"""
module CollinsLangman

using CSV
using ..Empirikos: NonCentralHypergeometricSample


const DATA = joinpath(@__DIR__, "collins_langman_1985.csv")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    Zs = NonCentralHypergeometricSample.(tbl.XC, tbl.NC, tbl.NT, tbl.XC + tbl.XT)
    Zs
end


end
