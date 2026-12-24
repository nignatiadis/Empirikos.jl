export Thyrion

"""
    Thyrion

Number of accidents `z` in one year among 9,461 vehicles insured by La Royale Belge.

Reference:

> Thyrion, P. (1960). Contribution à l'étude du bonus pour non sinistre en assurance automobile.
> *ASTIN Bulletin*, 1(3), 142–162.
"""
module Thyrion

using CSV
using ..Empirikos: PoissonSample, summarize

const DATA = joinpath(@__DIR__, "thyrion.csv")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    summarize(PoissonSample.(tbl.z), tbl.count)
end

end
