export Norberg

"""
    Norberg

Group life insurance in Norway: number of deaths and exposure for 72 occupational groups. The samples use
the exposure divided by 344, as in the R package REBayes.

Reference:

> Norberg, R. (1989). Experience rating in group life insurance. *Scandinavian Actuarial Journal*, 1989(4), 194–224.
"""
module Norberg

using CSV
using ..Empirikos: PoissonSample

const DATA = joinpath(@__DIR__, "norberg.csv")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    PoissonSample.(tbl.Death, tbl.Exposure ./ 344)
end

end
