export Bichsel

"""
    Bichsel

Number of claims `z` in 1961 among 119,853 holders of a Swiss automobile insurance policy.
With `ebayes_samples(combine=true)`, policies with 5 or more claims are grouped together.

Reference:

> Bichsel, F. (1964). Erfahrungs-Tarifierung in der Motorfahrzeughaftpflicht-Versicherung. *Mitteilungen der
> Vereinigung Schweizerischer Versicherungsmathematiker*, 64, 119–130.
"""
module Bichsel

using CSV
using ..Empirikos: PoissonSample, summarize, ExtendedFiniteGridDiscretizer

const DATA = joinpath(@__DIR__, "bichsel.csv")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples(; combine=false)
    tbl = load_table()
    discretizer = combine ? ExtendedFiniteGridDiscretizer(0:5) : identity
    summarize(PoissonSample.(discretizer.(tbl.z)), tbl.count)
end

end
