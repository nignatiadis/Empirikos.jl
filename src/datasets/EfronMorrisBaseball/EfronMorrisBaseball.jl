export EfronMorrisBaseball

"""
    EfronMorrisBaseball

Batting averages of 18 baseball players in the 1970 season: hits in their first 45 at bats, and the average over
the remainder of the season. By default, `ebayes_samples` applies a variance-stabilizing transformation, so that the
samples are approximately normal. `ebayes_samples(variance_stabilized=false)` returns the binomial samples.

Reference:

> Efron, B. and Morris, C. (1975). Data analysis using Stein's estimator and its generalizations.
> *Journal of the American Statistical Association*, 70(350), 311–319.
"""
module EfronMorrisBaseball

using CSV
using ..Empirikos: BinomialSample, StandardNormalSample, ntrials, response

const DATA = joinpath(@__DIR__, "EfronMorrisBB.txt")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples(; variance_stabilized=true)
    bb = EfronMorrisBaseball.load_table()
    Zs1 = BinomialSample.(bb.Hits, bb.AtBats)
    Zs = StandardNormalSample.(sqrt(45).* asin.( (2. * response.(Zs1) ./ ntrials.(Zs1)) .-1))
    if variance_stabilized
        return Zs
    else
        return Zs1
    end
end

end
