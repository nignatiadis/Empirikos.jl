export Tacks

"""
    Tacks

Rolls of thumbtacks: a tack landed point up in `x` out of `k = 9` rolls, for 320 combinations of tack, person and surface.

Reference:

> Beckett, L. and Diaconis, P. (1994). Spectral analysis for discrete longitudinal data.
> *Advances in Mathematics*, 103(1), 107–128.
"""
module Tacks

using CSV
using ..Empirikos: BinomialSample

const DATA = joinpath(@__DIR__, "tacks.csv")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    Zs = BinomialSample.(tbl.x, tbl.k)
end

end
