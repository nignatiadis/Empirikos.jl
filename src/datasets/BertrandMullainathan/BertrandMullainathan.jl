export BertrandMullainathan

"""
    BertrandMullainathan

Callbacks to fictitious job applications in Boston and Chicago: 1,112 job openings, each with 2 applications
under distinctively white names (`C_w` callbacks) and 2 under distinctively Black names (`C_b` callbacks).
`F` counts the openings with these callbacks.

Reference:

> Bertrand, M. and Mullainathan, S. (2004). Are Emily and Greg more employable than Lakisha and Jamal?
> A field experiment on labor market discrimination. *American Economic Review*, 94(4), 991–1013.
"""
module BertrandMullainathan

using CSV
using ..Empirikos: BinomialSample, BivariateBinomialSample, summarize

const DATA = joinpath(@__DIR__, "bm_counts.csv")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    Z1s = BinomialSample.(tbl.C_w, tbl.N_w)
    Z2s = BinomialSample.(tbl.C_b, tbl.N_b)
    Zs = BivariateBinomialSample.(Z1s, Z2s)
    summarize(Zs, tbl.F)
end


end
