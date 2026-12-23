export ArceoGomezCamposVasquez

"""
    ArceoGomezCamposVasquez

Callbacks to fictitious job applications in Mexico City: 799 job openings, each with applications from
4 women (`C_f` callbacks) and 4 men (`C_m` callbacks). `F` counts the openings with these callbacks.

Reference:

> Arceo-Gomez, E. O. and Campos-Vazquez, R. M. (2014). Race and marriage in the labor market: a discrimination
> correspondence study in a developing country. *American Economic Review*, 104(5), 376–380.
"""
module ArceoGomezCamposVasquez

using CSV
using ..Empirikos: BinomialSample, BivariateBinomialSample, summarize

const DATA = joinpath(@__DIR__, "agcv_counts.csv")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    Z1s = BinomialSample.(tbl.C_f, tbl.N_f) # Female
    Z2s = BinomialSample.(tbl.C_m, tbl.N_m) # Male
    Zs = BivariateBinomialSample.(Z1s, Z2s)
    summarize(Zs, tbl.F)
end


end
