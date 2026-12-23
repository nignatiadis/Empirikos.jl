export LordCressie

"""
    LordCressie

Scores `x` of 12,990 students on a psychological test with 20 questions. `N1` counts the students with each score.

Reference:

> Lord, F. M. and Cressie, N. (1975). An empirical Bayes procedure for finding an interval estimate.
> *Sankhyā: The Indian Journal of Statistics, Series B*, 37(1), 1–9.
"""
module LordCressie

using CSV
using ..Empirikos: summarize, BinomialSample

const DATA = joinpath(@__DIR__, "lord_cressie_1975.csv")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    summarize(BinomialSample.(tbl.x, 20), tbl.N1)
end

end
