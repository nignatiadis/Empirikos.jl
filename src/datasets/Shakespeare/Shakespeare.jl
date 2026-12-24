export Shakespeare

"""
    Shakespeare

Words in Shakespeare's works: `ns` distinct words occur exactly `Zs` times, for `Zs` up to 100.
Words that Shakespeare knew but did not use are not observed.

Reference:

> Efron, B. and Thisted, R. (1976). Estimating the number of unseen species: how many words did Shakespeare know?
> *Biometrika*, 63(3), 435–447.
"""
module Shakespeare

using CSV
using ..Empirikos: summarize, TruncatedPoissonSample

const DATA = joinpath(@__DIR__, "shakespeare.csv")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    summarize(TruncatedPoissonSample.(tbl.Zs), tbl.ns)
end

end
