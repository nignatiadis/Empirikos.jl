export Butterfly

"""
    Butterfly

Butterflies collected in Malaya: `y` species were caught exactly `x` times, for `x` up to 24.
Species that were never caught are not observed.

Reference:

> Fisher, R. A., Corbet, A. S. and Williams, C. B. (1943). The relation between the number of species and the number
> of individuals in a random sample of an animal population. *Journal of Animal Ecology*, 12(1), 42–58.
"""
module Butterfly

using CSV
using ..Empirikos: summarize, TruncatedPoissonSample

const DATA = joinpath(@__DIR__, "butterfly.txt")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    summarize(TruncatedPoissonSample.(tbl.x), tbl.y)
end

end
