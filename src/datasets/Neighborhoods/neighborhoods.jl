export Neighborhoods

"""
    Neighborhoods

Estimated effects of growing up in each of 741 US commuting zones on a child's income as an adult, for children of
parents at the 25th percentile of the income distribution (`p25_coef`, with standard error `p25_se`).
The samples are for the 595 zones with an estimate.

Reference:

> Chetty, R. and Hendren, N. (2018). The impacts of neighborhoods on intergenerational mobility II: county-level
> estimates. *The Quarterly Journal of Economics*, 133(3), 1163–1228.
"""
module Neighborhoods

using CSV
using ..Empirikos: NormalSample

const DATA = joinpath(@__DIR__, "neighborhoods.csv")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    has_estimate = .!ismissing.(tbl.p25_coef)
    NormalSample.(Float64.(tbl.p25_coef[has_estimate]), Float64.(tbl.p25_se[has_estimate]))
end

end
