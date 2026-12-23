export Surgery

"""
    Surgery

Surgery of 844 cancer patients: `s` of the `n` lymph nodes that were removed were malignant.

Reference:

> Gholami, S. et al. (2015). Number of lymph nodes removed and survival after gastric cancer resection: an analysis
> from the US Gastric Cancer Collaborative. *Journal of the American College of Surgeons*, 221(2), 291–299.
"""
module Surgery

using CSV
using ..Empirikos: BinomialSample

const DATA = joinpath(@__DIR__, "surgery.csv")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    Zs = BinomialSample.(tbl.s, tbl.n)
end

end
