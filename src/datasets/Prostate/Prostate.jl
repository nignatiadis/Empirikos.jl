export Prostate

"""
    Prostate

Z-scores of 6,033 genes, from two-sample t-tests that compare the gene expression of 52 prostate cancer patients
and 50 healthy controls.

Reference:

> Singh, D. et al. (2002). Gene expression correlates of clinical prostate cancer behavior.
> *Cancer Cell*, 1(2), 203–209.

See the following monograph for further illustrations of empirical Bayes methods on this dataset:

> Efron, B. (2012). *Large-Scale Inference: Empirical Bayes Methods for Estimation, Testing, and Prediction*.
> Cambridge University Press.
"""
module Prostate

using CSV
using ..Empirikos: MultinomialSummary, StandardNormalSample


const DATA = joinpath(@__DIR__, "prostz.txt")

function load_table()
    CSV.File(DATA)
end

function ebayes_samples()
    tbl = load_table()
    StandardNormalSample.(tbl.Z)
end

end
