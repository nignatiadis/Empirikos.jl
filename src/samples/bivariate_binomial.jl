"""
    BivariateBinomialSample(Z1::BinomialSample, Z2::BinomialSample)

A pair of independent Binomial samples, each with its own success probability:

```math
Z_1 \\sim \\text{Binomial}(n_1, p_1),\\;\\; Z_2 \\sim \\text{Binomial}(n_2, p_2).
```

``(p_1, p_2)`` is assumed unknown. The type above is used when the pair ``(Z_1, Z_2)`` is to be used for estimation or inference of ``(p_1, p_2)``.

```julia
BivariateBinomialSample(BinomialSample(2, 10), BinomialSample(5, 10))
```
"""
struct BivariateBinomialSample{T,S<:Integer} <: DiscreteEBayesSample{T}
    Z1::BinomialSample{T,S}
    Z2::BinomialSample{T,S}  #TODO: add checks that Z \in {0,...,n}
end

function response(Z::BivariateBinomialSample)
    [response(Z.Z1), response(Z.Z2)]
 end

 function nuisance_parameter(Z::BivariateBinomialSample)
    [nuisance_parameter(Z.Z1), nuisance_parameter(Z.Z2)]
 end

 function set_response(Z::BivariateBinomialSample, znew=missing)
    znew1 = ismissing(znew) ? missing : znew[1]
    znew2 = ismissing(znew) ? missing : znew[2]

    new_Z1 = set_response(Z.Z1, znew1)
    new_Z2 = set_response(Z.Z2, znew2)
    BivariateBinomialSample(new_Z1, new_Z2)
end

function Base.show(io::IO, Z::BivariateBinomialSample)
    resp_Z1 = response(Z.Z1)
    n1 = nuisance_parameter(Z.Z1)
    resp_Z2 = response(Z.Z2)
    n2 = nuisance_parameter(Z.Z2)
   print(io, "ℬ𝒾𝓃(", (resp_Z1, resp_Z2), "; (p₁,p₂), n=", (n1, n2),")")
   # print(io, "ℬ𝒾𝓃(", resp_Z1,"; p₁, n=", n1,")⊗ℬ𝒾𝓃(", resp_Z2,"; p₂, n=", n2,")")
end


function Empirikos.likelihood_distribution(Z::BivariateBinomialSample, p)
    product_distribution(Empirikos.likelihood_distribution(Z.Z1, p[1]), Empirikos.likelihood_distribution(Z.Z2, p[2]))
end

function Empirikos.marginalize(Z::BivariateBinomialSample, prior::Distributions.ProductDistribution)
    product_distribution(
        Empirikos.marginalize(Z.Z1, prior.dists[1]),
        Empirikos.marginalize(Z.Z2, prior.dists[2])
    )
end

function Empirikos.posterior(Z::BivariateBinomialSample, prior::Distributions.ProductDistribution)
    product_distribution(
        Empirikos.posterior(Z.Z1, prior.dists[1]),
        Empirikos.posterior(Z.Z2, prior.dists[2])
    )
end


# Targets about new samples. The file pair_targets.jl has targets that compare p₁ and p₂.

"""
    PredictiveComparison(L, Z::BivariateBinomialSample, compare) <: BasicPosteriorTarget

Probability that `compare(Z₁', Z₂')` holds for new samples ``Z_i' \\sim \\mathrm{Bin}(L, p_i)``, given `Z`.
For instance, `compare` may be `>`.
"""
struct PredictiveComparison{T,F} <: BasicPosteriorTarget
    L::Int
    Z::T
    compare::F
end

function (target::PredictiveComparison)(p::AbstractVector)
    new1, new2 = Binomial(target.L, p[1]), Binomial(target.L, p[2])
    sum(pdf(new1, i) * pdf(new2, j) for i in 0:target.L, j in 0:target.L if target.compare(i, j))
end

"""
    PredictiveOdds(L, Z::BivariateBinomialSample) <: AbstractPosteriorTarget

``P_G[Z_1' > Z_2' \\mid Z] / P_G[Z_1' < Z_2' \\mid Z]`` for new samples ``Z_i' \\sim \\mathrm{Bin}(L, p_i)``.
This is the posterior callback odds ratio, equation (6.1) in Gu, Ignatiadis and Shaikh (2025), arXiv:2508.13110.
"""
struct PredictiveOdds{T} <: AbstractPosteriorTarget
    L::Int
    Z::T
end

Base.numerator(target::PredictiveOdds) = numerator(PredictiveComparison(target.L, target.Z, >))
Base.denominator(target::PredictiveOdds) = numerator(PredictiveComparison(target.L, target.Z, <))
