# `marginalize` and `posterior` when there is no closed form. Conjugate pairs have more specific methods.
marginalize(Z::EBayesSample, prior::Distribution) = NumericalMarginal(Z, prior)
posterior(Z::EBayesSample, prior::Distribution) = NumericalPosterior(Z, prior)

"""
    NumericalMarginal(Z, prior)

Marginal distribution of `Z` when `μ ~ prior`, computed by integrating the likelihood over the prior.
"""
struct NumericalMarginal{V<:ValueSupport, EB, D} <: UnivariateDistribution{V}
    Z::EB
    prior::D
end

NumericalMarginal(Z::ContinuousEBayesSample, prior) = NumericalMarginal{Continuous, typeof(Z), typeof(prior)}(Z, prior)
NumericalMarginal(Z::DiscreteEBayesSample, prior) = NumericalMarginal{Discrete, typeof(Z), typeof(prior)}(Z, prior)

Distributions.pdf(d::NumericalMarginal, z::Real) = expectation(μ -> pdf(likelihood_distribution(d.Z, μ), z), d.prior)
Distributions.cdf(d::NumericalMarginal, z::Real) = expectation(μ -> cdf(likelihood_distribution(d.Z, μ), z), d.prior)
Distributions.logpdf(d::NumericalMarginal, z::Real) = log(pdf(d, z))

"""
    NumericalPosterior(Z, prior)

Posterior distribution of `μ` given `Z` when `μ ~ prior`, computed by Bayes' rule.
"""
struct NumericalPosterior{EB, D, T} <: ContinuousUnivariateDistribution
    Z::EB
    prior::D
    marginal_density::T
end

NumericalPosterior(Z, prior) = NumericalPosterior(Z, prior, pdf(prior, Z))

Base.minimum(post::NumericalPosterior) = minimum(post.prior)
Base.maximum(post::NumericalPosterior) = maximum(post.prior)

Distributions.pdf(post::NumericalPosterior, μ::Real) = likelihood(post.Z, μ) * pdf(post.prior, μ) / post.marginal_density
Distributions.logpdf(post::NumericalPosterior, μ::Real) = log(pdf(post, μ))
Distributions.cdf(post::NumericalPosterior, μ::Real) = quadgk(x -> pdf(post, x), minimum(post), clamp(μ, extrema(post)...))[1]

Statistics.mean(post::NumericalPosterior) = expectation(identity, post)
function Statistics.var(post::NumericalPosterior)
    m = mean(post)
    expectation(μ -> abs2(μ - m), post)
end
