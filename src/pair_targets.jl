#-----------------------------------------------------------------------
# Targets that compare two parameters θ = [θ₁, θ₂], e.g., the success probabilities of a
# BivariateBinomialSample or the means of a MultivariateNormalSample.
#-----------------------------------------------------------------------

# θ₁ - θ₂ = c'θ. An error is thrown if θ does not have length 2.
const PAIR_CONTRAST = [1, -1]
_difference(θ) = dot(PAIR_CONTRAST, θ)

# Mean and variance of θ₁ - θ₂
_mean_difference(dbn) = _difference(mean(dbn))
_var_difference(dbn) = dot(PAIR_CONTRAST, cov(dbn), PAIR_CONTRAST)
_var_difference(::Dirac) = 0.0
function _var_difference(dbn::MixtureModel)
    m = _mean_difference(dbn)
    sum(p * (_var_difference(c) + abs2(_mean_difference(c) - m)) for (p, c) in zip(probs(dbn), components(dbn)))
end

"""
    PriorProbabilityGreater() <: LinearEBayesTarget

``P_G[\\theta_1 > \\theta_2]``. For instance, the proportion of employers that favor group 1 over group 2, if
``\\theta_1`` and ``\\theta_2`` are the callback probabilities of the two groups.
"""
struct PriorProbabilityGreater <: LinearEBayesTarget end

(::PriorProbabilityGreater)(θ::AbstractVector) = float(_difference(θ) > 0)

# θ₁ - θ₂ has a Normal distribution if θ does.
expectation(::PriorProbabilityGreater, dbn::MvNormal) =
    ccdf(Normal(_mean_difference(dbn), sqrt(_var_difference(dbn))), 0)

"""
    PriorDifferenceSecondMoment() <: LinearEBayesTarget

``E_G[(\\theta_1 - \\theta_2)^2]``
"""
struct PriorDifferenceSecondMoment <: LinearEBayesTarget end

(::PriorDifferenceSecondMoment)(θ::AbstractVector) = abs2(_difference(θ))
(::PriorDifferenceSecondMoment)(prior::Distribution) = abs2(_mean_difference(prior)) + _var_difference(prior)

"""
    PosteriorProbabilityGreater(Z) <: BasicPosteriorTarget

``P_G[\\theta_1 > \\theta_2 \\mid Z]``. For instance, if `Z` is a [`BivariateBinomialSample`](@ref), the probability that an
employer with callbacks `Z` discriminates against group 2, equation (2.3) in Gu, Ignatiadis and Shaikh (2025), arXiv:2508.13110.
"""
struct PosteriorProbabilityGreater{T} <: BasicPosteriorTarget
    Z::T
end

(::PosteriorProbabilityGreater)(θ::AbstractVector) = float(_difference(θ) > 0)
posterior_value(::PosteriorProbabilityGreater, post) = expectation(PriorProbabilityGreater(), post)

"""
    PosteriorMeanDifference(Z) <: BasicPosteriorTarget

``E_G[\\theta_1 - \\theta_2 \\mid Z]``
"""
struct PosteriorMeanDifference{T} <: BasicPosteriorTarget
    Z::T
end

(::PosteriorMeanDifference)(θ::AbstractVector) = _difference(θ)
posterior_value(::PosteriorMeanDifference, post) = _mean_difference(post)

"""
    PosteriorDifferenceVariance(Z) <: NonlinearPosteriorTarget

``V_G[\\theta_1 - \\theta_2 \\mid Z]``
"""
struct PosteriorDifferenceVariance{T} <: NonlinearPosteriorTarget
    Z::T
end

posterior_value(::PosteriorDifferenceVariance, post) = _var_difference(post)
