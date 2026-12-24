"""
Abstract type that describes Empirical Bayes estimands (which we want to estimate or conduct inference for).
"""
abstract type EBayesTarget end


function (targets::AbstractArray{<:EBayesTarget})(prior)
    [target(prior) for target in targets]
end

abstract type AbstractPosteriorTarget <: EBayesTarget end
abstract type BasicPosteriorTarget <: AbstractPosteriorTarget end

"""
    LinearEBayesTarget <: EBayesTarget

Abstract type that describes Empirical Bayes estimands that are linear functionals of the
prior `G`.
"""
abstract type LinearEBayesTarget <: EBayesTarget end

Base.extrema(::EBayesTarget) = (-Inf, +Inf) # allow distribution-dependent choice?
_support(::LinearEBayesTarget) = Interval(-Inf, +Inf)
location(::LinearEBayesTarget) = nothing


#---------------------------------------------------------------------------------------
# How targets are evaluated
#
# Basic posterior targets: get the posterior, then summarize it.
# Other posterior targets: define `numerator` and `denominator`; the value is their ratio.
# Linear targets: integrate target(μ) against the prior.
#
# A new target only needs target(μ::Number). A method of `posterior_value` provides a shortcut.
# `posterior(Z, prior)` always works: it is numerical if there is no closed form.
#---------------------------------------------------------------------------------------

(target::BasicPosteriorTarget)(prior::Distribution) =
    posterior_value(target, posterior(location(target), prior))

(target::AbstractPosteriorTarget)(prior::Distribution) =
    numerator(target)(prior) / denominator(target)(prior)

(target::LinearEBayesTarget)(prior::Distribution) = by_quadrature(target, prior)

# Only reached if the target does not define target(μ::Number).
(target::EBayesTarget)(::Number) =
    throw(ArgumentError("$(nameof(typeof(target))) is not defined pointwise, i.e., as a function of μ."))

"""
    posterior_value(target, post)

Value of a posterior `target` when the posterior distribution is `post`. By default, this is the
expectation of `target(μ)` for `μ ~ post`. Add a method to provide a shortcut.
"""
posterior_value(target, post) = expectation(target, post)

# E[h(μ)] for μ ~ dbn
expectation(h, dbn::Dirac) = h(dbn.value)
expectation(h, dbn::DiscreteNonParametric) = sum(p * h(μ) for (μ, p) in zip(support(dbn), probs(dbn)))
expectation(h, dbn::ContinuousUnivariateDistribution) = quadgk(μ -> h(μ) * pdf(dbn, μ), minimum(dbn), maximum(dbn))[1]
# Each component uses the shortcut of the target, if it has one.
expectation(h, dbn::MixtureModel) = sum(p * posterior_value(h, c) for (p, c) in zip(probs(dbn), components(dbn)))

"""
    by_quadrature(target, prior; kwargs...)

Compute `target(prior)` by integrating (or summing) against the prior. This never uses conjugacy or
closed-form shortcuts, so it serves as an independent check of `target(prior)`. It is slower, and
can underflow when the sample is far from the prior. `kwargs` are passed to `quadgk`.
"""
function by_quadrature(target::LinearEBayesTarget, prior::ContinuousUnivariateDistribution; kwargs...)
    _interval = intersect(_support(target), _support(prior))
    quadgk(μ -> target(μ) * pdf(prior, μ), leftendpoint(_interval), rightendpoint(_interval); kwargs...)[1]
end

by_quadrature(target::LinearEBayesTarget, prior; kwargs...) = expectation(target, prior)

by_quadrature(target::LinearEBayesTarget, prior::MixtureModel; kwargs...) =
    sum(p * by_quadrature(target, c; kwargs...) for (p, c) in zip(probs(prior), components(prior)))

by_quadrature(target::AbstractPosteriorTarget, prior; kwargs...) =
    by_quadrature(numerator(target), prior; kwargs...) / by_quadrature(denominator(target), prior; kwargs...)


Base.@kwdef struct AffineTransformedLinearTarget{T, I, S} <: LinearEBayesTarget
    a::I = 0
    b::S = 1
    target::T
end

import Base.:*

function Base.:*(s::Number, t::LinearEBayesTarget)
    AffineTransformedLinearTarget(;b=s, target=t)
end

Base.:*(t::LinearEBayesTarget, s::Number) = s*t

(t::AffineTransformedLinearTarget)(μ::Number) = t.b * t.target(μ) + t.a
(t::AffineTransformedLinearTarget)(prior::Distribution) = t.b * t.target(prior) + t.a





"""
	cf(::LinearEBayesTarget, t)

The characteristic function of ``L(\\cdot)``, a `LinearEBayesTarget`, which we define as follows:

For ``L(\\cdot)`` which may be written as ``L(G) = \\int \\psi(\\mu)dG\\mu``
(for a measurable function ``\\psi``) this returns the Fourier transform of ``\\psi``
evaluated at t, i.e., ``\\psi^*(t) = \\int \\exp(it x)\\psi(x)dx``.
Note that ``\\psi^*(t)`` is such that for distributions ``G`` with density ``g``
(and ``g^*`` the Fourier Transform of ``g``) the following holds:
```math
L(G) = \\frac{1}{2\\pi}\\int g^*(\\mu)\\psi^*(\\mu) d\\mu
```
"""
function Distributions.cf(::LinearEBayesTarget, t) end

"""
	PriorDensity(z::Float64) <: LinearEBayesTarget
## Example call
```jldoctest
julia> PriorDensity(2.0)
PriorDensity{Float64}(2.0)
```
## Description
This is the evaluation functional of the density of ``G`` at `z`, i.e.,
``L(G) = G'(z) = g(z)`` or in Julia code `L(G) = pdf(G, z)`.
"""
struct PriorDensity{T} <: LinearEBayesTarget
    μ::T
end

location(target::PriorDensity) = target.μ

function Distributions.cf(target::PriorDensity{<:Real}, t)
    exp(im * location(target) * t)
end

#TODO: Not sure this is the right dispatch one(\mu) instead of e.g. one(Float64)
function (target::PriorDensity{<:Real})(μ::Number)
    location(target) == μ ? one(μ) : zero(μ)
end

function (target::PriorDensity{<:Interval})(μ::Number)
    in(μ, location(target)) ? one(μ) : zero(μ)
end

function (target::PriorDensity)(prior::Distribution)
    StatsDiscretizations.pdf(prior, location(target))
end

Base.extrema(target::PriorDensity) = (0, Inf)
Base.extrema(target::PriorDensity{<:AbstractInterval}) = (0, 1)


"""
	MarginalDensity(Z::EBayesSample) <: LinearEBayesTarget
## Example call
```julia
MarginalDensity(StandardNormalSample(2.0))
```
## Description
Describes the marginal density evaluated at ``Z=z``  (e.g. ``Z=2`` in the example above).
In the example above the sample is drawn from the hierarchical model
```math
\\mu \\sim G, Z \\sim \\mathcal{N}(0,1)
```
In other words, letting ``\\varphi`` the Standard Normal pdf
```math
L(G) = \\varphi \\star dG(z)
```
Note that `2.0` has to be wrapped inside `StandardNormalSample(2.0)` since this target
depends not only on `G` and the location, but also on the likelihood.
"""
struct MarginalDensity{T} <: LinearEBayesTarget
    Z::T
end

location(target::MarginalDensity) = target.Z

function (target::MarginalDensity)(μ::Number)
    likelihood(location(target), μ)
end

function (target::MarginalDensity)(prior::Distribution)
    pdf(prior, location(target))
end





location(target::AbstractPosteriorTarget) = target.Z


"""
    Base.denominator(target::BasicPosteriorTarget)

Suppose a posterior target ``\\theta_G(z)``, such as the posterior mean can be written as:
```math
\\theta_G(z) = \\frac{ a_G(z)}{f_G(z)} = \\frac{ \\int h(\\mu)dG(\\mu)}{\\int p(z \\mid \\mu)dG(\\mu)}.
```

For example, for the posterior mean ``h(\\mu) =  \\mu \\cdot p(z \\mid \\mu)``. Then `Base.denominator`
returns the linear functional representing ``G \\mapsto f_G(z)`` (i.e., typically the marginal density).
Also see [`Base.numerator(::BasicPosteriorTarget)`](@ref).
"""
Base.denominator(target::BasicPosteriorTarget) = MarginalDensity(location(target))

struct PosteriorTargetNumerator{T} <: LinearEBayesTarget
    posterior_target::T
end

location(target::PosteriorTargetNumerator) = location(target.posterior_target)

# The numerator is linear in the prior, which is what optimization over priors needs.
function (post_numerator::PosteriorTargetNumerator)(prior::Distribution)
    target = post_numerator.posterior_target
    target(prior) * denominator(target)(prior)
end

function (post_numerator::PosteriorTargetNumerator)(μ::Number)
    _post = post_numerator.posterior_target
    post_numerator.posterior_target(μ) * denominator(_post)(μ)
end

"""
    Base.numerator(target::BasicPosteriorTarget)

Suppose a posterior target ``\\theta_G(z)``, such as the posterior mean can be written as:
```math
\\theta_G(z) = \\frac{ a_G(z)}{f_G(z)} = \\frac{ \\int h(\\mu)dG(\\mu)}{\\int p(z \\mid \\mu)dG(\\mu)}.
```

For example, for the posterior mean ``h(\\mu) =  \\mu \\cdot p(z \\mid \\mu)``. Then `Base.numerator`
returns the linear functional representing ``G \\mapsto a_G(z)``.
"""
Base.numerator(target::BasicPosteriorTarget) = PosteriorTargetNumerator(target)

"""
    NonlinearPosteriorTarget <: BasicPosteriorTarget

Posterior targets that are not an average of some h(μ) over the posterior, e.g., the posterior variance.
They are not a ratio of linear functionals of the prior, so they have no numerator or denominator.
Confidence intervals need their own method, as `FLocalizationInterval` has for `PosteriorVariance`.
"""
abstract type NonlinearPosteriorTarget <: BasicPosteriorTarget end

Base.numerator(target::NonlinearPosteriorTarget) = _throw_nonlinear(target)
Base.denominator(target::NonlinearPosteriorTarget) = _throw_nonlinear(target)
_throw_nonlinear(target) =
    throw(ArgumentError("$(nameof(typeof(target))) is not a ratio of linear functionals of the prior."))


struct PosteriorTargetNullHypothesis{T,S} <: LinearEBayesTarget
    posterior_target::T
    c::S
end

location(target::PosteriorTargetNullHypothesis) = location(target.posterior_target)

(t::PosteriorTargetNullHypothesis)(μ::Number) =
    numerator(t.posterior_target)(μ) - t.c * denominator(t.posterior_target)(μ)
(t::PosteriorTargetNullHypothesis)(prior::Distribution) =
    numerator(t.posterior_target)(prior) - t.c * denominator(t.posterior_target)(prior)



Base.@kwdef struct AffineTransformedPosteriorTarget{T, I, S} <: BasicPosteriorTarget
    a::I = 0
    b::S = 1
    target::T
end

import Base.:*

function Base.:*(s::Number, t::BasicPosteriorTarget)
    AffineTransformedPosteriorTarget(;b=s, target=t)
end

Base.:*(t::BasicPosteriorTarget, s::Number) = s*t

(t::AffineTransformedPosteriorTarget)(μ::Number) = t.b * t.target(μ) + t.a
(t::AffineTransformedPosteriorTarget)(prior::Distribution) = t.b * t.target(prior) + t.a

location(target::AffineTransformedPosteriorTarget) = location(target.target)
Base.denominator(target::AffineTransformedPosteriorTarget) = denominator(target.target)

"""
    PosteriorDensity(Z::EBayesSample, μ) <: AbstractPosteriorTarget

Type representing the posterior density given Z at ``\\mu``, i.e.,

```math
p_G(\\mu \\mid Z_i = z)
```
"""
struct PosteriorDensity{T,S} <: BasicPosteriorTarget
    Z::T
    μ::S
end

posterior_value(target::PosteriorDensity, post) = pdf(post, target.μ)




"""
    PosteriorMean(Z::EBayesSample) <: AbstractPosteriorTarget

Type representing the posterior mean, i.e.,

```math
E_G[\\mu_i \\mid Z_i = z]
```
"""
struct PosteriorMean{T} <: BasicPosteriorTarget
    Z::T
end

posterior_value(::PosteriorMean, post) = mean(post)

function (postmean::PosteriorMean)(μ::Number)
    μ
end

function Base.show(io::IO, target::PosteriorMean)
    Z = target.Z
    param = primary_parameter(Z)
    print(io, "𝔼[", param," | ", Z,"]")
end

"""
    SymmetrizedPosteriorMean(Z::EBayesSample) <: AbstractPosteriorTarget

Type representing the symmetrized posterior mean, i.e.,

```math
E_{\\text{Symm}[G]}[\\mu \\mid Z=z], \\text{where Symm}[G] := \\varepsilon \\cdot \\mu,  \\varepsilon \\sim \\mathrm{Rademacher}, \\mu \\perp\\varepsilon
```
"""
struct SymmetrizedPosteriorMean{T} <: BasicPosteriorTarget
    Z::T
end

function Base.show(io::IO, target::SymmetrizedPosteriorMean)
    Z = target.Z
    param = primary_parameter(Z)
    print(io, "Symm𝔼[", param," | ", Z,"]")
end


"""
    PosteriorSecondMoment(Z::EBayesSample) <: AbstractPosteriorTarget

Type representing the second moment of the posterior centered around c, i.e.,

```math
E_G[(\\mu_i-c)^2 \\mid Z_i = z]
```
"""
struct PosteriorSecondMoment{T,S} <: BasicPosteriorTarget
    Z::T
    c::S
end

PosteriorSecondMoment(z) = PosteriorSecondMoment(z, zero(Float64))

posterior_value(target::PosteriorSecondMoment, post) = var(post) + abs2(mean(post) - target.c)

function (postmoment::PosteriorSecondMoment)(μ::Number)
    abs2(μ - postmoment.c)
end


"""
    PosteriorVariance(Z::EBayesSample) <: AbstractPosteriorTarget

Type representing the posterior variance, i.e.,

```math
V_G[\\mu_i \\mid Z_i = z]
```

With a [`FLocalizationInterval`](@ref), the confidence interval is based on
``V_G[\\mu_i \\mid Z_i = z] = \\min_c E_G[(\\mu_i - c)^2 \\mid Z_i = z]``. This is Algorithm 2 in the rejoinder of
@ignatiadis2022confidence, except that the upper end is also minimized over ``c``, which can make the interval shorter.
"""
struct PosteriorVariance{T} <: NonlinearPosteriorTarget
    Z::T
end
PosteriorVariance() = PosteriorVariance(missing)

posterior_value(::PosteriorVariance, post) = var(post)


"""
    PosteriorProbability(Z::EBayesSample, s) <: AbstractPosteriorTarget

Type representing the posterior probability, i.e.,

```math
\\Prob_G[\\mu_i \\in s \\mid Z_i = z]
```

"""
struct PosteriorProbability{T,S} <: BasicPosteriorTarget
    Z::T
    s::S
end


posterior_value(target::PosteriorProbability, post) = StatsDiscretizations.pdf(post, target.s)

# A normal posterior with σ = 0 is a point mass. Mixtures may have such components, so average over them.
posterior_value(target::PosteriorProbability, post::Normal) =
    iszero(std(post)) ? target(mean(post)) : StatsDiscretizations.pdf(post, target.s)
posterior_value(target::PosteriorProbability, post::MixtureModel) = expectation(target, post)

function (postprob::PosteriorProbability{T, <:Interval})(μ::Number) where {T}
    _interval = postprob.s
    eltype(_interval)(μ in postprob.s)
end


function Base.extrema(target::PosteriorProbability)
    (0.0, 1.0)
end

# TODO: once we define support for posterior targets as well?
function _support(target::PosteriorTargetNumerator{<:PosteriorProbability})
    target.posterior_target.s
end

"""
    SignedPosteriorTarget{T} <: BasicPosteriorTarget

Posterior targets whose definition depends on the sign of `Z`, e.g., "μ has the same sign as Z".
If only |Z| is observed, they are averaged over the two possible signs.
"""
abstract type SignedPosteriorTarget{T} <: BasicPosteriorTarget end

"""
    SignAgreementProbability(Z) <: AbstractPosteriorTarget

Type representing the probability that the observed z-score and the true stan-
dardized effect share the same sign.
For instance, for folded normal samples with ``z > 0`` this is defined as

```math
P_{G}{\\mu \\cdot Z > 0 \\mid \\abs{Z}=z}
```
And for normal samples with ``z \\neq 0``, this is defined as
```math
P_{G}{\\mu \\cdot Z > 0 \\mid Z=z}
```
At ``z = 0`` we define the sign agreement probability by convention:
for foldednormal sample we define by the continuous extension so that it takes the value of
``1/2 (P_{G}{\\mu > 0 \\mid Z=0} + P_{G}{\\mu < 0 \\mid Z=0})``, 
and for normal samples we define a right-continuous extension, setting it equal to
``P_{G}{\\mu > 0 \\mid Z=0}``.
"""
struct SignAgreementProbability{T} <: SignedPosteriorTarget{T}
    Z::T
end

"""
    ReplicationProbability(Z::EBayesSample) <: AbstractPosteriorTarget

Type representing the probability that a z-score ``Z'`` from a replication achieves 
statistical significance and has the same sign as the original z-score ``Z``.
For instance, for folded normal samples with ``z > 0`` this is defined as
```math
P_{G}{|Z'| > 1.96, ZZ'>0\\mid |Z|=z}
```
And for normal samples with ``z \\neq 0``, this is defined as
```math
P_{G}{|Z'| > 1.96, ZZ'>0\\mid Z=z}
```
At ``z = 0`` we define the replication probability by convention:
for foldednormal sample we define by the continuous extension so that it takes the value of
``1/2 (P_{G}{Z' > 1.96 \\mid Z=0} + P_{G}{Z' < -1.96 \\mid Z=0})``, 
and for normal samples we define a right-continuous extension, setting it equal to
``P_{G}{Z' > 1.96 \\mid Z=0}``.
"""
struct ReplicationProbability{T} <: SignedPosteriorTarget{T}
    Z::T
    function ReplicationProbability(Z::T) where {T}
        _check_z_score(Z)
        new{T}(Z)
    end
end

"""
    FutureCoverageProbability(Z::EBayesSample) <: AbstractPosteriorTarget

Type representing the probability that a 95% confidence interval of z-score ``Z'`` 
from a replication contains the original z-score ``Z``.
For instance, for folded normal samples this is defined as
```math
P_{G}{Z \\in Z' \\pm 1.96\\mid |Z|=z}
```
And for normal samples this is defined as
```math
P_{G}{Z \\in Z' \\pm 1.96 \\mid Z=z}
```
"""
struct FutureCoverageProbability{T} <: SignedPosteriorTarget{T}
    Z::T
    function FutureCoverageProbability(Z::T) where {T}
        _check_z_score(Z)
        new{T}(Z)
    end
end

_check_z_score(Z) = isone(nuisance_parameter(Z)) ||
    throw(ArgumentError("This target is only defined for z-scores, i.e., samples with σ = 1."))

# Some additional linear targets that we keep unexported for now.


struct PriorMean <: LinearEBayesTarget end

(target::PriorMean)(μ::Number) = μ
(target::PriorMean)(prior::Distribution) = mean(prior)

struct PriorSecondMoment <: LinearEBayesTarget end

(target::PriorSecondMoment)(μ::Number) = abs2(μ)
(target::PriorSecondMoment)(prior::Distribution) = abs2(mean(prior)) + var(prior)

# Add some targets that are useful for studying RCTs and predictive power.






# Plotting code

@recipe function f(targets::AbstractVector{<:EBayesTarget}, g)
    length(unique(typeof.(targets))) == 1 || error("Expected homogeneous targets")
    xs = Float64.(location.(targets))
    ys = targets.(g)

    background_color_legend --> :transparent
    foreground_color_legend --> :transparent

    seriestype --> :path
    seriescolor --> "#550133"

    xs, ys
end
