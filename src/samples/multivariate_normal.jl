"""
    MultivariateNormalSample(Z, Σ)

An observed vector ``Z`` drawn from a multivariate Normal distribution with known covariance matrix ``\\Sigma``.

```math
Z \\sim \\mathcal{N}(\\mu, \\Sigma)
```

The vector ``\\mu`` is assumed unknown. The type above is used when the sample ``Z`` is to be used for estimation or inference of ``\\mu``.

```jldoctest
julia> MultivariateNormalSample([0.5, 1.0], [1.0 0.2; 0.2 2.0])
N([0.5, 1.0]; μ, Σ=[1.0 0.2; 0.2 2.0])
```
"""
struct MultivariateNormalSample{T,S<:AbstractPDMat} <: ContinuousEBayesSample{T}
    Z::T
    Σ::S      # stored with its Cholesky factorization
end

MultivariateNormalSample(Z, Σ::AbstractMatrix) = MultivariateNormalSample(Z, PDMat(Σ))

nuisance_parameter(Z::MultivariateNormalSample) = Z.Σ
primary_parameter(::MultivariateNormalSample) = :μ

likelihood_distribution(Z::MultivariateNormalSample, μ) = MvNormal(μ, Z.Σ)

function Base.show(io::IO, Z::MultivariateNormalSample)
    print(io, "N(", response(Z), "; μ, Σ=", Matrix(Z.Σ), ")")
end

# Conjugate computations
marginalize(Z::MultivariateNormalSample, prior::MvNormal) = MvNormal(mean(prior), cov(prior) + Matrix(Z.Σ))

function posterior(Z::MultivariateNormalSample{<:AbstractVector{<:Number}}, prior::MvNormal)
    A = cov(prior)
    Σ = Matrix(Z.Σ)
    W = A / (A + Σ)      # weight of the observation
    MvNormal(mean(prior) + W * (response(Z) - mean(prior)), Symmetric(W * Σ))
end

posterior_value(::PosteriorProbabilityGreater, post::MvNormal) =
    ccdf(Normal(_mean_difference(post), sqrt(_var_difference(post))), 0)
