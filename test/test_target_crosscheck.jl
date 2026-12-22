# Compare every target with a direct calculation that uses no conjugacy or shortcuts.
# Known failures are marked @test_broken; they turn into errors once fixed, so that we notice.

using Empirikos
using Distributions
using QuadGK
using StatsDiscretizations
using Test

using Empirikos: by_quadrature, PosteriorSecondMoment, PosteriorProbability

const NORMAL_PRIORS = [
    Normal(0.5, 1.2),
    MixtureModel([Normal(0, 0.5), Normal(1, 2)], [0.4, 0.6]),
]
const DISCRETE_PRIOR = DiscreteNonParametric([-1.0, 0.5, 2.0], [0.3, 0.3, 0.4])

const SAMPLE_PRIOR_PAIRS = [
    [(NormalSample(1.5, σ), G) for σ in (1.0, 2.0) for G in [NORMAL_PRIORS; DISCRETE_PRIOR; Dirac(0.7); Uniform(-1, 3)]]
    (FoldedNormalSample(1.5, 1.0), Normal(0.5, 1.2))
    (BinomialSample(3, 10), Beta(2, 3))
    (BinomialSample(3, 10), MixtureModel([Beta(1, 1), Beta(5, 2)], [0.4, 0.6]))
    (BinomialSample(3, 10), DiscreteNonParametric([0.1, 0.4, 0.8], [0.3, 0.3, 0.4]))
    (PoissonSample(3, 2.0), Gamma(2.0, 0.7))
    (PoissonSample(3), DiscreteNonParametric([0.5, 2.0, 4.0], [0.3, 0.3, 0.4]))
    (ScaledChiSquareSample(1.3, 5), Empirikos.InverseScaledChiSquare(1.2, 9.0))
]

@testset "Posterior and linear targets: $(typeof(Z).name.name), $(typeof(G).name.name)" for (Z, G) in SAMPLE_PRIOR_PAIRS
    for target in (PosteriorMean(Z), PosteriorSecondMoment(Z, 0.3), PosteriorProbability(Z, Interval(0.2, 1.7)), 2.0 * PosteriorMean(Z))
        @test target(G) ≈ by_quadrature(target, G) rtol = 1e-6
        @test numerator(target)(G) ≈ by_quadrature(numerator(target), G) rtol = 1e-6
    end

    postmean = by_quadrature(PosteriorMean(Z), G)
    @test PosteriorVariance(Z)(G) ≈ by_quadrature(PosteriorSecondMoment(Z, postmean), G) rtol = 1e-6 atol = 1e-12

    for target in (
        MarginalDensity(Z),
        Empirikos.PriorMean(),
        Empirikos.PriorSecondMoment(),
        Empirikos.PosteriorTargetNullHypothesis(PosteriorMean(Z), 0.6),
        2.0 * Empirikos.PriorMean(),
    )
        @test target(G) ≈ by_quadrature(target, G) rtol = 1e-6 atol = 1e-12
    end
end

@testset "Densities (point masses, so no integration)" begin
    Z = NormalSample(1.5, 1.0)
    for G in NORMAL_PRIORS
        @test PriorDensity(0.4)(G) ≈ pdf(G, 0.4)
        bayes_rule = likelihood(Z, 0.4) * pdf(G, 0.4) / by_quadrature(MarginalDensity(Z), G)
        @test Empirikos.PosteriorDensity(Z, 0.4)(G) ≈ bayes_rule rtol = 1e-6
    end
end

@testset "Far from the prior: numerator / denominator would be 0 / 0" begin
    Z = NormalSample(60.0, 1.0)
    same_component_twice = MixtureModel([Normal(0, 1), Normal(0, 1)], [0.3, 0.7])
    for G in (Normal(0, 1), same_component_twice)
        @test PosteriorMean(Z)(G) ≈ 30
        @test PosteriorVariance(Z)(G) ≈ 0.5
        @test PosteriorSecondMoment(Z, 0.3)(G) ≈ 0.5 + 29.7^2
    end
    @test PosteriorMean(Z)(DISCRETE_PRIOR) ≈ 2
    @test PosteriorSecondMoment(Z, 0.3)(DISCRETE_PRIOR) ≈ 1.7^2
end

# Write h(μ) = E[· | μ, Z] by hand, to have a check that does not depend on the package.
struct HandWrittenTarget{T,F} <: Empirikos.BasicPosteriorTarget
    Z::T
    h::F
end
(target::HandWrittenTarget)(μ::Number) = target.h(μ)

Φ(x) = cdf(Normal(), x)
significant(μ) = 1 - Φ(1.96 - μ)
covered(z, μ) = Φ(z - μ + 1.96) - Φ(z - μ - 1.96)

# For a folded sample, average over the two possible signs of z given μ
function folded(h_plus, h_minus, z)
    μ -> begin
        prob_plus = 1 / (1 + exp(-2 * μ * z)) # = φ(z - μ) / (φ(z - μ) + φ(z + μ))
        prob_plus * h_plus(μ) + (1 - prob_plus) * h_minus(μ)
    end
end

@testset "z-score targets: $(typeof(Z).name.name)" for Z in (NormalSample(1.5, 1.0), FoldedNormalSample(1.5, 1.0))
    z = response(Z)
    h_replication = significant
    h_coverage = μ -> covered(z, μ)
    if Z isa FoldedNormalSample
        h_replication = folded(significant, μ -> significant(-μ), z)
        h_coverage = folded(μ -> covered(z, μ), μ -> covered(-z, μ), z)
    end
    replication = HandWrittenTarget(Z, h_replication)
    coverage = HandWrittenTarget(Z, h_coverage)

    for G in [NORMAL_PRIORS; DISCRETE_PRIOR; Dirac(0.7); Uniform(-1, 3)]
        @test Empirikos.ReplicationProbability(Z)(G) ≈ by_quadrature(replication, G) rtol = 1e-6
        @test Empirikos.FutureCoverageProbability(Z)(G) ≈ by_quadrature(coverage, G) rtol = 1e-6
    end
end

@testset "A new target only needs h(μ)" begin
    target = HandWrittenTarget(NormalSample(1.5, 1.0), cos)
    @test by_quadrature(target, Normal(0, 1)) ≈ exp(-1 / 4) * cos(0.75)
    @test by_quadrature(target, Laplace(0, 1)) ≈ 0.51997718998 rtol = 1e-6
    for G in [NORMAL_PRIORS; DISCRETE_PRIOR; Dirac(0.7); Uniform(-1, 3)]
        @test target(G) ≈ by_quadrature(target, G)
        @test numerator(target)(G) ≈ by_quadrature(numerator(target), G)
    end
    # The marginal density is not implemented for this prior
    @test_broken target(Laplace(0, 1)) ≈ by_quadrature(target, Laplace(0, 1))
end

@testset "z-score targets require σ = 1" begin
    for Z in (NormalSample(1.5, 2.0), FoldedNormalSample(1.5, 2.0))
        @test_throws ArgumentError Empirikos.ReplicationProbability(Z)
        @test_throws ArgumentError Empirikos.FutureCoverageProbability(Z)
    end
end

@testset "Targets that are not a function of μ say so" begin
    Z = NormalSample(1.5, 1.0)
    @test_throws ArgumentError Empirikos.PosteriorDensity(Z, 0.4)(0.4)
    @test_throws ArgumentError by_quadrature(Empirikos.PosteriorDensity(Z, 0.4), Normal())
end
