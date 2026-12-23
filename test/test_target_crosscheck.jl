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
    @test_throws ArgumentError numerator(PosteriorVariance(Z))
    @test_throws ArgumentError denominator(2.0 * PosteriorVariance(Z))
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

# Symmetrize the prior density by hand, then compute the ordinary posterior mean.
function symmetrized_mean_by_hand(z, σ, G::ContinuousUnivariateDistribution)
    g(μ) = (pdf(G, μ) + pdf(G, -μ)) / 2
    integral(h) = quadgk(μ -> h(μ) * pdf(Normal(μ, σ), z) * g(μ), -30, -3, -1, 0, 1, 3, 30)[1]
    integral(identity) / integral(one)
end
function symmetrized_mean_by_hand(z, σ, G)
    μs = [support(G); -support(G)]
    ws = [probs(G); probs(G)] .* pdf.(Normal.(μs, σ), z)
    sum(ws .* μs) / sum(ws)
end

@testset "Symmetrized posterior mean" begin
    symm(Z) = Empirikos.SymmetrizedPosteriorMean(Z)
    asymmetric_mixture = MixtureModel([Normal(1, 1), Normal(-2, 0.5)], [0.3, 0.7])
    for z in (1.5, -0.8), σ in (1.0, 2.0)
        target = symm(NormalSample(z, σ))
        for G in [NORMAL_PRIORS; asymmetric_mixture; DISCRETE_PRIOR; Uniform(-1, 3)]
            expected = symmetrized_mean_by_hand(z, σ, G)
            @test target(G) ≈ expected rtol = 1e-6
            @test by_quadrature(target, G) ≈ expected rtol = 1e-6
            @test numerator(target)(G) / denominator(target)(G) ≈ expected rtol = 1e-6
            @test (2.0 * target)(G) ≈ 2 * expected rtol = 1e-6
            @test numerator(2.0 * target)(G) / denominator(2.0 * target)(G) ≈ 2 * expected rtol = 1e-6
        end
        for G in (Laplace(1.0, 0.8), truncated(Normal(1, 1), 0, 3))
            @test target(G) ≈ symmetrized_mean_by_hand(z, σ, G) rtol = 1e-6
            @test by_quadrature(target, G) ≈ symmetrized_mean_by_hand(z, σ, G) rtol = 1e-6
        end
        @test target(0.7) ≈ target(Dirac(0.7)) ≈ 0.7 * tanh(0.7 * z / σ^2)

        # The optimizer works with one coefficient per component, so all parts must be linear in G.
        for part in (numerator(target), denominator(target), numerator(2.0 * target), denominator(2.0 * target))
            by_component = sum(probs(asymmetric_mixture) .* part.(components(asymmetric_mixture)))
            @test part(asymmetric_mixture) ≈ by_component
        end
    end
    @test symm(StandardNormalSample(60.0))(Normal(0, 1)) ≈ 30
    @test symm(StandardNormalSample(0.0))(Normal(1, 1)) ≈ 0 atol = 1e-12

    # Only defined for Normal samples; other samples must not be treated as the value of a Normal sample.
    poisson_target = symm(PoissonSample(2))
    @test_throws ArgumentError poisson_target(Gamma(1, 1))
    @test denominator(poisson_target)(0.5) ≈ pdf(Poisson(0.5), 2)
end

# The targets of https://github.com/Yefeng0920/replication_EcoEvo_git, defined outside of the package.
struct HandWrittenLinear{F} <: Empirikos.LinearEBayesTarget
    h::F
end
(target::HandWrittenLinear)(μ::Number) = target.h(μ)

struct AverageReplication <: Empirikos.LinearEBayesTarget end
(::AverageReplication)(μ::Number) = 2 * cdf(Normal(), μ) * cdf(Normal(), μ - 1.96)

struct ReplicationAmongSignificant <: Empirikos.BasicPosteriorTarget end
Empirikos.location(::ReplicationAmongSignificant) = StandardNormalSample(Interval{:closed,:open}(1.96, Inf))
(::ReplicationAmongSignificant)(μ::Number) = cdf(Normal(), μ - 1.96)

struct ReplicationWithLargerSample{T,S} <: Empirikos.BasicPosteriorTarget
    Z::T
    multiplier::S
end
(t::ReplicationWithLargerSample)(μ::Number) = cdf(Normal(), sqrt(t.multiplier) * μ - 1.96)
Empirikos.posterior_value(t::ReplicationWithLargerSample, post::Normal) =
    ccdf(Normal(mean(post), sqrt(var(post) + 1 / t.multiplier)), 1.96 / sqrt(t.multiplier))

@testset "Targets from the replication paper" begin
    significant_twice(μ) = cdf(Normal(), μ - 1.96)^2
    larger = ReplicationWithLargerSample(StandardNormalSample(2.6), 4.0)
    for G in [NORMAL_PRIORS; DISCRETE_PRIOR; Dirac(0.7); Uniform(-1, 3)]
        expect(h) = by_quadrature(HandWrittenLinear(h), G)
        target = ReplicationAmongSignificant()
        @test AverageReplication()(G) ≈ expect(μ -> 2 * cdf(Normal(), μ) * cdf(Normal(), μ - 1.96))
        @test numerator(target)(G) ≈ expect(significant_twice) rtol = 1e-6
        @test target(G) ≈ expect(significant_twice) / expect(μ -> cdf(Normal(), μ - 1.96)) rtol = 1e-6
        @test larger(G) ≈ by_quadrature(larger, G) rtol = 1e-6
    end
end

@testset "Z known up to an interval: $(typeof(Z).name.name)" for (Z, G) in (
    (NormalSample(Interval(1.0, 2.0), 1.0), Normal(0.5, 1.2)),
    (BinomialSample(Interval(3, 5), 10), Beta(2, 3)),
    (PoissonSample(Interval(2, 4), 1.0), Gamma(2.0, 1.0)),
)
    for target in (PosteriorMean(Z), HandWrittenTarget(Z, cos))
        joint(h) = by_quadrature(HandWrittenLinear(μ -> h(μ) * likelihood(Z, μ)), G)
        h = target isa PosteriorMean ? identity : cos
        @test target(G) ≈ joint(h) / joint(one) rtol = 1e-6
    end
end

@testset "Z known up to an interval: FoldedNormalSample" begin
    Z = FoldedNormalSample(Interval(1.0, 2.0), 1.0)
    # The likelihood is NaN for huge μ, which the quadrature over the real line runs into
    @test_broken isfinite(likelihood(Z, 1e200))
end

@testset "Priors without a closed form: $(nameof(typeof(G)))" for G in (
    Laplace(1.0, 0.8),
    truncated(Normal(1, 1), 0, 3),
    MixtureModel(ContinuousUnivariateDistribution[Normal(0, 1), Laplace(1.0, 0.5)], [0.4, 0.6]),
)
    Z = NormalSample(-1.5, 1.0)
    for target in (
        PosteriorMean(Z), PosteriorSecondMoment(Z, 0.3), PosteriorProbability(Z, Interval(0.2, 1.7)), MarginalDensity(Z),
        Empirikos.SignAgreementProbability(Z), Empirikos.ReplicationProbability(Z), Empirikos.FutureCoverageProbability(Z),
        Empirikos.SignAgreementProbability(FoldedNormalSample(1.5, 1.0)),
    )
        @test target(G) ≈ by_quadrature(target, G) rtol = 1e-6 atol = 1e-10
    end
    m = PosteriorMean(Z)(G)
    @test PosteriorVariance(Z)(G) ≈ by_quadrature(PosteriorSecondMoment(Z, m), G) rtol = 1e-6
end

@testset "Sign agreement is zero if the prior rules out the sign" begin
    @test Empirikos.SignAgreementProbability(NormalSample(-1.5, 1.0))(Uniform(0, 1)) == 0
end

@testset "A new target only needs h(μ)" begin
    target = HandWrittenTarget(NormalSample(1.5, 1.0), cos)
    @test by_quadrature(target, Normal(0, 1)) ≈ exp(-1 / 4) * cos(0.75)
    @test by_quadrature(target, Laplace(0, 1)) ≈ 0.51997718998 rtol = 1e-6
    for G in [NORMAL_PRIORS; DISCRETE_PRIOR; Dirac(0.7); Uniform(-1, 3)]
        @test target(G) ≈ by_quadrature(target, G)
        @test numerator(target)(G) ≈ by_quadrature(numerator(target), G)
    end
    @test target(Laplace(0, 1)) ≈ by_quadrature(target, Laplace(0, 1))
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
