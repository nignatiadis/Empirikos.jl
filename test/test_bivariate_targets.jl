# Targets for pairs (p₁, p₂), compared with sums over the prior written out by hand.

using Empirikos
using Distributions
using JuMP
using Test

using Empirikos: PriorProbabilityGreater, PriorDifferenceSecondMoment, PosteriorProbabilityGreater,
    PosteriorMeanDifference, PosteriorDifferenceVariance, PredictiveOdds

const PAIRS = [(0.0, 0.1), (0.1, 0.1), (0.3, 0.1), (0.7, 0.2), (0.4, 0.9)]
const WEIGHTS = [0.4, 0.2, 0.2, 0.1, 0.1]
const PAIR_COMPONENTS = [product_distribution(Dirac(p1), Dirac(p2)) for (p1, p2) in PAIRS]
const PAIR_PRIOR = MixtureModel(PAIR_COMPONENTS, WEIGHTS)

# E[h(p₁, p₂)] under the given weights
average(h, ws) = sum(w * h(p...) for (w, p) in zip(ws, PAIRS))

@testset "Prior targets for pairs" begin
    @test PriorProbabilityGreater()(PAIR_PRIOR) ≈ 0.3
    @test PriorDifferenceSecondMoment()(PAIR_PRIOR) ≈ average((p1, p2) -> (p1 - p2)^2, WEIGHTS)
end

@testset "Posterior targets for pairs, Z = ($z1, $z2)" for (z1, z2) in ((4, 0), (1, 0), (2, 3))
    Z = BivariateBinomialSample(BinomialSample(z1, 4), BinomialSample(z2, 4))
    f = average((p1, p2) -> pdf(Binomial(4, p1), z1) * pdf(Binomial(4, p2), z2), WEIGHTS)
    posterior_weights = [w * pdf(Binomial(4, p1), z1) * pdf(Binomial(4, p2), z2) / f for (w, (p1, p2)) in zip(WEIGHTS, PAIRS)]

    prob = average((p1, p2) -> p1 > p2, posterior_weights)
    m = average(-, posterior_weights)
    v = average((p1, p2) -> (p1 - p2 - m)^2, posterior_weights)
    more(p1, p2) = sum(pdf(Binomial(4, p1), i) * cdf(Binomial(4, p2), i - 1) for i in 1:4)
    index = average(more, posterior_weights) / average((p1, p2) -> more(p2, p1), posterior_weights)

    @test PosteriorDifferenceVariance(Z)(PAIR_PRIOR) ≈ v
    @test_throws ArgumentError numerator(PosteriorDifferenceVariance(Z))

    for (target, expected) in (
        PosteriorProbabilityGreater(Z) => prob,
        PosteriorMeanDifference(Z) => m,
        PredictiveOdds(4, Z) => index,
    )
        @test target(PAIR_PRIOR) ≈ expected
        @test numerator(target)(PAIR_PRIOR) / denominator(target)(PAIR_PRIOR) ≈ expected

        # What confidence intervals use: one coefficient per component of the prior
        model = Model()
        G = Empirikos.prior_variable!(model, MixturePriorClass(PAIR_COMPONENTS))
        for part in (numerator(target), denominator(target))
            @test value(i -> WEIGHTS[findfirst(==(i), G.finite_param)], part(G)) ≈ part(PAIR_PRIOR)
        end
    end
end

@testset "Independent Beta priors" begin
    Z = BivariateBinomialSample(BinomialSample(3, 4), BinomialSample(1, 4))
    G = product_distribution(Beta(1, 2), Beta(2, 2))
    @test PosteriorMeanDifference(Z)(G) ≈ mean(Beta(4, 3)) - mean(Beta(3, 5))
    @test PosteriorDifferenceVariance(Z)(G) ≈ var(Beta(4, 3)) + var(Beta(3, 5))
end
