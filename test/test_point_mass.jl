using Empirikos
using Empirikos: Interval
using Test
using Distributions
using Hypatia
using JuMP

# μ is exactly 0 with probability 0.8, and N(0, 2²) otherwise
null_prob = 0.8
nonnull = Normal(0.0, 2.0)
spike_slab = MixtureModel([Normal(0.0, 0.0), nonnull], [null_prob, 1 - null_prob])

# P(μ = 0 | Z = z)
function exact_lfdr(z)
    f0 = null_prob * pdf(Normal(), z)
    f1 = (1 - null_prob) * pdf(Normal(0, sqrt(5)), z)
    f0 / (f0 + f1)
end

@testset "Probabilities, z = $z" for z in (-3.0, -1.0, 0.0, 1.0, 3.0)
    Z = StandardNormalSample(z)
    prob(a, b) = Empirikos.PosteriorProbability(Z, Interval(a, b))(spike_slab)

    # given Z = z and μ ≠ 0: μ ~ N(0.8z, 0.8)
    lfdr = exact_lfdr(z)
    positive = (1 - lfdr) * cdf(Normal(), 0.8 * z / sqrt(0.8))
    negative = (1 - lfdr) * cdf(Normal(), -0.8 * z / sqrt(0.8))

    @test prob(0, 0) ≈ lfdr
    @test prob(0, Inf) ≈ lfdr + positive
    @test prob(-Inf, 0) ≈ lfdr + negative
    @test prob(1, Inf) ≈ (1 - lfdr) * ccdf(Normal(0.8 * z, sqrt(0.8)), 1)

    same_sign = z < 0 ? negative : positive
    @test Empirikos.SignAgreementProbability(Z)(spike_slab) ≈ same_sign
    @test Empirikos.SignAgreementProbability(FoldedNormalSample(Z))(spike_slab) ≈ same_sign
end

# The posterior is a mixture of a point mass at 0 and the posterior under `nonnull`, and so is each target.
@testset "$(nameof(target)), z = $z" for z in (-3.0, -1.0, 1.0, 3.0), target in (
        PosteriorMean, Empirikos.PosteriorSecondMoment, Empirikos.SymmetrizedPosteriorMean,
        Empirikos.SignAgreementProbability, Empirikos.ReplicationProbability, Empirikos.FutureCoverageProbability)
    t = target(StandardNormalSample(z))
    expected = exact_lfdr(z) * t(Dirac(0.0)) + (1 - exact_lfdr(z)) * t(nonnull)
    @test t(spike_slab) ≈ expected
    @test numerator(t)(spike_slab) / denominator(t)(spike_slab) ≈ expected
end

@testset "Confidence intervals" begin
    solver = optimizer_with_attributes(Hypatia.Optimizer, "verbose" => false)
    floc = FLocalizationInterval(; flocalization = DvoretzkyKieferWolfowitz(0.05),
        convexclass = GaussianScaleMixtureClass([0.0; 0.5:0.5:4]), solver)
    Zs = StandardNormalSample.(quantile.(marginalize(StandardNormalSample(), spike_slab), 0.0005:0.001:1))

    for z in (-3.0, 0.0, 3.0)
        Z = StandardNormalSample(z)
        lfdr = Empirikos.PosteriorProbability(Z, Interval(0, 0))
        for target in (lfdr, Empirikos.SignAgreementProbability(Z))
            ci = confint(floc, target, Zs)
            @test ci.lower <= target(spike_slab) <= ci.upper
        end
        # the same as widening the interval by a tiny amount
        lfdr_wide = Empirikos.PosteriorProbability(Z, Interval(-eps(), eps()))
        @test confint(floc, lfdr, Zs).upper ≈ confint(floc, lfdr_wide, Zs).upper atol = 1e-5
    end
end
