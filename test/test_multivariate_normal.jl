using Empirikos
using Distributions
using Hypatia
using JuMP
using LinearAlgebra
using QuadGK
using StableRNGs
using Test

using Empirikos: PosteriorDifferenceVariance, PosteriorMeanDifference, PosteriorProbabilityGreater,
    PriorDifferenceSecondMoment, PriorProbabilityGreater

mvn_Σ = [1.0 0.5; 0.5 2.0]
mvn_Z = MultivariateNormalSample([1.0, 0.3], mvn_Σ)
mvn_prior = MvNormal([0.1, 0.2], [2.0 -0.3; -0.3 1.0])

@testset "Bayes' rule holds pointwise" begin
    post = Empirikos.posterior(mvn_Z, mvn_prior)
    for μ in ([0.0, 0.0], [1.0, -2.0], [3.0, 0.5])
        @test pdf(post, μ) ≈ pdf(MvNormal(μ, mvn_Σ), [1.0, 0.3]) * pdf(mvn_prior, μ) / pdf(mvn_prior, mvn_Z)
    end
    @test PosteriorMean(mvn_Z)(mvn_prior) == mean(post)
    @test loglikelihood([mvn_Z, mvn_Z], mvn_prior) ≈ 2 * log(pdf(mvn_prior, mvn_Z))
end

@testset "Independent coordinates agree with NormalSample" begin
    Z = MultivariateNormalSample([1.0, 0.3], [4.0 0.0; 0.0 0.25])
    Z1, Z2 = NormalSample(1.0, 2.0), NormalSample(0.3, 0.5)
    G1, G2 = Normal(0.1, 1.5), Normal(-0.2, 0.7)
    G = MvNormal([0.1, -0.2], Diagonal([1.5^2, 0.7^2]))
    @test pdf(G, Z) ≈ pdf(G1, Z1) * pdf(G2, Z2)
    @test PosteriorMean(Z)(G) ≈ [PosteriorMean(Z1)(G1), PosteriorMean(Z2)(G2)]

    post1, post2 = Empirikos.posterior(Z1, G1), Empirikos.posterior(Z2, G2)
    @test PosteriorProbabilityGreater(Z)(G) ≈ quadgk(μ -> pdf(post1, μ) * cdf(post2, μ), -Inf, Inf)[1]
    @test PosteriorDifferenceVariance(Z)(G) ≈ var(post1) + var(post2)
end

@testset "Mixture priors" begin
    grid = [[0.0, 0.0], [1.0, 1.0], [2.0, -1.0]]
    πs = [0.5, 0.3, 0.2]
    G = DiscretePriorClass(grid)(πs)
    fs = [pdf(MvNormal(μ, mvn_Σ), [1.0, 0.3]) for μ in grid]
    weights = πs .* fs ./ dot(πs, fs)
    @test pdf(G, mvn_Z) ≈ dot(πs, fs)
    @test PosteriorMean(mvn_Z)(G) ≈ sum(weights .* grid)
    @test PosteriorMeanDifference(mvn_Z)(G) ≈ 3 * weights[3]
    @test PosteriorProbabilityGreater(mvn_Z)(G) ≈ weights[3]
    @test PosteriorDifferenceVariance(mvn_Z)(G) ≈ 9 * weights[3] * (1 - weights[3])
    @test PriorProbabilityGreater()(G) ≈ 0.2
    @test PriorDifferenceSecondMoment()(G) ≈ 9 * 0.2

    H = MvNormal([0.0, 0.0], [0.5 0.4; 0.4 0.5])
    p = 0.3 * pdf(mvn_prior, mvn_Z) / (0.3 * pdf(mvn_prior, mvn_Z) + 0.7 * pdf(H, mvn_Z))
    @test PosteriorMean(mvn_Z)(MixtureModel([mvn_prior, H], [0.3, 0.7])) ≈
          p * PosteriorMean(mvn_Z)(mvn_prior) + (1 - p) * PosteriorMean(mvn_Z)(H)
end

@testset "Prior targets for pairs" begin
    G1, G2 = Normal(0.3, 1.5), Normal(-0.2, 0.7)
    G = MvNormal([0.3, -0.2], Diagonal([1.5^2, 0.7^2]))
    @test PriorProbabilityGreater()(G) ≈ quadgk(μ -> pdf(G1, μ) * cdf(G2, μ), -Inf, Inf)[1]

    # Under mvn_prior, μ₁ - μ₂ ~ N(-0.1, 2 + 1 + 2 * 0.3)
    @test PriorProbabilityGreater()(mvn_prior) ≈ ccdf(Normal(-0.1, sqrt(3.6)), 0)
    @test PriorProbabilityGreater()(MixtureModel([mvn_prior, G], [0.3, 0.7])) ≈
          0.3 * PriorProbabilityGreater()(mvn_prior) + 0.7 * PriorProbabilityGreater()(G)
end

@testset "Targets for pairs need two parameters" begin
    Z = MultivariateNormalSample(zeros(3), Matrix(1.0I, 3, 3))
    G = MvNormal(zeros(3), Matrix(1.0I, 3, 3))
    for target in (PosteriorMeanDifference(Z), PosteriorProbabilityGreater(Z), PosteriorDifferenceVariance(Z))
        @test_throws DimensionMismatch target(G)
    end
end

# G maximizes the likelihood if and only if the average of f_component(Zᵢ) / f_G(Zᵢ) is at most 1 for each component.
largest_gradient(class, G, Zs) = maximum(sum(pdf(component, Z) / pdf(G, Z) for Z in Zs) / length(Zs) for component in Empirikos.components(class))

quiet = JuMP.optimizer_with_attributes(Hypatia.Optimizer, "verbose" => false)
general = () -> Hypatia.Optimizer(; verbose = false)      # the formulation used for other solvers

@testset "NPMLE" begin
    rng = StableRNG(1)
    Zs = map(1:60) do i
        Σ = isodd(i) ? mvn_Σ : [1.0 0.0; 0.0 0.5]
        MultivariateNormalSample(rand(rng, MvNormal(rand(rng, [[-2.0, 0.0], [2.0, 1.0]]), Σ)), Σ)
    end
    grid_class = DiscretePriorClass([[μ1, μ2] for μ1 in -4:0.5:4, μ2 in -3:0.5:3])
    normal_class = MixturePriorClass([MvNormal([0.0, 0.0], A) for A in ([0.1 0.0; 0.0 0.1], [4.0 0.0; 0.0 1.0], [4.0 1.8; 1.8 1.0])])
    for class in (grid_class, normal_class), solver in (quiet, general)
        G = fit(NPMLE(class, solver), Zs).prior
        @test largest_gradient(class, G, Zs) ≈ 1 atol = 1e-4
    end
end

@testset "NPMLE for the mean and variance of NormalChiSquareSample" begin
    rng = StableRNG(2)
    Zs = map(1:60) do _
        μ, σ² = rand(rng, [(0.0, 1.0), (3.0, 0.5)])
        NormalChiSquareSample(μ + sqrt(σ²) * randn(rng), σ² * rand(rng, Chisq(5)) / 5, 5)
    end
    class = DiscretePriorClass([[μ, σ²] for μ in -2:0.5:5, σ² in 0.25:0.25:3])
    G = fit(NPMLE(class, quiet), Zs).prior
    @test largest_gradient(class, G, Zs) ≈ 1 atol = 1e-4
end
