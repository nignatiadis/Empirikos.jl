using Empirikos
using Distributions
using ForwardDiff
using Hypatia
using JuMP
using LinearAlgebra
using StableRNGs
using Test

hypatia_ext = Base.get_extension(Empirikos, :EmpirikosHypatiaExt)

# Derivatives of the cone's barrier function agree with automatic differentiation.

rng = StableRNG(1)
M = rand(rng, 40, 5)
x = rand(rng, 5)
dir = randn(rng, 5)
barrier(x) = -sum(log, M * x)
curvature(x) = dot(dir, ForwardDiff.hessian(barrier, x), dir)

cone = hypatia_ext.PolyhedralCone(M, x)
Hypatia.Cones.setup_data!(cone)
Hypatia.Cones.load_point(cone, x)
@test Hypatia.Cones.is_feas(cone)
@test Hypatia.Cones.grad(cone) ≈ ForwardDiff.gradient(barrier, x)
@test Hypatia.Cones.hess(cone) ≈ ForwardDiff.hessian(barrier, x)
@test Hypatia.Cones.hess_prod!(zeros(5), dir, cone) ≈ ForwardDiff.hessian(barrier, x) * dir
@test Hypatia.Cones.dder3(cone, dir) ≈ -ForwardDiff.gradient(curvature, x) / 2

# The Hypatia version and the version for all other solvers find the same modulus.

μs = rand(rng, Normal(1, 0.5), 1000)
homoskedastic_samples = StandardNormalSample.(μs .+ randn(rng, 1000))
σs = rand(rng, 1:5, 1000) ./ 2
heteroskedastic_samples = NormalSample.(μs .+ σs .* randn(rng, 1000), σs)

locations = DiscretePriorClass(-4:0.2:4)
smooth = MixturePriorClass(Normal.(-3:0.5:3, 0.2))
scales = GaussianScaleMixtureClass(0.1 .* 1.3 .^ (0:15))
dkw_band = DvoretzkyKieferWolfowitz(; α = 0.01)
kde_band = Empirikos.InfinityNormDensityBand(; a_min = -2.0, a_max = 3.0, α = 0.01, rng = StableRNG(1))

amari_method(convexclass, flocalization, solver) = AMARI(; convexclass, flocalization, solver,
    plugin_G = NPMLE(convexclass, Hypatia.Optimizer),
    discretizer = Empirikos.RealLineDiscretizer{:open,:closed}(-3:0.1:4))
general_solver() = Hypatia.Optimizer()

null_hypothesis = Empirikos.PosteriorTargetNullHypothesis(PosteriorMean(StandardNormalSample(1.0)), 0.8)

for (convexclass, flocalization, target, Zs) in [
    (locations, dkw_band, null_hypothesis, homoskedastic_samples),
    (locations, kde_band, null_hypothesis, homoskedastic_samples),
    (smooth, dkw_band, Empirikos.PriorDensity(1.5), heteroskedastic_samples),
    (scales, dkw_band, MarginalDensity(StandardNormalSample(0.0)), StandardNormalSample.(randn(rng, 1000))),
    (locations, DvoretzkyKieferWolfowitz(; α = 0.01, max_constraints = 3), null_hypothesis, homoskedastic_samples),
    (locations, DvoretzkyKieferWolfowitz(; α = 0.01, side = :upper), null_hypothesis, homoskedastic_samples),
]
    fast, general = map((Hypatia.Optimizer, general_solver)) do solver
        Empirikos.initialize_method(amari_method(convexclass, flocalization, solver), target, Zs).modulus_model
    end
    @test fast isa hypatia_ext.LowRankModulusModel
    @test general isa Empirikos.ModulusModelWithoutF
    C, b = hypatia_ext.linear_constraints(fast.method.flocalization, convexclass)
    U = Empirikos.modulus_cholesky_factor(convexclass, fast.method.plugin_G,
        fast.discretizer, fast.representative_eb_samples).U
    for δ in (0.01, 0.1)
        fast_solution, general_solution = Empirikos.modulus_solution.(Empirikos.set_δ!.((fast, general), δ))
        @test fast_solution.ω_δ ≈ general_solution.ω_δ rtol = 1e-4
        @test fast_solution.ω_δ_prime ≈ general_solution.ω_δ_prime rtol = 1e-2
        @test target(fast_solution.g2) - target(fast_solution.g1) ≈ fast_solution.ω_δ rtol = 1e-4
        # the priors satisfy the original constraints, before the low-rank approximation
        g1, g2 = probs(fast_solution.g1), probs(fast_solution.g2)
        @test maximum(C * [g1 g2] .- b) < 1e-7
        @test norm(U * (g1 - g2)) < δ * (1 + 1e-6)
    end
end

# Same confidence intervals.

target = PosteriorMean(StandardNormalSample(1.0))
fast, general = [confint(amari_method(locations, dkw_band, solver), target, homoskedastic_samples)
    for solver in (Hypatia.Optimizer, general_solver)]
@test fast.lower ≈ general.lower atol = 1e-4
@test fast.upper ≈ general.upper atol = 1e-4

# The posterior mean at 0 is 0 for every scale mixture, so the target is 0 for all priors.

zero_target = PosteriorMean(StandardNormalSample(0.0))
ci = confint(amari_method(scales, dkw_band, Hypatia.Optimizer), zero_target, StandardNormalSample.(randn(rng, 1000)))
@test ci.lower ≈ 0 atol = 1e-6
@test ci.upper ≈ 0 atol = 1e-6
zero_hypothesis = Empirikos.PosteriorTargetNullHypothesis(zero_target, 0.0)
fitted = fit(amari_method(scales, dkw_band, Hypatia.Optimizer), zero_hypothesis, StandardNormalSample.(randn(rng, 1000)))
@test fitted.ω_δ ≈ 0 atol = 1e-6

# F-localizations with other constraints use the general version.

discretizer = Empirikos.ExtendedFiniteGridDiscretizer(1:5)
Zs = summarize(collect(discretizer.(BinomialSample.(0:5, 5))), [10, 20, 30, 25, 10, 5])
chisq = AMARI(; convexclass = DiscretePriorClass(0:0.1:1), solver = Hypatia.Optimizer, discretizer,
    flocalization = Empirikos.ChiSquaredFLocalization(; α = 0.01, discretizer))
chisq_target = Empirikos.PosteriorTargetNullHypothesis(PosteriorMean(BinomialSample(3, 5)), 0.5)
@test Empirikos.initialize_method(chisq, chisq_target, Zs).modulus_model isa Empirikos.ModulusModelWithoutF
