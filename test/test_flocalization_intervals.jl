# Some additional checks compared to
# test_lord_cressie.jl

using Empirikos
using Test
using Hypatia
using Random
using StableRNGs
using JuMP
hypatia_slow = JuMP.optimizer_with_attributes(Hypatia.Optimizer, "tol_slow" => 1e-5)

Hypatia.Optimizer(;tol_slow=1e-5, iter_limit=2000)

rng = StableRNG(1)
Zs_standard = StandardNormalSample.(randn(rng, 1000) .* sqrt(2))
true_prior = Normal(0, 1)

g_prior = MixturePriorClass(Normal.(-2:0.1:2, 1))

gauss_loc_02 =
    InfinityNormDensityBand(; a_min = -3.0, a_max = 3.0, α = 0.2, rng = StableRNG(100))

# deepcopying below to make sure RNG status remains the same.
floc_interval = FLocalizationInterval(;
    flocalization = deepcopy(gauss_loc_02),
    solver = hypatia_slow,
    convexclass = g_prior,
)


fitted_gauss_loc_02 = fit(gauss_loc_02, Zs_standard)


floc_interval_prefitted = FLocalizationInterval(;
    flocalization = fitted_gauss_loc_02,
    solver = hypatia_slow,
    convexclass = g_prior,
)

target1 = PosteriorMean(StandardNormalSample(1.0))

@test target1(true_prior) == 0.5

# check if result is same with unfitted or prefitted flocalization

confint1 = confint(floc_interval, target1, Zs_standard)
confint1_prefitted = confint(floc_interval_prefitted, target1, Zs_standard)
confint1_prefitted2 = confint(floc_interval_prefitted, target1)

# Compare to mosek solution
mosek_confint1_lower = 0.45212135895206856
mosek_confint1_upper = 0.6648705613789273
@test confint1.lower ≈ mosek_confint1_lower rtol = 0.005
@test confint1.upper ≈ mosek_confint1_upper rtol = 0.005

@test confint1 == confint1_prefitted
@test confint1 == confint1_prefitted2


# For KDE-F-Localization, check whether Charnes-Cooper and bisection match up to numerical error.


confint1_prefitted_bisection =
    confint(floc_interval_prefitted, target1, Empirikos.QuasiConvexBisection())


@test confint1.α == confint1_prefitted_bisection.α
@test confint1.lower ≈ confint1_prefitted_bisection.lower rtol = 0.005
@test confint1.upper ≈ confint1_prefitted_bisection.upper rtol = 0.005

# For multiple targets, check if broadcasting works correctly.

target2 = PosteriorMean(StandardNormalSample(2.0))
@test target2(true_prior) == 1.0

confint2 = confint(floc_interval, target2, Zs_standard)

both_targets = [target1; target2]

both_cis = confint(floc_interval, both_targets, Zs_standard)
@test both_cis[1] == confint1
@test both_cis[2] == confint2

both_cis_prefitted = confint(floc_interval_prefitted, both_targets)
@test both_cis_prefitted == both_cis

both_cis_level = confint(floc_interval, both_targets, Zs_standard; level = 0.8)
@test both_cis == both_cis_level

both_cis_prefitted_level = confint(floc_interval_prefitted, both_targets; level = 0.8)
@test both_cis_prefitted_level == both_cis

@test confint(floc_interval_prefitted, [target1 target2]) == permutedims(both_cis)

# The optimization method chosen by the user is used for all targets.
floc_interval_bisection = Empirikos.@set floc_interval_prefitted.optimization_method = Empirikos.QuasiConvexBisection()
both_cis_bisection = confint(floc_interval_bisection, both_targets)
@test both_cis_bisection[1] == confint1_prefitted_bisection
@test both_cis_bisection[2] == confint(floc_interval_bisection, target2)

# All targets use the full dataset, so broadcasting over the targets and Zs is an error.
@test_throws MethodError confint.(floc_interval, both_targets, Zs_standard)
@test_throws MethodError confint.(floc_interval, PosteriorMean.(Zs_standard), Zs_standard)

# Check if level is double-checked when using `confint` command.
@test_throws ErrorException confint(floc_interval, target1; level = 0.95)
@test_throws ErrorException confint(floc_interval, both_targets, Zs_standard; level = 0.95)
@test_throws ErrorException confint(floc_interval_prefitted, both_targets; level = 0.1)

# When target is marginal density, check whether it works for linear functionals.

density_target = MarginalDensity(StandardNormalSample(0.0))
estimated_density_at_1 = fitted_gauss_loc_02.interp_kde.itp(0.0)
band_width = fitted_gauss_loc_02.C∞
true_density_at_1 = density_target(true_prior)

infinity_band_ub = estimated_density_at_1 + band_width
infinity_band_lb = estimated_density_at_1 - band_width

density_ci = confint(floc_interval_prefitted, density_target)

@test infinity_band_ub >= density_ci.upper
@test infinity_band_lb <= density_ci.lower * 1.000001


# now use a more-fine grained prior class so that we can get exact equality
floc_interval_discrete = FLocalizationInterval(;
    flocalization = fitted_gauss_loc_02,
    solver = hypatia_slow,
    convexclass = DiscretePriorClass(-3:0.01:3),
)

density_ci_discrete = confint(floc_interval_discrete, density_target)

@test infinity_band_ub ≈ density_ci_discrete.upper rtol = 0.001
@test infinity_band_lb ≈ density_ci_discrete.lower rtol = 0.001


# Targets of different kinds can be combined, in any order.
mixed_targets = [target1, density_target, PosteriorVariance(StandardNormalSample(1.0)), Empirikos.PriorMean(), target2]
floc_interval_dkw = FLocalizationInterval(;
    flocalization = DvoretzkyKieferWolfowitz(0.05),
    solver = () -> Hypatia.Optimizer(; verbose = false),
    convexclass = MixturePriorClass(Normal.(-2:0.25:2, 1)),
    n_bisection = 10,
)
for targets in (mixed_targets, reverse(mixed_targets))
    for (ci, target) in zip(confint(floc_interval_dkw, targets, Zs_standard), targets)
        ci_alone = confint(floc_interval_dkw, target, Zs_standard)
        @test ci.target == target
        @test ci.lower ≈ ci_alone.lower atol = 1e-6
        @test ci.upper ≈ ci_alone.upper atol = 1e-6
    end
end


# Posterior variance: the upper end is the largest variance over all priors in the F-localization.
# We compare with mixtures of the priors that maximize E[(μ - c)² | Z] for different c.
variance_Z = StandardNormalSample(2.5)
floc_interval_variance = FLocalizationInterval(;
    flocalization = fit(DvoretzkyKieferWolfowitz(0.05), summarize(Zs_standard)),
    solver = () -> Hypatia.Optimizer(; verbose = false),
    convexclass = DiscretePriorClass(-4:0.25:4),
    n_bisection = 50,
)
variance_ci = confint(floc_interval_variance, PosteriorVariance(variance_Z))
mean_ci = confint(floc_interval_variance, PosteriorMean(variance_Z))
second_moment_targets = Empirikos.PosteriorSecondMoment.(variance_Z, range(mean_ci.lower, mean_ci.upper; length = 50))
extreme_priors = [fit(floc_interval_variance, target).g2 for target in second_moment_targets]
largest_variance = maximum(
    PosteriorVariance(variance_Z)(DiscreteNonParametric(support(G), λ * probs(G) + (1 - λ) * probs(H)))
    for G in extreme_priors, H in extreme_priors, λ in 0:0.05:1
)

@test largest_variance <= variance_ci.upper + 1e-4
@test largest_variance ≈ variance_ci.upper rtol = 0.02
@test variance_ci.upper ≈ minimum(ci.upper for ci in confint(floc_interval_variance, second_moment_targets)) atol = 1e-6


# Intervals are nested for larger level.

gauss_loc_01 =
    InfinityNormDensityBand(; a_min = -3.0, a_max = 3.0, α = 0.1, rng = StableRNG(100))

floc_interval_01 = FLocalizationInterval(;
    flocalization = gauss_loc_01,
    solver = hypatia_slow,
    convexclass = g_prior,
)
confint1_01 = confint(floc_interval_01, target1, Zs_standard)

@test confint1_01.α == 0.1
@test confint1_01.lower < confint1.lower
@test confint1_01.upper > confint1.upper
