using Empirikos
using Distributions
using Hypatia
using JuMP
using StableRNGs
using StatsDiscretizations
using Test

prox_bound(solver) =
    unsafe_backend(Model(Empirikos.with_defaults(solver))).solver.stepper.searcher_options[:prox_bound]

with_own_stepper = optimizer_with_attributes(
    Hypatia.Optimizer,
    "stepper" => Hypatia.Solvers.CombinedStepper{Float64}(prox_bound = 0.7),
)

@test prox_bound(Hypatia.Optimizer) == 0.8
@test prox_bound(with_own_stepper) == 0.7

with_tol_slow = Empirikos.with_defaults(optimizer_with_attributes(Hypatia.Optimizer, "tol_slow" => 1e-5))
@test first.(with_tol_slow.params) == [MOI.RawOptimizerAttribute("stepper"), MOI.RawOptimizerAttribute("tol_slow")]

# solvers without an extension are left alone
@test isempty(Empirikos.with_defaults(() -> Hypatia.Optimizer()).params)

# With Hypatia's own default for `prox_bound`, the upper end here is 2.387.
Zs = Prostate.ebayes_samples()
band = fit(InfinityNormDensityBand(; a_min = -3.0, a_max = 3.0, α = 0.05, rng = StableRNG(4)), Zs)
convexclass = MixturePriorClass(Normal.(-3:0.05:3, 0.25))
interval_method(solver) = FLocalizationInterval(;
    flocalization = band,
    convexclass = convexclass,
    solver = solver,
)
target = PosteriorMean(StandardNormalSample(3.0))
ci = confint(interval_method(Hypatia.Optimizer), target)
mosek_lower, mosek_upper = 0.152209, 2.419222
@test ci.lower ≈ mosek_lower atol = 1e-4
@test ci.upper ≈ mosek_upper atol = 1e-4

# warn if the solver stops early, throw if it fails
stops_early = optimizer_with_attributes(Hypatia.Optimizer, "tol_slow" => 10.0)
fails = optimizer_with_attributes(Hypatia.Optimizer, "iter_limit" => 2)

@test_logs (:warn, r"may be too short") match_mode = :any confint(interval_method(stops_early), target)
@test_throws ErrorException confint(interval_method(fails), target)

npmle = fit(NPMLE(convexclass, Hypatia.Optimizer), Zs)
amari = AMARI(;
    flocalization = band,
    convexclass = convexclass,
    solver = fails,
    plugin_G = npmle.prior,
    discretizer = RealLineDiscretizer{:open,:closed}(-3:0.1:3),
)
@test_throws ErrorException fit(amari, MarginalDensity(StandardNormalSample(1.0)), Zs)
