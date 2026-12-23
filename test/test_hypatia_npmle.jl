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
Q = rand(rng, 40, 5)
w = normalize(rand(rng, 40), 1)
y₀ = rand(rng, 5)
barrier(x) = (f = Q * x[2:end]; -log(exp(dot(w, log.(f))) - x[1]) - sum(log, f))

for t in (-0.5, 0.2)
    cone = hypatia_ext.MixtureGeomeanCone(Q, w, y₀)
    Hypatia.Cones.setup_data!(cone)
    x = [t; y₀]
    dir = randn(rng, 6)
    Hypatia.Cones.load_point(cone, x)
    @test Hypatia.Cones.is_feas(cone)
    @test Hypatia.Cones.grad(cone) ≈ ForwardDiff.gradient(barrier, x)
    @test Hypatia.Cones.hess(cone) ≈ ForwardDiff.hessian(barrier, x)
    @test Hypatia.Cones.hess_prod!(zeros(6), dir, cone) ≈ ForwardDiff.hessian(barrier, x) * dir
    curvature(x) = dot(dir, ForwardDiff.hessian(barrier, x), dir)
    @test Hypatia.Cones.dder3(cone, dir) ≈ -ForwardDiff.gradient(curvature, x) / 2
end

# The Hypatia version and the version for all other solvers find the same maximum.

normal_samples = NormalSample.(3 .* randn(rng, 500), 0.2 .+ rand(rng, 500))

for (convexclass, Zs) in [
    (DiscretePriorClass(-8:0.1:8), normal_samples),
    (DiscretePriorClass(-8:0.1:8), normal_samples[1:3]),
    (MixturePriorClass(Normal.(-8:0.1:8, 0.25)), normal_samples),
    (GaussianScaleMixtureClass(0.1 .* 1.1 .^ (0:45)), normal_samples),
    (DiscretePriorClass(0.01:0.01:0.99), summarize(BinomialSample.(rand(rng, 0:12, 100), 12))),
    # with `prox_bound = 0.9`, Hypatia gets stuck here
    (MixturePriorClass(Normal.(range(-6, 6; length = 300), 0.25)),
        summarize([NormalSample(3.465315111387448, 1.1031250379885955),
            NormalSample(-2.595681387311865, 0.22207707783919367)], [1, 4])),
]
    fast = fit(NPMLE(convexclass, Hypatia.Optimizer), Zs)
    standard = fit(NPMLE(convexclass, () -> Hypatia.Optimizer()), Zs)
    @test num_variables(fast.model) < num_variables(standard.model)
    @test loglikelihood(Zs, fast.prior) / nobs(Zs) ≈ loglikelihood(Zs, standard.prior) / nobs(Zs) atol = 1e-6
end
