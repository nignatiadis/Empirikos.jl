using SpecialFunctions
using Empirikos
using Distributions
using QuadGK
using Setfield
using Splines2
using StatsDiscretizations
using Test 
using Random


function _limma_pvalue_tweedie(β_hat, Z::ScaledChiSquareSample, prior)
    ν_lik = Z.ν
    s² = response(Z)
    function C(ν)
        num = (1+1/ν)^(-ν/2)*gamma((ν+1)/2)*sqrt(ν +1)
        denom = sqrt(pi)*gamma(ν/2)
        num/denom
    end
    function fp1(u)
        S = ScaledChiSquareSample(u, ν_lik+1)
        pdf(prior, S)
    end
    function integrand(u)
        u^(-(ν_lik-1)/2) * fp1(u) / sqrt((ν_lik+1)*u - ν_lik*s²)
    end
    lower_end = (ν_lik*s² + abs2(β_hat))/(ν_lik+1)
    term1 = (s²)^(ν_lik/2-1)*C(ν_lik)/ pdf(prior, Z)
    term2 = quadgk(integrand, lower_end, Inf)[1]
    term1 * term2
end

Gsingle = DiscreteNonParametric([1.0], [1.0])
Glimma = Empirikos.InverseScaledChiSquare(3.1, 2.0)
Gmix = DiscreteNonParametric([1.0;0.5], [1/2; 1/2])

νs = [1;2;2.5; 3; 10; 31]
βs_hat= [-2.0; 0.01; 0.5; 2.0; 4.0]
s = [0.2 1.0 4.0]
Zs = ScaledChiSquareSample.(s, νs)

Gs = [Gsingle, Glimma, Gmix]
for β in βs_hat, Z in Zs, G in Gs 
    @show β, Z 
    @test (@show _limma_pvalue_tweedie(β, Z, G)) ≈ (@show Empirikos.limma_pvalue(β, Z, G)) 
end

# Check chi square likelihood 

s²s = [0.001; 1.0; 3.0; 10.0; 100.0]
σ²s = [0.001; 2.0; 4.0; 10.0; 500.0]
νs = [2; 3; 5.5; 10; 100]

function scaled_chisq_lik(s², σ², ν)
    (ν/2)^(ν/2) / gamma(ν/2) / σ²^(ν/2) * s²^(ν/2-1) * exp(-ν*s²/(2*σ²))
end

for s² in s²s, σ² in σ²s, ν in νs
    @test scaled_chisq_lik(s², σ², ν) ≈ likelihood(ScaledChiSquareSample(s², ν), σ²)
end

# Test NPMLE 

## Note that the below was the reason to use rescaled likelihoods in NPMLE.jl
Ss = ScaledChiSquareSample.([0.074; 0.5; 2.0; 2.0; 2.0], 64)
priorclass = DiscretePriorClass(0.53:0.01:2.0)
_hyp_fit = fit(NPMLE(priorclass, Hypatia.Optimizer), Ss)

# test against mosek
@test Empirikos.loglikelihood(Ss, _hyp_fit.prior) ≈ -33.614 atol=1e-3


# Tests on Mellin transform

G1 = Empirikos.InverseScaledChiSquare(3.1, 2.0)
G2 = Empirikos.InverseScaledChiSquare(4.0, 2.5)

function mellin(G::Empirikos.InverseScaledChiSquare, c, t)
    ν0 = G.ν
    s² = G.σ²
    exp(log(2/ν0/s²)*(- c + 1 - im*t)) * gamma(ν0/2 - c + 1 - im*t) / gamma(ν0/2)
end

function mellin_quadgk(G::Distribution, c, t)
    quadgk(u->pdf(G,u)*exp(log(u)*(c-1 + im*t)), 0, Inf)[1]
end 

@test mellin(G1, 1/2, 0.0) ≈ mellin_quadgk(G1, 1/2, 0.0)
@test mellin(G2, 1/2, 0.0) ≈ mellin_quadgk(G2, 1/2, 0.0)
@test mellin(G2, 1/2, 3.0) ≈ mellin_quadgk(G2, 1/2, 3.0)
@test mellin(G2, 1/2, -3.0) ≈ mellin_quadgk(G2, 1/2, -3.0)
@test mellin(G2, 1, 1.0) ≈ mellin_quadgk(G2, 1, 1.0)


# for the likelihood function under σ=1
function mellin(S::ScaledChiSquareSample, c, t)
    ν = S.ν
    exp(log(2/ν)*(c - 1 + im*t)) * gamma(c + ν/2 - 1 + im*t) / gamma(ν/2)
end

function mellin_quadgk(S::ScaledChiSquareSample, c, t)
    d = Empirikos.likelihood_distribution(S, 1.0)
    quadgk(u->pdf(d,u)*exp(log(u)*(c-1 + im*t)), 0, Inf)[1]
end

S2 = ScaledChiSquareSample(1.0, 2)
S3 = ScaledChiSquareSample(1.0, 3)

function ratio_fun(ν, c, t)
    (ν/(ν+1))^(c-1) * gamma(ν/2) / gamma((ν+1)/2) * sqrt(t)
end
ts = 0.0:0.1:10.0

mell_S2_ts = mellin.(S2, 1/2, ts)
mell_S3_ts = mellin.(S3, 1/2, ts)

#plot(ts, abs.(mell_S3_ts ./ mell_S2_ts))
#plot!(ts, ratio_fun.(2, 1/2, ts))

@test mellin(S2, 1/2, 2.0) ≈ mellin_quadgk(S2, 1/2, 2.0)
@test  mellin(S2, 1.1, 2.0) ≈ mellin_quadgk(S2, 1.1, 2.0)
@test mellin(S3, 1/2, 2.0) ≈ mellin_quadgk(S3, 1/2, 2.0)
@test  mellin(S3, 1.1, 2.0) ≈ mellin_quadgk(S3, 1.1, 2.0)

F_1_2_marg = Empirikos.marginalize(S2, G1)
@test mellin_quadgk(F_1_2_marg, 1/2, 2.0) ≈  mellin(G1, 1/2, 2.0) * mellin(S2, 1/2, 2.0) 

F_2_2_marg = Empirikos.marginalize(S2, G2)
@test mellin_quadgk(F_2_2_marg, 1/2, 2.0) ≈  mellin(G2, 1/2, 2.0) * mellin(S2, 1/2, 2.0) 


F_1_3_marg = Empirikos.marginalize(S3, G1)
@test mellin_quadgk(F_1_3_marg, 1/2, 2.0) ≈  mellin(G1, 1/2, 2.0) * mellin(S3, 1/2, 2.0) 

F_2_3_marg = Empirikos.marginalize(S3, G2)
@test mellin_quadgk(F_2_3_marg, 1/2, 2.0) ≈  mellin(G2, 1/2, 2.0) * mellin(S3, 1/2, 2.0) 



@test quadgk(t ->  abs2((mellin(G1, 1/2, t) - mellin(G2, 1/2, t))* mellin(S2, 1/2, t)), -Inf, +Inf)[1]/2/π ≈ quadgk(t ->  abs2(pdf(F_1_2_marg, t ) - pdf(F_2_2_marg, t)), 0, +Inf)[1]

@test quadgk(t ->  abs2((mellin(G1, 1/2, t) - mellin(G2, 1/2, t))* mellin(S3, 1/2, t)), -Inf, +Inf)[1]/2/π ≈ quadgk(t ->  abs2(pdf(F_1_3_marg, t ) - pdf(F_2_3_marg, t)), 0, +Inf)[1]



G3(s) =  Empirikos.InverseScaledChiSquare(3.1, s)
s_grid = 2.01:0.001:2.2

function compute_l2_distance(G, H, dof)
    S = ScaledChiSquareSample(1.0, dof)
    FG = Empirikos.marginalize(S, G)
    FH = Empirikos.marginalize(S, H)
    quadgk(t ->  abs2(pdf(FG, t ) - pdf(FH, t)), 0, +Inf)[1]
end

function compute_l2_distance_mellin(G, H, dof)
    S = ScaledChiSquareSample(1.0, dof)
    quadgk(t ->  abs2((mellin(G, 1/2, t) - mellin(H, 1/2, t))* mellin(S, 1/2, t)), -Inf, +Inf)[1]/2/π 
end


dists_at_2 = compute_l2_distance.(G1, G3.(s_grid), 2)
dists_at_3 = compute_l2_distance.(G1, G3.(s_grid), 3)

dists_at_2_mellin = compute_l2_distance_mellin.(G1, G3.(s_grid), 2)
@test dists_at_2 ≈ dists_at_2_mellin

dists_at_3_mellin = compute_l2_distance_mellin.(G1, G3.(s_grid), 3)
@test dists_at_3 ≈ dists_at_3_mellin

dists_at_10 = compute_l2_distance.(G1, G3.(s_grid), 10)
dists_at_10_mellin = compute_l2_distance_mellin.(G1, G3.(s_grid), 10)
@test dists_at_10 ≈ dists_at_10_mellin



#plot(dists_at_2, dists_at_3, seriestype=:scatter)
#plot!([0.0;dists_at_2[end]], [0.0;dists_at_2[end]])

#plot(dists_at_3, dists_at_2 .* log.(1 ./ dists_at_2), seriestype=:scatter)
#plot!([0.0;0.0012], [0.0;0.0012])

all(dists_at_3 .< dists_at_2 .* log.(1 ./ dists_at_2))
# TODO: also add some more tests, also e.g. on Limma.


ν = 20
u=1e-7
@test cdf(Chisq(ν), u)*u^(-ν/2) ≈ 2^(-ν/2)/gamma(1 + (ν/2)) rtol = 1e-5


@testset "Trended partially Bayes t-test" begin
    Ms = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0]
    vars = [0.45, 0.32, 0.25, 0.24, 0.18, 0.13, 0.11, 0.08]
    Zs = NormalChiSquareSample.(zeros(length(vars)), vars, 6)

    trend_fit = fit(
        Empirikos.EmpiricalPartiallyBayesTTest(
            prior = Empirikos.TrendedPrior(
                base = Dirac(1.0),
                trend = Empirikos.NaturalSplineVarianceTrend(),
            ),
            solver = nothing,
        ),
        Zs,
        Ms,
    )

    basis = Splines2.ns(Ms; df=3, intercept=true)
    expected_logvariance = basis * (basis \ log.(vars))
    @test trend_fit.fitted_logvariance ≈ expected_logvariance
    @test trend_fit.trend.(Ms) ≈ expected_logvariance
    @test response.(ScaledChiSquareSample.(Zs)) ./ exp.(trend_fit.fitted_logvariance) ≈ vars ./ exp.(expected_logvariance)

    βs = [-2.0, -0.5, 0.25, 1.5]
    vars_prefit = [0.5, 0.3, 0.8, 0.4]
    Zs_prefit = NormalChiSquareSample.(βs, vars_prefit, 6)
    trend = m -> log(1 + m / 10)
    fitted_logvariance = trend.(Ms[1:length(Zs_prefit)])
    callable_fit = fit(
        Empirikos.EmpiricalPartiallyBayesTTest(
            prior = Empirikos.TrendedPrior(base = Dirac(1.0), trend = trend),
            solver = nothing,
        ),
        Zs_prefit,
        Ms[1:length(Zs_prefit)],
    )

    @test callable_fit.trend === trend
    @test callable_fit.fitted_logvariance ≈ fitted_logvariance
    @test callable_fit.pvalue ≈ 2 .* ccdf.(Normal(), abs.(βs ./ sqrt.(exp.(fitted_logvariance))))
end

@testset "Binned partially Bayes t-test" begin
    βs = [-1.0, 0.2, 1.3, -0.5, 2.0, -1.6]
    vars = [0.4, 0.55, 0.48, 1.7, 2.1, 1.9]
    Zs = NormalChiSquareSample.(βs, vars, 8)
    bins = [:small, :small, :small, :large, :large, :large]
    priorclass = DiscretePriorClass(0.2:0.2:2.4)

    binned_test = Empirikos.EmpiricalPartiallyBayesTTest(
        prior = Empirikos.BinnedPrior(base = priorclass),
        solver = Hypatia.Optimizer,
    )
    binned_fit = fit(binned_test, Zs, bins)

    small = findall(==(:small), bins)
    large = findall(==(:large), bins)
    unbinned_test = Empirikos.EmpiricalPartiallyBayesTTest(
        prior = priorclass,
        solver = Hypatia.Optimizer,
    )
    small_fit = fit(unbinned_test, Zs[small])
    large_fit = fit(unbinned_test, Zs[large])

    @test binned_fit.bin == bins
    @test collect(keys(binned_fit.prior)) == [:small, :large]
    @test binned_fit.pvalue[small] ≈ small_fit.pvalue
    @test binned_fit.pvalue[large] ≈ large_fit.pvalue

    Ms = [1, 2, 3, 8, 9, 10]
    binning = m -> m <= 3 ? :small : :large
    function_binned_fit = fit(
        Empirikos.EmpiricalPartiallyBayesTTest(
            prior = Empirikos.BinnedPrior(base = Dirac(1.0), binning = binning),
            solver = nothing,
        ),
        Zs,
        Ms,
    )

    @test function_binned_fit.bin == bins
    @test function_binned_fit.pvalue ≈ Empirikos.limma_pvalue.(βs, ScaledChiSquareSample.(Zs), Ref(Dirac(1.0)))

    discretizer = RealLineDiscretizer{:closed,:open}([0.0, 4.0])
    discretized_fit = fit(
        Empirikos.EmpiricalPartiallyBayesTTest(
            prior = Empirikos.BinnedPrior(base = Dirac(1.0), binning = discretizer),
            solver = nothing,
        ),
        Zs,
        Ms,
    )

    @test discretized_fit.bin == discretizer.(Ms)
    @test discretized_fit.pvalue ≈ function_binned_fit.pvalue
end

@testset "Robust limma partially Bayes t-test" begin
    # Reference values from limma 3.66.0:
    # fitFDistRobustly(vars, df1=6, winsor.tail.p=c(0.05,0.1))
    # Here the same clipping is represented directly as winsor_p = (0.05, 0.9).
    fixtures = [
        (
            vars = [0.4, 0.6, 0.7, 0.9, 1.0, 1.2, 1.6, 2.0, 2.6, 3.4, 4.2, 5.0, 12.0, 20.0],
            σ² = 1.7141132225349007,
            ν = 3.0921988246340457,
        ),
        (
            vars = exp.(range(log(0.3), log(3.0); length = 100)),
            σ² = 1.0939333000608242,
            ν = 34.119220646215418,
        ),
        (
            vars = [exp.(range(log(0.3), log(3.0); length = 100)); 10.0; 20.0],
            σ² = 1.0603175935832228,
            ν = 11.200395251864199,
        ),
        (
            vars = [exp.(range(log(0.2), log(5.0); length = 100)); 15.0; 30.0],
            σ² = 0.9584622881775039,
            ν = 3.9235999144308367,
        ),
    ]

    for fixture in fixtures
        robust_prior = Empirikos.fit_limma_robust(ScaledChiSquareSample.(fixture.vars, 6))

        @test robust_prior isa Empirikos.InverseScaledChiSquare
        @test robust_prior.σ² ≈ fixture.σ² rtol = 1e-10
        @test robust_prior.ν ≈ fixture.ν rtol = 1e-10
    end
    @test_throws ArgumentError Empirikos.fit_limma_robust(
        ScaledChiSquareSample.([1.0, 2.0, 3.0], [5, 6, 6]),
    )

    vars = first(fixtures).vars
    robust_prior = Empirikos.fit_limma_robust(ScaledChiSquareSample.(vars, 6))
    βs = fill(1.5, length(vars))
    βs[end] = 8.0
    ν = 6
    Zs = NormalChiSquareSample.(βs, vars, ν)
    robust_fit = fit(
        Empirikos.EmpiricalPartiallyBayesTTest(
            prior = Empirikos.Limma(method = Empirikos.WinsorizedLimma()),
            solver = nothing,
        ),
        Zs,
    )

    @test robust_fit.prior isa Empirikos.InverseScaledChiSquare
    @test robust_fit.prior.σ² ≈ robust_prior.σ²
    @test robust_fit.prior.ν ≈ robust_prior.ν
    @test robust_fit.pvalue ≈ Empirikos.limma_pvalue(
        βs,
        ScaledChiSquareSample.(Zs),
        robust_fit.prior,
    )
end

@testset "Quantile limma partially Bayes t-test" begin
    vars = [exp.(range(log(0.3), log(3.0); length = 100)); 8.0; 12.0]
    ν = 6
    quantile_p = (0.2, 0.8)
    scale_p = 0.5
    Zs_var = ScaledChiSquareSample.(vars, ν)
    quantile_prior = Empirikos.fit_limma_quantile(
        Zs_var;
        quantile_p = quantile_p,
        scale_p = scale_p,
    )

    @test quantile_prior isa Empirikos.InverseScaledChiSquare
    @test quantile(FDist(ν, quantile_prior.ν), quantile_p[2]) /
          quantile(FDist(ν, quantile_prior.ν), quantile_p[1]) ≈
          quantile(vars, quantile_p)[2] / quantile(vars, quantile_p)[1]
    @test quantile_prior.σ² * quantile(FDist(ν, quantile_prior.ν), scale_p) ≈
          quantile(vars, scale_p)
    @test_throws ArgumentError Empirikos.fit_limma_quantile(
        ScaledChiSquareSample.([1.0, 2.0, 3.0], [5, 6, 6]),
    )

    βs = fill(1.5, length(vars))
    βs[end] = 8.0
    Zs = NormalChiSquareSample.(βs, vars, ν)
    quantile_fit = fit(
        Empirikos.EmpiricalPartiallyBayesTTest(
            prior = Empirikos.Limma(
                method = Empirikos.QuantileLimma(
                    quantile_p = quantile_p,
                    scale_p = scale_p,
                ),
            ),
            solver = nothing,
        ),
        Zs,
    )

    @test quantile_fit.prior isa Empirikos.InverseScaledChiSquare
    @test quantile_fit.prior.σ² ≈ quantile_prior.σ²
    @test quantile_fit.prior.ν ≈ quantile_prior.ν
    @test quantile_fit.pvalue ≈ Empirikos.limma_pvalue(
        βs,
        ScaledChiSquareSample.(Zs),
        quantile_fit.prior,
    )
end

@testset "InverseScaledChiSquare support and variance" begin
    d = Empirikos.InverseScaledChiSquare(1.5, 10.0)
    @test minimum(d) == 0.0
    @test maximum(d) == Inf
    @test support(d) == support(InverseGamma(d))
    @test var(d) ≈ quadgk(x -> abs2(x - mean(d)) * pdf(d, x), 0, Inf)[1]
    @test var(d) ≈ std(d)^2
    @test var(Empirikos.InverseScaledChiSquare(1.5, 3.0)) == Inf
end
