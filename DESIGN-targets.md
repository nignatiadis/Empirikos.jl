# How targets are evaluated

Status: implemented on the branch `target-cleanup`.

## The idea

**Get the posterior, then summarize it.**

```julia
target(prior) = posterior_value(target, posterior(Z, prior))
```

| Step | Depends on | Default, always works | Faster version |
|---|---|---|---|
| `posterior(Z, prior)` | sample and prior | `NumericalPosterior`: Bayes' rule, integrating numerically | a method for a conjugate pair |
| `posterior_value(target, post)` | target and posterior | average `target(μ)` over the posterior | a method such as `mean(post)` |

In other words, a posterior target is a prior target applied to the posterior instead of the prior. For example,
`PosteriorMean(Z)` is `PriorMean()` applied to `posterior(Z, prior)`.

Julia picks the most specific method. So a formula is used whenever there is one, and nothing has to be
declared or tagged. For a mixture prior, each component uses its own formula if it has one.

Where to look: `src/ebayes_targets.jl` (the rule), `src/numerical_posterior.jl` (the numerical defaults),
`src/samples/*.jl` (formulas for each kind of sample).

## Adding things

**A target**: what was observed, and what you want to know for a given μ.

```julia
struct PosteriorCos{T} <: BasicPosteriorTarget
    Z::T
end
(::PosteriorCos)(μ::Number) = cos(μ)
```

**A shortcut** (optional): `posterior_value(::PosteriorMean, post) = mean(post)`

**A conjugate pair**: `marginalize(Z, prior)` and `posterior(Z, prior)`. Require `{<:Number}` in `posterior`:
if Z is only known to lie in an interval, the formula does not apply.

So the work is (number of pairs) + (number of targets), not one entry per combination.

## The meaning of `target(μ)`

It is the answer if the prior is a point mass at μ: `target(μ) == target(Dirac(μ))`.

The symmetrized posterior mean is computed from the ordinary posterior means at Z and -Z, with weights given by
the marginal densities at Z and -Z:

```julia
prob * PosteriorMean(Z)(prior) - (1 - prob) * PosteriorMean(Z_flipped)(prior)
```

Given only |Z|, sign agreement, replication and coverage average over the two possible signs of Z.

## What the optimizer needs

Confidence intervals need functionals that are linear in the prior G. A posterior target is a ratio of two:

```julia
denominator(target)(prior) = f(z)                    # the marginal density
numerator(target)(prior)   = target(prior) * f(z)    # so it also uses the formulas
```

With G = Σ πₖ Gₖ, the optimizer needs one number per component, so formulas are used there too.
The symmetrized posterior mean has its own denominator, the density of |Z|.

Targets that are linear in the prior, such as `PriorMean`, have no posterior. They integrate `target(μ)`
against the prior, unless they have a shortcut.

## An independent check

`by_quadrature(target, prior)` integrates numerator and denominator against the prior. It never uses `posterior`
or a shortcut. `test/test_target_crosscheck.jl` compares every target with it.

## Ratios and pairs

- A `BasicPosteriorTarget` follows the rule above. Any other `AbstractPosteriorTarget` defines its own `numerator` and
  `denominator`, and its value is their ratio. Example: `PredictiveOdds`, a posterior odds.
- If the parameter is a pair, as for `BivariateBinomialSample`, targets are functions of the vector `p`, e.g., `p[1] - p[2]`.

## Exceptions

- `PosteriorVariance` is not an average of some h(μ), and is `var(post)`. Such a target is a `NonlinearPosteriorTarget`:
  it has no numerator or denominator, so confidence intervals need their own method.
- `PosteriorDensity` is a point mass, not a function of μ, and is `pdf(post, μ)`.
- Replication and future coverage are only defined for z-scores, so they throw an error unless σ = 1.

## Limits

- For pairs, there is no numerical integration. The prior must be made of point masses, unless the target has a shortcut.
- Without a formula, a sample extremely far from the prior gives `NaN`, because the density underflows.
- Without a formula, a prior that does not suit the sample may give a confusing error or a meaningless number.
- For a folded normal sample known only up to an interval, the likelihood is `NaN` for huge μ, so the posterior mean
  fails for a Normal prior.
