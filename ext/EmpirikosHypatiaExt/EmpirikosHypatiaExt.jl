module EmpirikosHypatiaExt

using Empirikos
using Hypatia
using Hypatia: Cones
using JuMP
using LinearAlgebra
using Random: Xoshiro

import MathOptInterface

include("mixture_geomean_cone.jl")
include("polyhedral_cone.jl")

# With Hypatia's default `prox_bound = 0.99`, iterates can get so far from the central path that
# the solver cannot recover and stops early.
Empirikos.default_attributes(::Type{<:Hypatia.Optimizer}) =
    ("stepper" => Hypatia.Solvers.CombinedStepper{Float64}(prox_bound = 0.8),)

# Matrices `Q` (n × r) and `R` (r × K) with `A ≈ Q * R`, where r is as small as possible for an
# error of at most about `tol` in each entry. Found from the products of `A` with random vectors,
# whose number is doubled until the error is small enough.
function low_rank(A; tol = 1e-11)
    r = 50
    while true
        r = min(r, size(A)...)
        Q = Matrix(qr(A * randn(Xoshiro(1), size(A, 2), r)).Q)
        U, s, V = svd(Q' * A)
        keep = s .> tol
        Q = Q * U[:, keep]
        R = s[keep] .* V[:, keep]'
        (r == minimum(size(A)) || maximum(abs, A - Q * R) < tol) && return Q, R
        r *= 2
    end
end

# As in the general version, `f = A * g` are the rescaled marginal densities of the samples under
# the prior with mixing weights `g`. With A ≈ Q R, we have f ≈ Q y for the short vector y = R g.
# The NPMLE maximizes the geometric mean ∏ᵢ fᵢ^wᵢ. We solve its dual, which has only r + 1
# variables, and in which g are the multipliers of `R'η ≤ δ`.
function Empirikos._fit(npmle::NPMLE, Zs, ::Type{<:Hypatia.Optimizer})
    (; convexclass, solver) = npmle
    model = Model(Empirikos.with_defaults(solver))

    A = stack(Empirikos.rescaled_component_pdfs.(Ref(convexclass), Zs); dims = 1)
    w = Empirikos.multiplicity(Zs) ./ nobs(Zs)
    Q, R = low_rank(A)
    r, K = size(R)

    @variable(model, δ)
    @variable(model, η[1:r])
    g = @constraint(model, δ .- R' * η in MathOptInterface.Nonnegatives(K))
    @constraint(model, [-1; η] in DualMixtureGeomeanCone(Q, w, vec(sum(R; dims = 2)) / K))
    @objective(model, Min, δ)
    optimize!(model)
    Empirikos.check_moi_optimal(model)
    Empirikos.FittedConvexMinimumDistance(convexclass(dual(g)), npmle, model)
end

include("amari.jl")

end
