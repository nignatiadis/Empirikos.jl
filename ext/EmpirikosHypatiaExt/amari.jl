# The modulus problem of AMARI is
#
#     maximize    t'(g₂ - g₁)
#     subject to  C g₁ ≤ b,  C g₂ ≤ b,  ‖U (g₁ - g₂)‖ ≤ δ,  with g₁, g₂ on the probability simplex,
#
# where t is the target and C g ≤ b the F-localization. With C ≈ Q R and U'U ≈ Rᵤ'Rᵤ for matrices
# R and Rᵤ with few rows, we solve its dual, in which g₁ and g₂ are multipliers.
Base.@kwdef mutable struct LowRankModulusModel <: Empirikos.AbstractModulusModel
    method
    target
    discretizer
    representative_eb_samples
    R::Matrix{Float64}
    Rᵤ::Matrix{Float64}
    band::DualPolyhedralCone      # dual of {(τ, y) : Q y ≤ τ b, τ ≥ 0}
    model = nothing
    solution = nothing
end

# `C` and `b` such that the F-localization is C g ≤ b, or `nothing` if it is not of this form
function linear_constraints(flocalization, convexclass)
    model = Model()
    g = Empirikos.prior_variable!(model, convexclass)
    Empirikos.flocalization_constraint!(model, flocalization, g)
    linear_sets = Union{MathOptInterface.LessThan,MathOptInterface.GreaterThan,MathOptInterface.EqualTo}
    all(((F, S),) -> S <: linear_sets, list_of_constraint_types(model)) || return nothing
    (; A, b_lower, b_upper) = lp_matrix_data(model)
    lower = isfinite.(b_lower) .&& b_lower .< b_upper      # leaves out the constraint sum(g) == 1
    upper = isfinite.(b_upper) .&& b_lower .< b_upper
    [Matrix(A[upper, :]); -Matrix(A[lower, :])], [b_upper[upper]; -b_lower[lower]]
end

# `y` with Q y < b, far from the boundary. It only serves as a starting point, so we check that it
# satisfies the constraints rather than that it is optimal.
function interior_point(Q, b, solver)
    model = Model(Empirikos.with_defaults(solver))
    @variable(model, y[1:size(Q, 2)])
    @variable(model, slack <= 1)
    @constraint(model, b .- Q * y .- slack in MathOptInterface.Nonnegatives(length(b)))
    @objective(model, Max, slack)
    optimize!(model)
    all(Q * value.(y) .< b) || error("No distribution satisfies the constraints of the F-localization.")
    value.(y)
end

function Empirikos.initialize_modulus_model(method::AMARI, M::Type{Empirikos.ModulusModelWithoutF},
        target::Empirikos.LinearEBayesTarget, δ, optimizer::Type{<:Hypatia.Optimizer})
    (; flocalization, convexclass, discretizer, plugin_G, solver, representative_eb_samples) = method

    constraints = linear_constraints(flocalization, convexclass)
    isnothing(constraints) && return invoke(Empirikos.initialize_modulus_model,
        Tuple{AMARI,Type{Empirikos.ModulusModelWithoutF},Empirikos.LinearEBayesTarget,Any,Any},
        method, M, target, δ, optimizer)

    C, b = constraints
    Q, R = low_rank(C)
    band = DualPolyhedralCone([b -Q; 1 zeros(1, size(Q, 2))], [1; interior_point(Q, b, solver)])
    U = Empirikos.modulus_cholesky_factor(convexclass, plugin_G, discretizer, representative_eb_samples).U
    _, Rᵤ = low_rank(Matrix(U))
    LowRankModulusModel(; method, target, discretizer, representative_eb_samples, R, Rᵤ, band)
end

Empirikos.modulus_solution(modulus_model::LowRankModulusModel) = modulus_model.solution

Empirikos.set_target!(modulus_model::LowRankModulusModel, target::Empirikos.LinearEBayesTarget) =
    LowRankModulusModel(; (f => getfield(modulus_model, f) for f in fieldnames(LowRankModulusModel))...,
        target, model = nothing, solution = nothing)

function Empirikos.set_δ!(modulus_model::LowRankModulusModel, δ)
    (; method, target, R, Rᵤ, band) = modulus_model
    (; convexclass, solver) = method
    model = Model(Empirikos.with_defaults(solver))

    t = Float64.(target.(Empirikos.components(convexclass)))
    scale = any(!iszero, t) ? maximum(abs, t) : 1.0      # makes the optimal value of order one
    r, K = size(R)

    @variable(model, μ[1:2])
    @variable(model, p[1:2])
    @variable(model, q[1:r, 1:2])
    @variable(model, ρ)
    @variable(model, w[1:size(Rᵤ, 1)])

    g1 = @constraint(model, μ[1] .+ t ./ scale .- R' * q[:, 1] .- Rᵤ' * w ./ δ in MathOptInterface.Nonnegatives(K))
    g2 = @constraint(model, μ[2] .- t ./ scale .- R' * q[:, 2] .+ Rᵤ' * w ./ δ in MathOptInterface.Nonnegatives(K))
    @constraint(model, [p[1]; q[:, 1]] in band)
    @constraint(model, [p[2]; q[:, 2]] in band)
    @constraint(model, [ρ; w] in SecondOrderCone())
    @objective(model, Min, sum(μ) + sum(p) + ρ)
    optimize!(model)
    Empirikos.check_moi_optimal(model)

    modulus_model.model = model
    modulus_model.solution = (; δ, ω_δ = scale * objective_value(model), ω_δ_prime = scale * value(ρ) / δ,
        g1 = convexclass(dual(g1)), g2 = convexclass(dual(g2)))
    modulus_model
end
