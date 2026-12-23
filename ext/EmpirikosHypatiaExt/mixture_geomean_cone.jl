# The cone {(t, y) : t ≤ ∏ᵢ (Q y)ᵢ^wᵢ, Q y ≥ 0}, where the weights w sum to 1. Its dimension is
# 1 + size(Q, 2), however many rows Q has. The barrier function is
#
#     F(t, y) = -log(ζ) - ∑ᵢ log(fᵢ),   where f = Q y, P = ∏ᵢ fᵢ^wᵢ, ζ = P - t.
#
# The functions below compute its derivatives, as described in Hypatia's `Cones.Cone` interface.

mutable struct MixtureGeomeanCone <: Cones.Cone{Float64}
    Q::Matrix{Float64}
    w::Vector{Float64}
    y₀::Vector{Float64}      # Q y₀ > 0
    use_dual_barrier::Bool
    dim::Int

    # fields that Hypatia expects
    point::Vector{Float64}
    dual_point::Vector{Float64}
    grad::Vector{Float64}
    dder3::Vector{Float64}
    vec1::Vector{Float64}
    vec2::Vector{Float64}
    feas_updated::Bool
    grad_updated::Bool
    hess_updated::Bool
    inv_hess_updated::Bool
    hess_fact_updated::Bool
    is_feas::Bool
    hess::Symmetric{Float64,Matrix{Float64}}
    inv_hess::Symmetric{Float64,Matrix{Float64}}
    hess_fact::Cholesky{Float64,Matrix{Float64}}

    # computed in `update_feas`
    f::Vector{Float64}
    P::Float64
    ζ::Float64

    function MixtureGeomeanCone(Q, w, y₀; use_dual = false)
        cone = new(Q, w, y₀, use_dual, 1 + size(Q, 2))
        cone.f = zeros(length(w))
        cone
    end
end

Cones.get_nu(cone::MixtureGeomeanCone) = 1 + length(cone.w)

function Cones.set_initial_point!(point::AbstractVector, cone::MixtureGeomeanCone)
    point[1] = 0
    point[2:end] = cone.y₀
    point
end

function Cones.update_feas(cone::MixtureGeomeanCone)
    (; Q, w, f, point) = cone
    mul!(f, Q, view(point, 2:cone.dim))
    cone.is_feas = all(>(eps()), f)
    if cone.is_feas
        cone.P = exp(dot(w, log.(f)))
        cone.ζ = cone.P - point[1]
        cone.is_feas = cone.ζ > eps()
    end
    cone.feas_updated = true
    cone.is_feas
end

function Cones.update_grad(cone::MixtureGeomeanCone)
    (; Q, w, f, P, ζ, grad) = cone
    θ = P / ζ
    grad[1] = 1 / ζ
    grad[2:end] = -Q' * ((1 .+ θ .* w) ./ f)
    cone.grad_updated = true
    grad
end

# The Hessian is U'U with the upper triangular U = [1/ζ  -θ g'; 0  V], where θ = P / ζ, g is the
# gradient of log(P), and V'V = X'X + θ (X .- g')' Diagonal(w) (X .- g') with X = Q ./ f.
# Computing U directly avoids the rounding errors of factorizing the Hessian when ζ is small.
function Cones.update_hess_fact(cone::MixtureGeomeanCone)
    cone.hess_fact_updated && return true
    (; Q, w, f, P, ζ, dim) = cone
    θ = P / ζ
    X = Q ./ f
    g = X' * w
    Y = sqrt.(θ .* w) .* (X .- g')
    U = zeros(dim, dim)
    U[1, 1] = 1 / ζ
    U[1, 2:end] = -θ * g
    U[2:end, 2:end] = cholesky(Symmetric(X' * X + Y' * Y)).U
    cone.hess_fact = Cholesky(UpperTriangular(U))
    cone.hess_fact_updated = true
end

function Cones.update_hess(cone::MixtureGeomeanCone)
    isdefined(cone, :hess) || Cones.alloc_hess!(cone)
    Cones.update_hess_fact(cone)
    (; U) = cone.hess_fact
    mul!(cone.hess.data, U', U)
    cone.hess_updated = true
    cone.hess
end

function Cones.hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::MixtureGeomeanCone)
    Cones.update_hess_fact(cone)
    (; U) = cone.hess_fact
    mul!(prod, U', U * arr)
end

# -1/2 times the second derivative of the gradient along `dir`. Below, x′ and x″ are the
# first two derivatives of x along `dir`, relative to x itself.
function Cones.dder3(cone::MixtureGeomeanCone, dir::AbstractVector)
    (; Q, w, f, P, ζ, dder3) = cone
    θ = P / ζ
    f′ = Q * view(dir, 2:cone.dim) ./ f
    P′ = dot(w, f′)
    P″ = P′^2 - dot(w, f′ .^ 2)
    ζ′ = θ * P′ - dir[1] / ζ
    ζ″ = θ * P″
    θ′ = P′ - ζ′
    θ″ = P″ - ζ″ - 2ζ′ * θ′
    dder3[1] = (ζ″ / 2 - ζ′^2) / ζ
    dder3[2:end] = Q' * ((θ .* w .* (θ″ / 2 .- θ′ .* f′ .+ f′ .^ 2) .+ f′ .^ 2) ./ f)
    dder3
end

# The dual cone, for use in JuMP constraints.
struct DualMixtureGeomeanCone <: Hypatia.HypatiaCones{Float64}
    Q::Matrix{Float64}
    w::Vector{Float64}
    y₀::Vector{Float64}
end

MathOptInterface.dimension(set::DualMixtureGeomeanCone) = 1 + size(set.Q, 2)
Base.copy(set::DualMixtureGeomeanCone) = set
Hypatia.cone_from_moi(::Type{Float64}, set::DualMixtureGeomeanCone) =
    MixtureGeomeanCone(set.Q, set.w, set.y₀; use_dual = true)
