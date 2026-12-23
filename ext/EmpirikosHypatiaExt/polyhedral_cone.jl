# The cone {x : M x ≥ 0}. Its dimension is size(M, 2), however many rows M has. The barrier
# function is F(x) = -∑ᵢ log(sᵢ), where s = M x.

mutable struct PolyhedralCone <: Cones.Cone{Float64}
    M::Matrix{Float64}
    x₀::Vector{Float64}      # M x₀ > 0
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
    hess_fact_mat::Symmetric{Float64,Matrix{Float64}}
    hess_fact::Factorization{Float64}

    # computed in `update_feas`
    s::Vector{Float64}

    PolyhedralCone(M, x₀; use_dual = false) = new(M, x₀, use_dual, size(M, 2))
end

Cones.get_nu(cone::PolyhedralCone) = size(cone.M, 1)

Cones.set_initial_point!(point::AbstractVector, cone::PolyhedralCone) = copyto!(point, cone.x₀)

function Cones.update_feas(cone::PolyhedralCone)
    cone.s = cone.M * cone.point
    cone.feas_updated = true
    cone.is_feas = all(>(eps()), cone.s)
end

function Cones.update_grad(cone::PolyhedralCone)
    (; M, s) = cone
    cone.grad .= -M' * (1 ./ s)
    cone.grad_updated = true
    cone.grad
end

function Cones.update_hess(cone::PolyhedralCone)
    isdefined(cone, :hess) || Cones.alloc_hess!(cone)
    (; M, s) = cone
    X = M ./ s
    mul!(cone.hess.data, X', X)
    cone.hess_updated = true
    cone.hess
end

# Applies X' and X one after the other, which is more accurate than multiplying by the Hessian X'X.
function Cones.hess_prod!(prod::AbstractVecOrMat, arr::AbstractVecOrMat, cone::PolyhedralCone)
    (; M, s) = cone
    mul!(prod, M', (M * arr) ./ s .^ 2)
end

# -1/2 times the second derivative of the gradient along `dir`
function Cones.dder3(cone::PolyhedralCone, dir::AbstractVector)
    (; M, s) = cone
    cone.dder3 .= M' * ((M * dir ./ s) .^ 2 ./ s)
end

# The dual cone, for use in JuMP constraints.
struct DualPolyhedralCone <: Hypatia.HypatiaCones{Float64}
    M::Matrix{Float64}
    x₀::Vector{Float64}
end

MathOptInterface.dimension(set::DualPolyhedralCone) = size(set.M, 2)
Base.copy(set::DualPolyhedralCone) = set
Hypatia.cone_from_moi(::Type{Float64}, set::DualPolyhedralCone) =
    PolyhedralCone(set.M, set.x₀; use_dual = true)
