module EmpirikosHypatiaExt

using Empirikos
using Hypatia

# With Hypatia's default `prox_bound = 0.99`, iterates can get so far from the central path that
# the solver cannot recover and stops early.
Empirikos.default_attributes(::Type{<:Hypatia.Optimizer}) =
    ("stepper" => Hypatia.Solvers.CombinedStepper{Float64}(prox_bound = 0.9),)

end
