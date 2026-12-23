function check_moi_optimal(model)
    status = JuMP.termination_status(model)
    status == MathOptInterface.OPTIMAL && return

    if status == MathOptInterface.ALMOST_OPTIMAL || status == MathOptInterface.SLOW_PROGRESS
        @warn "The solver stopped early with status $status. The result may be inaccurate, and \
               confidence intervals based on it may be too short. Try other solver settings or \
               another solver."
    else
        error("The solver failed with status $status.")
    end
end

"""
    default_attributes(optimizer)

Solver settings that Empirikos uses unless the user sets them. Package extensions add methods
for specific solvers.
"""
default_attributes(optimizer) = ()

# `solver` with our default settings added. Settings chosen by the user come last, so they win.
with_defaults(solver) = optimizer_with_attributes(solver, default_attributes(solver)...)

function with_defaults(solver::MathOptInterface.OptimizerWithAttributes)
    (; optimizer_constructor, params) = solver
    defaults = with_defaults(optimizer_constructor).params
    MathOptInterface.OptimizerWithAttributes(optimizer_constructor, [defaults; params])
end
