using Empirikos
using Hypatia
using Test

using Empirikos: autoconvexclass

normal_Zs = StandardNormalSample.([1.0, 2.0])
grid = support(autoconvexclass(DiscretePriorClass(), normal_Zs))
@test all(extrema(grid) .≈ (1.0 - 1e-4, 2.0 + 1e-4))
@test length(grid) == 300
@test length(support(autoconvexclass(DiscretePriorClass(), normal_Zs; prior_grid_size = 991))) == 991

# Rates are counts divided by exposures, and have to be positive.
@test all(extrema(support(autoconvexclass(DiscretePriorClass(), PoissonSample.([0, 6], [1.0, 2.0])))) .≈ (2e-4, 3.0 + 1e-4))

# Probabilities do not depend on the data.
@test all(extrema(support(autoconvexclass(DiscretePriorClass(), BinomialSample.([3, 4], 10)))) .≈ (1e-4, 1 - 1e-4))

# A grid chosen by the user is not changed.
user_class = DiscretePriorClass(0:0.1:10)
@test autoconvexclass(user_class, normal_Zs) == user_class

# Options are passed to `fit`, not to `NPMLE`.
npmle = NPMLE(DiscretePriorClass(), () -> Hypatia.Optimizer(; verbose = false))
@test length(support(fit(npmle, normal_Zs; prior_grid_size = 50).prior)) == 50
@test_throws MethodError NPMLE(DiscretePriorClass(), Hypatia.Optimizer; prior_grid_size = 50)
