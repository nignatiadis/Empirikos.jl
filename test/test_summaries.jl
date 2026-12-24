using Empirikos
using StableRNGs
using Test

# Samples with the same exposure: sorted by response, with the correct counts.
Zs = PoissonSample.(rand(StableRNG(1), 1:20, 200))
Zs_summary = summarize(Zs)
unique_Zs = collect(keys(Zs_summary))

@test issorted(response.(unique_Zs))
@test allunique(unique_Zs)
@test collect(values(Zs_summary)) == [count(==(Z), Zs) for Z in unique_Zs]
@test nobs(Zs_summary) == 200

# Samples with the same response but different standard errors are kept apart.
Zs = NormalSample.([1.0, 1.0, 0.5, 1.0], [1.0, 2.0, 1.0, 1.0])
Zs_summary = summarize(Zs)
@test Dict(zip(keys(Zs_summary), values(Zs_summary))) ==
      Dict(NormalSample(0.5, 1.0) => 1, NormalSample(1.0, 1.0) => 2, NormalSample(1.0, 2.0) => 1)

# Compound samples forget which standard error belongs to which response.
Zs_compound = compound(NormalSample.([1.0, 2.0, 1.0, 0.5], [2.0, 1.0, 1.0, 2.0]))
@test Zs_compound[1] < Zs_compound[2]
@test Zs_compound[1] == Zs_compound[3]
