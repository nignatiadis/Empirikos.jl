using Empirikos
using Test

sample_sizes = Dict(
    ArceoGomezCamposVasquez => 799,
    BertrandMullainathan => 1112,
    Bichsel => 119853,
    Butterfly => 501,
    CollinsLangman => 25,
    EfronMorrisBaseball => 18,
    LordCressie => 12990,
    Neighborhoods => 595,
    Norberg => 72,
    Prostate => 6033,
    PsychologyReproducibility => 86,
    Shakespeare => 30688,
    Surgery => 844,
    Tacks => 320,
    Thyrion => 9461,
)

@testset "$dataset" for (dataset, n) in sample_sizes
    @test nobs(dataset.ebayes_samples()) == n
end

@test first(Neighborhoods.ebayes_samples()) == NormalSample(-0.416, 0.250)

thyrion = Thyrion.ebayes_samples()
@test thyrion(PoissonSample(0)) == 7840
@test thyrion(PoissonSample(7)) == 1

# policies with 5 or more claims are combined
@test collect(weights(Bichsel.ebayes_samples(combine=true))) == [103704, 14075, 1766, 255, 45, 8]
@test nobs(Bichsel.ebayes_samples(combine=true)) == 119853

# Roberto Clemente had 18 hits in 45 at bats
@test first(EfronMorrisBaseball.ebayes_samples(variance_stabilized=false)) == BinomialSample(18, 45)
@test response(first(EfronMorrisBaseball.ebayes_samples())) ≈ sqrt(45) * asin(2 * 18/45 - 1)
