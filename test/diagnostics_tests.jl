# The binary's diagnostics (INSPIRAL-PLAN.md, M6b and M7): its orbit,
# energy and centre of mass from the particles' state, the inspiral at the
# leading order and to all orders in `v`, and the eccentricity fit, each
# held to an orbit known in closed form.

using LinearAlgebra: norm
using StaticArrays: SVector

@testset "On the binary's circle the diagnostics are the circle's" begin
    # Guards `orbit_diagnostics`: on `newtonian_binary`'s circle the
    # separation and frequency are the circle's, the separation does not
    # change, the centre of mass is the circle's centre and the momentum
    # vanishes, and the phase advances by `Ωt`; a frequency taken from one
    # particle's speed alone, a relative velocity of the wrong sign or a
    # centre without `γ` breaks one of them.
    q = sqrt(0.005)
    ms = (ParticleModel(; Q=q, ℓ=1e-3, M=1.0), ParticleModel(; Q=-q, ℓ=1e-3, M=1.0))
    c = SVector(1.0, 2.0, 3.0)
    for v in (0.05, 0.2)
        f, motion = newtonian_binary(ms, 1.0, v; centre=c, phase=0.3)
        Ω = 2v
        o(t) = (trs = motion.path(t);
                orbit_diagnostics(ms, f, map(tr -> tr.z, trs), map(tr -> tr.v, trs)))
        d0 = o(0.0)
        @test d0.d ≈ 1 rtol = 1e-15
        @test abs(d0.ddot) <= 1e-15
        @test d0.omega ≈ Ω rtol = 1e-14
        @test norm(d0.centre - c) <= 1e-15
        @test norm(d0.momentum) <= 1e-16
        @test mod(o(1.0).phase - d0.phase, 2π) ≈ Ω rtol = 1e-13
        γ = 1 / sqrt(1 - v^2)
        # The scalar interaction's velocity terms are `3v²/2` on a circle.
        @test d0.energy ≈ 2(γ - 1) - binding_constant(ms, f) + q^2 / 4π * 3v^2 / 2 rtol = 1e-14
        # In the slow limit, the virial theorem: `E = -K/2d` to `O(v²)`.
        @test abs(d0.energy / (-binding_constant(ms, f) / 2) - 1) < 2v^2
    end
end

@testset "The orbital energy holds the scalar interaction's velocity terms" begin
    # Guards the energy's `-(Q₁Q₂/4πd) V` (`CODE.md`, "The predictor with
    # the potential"): `V = ½(v₁² + v₂²) - ½(v₁⋅v₂ - (n⋅v₁)(n⋅v₂))` from
    # each charge's `dτ` and the field's retardation. Without it, or with
    # the retardation's `n⋅v` terms dropped or of the wrong sign, the
    # energy of an eccentric binary swings around its orbit. Along `n`
    # the retardation cancels, across it it is `-v₁⋅v₂/2`.
    q = sqrt(0.2)
    ms = (ParticleModel(; Q=q, ℓ=0.04, M=1.0), ParticleModel(; Q=-q, ℓ=0.04, M=1.0))
    f = NewtonianForce(0.1)
    zs = (SVector(0.5, 0.0, 0.0), SVector(-0.5, 0.0, 0.0))
    E(vs) = orbit_diagnostics(ms, f, zs, vs).energy
    kinetic(vs) = sum(v -> 1 / sqrt(1 - norm(v)^2) - 1, vs)
    K = binding_constant(ms, f)
    u, w = 0.15, 0.1
    along = (SVector(u, 0.0, 0.0), SVector(w, 0.0, 0.0))
    @test E(along) ≈ kinetic(along) - K + q^2 / 4π * (u^2 + w^2) / 2 rtol = 1e-14
    across = (SVector(0.0, u, 0.0), SVector(0.0, w, 0.0))
    @test E(across) ≈ kinetic(across) - K + q^2 / 4π * (u^2 + w^2 - u * w) / 2 rtol = 1e-14
end

@testset "The orbital energy holds the scalar interaction's order v⁴" begin
    # Guards `interaction_energy4` and its place in `orbit_diagnostics`
    # (`CODE.md`, "The energy's velocity terms"). On a circle of diameter
    # `d` it is `(33/8)v⁴/d` per `Q₁Q₂/4π`, from the circle's `E = ωJ − L`
    # of the Lagrangian, which a sign or a missing `ȧ` term breaks; at a
    # generic point it is the value of an independent derivation in sympy
    # (`scalar_interaction_energy.py` of the paper's session), where every
    # term of the Lagrangian counts.
    for v in (0.1, 0.25), d in (1.0, 0.7)
        R, Ω = d / 2, 2v / d
        zs = (SVector(R, 0.0, 0.0), SVector(-R, 0.0, 0.0))
        vs = (SVector(0.0, R * Ω, 0.0), SVector(0.0, -R * Ω, 0.0))
        as = (SVector(-R * Ω^2, 0.0, 0.0), SVector(R * Ω^2, 0.0, 0.0))
        ȧs = (SVector(0.0, -R * Ω^3, 0.0), SVector(0.0, R * Ω^3, 0.0))
        @test interaction_energy4(zs, vs, as, ȧs) ≈ 33v^4 / 8d rtol = 1e-14
        q = sqrt(0.2)
        ms = (ParticleModel(; Q=q, ℓ=0.04, M=1.0), ParticleModel(; Q=-q, ℓ=0.04, M=1.0))
        f = NewtonianForce(0.1)
        o2 = orbit_diagnostics(ms, f, zs, vs)
        o4 = orbit_diagnostics(ms, f, zs, vs, as, ȧs)
        @test o2.energy4 == 0
        @test o4.energy4 ≈ -q^2 / 4π * 33v^4 / 8d rtol = 1e-14
        @test o4.energy ≈ o2.energy + o4.energy4 rtol = 1e-15
    end
    zs = (SVector(0.6, 0.1, -0.2), SVector(-0.5, 0.0, 0.1))
    vs = (SVector(0.3, -0.1, 0.2), SVector(-0.2, 0.25, 0.05))
    as = (SVector(-0.4, 0.2, 0.1), SVector(0.3, -0.1, 0.2))
    ȧs = (SVector(0.5, 0.3, -0.6), SVector(0.1, -0.7, 0.4))
    @test interaction_energy4(zs, vs, as, ȧs) ≈ 0.0606651009959455 rtol = 1e-13
end

@testset "The leading-order inspiral is the plan's first run's" begin
    # Guards `dipole_ddot` and `binding_constant` against INSPIRAL.md's
    # "Parameters for a first run": opposite charges `q² = 0.005`, `M = 1`,
    # `d = 1`, `K = 0.08` give `ḋ = -8.5·10⁻⁵`; like charges with no
    # difference of charge over mass do not radiate a dipole.
    q = sqrt(0.005)
    ms = (ParticleModel(; Q=q, ℓ=1e-3, M=1.0), ParticleModel(; Q=-q, ℓ=1e-3, M=1.0))
    f = NewtonianForce(0.08 + q^2 / 4π)
    @test binding_constant(ms, f) ≈ 0.08 rtol = 1e-15
    @test dipole_ddot(ms, f, 1.0) ≈ -(2q)^2 * 0.08 / 6π rtol = 1e-15
    @test round(dipole_ddot(ms, f, 1.0); sigdigits=2) == -8.5e-5
    @test dipole_ddot((ms[1], ms[1]), f, 1.0) == 0
    @test binding_constant((ms[1], ms[1]), NoInteraction()) ≈ q^2 / 4π rtol = 1e-15
end

@testset "The flux of a turning pair is the sum over its harmonics" begin
    # Guards `circular_flux` (`derivations/inspiral.wl`): one charge alone
    # radiates `γ⁴Q²a²/12π` (CODE.md, "The flux"), which every harmonic
    # contributes to, and two opposite charges `0.96395…` of the point
    # dipole's at `v = 0.2`, the value of the Bessel integrals in Wolfram.
    # A wrong coefficient, a dropped `1/γ²` or a harmonic cut short breaks
    # one of them; past `v = 1/3` the series' terms grow and it refuses.
    for v in (0.05, 0.2, 1 / 3)
        Ω = 0.4
        γ⁴ = 1 / (1 - v^2)^2
        @test circular_flux(1.0, 0.0, Ω, v) ≈ γ⁴ * (Ω * v)^2 / 12π rtol = 4e-15
    end
    v = big(1) / 5
    exact = v^2 / 12big(π) / (1 - v^2)^2
    @test abs(circular_flux(big(1), big(0), big(1), v) / exact - 1) < 1e-70
    q = sqrt(0.005)
    dipole = (2q * 0.2 * 0.4)^2 / 12π
    @test circular_flux(q, -q, 0.4, 0.2) / dipole ≈ 0.96395750645838311132 rtol = 4e-16
    @test circular_flux(Float32(q), Float32(-q), 0.4f0, 0.2f0) isa Float32
    @test_throws ArgumentError circular_flux(q, -q, 1.0, 0.34)
end

@testset "The circular orbit's inspiral holds every order in v" begin
    # Guards `circular_orbit` (`derivations/inspiral.wl`): at M6b's binary
    # its rate and flux are those of the Bessel integrals and the circular
    # orbits evaluated in Wolfram; at small `v` its rate over the leading
    # order follows `1 - 17v²/10 + (302/35 + 39κ/8K)v⁴`; its energy is
    # `orbit_diagnostics`' with the order `v⁴` on `newtonian_binary`'s
    # circle, whose speed it finds to the `(33/32)(|κ|/Md)v²` by which the
    # predictor's boosted static field, without the order `v⁴`, differs from
    # the Lagrangian, the energy to the matching `4·10⁻⁵`; and `Ω_r` is `Ω/γ`
    # but for the scalar interaction. Unequal masses are refused.
    q = sqrt(0.005)
    ms = (ParticleModel(; Q=q, ℓ=1e-3, M=1.0), ParticleModel(; Q=-q, ℓ=1e-3, M=1.0))
    f = NewtonianForce(0.08204)
    o = circular_orbit(ms, f, 0.9988)
    @test o.v ≈ 0.20008306949540984703 rtol = 1e-15
    @test o.flux ≈ 3.2861830357950987977e-6 rtol = 1e-14
    @test o.ddot ≈ -8.2023314916778508912e-5 rtol = 1e-14
    @test o.ddot / dipole_ddot(ms, f, 0.9988) ≈ 0.94460725630236090113 rtol = 1e-14
    @test o.omega ≈ 2o.v / 0.9988 rtol = 1e-15
    @test 0.979 < o.omega_r / o.omega < 0.9795
    K = binding_constant(ms, f)
    ε = -q^2 / 4π / K
    for d in (40.0, 60.0)
        od = circular_orbit(ms, f, d)
        series = 1 - 17od.v^2 / 10 + (302 / 35 + 39ε / 8) * od.v^4
        @test abs(od.ddot / dipole_ddot(ms, f, d) - series) < 30 * od.v^6
        # The scalar interaction's first order is `(5κ/2K) v²`.
        first = sqrt(1 - od.v^2) * (1 - 5ε * od.v^2 / 2)
        @test od.omega_r / od.omega ≈ first rtol = 4ε^2
    end
    for v in (0.05, 0.2)
        fv, motion = newtonian_binary(ms, 1.0, v)
        trs = motion.path(0.0)
        oc = circular_orbit(ms, fv, 1.0)
        @test oc.v ≈ v rtol = 6e-4 * v^2
        @test oc.energy ≈ orbit_diagnostics(ms, fv, map(tr -> tr.z, trs),
                                            map(tr -> tr.v, trs), map(tr -> tr.a, trs),
                                            map(tr -> tr.ȧ, trs)).energy rtol = 6e-5
    end
    heavy = (ms[1], ParticleModel(; Q=-q, ℓ=1e-3, M=2.0))
    @test_throws ArgumentError circular_orbit(heavy, f, 1.0)
end

@testset "The binary that already inspirals starts at the circular orbit's rates" begin
    # Guards `newtonian_binary(…; inspiral = true)` (INSPIRAL-PLAN.md's
    # M7): the same `G` as the circle's, and at `t = 0` the circle's
    # separation and frequency with the separation falling at
    # `circular_orbit`'s `ḋ` and the frequency rising at `(dΩ/dd) ḋ`, with
    # `dΩ/dd` about Kepler's `-3Ω/2d`; a radial speed of the particle
    # taken for the separation's, or `Ω̇` of the wrong sign, breaks them.
    q = sqrt(0.005)
    ms = (ParticleModel(; Q=q, ℓ=1e-3, M=1.0), ParticleModel(; Q=-q, ℓ=1e-3, M=1.0))
    f, motion = newtonian_binary(ms, 1.0, 0.2; past=30.0, ramp=10.0, inspiral=true)
    f0, _ = newtonian_binary(ms, 1.0, 0.2; past=30.0, ramp=10.0)
    @test f == f0
    o = circular_orbit(ms, f, 1.0)
    od(t) = (trs = motion.path(t);
             orbit_diagnostics(ms, f, map(tr -> tr.z, trs), map(tr -> tr.v, trs)))
    @test od(0.0).d ≈ 1 rtol = 1e-15
    @test od(0.0).ddot ≈ o.ddot rtol = 1e-12
    @test od(0.0).omega ≈ 0.4 rtol = 1e-14
    @test (od(1.0).omega - od(-1.0).omega) / 2 ≈ o.domega * o.ddot rtol = 1e-9
    @test o.domega ≈ -1.5o.omega rtol = 0.01
    @test od(10.0).d ≈ 1 + 10o.ddot rtol = 1e-15
    @test norm(od(5.0).centre) <= 1e-15
end

@testset "The eccentricity fit finds the oscillation about a secular trend" begin
    # Guards `eccentricity_fit`: a separation that falls and curves while
    # it oscillates at the orbital frequency must give the oscillation's
    # amplitude over the trend's start, and the trend; a fit without the
    # trend's curvature or at the wrong phase misreads the amplitude.
    ω = 0.4
    t = collect(range(0, 3 * 2π / ω; length=600))
    d = @. 1 - 1e-4 * t + 3e-6 * t^2 + 2e-3 * cos(ω * t + 0.7)
    fit = eccentricity_fit(t, d, ω)
    @test fit.e ≈ 2e-3 rtol = 1e-10
    @test all(abs.(fit.trend .- (1.0, -1e-4, 3e-6)) .< 1e-11)
    @test_throws ArgumentError eccentricity_fit(t[1:4], d[1:4], ω)
end
