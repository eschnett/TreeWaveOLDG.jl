# Dynamic particles (INSPIRAL-PLAN.md, M6a): the analytic parts of the
# equation of motion, each held to a closed form where one exists, and
# the solve of the particles' jets from the state. See "The equations of
# motion" in `CODE.md`.

using LinearAlgebra: cross, dot, norm
using StaticArrays: SVector
using IMEXRungeKutta: solve!, step!
using TreeWaveOLDG: self_force_addot, self_force_a2a, self_potential_a2, lorentz_factor,
                    near_field, field_force

@testset "The own near field's force is M1's self-force, and -δm γ a moving" begin
    # Guards the quadrature over the support and its map to the lab: at
    # rest the own near field must give M1's generated coefficients, and
    # moving its order-1 force must be `-δm γ a` in every direction, the
    # covariant renormalization `M₀ + δm = M` in `mγ a`, which a wrong
    # boost of the points, a wrong volume element `1/γ`, a lost lab slice
    # or a lost rate term `-v∫ρ ġ` breaks.
    m = ParticleModel(; Q=sqrt(0.005), ℓ=1e-3, M=1.0)
    δm = self_inertia(m)
    z = SVector(0.1, 0.2, 0.3)
    a, ȧ, ä = SVector(0.3, -0.2, 0.1), SVector(0.05, 0.02, -0.04), SVector(0.01, 0.03, 0.02)
    rule = SupportRule(Float64)
    rest = Trajectory(; z, v=zero(z), a, ȧ, ä, a⃛=SVector(0.002, 0.0, 0.001))
    F1, P1 = own_force(m, rest, rule; order=1)
    @test norm(F1 + δm * a) <= 1e-14 * δm * norm(a)
    @test abs(P1) <= 1e-14 * m.Q * norm(a)
    F2, P2 = own_force(m, rest, rule; order=2)
    @test norm(F2 - F1) <= 1e-14 * norm(F1)
    @test P2 ≈ m.Q * self_potential_a2(m.Q, m.ℓ) * dot(a, a) rtol = 1e-12
    # The order-3 term alone, whose force is far below order 1's.
    h3(x) = (near_field(m, Val(3), x, rest), 0.0)
    F3, _ = field_force(m, rest, rule, h3)
    @test F3 ≈ self_force_addot(m.Q, m.ℓ) * ä + self_force_a2a(m.Q, m.ℓ) * dot(a, a) * a rtol = 1e-12
    fine = SupportRule(Float64; n_r=24, n_θ=12)
    for v in (SVector(0.2, 0.0, 0.0), SVector(0.0, 0.0, 0.2), SVector(0.1, -0.1, 0.1))
        tr = Trajectory(; z, v, a, ȧ, ä)
        F1, _ = own_force(m, tr, rule; order=1)
        @test F1 ≈ -δm * lorentz_factor(v) * a rtol = 1e-13
        F3, P3 = own_force(m, tr, rule; order=3)
        F3f, P3f = own_force(m, tr, fine; order=3)
        @test F3 ≈ F3f rtol = 1e-13
        @test P3 ≈ P3f rtol = 1e-12
    end
end

@testset "Another particle's field pushes as its value at the particle" begin
    # Guards the other particle's average: outside a particle at rest its
    # field `-Q_b/4πr` is harmonic, so its average over the spherical
    # density is its value at the centre and the force is `-Q∇Φ_b(z)`,
    # which a wrong sign of `∫(∇ρ) g` or a wrong weight breaks.
    m = ParticleModel(; Q=sqrt(0.005), ℓ=1e-3, M=1.0)
    mb = ParticleModel(; Q=-0.1, ℓ=1e-2, M=2.0)
    z, zb = SVector(0.1, 0.2, 0.3), SVector(0.9, -0.3, 0.5)
    tr, trb = Trajectory(; z, v=zero(z)), Trajectory(; z=zb, v=zero(zb))
    F, P = other_force(m, tr, mb, trb, SupportRule(Float64))
    r = z - zb
    Φ = -mb.Q / (4π * norm(r))
    @test F ≈ -m.Q * (mb.Q / (4π * norm(r)^3)) * r rtol = 1e-12
    @test P ≈ m.Q * Φ rtol = 1e-12
end

# A constant external force, for the tests.
struct ConstantForce{T}
    F::SVector{3,T}
end
(f::ConstantForce)(z, v) = f.F

@testset "A pushed particle at rest accelerates as M a = F" begin
    # Guards the equation of motion's assembly: from rest in its own
    # static field, under a constant force, the solve must give
    # `M a = F` with the physical mass, its own near field's `-δm a`
    # making up `M - M₀`, and no rate; a lost own force, a bare mass in
    # its place, a wrong sign of the external force or of the grid's
    # part breaks it.
    L, P = 4.0, 3
    forest = wave_forest(Float64, Val(3), P, 2; roots=4, L=L)
    wave = WaveProblem(forest, Element(Float64, P))
    c = SVector(L / 2, L / 2, L / 2)
    m = ParticleModel(; Q=0.1, ℓ=0.01, M=1.0)
    past = uniform_motion((c + SVector(0.11, 0.07, 0.13),), (SVector(0.0, 0.0, 0.0),))
    F = SVector(0.01, -0.02, 0.005)
    dyn = Dynamic((ConstantForce(F),), past)
    p = InspiralProblem(wave, (m,), Window(c, 1.0, 1.75; continuity=P + 1), dyn)
    u = inspiral_initial_state(p)
    tr = TreeWaveOLDG.trajectories(dyn, p, u, 0.0)[1]
    @test tr.a ≈ F / m.M rtol = 1e-8
    @test norm(tr.ȧ) <= 1e-12 * norm(F)
    @test dyn.scratch.last.residual <= 1e-14 * norm(F)
    @test particle_state(u, p)[1][1] == tr.z
end

# The hand-over and the two ways the source takes `ä`, each a `Dynamic` of
# its own type and compiled again: the gate's.
@tier :gate @testset "A pushed particle hands over from its past, and the source reads the ä it is told" begin
    L, P = 4.0, 3
    forest = wave_forest(Float64, Val(3), P, 2; roots=4, L=L)
    wave = WaveProblem(forest, Element(Float64, P))
    c = SVector(L / 2, L / 2, L / 2)
    m = ParticleModel(; Q=0.1, ℓ=0.01, M=1.0)
    past = uniform_motion((c + SVector(0.11, 0.07, 0.13),), (SVector(0.0, 0.0, 0.0),))
    F = SVector(0.01, -0.02, 0.005)
    p0 = InspiralProblem(wave, (m,), Window(c, 1.0, 1.75; continuity=P + 1),
                         Dynamic((ConstantForce(F),), past))
    u = inspiral_initial_state(p0)
    # The hand-over: from rest, `(1 - S) M a + S (M a - F) = 0` gives
    # `a = S F/M`, and its derivatives in time those of `S`, which a
    # blend whose time derivatives were lost would not; the remainder, a
    # particle's at rest, answers the accelerating jets at `10⁻⁶`.
    onset = 2.0
    dyn = Dynamic((ConstantForce(F),), past; onset)
    p = InspiralProblem(wave, (m,), Window(c, 1.0, 1.75; continuity=P + 1), dyn)
    @test TreeWaveOLDG.trajectories(dyn, p, u, 0.0)[1] === past.path(0.0)[1]
    t = 0.6
    tr = TreeWaveOLDG.trajectories(dyn, p, u, t)[1]
    S(d) = smoothstep(4, t / onset, d) / onset^d
    @test tr.a ≈ S(0) * F / m.M rtol = 1e-4
    @test tr.ȧ ≈ S(1) * F / m.M rtol = 1e-4
    @test tr.ä ≈ S(2) * F / m.M rtol = 1e-4
    # With `source_addot = :predicted` the source takes the predictor's
    # `ä`, blended as `a⃛` is, and the solve still finds and records its
    # own: a run comparing the two must not have both read one `ä`.
    dyp = Dynamic((ConstantForce(F),), past; onset, source_addot=:predicted)
    pp = InspiralProblem(wave, (m,), Window(c, 1.0, 1.75; continuity=P + 1), dyp)
    trp = TreeWaveOLDG.trajectories(dyp, pp, u, t)[1]
    zv = particle_state(u, pp)[1]
    pred = predicted_jets((m,), (ConstantForce(F),), (zv[1],), (zv[2],))[1]
    @test trp.ä ≈ smoothstep(4, t / onset) * pred.ä atol = 1e-12
    @test dyp.scratch.last.trajs[1].ä ≈ S(2) * F / m.M rtol = 1e-4
    @test dyp.scratch.last.addot_predicted[1] == trp.ä
    @test trp.a ≈ S(0) * F / m.M rtol = 1e-4
    @test_throws ArgumentError Dynamic((ConstantForce(F),), past; source_addot=:smoothed)
    # With `:corrected` the bias's mean is held while the force takes
    # over: the solved `ä` follows the blend there, not the predictor's
    # bias, and a mean that took it would write the source with it.
    dyc = Dynamic((ConstantForce(F),), past; onset, source_addot=:corrected)
    pc = InspiralProblem(wave, (m,), Window(c, 1.0, 1.75; continuity=P + 1), dyc)
    TreeWaveOLDG.trajectories(dyc, pc, u, t / 2)
    trc = TreeWaveOLDG.trajectories(dyc, pc, u, t)[1]
    @test all(iszero, dyc.scratch.bias[1]) && dyc.scratch.bias_t == t
    @test trc.ä == trp.ä
    # The Jacobian found during the ramp is the blend's, and the chord
    # iteration converges with it after the take-over too, so without
    # finding it again there the solve would keep it for good, and
    # `bin/dynamic.jl` would record the blend's conditioning.
    @test dyn.scratch.last.fresh && dyn.scratch.last.σ == smoothstep(4, t / onset)
    TreeWaveOLDG.trajectories(dyn, p, u, onset + 0.1)
    @test dyn.scratch.last.fresh && dyn.scratch.last.σ == 1
    TreeWaveOLDG.trajectories(dyn, p, u, onset + 0.2)
    @test !dyn.scratch.last.fresh && dyn.scratch.last.σ == 1
    # Asked for, the next solve finds it afresh, and only that one.
    renew_jacobian!(dyn)
    TreeWaveOLDG.trajectories(dyn, p, u, onset + 0.3)
    @test dyn.scratch.last.fresh && !dyn.scratch.renew
    TreeWaveOLDG.trajectories(dyn, p, u, onset + 0.4)
    @test !dyn.scratch.last.fresh
end

# Runs of the solved particle on a grid, a minute to four bounds-checked: the gate's.
@tier :gate @testset "A spring-held particle keeps its circle, slowed by the remainder's force" begin
    # Guards the solve on the circle M4 measured: from the circle's
    # retarded field, a particle held by the spring that keeps it there
    # must get the circle's jets, but for the remainder's tangential force
    # `F_t`, radiation reaction, which slows it, `Mγ a·τ̂ = F_t`; a lost
    # grid part, a grid part read at the wrong `t`, a wrong `γ` or an own
    # field that pushes along the motion breaks it.
    w₀, levels = 2.0, 3
    L = 2^levels * w₀
    forest = wave_forest(Float64, Val(3), 3, 2; roots=4, L=L,
                         refined=nested_cubes(Val(3), w₀, levels))
    wave = WaveProblem(forest, Element(Float64, 3))
    c = SVector(L / 2, L / 2, L / 2)
    m = ParticleModel(; Q=0.1, ℓ=0.01, M=1.0)
    w = Window(c, 1.0, 1.75; continuity=4)
    F, circle = spring_circle(m, c + SVector(0.011, 0.007, 0.013), 0.25, 0.3)
    dyn = Dynamic((F,), circle)
    p = InspiralProblem(wave, (m,), w, dyn)
    u = inspiral_initial_state(p; retarded=Window(c, 1.5, 1.9; continuity=4))
    tr = TreeWaveOLDG.trajectories(dyn, p, u, 0.0)[1]
    tc = circle.path(0.0)[1]
    τ = tc.v / norm(tc.v)
    Ft = dot(particle_forces(p, u, 0.0)[1], τ)
    rr = m.Q^2 / 12π * norm(tc.ȧ)
    @test 0.5 < -Ft / rr < 2
    @test m.M * lorentz_factor(tc.v) * dot(tr.a, τ) ≈ Ft rtol = 1e-3
    # Across the motion it leaves the circle only by the remainder's force
    # and the own near field's beyond `-δm γ a`, the circle's spring
    # holding neither.
    Fg = particle_forces(p, u, 0.0)[1]
    Fo = own_force(m, tc, dyn.rule)[1] + self_inertia(m) * lorentz_factor(tc.v) * tc.a
    across(f) = f - dot(f, τ) * τ
    @test m.M * lorentz_factor(tc.v) * across(tr.a - tc.a) ≈ across(Fg + Fo) rtol = 1e-2
    @test tr.ȧ ≈ tc.ȧ rtol = 1e-2
    @test tr.ä ≈ tc.ä rtol = 1e-2
    # With `source_addot = :corrected` the source takes the predictor's
    # `ä` plus the running mean of its bias, which starts at zero, follows
    # the fit of each solve later in time by `1 - exp(-Δt/τ)`, and stands
    # still at a solve at the same time; the fit spans the solved `ä`'s
    # departure along the predictor's `ä` and `ȧ`, which on the circle
    # holds all of it but the remainder's push out of the plane. A mean
    # that moved within a step's stages at one time, or a source that took
    # the mean after the solve, breaks it.
    τc = 0.5
    dyc = Dynamic((F,), circle; source_addot=:corrected, source_tau=τc)
    pc = InspiralProblem(wave, (m,), w, dyc)
    pred = predicted_jets((m,), (F,), (tc.z,), (tc.v,))[1]
    trc = TreeWaveOLDG.trajectories(dyc, pc, u, 0.0)[1]
    @test trc.ä == pred.ä
    @test all(iszero, dyc.scratch.bias[1])
    fit = dyc.scratch.last.fit[1]
    δ = dyc.scratch.last.trajs[1].ä - pred.ä
    b2 = norm(pred.ä) / norm(pred.ȧ) * pred.ȧ
    nrm = cross(pred.ä, pred.ȧ) / norm(cross(pred.ä, pred.ȧ))
    @test fit[1] * pred.ä + fit[2] * b2 ≈ δ - dot(δ, nrm) * nrm rtol = 1e-8
    TreeWaveOLDG.trajectories(dyc, pc, u, 0.25)
    @test dyc.scratch.bias[1] ≈ -expm1(-0.25 / τc) * dyc.scratch.last.fit[1] rtol = 1e-12
    μ = dyc.scratch.bias[1]
    trc = TreeWaveOLDG.trajectories(dyc, pc, u, 0.25)[1]
    @test dyc.scratch.bias[1] == μ
    @test trc.ä ≈ pred.ä + μ[1] * pred.ä + μ[2] * b2 rtol = 1e-12
    @test dyc.scratch.last.addot_source[1] == trc.ä
    @test_throws ArgumentError Dynamic((F,), circle; source_addot=:corrected, source_tau=0)
end

@tier :gate @testset "The binary's solved jets keep its symmetry, and its centre of mass stays" begin
    # Guards two dynamic particles together (M6b): the binary of equal
    # masses and opposite charges is odd under the half-turn about its
    # centre's normal, and so is a grid centred there, so the joint solve
    # of both particles' jets must give each the other's turned, and the
    # orbit's centre of mass and momentum must stay put over steps. A
    # Newton's force left out of the residual, the other particle's field
    # read along the wrong jets or a Jacobian mixing the particles breaks
    # the first; a particle's state stepped with the other's jets the
    # second. The jets are the circle's but for the full fields beyond
    # the predictor's point charges, `1.4·10⁻³` of the binding.
    w₀, levels = 2.0, 3
    L = 2^levels * w₀
    forest = wave_forest(Float64, Val(3), 3, 2; roots=4, L=L,
                         refined=nested_cubes(Val(3), w₀, levels))
    wave = WaveProblem(forest, Element(Float64, 3))
    c = SVector(L / 2, L / 2, L / 2)
    ms = (ParticleModel(; Q=0.1, ℓ=0.01, M=1.0), ParticleModel(; Q=-0.1, ℓ=0.01, M=1.0))
    f, binary = newtonian_binary(ms, 0.5, 0.3; centre=c, phase=0.3)
    dyn = Dynamic((NoForce(), NoForce()), binary; interaction=f)
    p = InspiralProblem(wave, ms, Window(c, 1.0, 1.75; continuity=4), dyn)
    u = inspiral_initial_state(p; retarded=Window(c, 1.5, 1.9; continuity=4))
    trs = TreeWaveOLDG.trajectories(dyn, p, u, 0.0)
    turn(x) = SVector(-x[1], -x[2], x[3])
    # Newton's residual is `10⁻¹⁵`; the field the residual reads is not
    # symmetric to rounding, and each derivative in time reads it through
    # the grid's second differences (`LΦ`, then `LΠ`), so the jets keep
    # the symmetry to `10⁻¹²`, `10⁻¹⁰` and `10⁻⁸` (measured), `10⁻⁵` of
    # the grid's part of `ä`.
    for (s, tol) in ((:a, 1e-11), (:ȧ, 1e-9), (:ä, 1e-7))
        @test getfield(trs[2], s) ≈ turn(getfield(trs[1], s)) rtol = tol
        @test getfield(trs[1], s) ≈ getfield(binary.path(0.0)[1], s) rtol = 5e-3
    end
    dt = oldg_timestep(p.wave; cfl=1 // 2)
    integ = solve!(inspiral_integrator(p, u, 0.0, 2dt; dt=dt))
    (z1, v1), (z2, v2) = particle_state(integ.u, p)
    @test norm((z1 + z2) / 2 - c) <= 1e-13
    @test norm(lorentz_factor(v1) * v1 + lorentz_factor(v2) * v2) <= 1e-13
    @test z2 - c ≈ turn(z1 - c) rtol = 1e-12
    # It follows the circle, but for the percent of the acceleration that
    # is not the predictor's.
    @test norm(z1 - binary.path(2dt)[1].z) <= 0.1 * norm(trs[1].a) * (2dt)^2 / 2
    # The predictor's own forces reach its `a⃛`, `a⃜` and `ä`, and the
    # solve only through the source's `a⃛` and `a⃜`, which move `a`, `ȧ`
    # and `ä` by `6·10⁻⁸`, `5·10⁻⁷` and `1.2·10⁻⁶` (measured)
    # (`predictor_external`); a solve that read the drag itself would move
    # them by its share, `6·10⁻⁴`.
    drag = (DipoleDrag(c, 0.01, 1.0), DipoleDrag(c, 0.01, 1.0))
    dd = Dynamic((NoForce(), NoForce()), binary; interaction=f, predictor_external=drag)
    pd = InspiralProblem(wave, ms, Window(c, 1.0, 1.75; continuity=4), dd)
    trd = TreeWaveOLDG.trajectories(dd, pd, u, 0.0)
    zs, vs = map(tr -> tr.z, trs), map(tr -> tr.v, trs)
    pj = predicted_jets(ms, drag, zs, vs; interaction=f)
    p0 = predicted_jets(ms, (NoForce(), NoForce()), zs, vs; interaction=f)
    for k in 1:2
        for (s, tol) in ((:a, 1e-6), (:ȧ, 1e-5), (:ä, 1e-5))
            @test getfield(trd[k], s) ≈ getfield(trs[k], s) rtol = tol
        end
        for s in (:a⃛, :a⃜)
            @test getfield(trd[k], s) == getfield(pj[k], s)
            @test norm(getfield(trd[k], s) - getfield(p0[k], s)) >
                  1e-4 * norm(getfield(p0[k], s))
        end
        @test dd.scratch.last.addot_predicted[k] == pj[k].ä
    end
    @test_throws ArgumentError Dynamic((NoForce(), NoForce()), binary;
                                       predictor_external=(NoForce(),))
end

# Eight minutes bounds-checked, the gate's run on its own: the full tier's.
@tier :full @testset "A binary resumed from a checkpoint takes the uninterrupted run's steps" begin
    # Guards `bin/binary.jl`'s `--checkpoint`: a run stopped after a step
    # and resumed in a fresh motion and integrator must go on as if never
    # stopped, to the bit. The integrator's time not recomputed as
    # `step!` computes it, or the solve's guess or kept Jacobian not
    # carried over, moves Newton's iterate, and so the state, in its last
    # bits.
    w₀, levels = 2.0, 3
    L = 2^levels * w₀
    forest = wave_forest(Float64, Val(3), 3, 2; roots=4, L=L,
                         refined=nested_cubes(Val(3), w₀, levels))
    wave = WaveProblem(forest, Element(Float64, 3))
    c = SVector(L / 2, L / 2, L / 2)
    ms = (ParticleModel(; Q=0.1, ℓ=0.01, M=1.0), ParticleModel(; Q=-0.1, ℓ=0.01, M=1.0))
    f, binary = newtonian_binary(ms, 0.5, 0.3; centre=c, phase=0.3)
    problem() = InspiralProblem(wave, ms, Window(c, 1.0, 1.75; continuity=4),
                                Dynamic((NoForce(), NoForce()), binary; interaction=f,
                                        onset=0.05))
    p = problem()
    u0 = inspiral_initial_state(p; retarded=Window(c, 1.5, 1.9; continuity=4))
    dt = oldg_timestep(p.wave; cfl=1 // 2)
    whole = solve!(inspiral_integrator(p, u0, 0.0, 3dt; dt=dt))
    q = problem()
    part = inspiral_integrator(q, u0, 0.0, 3dt; dt=dt)
    step!(part)
    checkpoint = deepcopy((; u=part.u, nstep=part.nstep, solve=solve_state(q.motion)))
    r = problem()
    resumed = inspiral_integrator(r, u0, 0.0, 3dt; dt=dt)
    resume_integrator!(resumed, checkpoint.u, checkpoint.nstep)
    solve_state!(r.motion, checkpoint.solve)
    @test resumed.t == part.t
    solve!(resumed)
    @test resumed.t == whole.t
    @test resumed.u == whole.u
    @test r.motion.scratch.last.trajs == p.motion.scratch.last.trajs
    @test_throws ArgumentError resume_integrator!(resumed, checkpoint.u, 3)
end
