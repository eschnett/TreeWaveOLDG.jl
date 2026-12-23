using ForwardDiff
using LinearAlgebra: dot, norm, tr
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "bin", "m7_baseline.jl"))
include(joinpath(@__DIR__, "..", "bin", "enriched_ball.jl"))
include(joinpath(@__DIR__, "..", "bin", "instantaneous_reference.jl"))

@testset "M7 baseline preserves the production checkpoint options" begin
    # A changed implicit argument would reject an archived restart.
    for h in (4,6,8)
        old = split("--levels=3 --w0=4 --R1=100 --hshell=1 --rx1=200 --rx2=210 " *
                    "--tend=96.5 --every=1 --inspiral --instantaneous --truncate-first " *
                    "--relative-proxy --accepted-forces --hdiv=$h --degree-width=3")
        args = h==4 ? ["--m7-baseline"] : ["--hdiv=$h", "--m7-baseline"]
        @test sort(expand_m7_baseline!(args)) == sort(old)
    end
    overrides = ["--tend=8", "--v=0.25", "--degree-width=3", "--q2=0.006"]
    @test expand_m7_baseline!(copy(overrides)) == overrides
    args = expand_m7_baseline!(["--m7-baseline"; overrides])
    @test all(a->count(==(a),args)==1,overrides)
    @test "--tend=96.5" ∉ args
end

@testset "Both grid sources differentiate the prescribed split" begin
    # Equating K with DH hides a wrong first source on a circle.
    c = SVector(0., 0., 0.)
    model = ParticleModel(; Q=0.05, ℓ=0.03, M=1.)
    window = Window(c, 0.8, 1.6; continuity=4)
    motion = circular_motion(c, 0.5, 0.2)
    proxy = HarmonicProxy(0.4^2)
    split = Instantaneous(motion, proxy)
    problem = (; motion=split, models=(model,), window)
    at = 0.27
    orbit = only(motion.path(at))
    x = SVector(1.20, 0.13, 0.21)

    function sources(state)
        return map(s -> s(x), TreeWaveOLDG.instant_sources(problem, (state,)))
    end

    first, second = sources(orbit)
    @test abs(first) < 1e-14
    @test second ≈ -ParticleSource((model,), window, (orbit,))(x) atol=1e-13

    # An independently specified actual jerk changes both rates at fixed
    # z,v,a. Differentiate the two analytic subtractions along that state.
    actual = Trajectory(; orbit.z, orbit.v, orbit.a, ȧ=orbit.ȧ+SVector(.03,.01,-.02))
    state(t) = trajectory_at(actual, t)
    function H(x,z,v,a)
        approx = Trajectory(; z, v, a, ȧ=-proxy.omega2*v, ä=-proxy.omega2*a)
        return window(x)*particle_field(model,x,approx)
    end
    function K(x,s)
        return ForwardDiff.derivative(zero(eltype(s.z))) do t
            H(x,s.z+t*s.v,s.v+t*s.a,s.a-t*proxy.omega2*s.v)
        end
    end
    A, B = sources(actual)
    dh = ForwardDiff.derivative(t -> (s=state(t); H(x,s.z,s.v,s.a)),0.)
    dk = ForwardDiff.derivative(t -> K(x,state(t)),0.)
    lap = tr(ForwardDiff.hessian(y -> H(y,actual.z,actual.v,actual.a),x))
    @test abs(A) > 1e-9
    @test A ≈ K(x,actual)-dh atol=1e-13
    @test B ≈ lap-particle_density(model,x,actual.z,actual.v)-dk atol=1e-13
end

@testset "The binary snap differentiates the relative frequency too" begin
    # Freezing the frequency misses its radial derivative.
    p = BinaryProxy(0.16)
    s1 = Trajectory(; z=SVector(.58,.02,.03), v=SVector(.01,.2,0.), a=SVector(-.08,.01,0.))
    s2 = Trajectory(; z=SVector(-.42,.08,.01), v=SVector(-.02,-.18,0.), a=SVector(.07,.02,.01))
    s = (s1,s2)
    a,b = TreeWaveOLDG.proxy_fields(p,s)
    @test a.ȧ ≈ -b.ȧ
    @test a.ä ≈ -b.ä
    function jerk(t)
        moved = map(v -> trajectory_at(v,t),s)
        r = moved[1].z-moved[2].z
        return -p.mu*(moved[1].v-moved[2].v)/(2norm(r)^3)
    end
    @test a.ȧ ≈ jerk(0.)
    @test a.ä ≈ ForwardDiff.derivative(jerk,0.)
end

@testset "Extraction uses K and the first-source limiter leaves the second rate alone" begin
    # Using DH for extraction or limiting both rates together changes the fields.
    c = SVector(2.,2.,2.)
    s = Trajectory(; z=c+SVector(.11,.08,-.03), v=SVector(.08,.15,.01),
                   a=SVector(-.06,.01,.02), ȧ=SVector(.03,-.02,.01))
    path = Prescribed(t -> (trajectory_at(s,t),))
    wave = WaveProblem(wave_forest(Float64, Val(3), 3, 2; roots=2, L=4.), Element(Float64,3))
    m = ParticleModel(; Q=.07, M=1., ℓ=.04)
    w = Window(c, .5, 1.5; continuity=4)
    proxy=HarmonicProxy(.16)
    make(filter)=InspiralProblem(wave,(m,),w,Instantaneous(path,proxy;truncate_first=filter))
    p=make(true)
    u=zeros(TreeWaveOLDG.fieldlength(p)+6)
    ex=PlaneExtraction(wave,c+SVector(.75,.125,.0625),.125,3)
    fields,momenta=plane_values(ex,p,u,0.;trajs=(s,))
    for (i,x) in enumerate(ex.points)
        function field(t)
            z,v,a = s.z+t*s.v, s.v+t*s.a, s.a-t*.16*s.v
            return w(x)*particle_field(m,x,Trajectory(;z,v,a,ȧ=-.16*v,ä=-.16*a))
        end
        @test fields[i] ≈ field(0.)
        @test momenta[i] ≈ ForwardDiff.derivative(field,0.)
    end
    base=zeros(TreeWaveOLDG.fieldlength(p))
    original=TreeWaveOLDG.sourced_rates!(similar(base),base,make(false),(s,))
    projected=TreeWaveOLDG.sourced_rates!(similar(base),base,p,(s,))
    # Reuse the standard momentum projection on a copy of the old first rate.
    variables(v)=TreeWaveOLDG.statearray(v,wave.fs)
    var(v,i)=selectdim(variables(v),4,i)
    tmp=copy(original)
    var(tmp,2) .= var(original,1)
    truncate_state!(tmp,wave)
    @test norm(var(projected,1)-var(original,1)) > 1e-10
    @test var(projected,1) ≈ var(tmp,2)
    @test var(projected,2) == var(original,2)
    du = similar(u)
    inspiral_rhs!(du, u, p, 0.)
    @test field_state(du, p) == projected
    @test projected == reference_rates!(similar(base), base, p, (s,))
end

@testset "Relative jerk and snap include tangential motion" begin
    # Freezing the inferred drag coefficient gives the wrong snap.
    r, u, g = SVector(1.,.04,.01), SVector(-.001,.4,.015), SVector(-.16,-.008,.002)
    jets = (Trajectory(; z=r/2, v=u/2, a=g/2), Trajectory(; z=-r/2, v=-u/2, a=-g/2))
    a,b = TreeWaveOLDG.proxy_fields(RelativeForceProxy(),jets)
    @test a.ȧ == -b.ȧ && a.ä == -b.ä
    jerk(t) = TreeWaveOLDG.relative_jerk(r+t*u,u+t*g,g+t*(a.ȧ-b.ȧ))/2
    @test a.ȧ ≈ jerk(0.)
    @test a.ä ≈ (jerk(1e-5)-jerk(-1e-5))/(2e-5) rtol=1e-8
    @test_throws DomainError TreeWaveOLDG.relative_jerk(SVector(1.,0.,0.),SVector(.3,0.,0.),g)
end

@testset "The instantaneous closure initializes and differentiates the full force" begin
    # A zero onset used to select the old jet solve during initialization.
    # Cross two block faces and include a one-body force absent from M7.
    c = SVector(2., 2., 2.)
    wave = WaveProblem(wave_forest(Float64, Val(3), 3, 2; roots=4, L=4.), Element(Float64, 3))
    model = ParticleModel(; Q=.04, M=1., ℓ=.04)
    force = SpringForce(c, .12)
    past = circular_motion(c, .48, .2)
    dyn = Dynamic((force,), past; onset=0.)
    split = Instantaneous(dyn, HarmonicProxy(.16); truncate_first=true)
    p = InspiralProblem(wave, (model,), Window(c, .8, 1.5; continuity=4), split)
    initial = inspiral_initial_state(p)
    jets = EB.trajectories(p, initial, 0.)
    expected = inspiral_initial_state(p; trajs=jets)
    @test expected != initial
    u = dynamic_initial_state(p; passes=1)
    @test u == expected

    du = similar(u)
    inspiral_rhs!(du, u, p, 0.)
    record = dyn.scratch.last
    state = record.trajs
    tr = only(state)
    # A residual acceleration of one sign adds up along the orbit: it
    # must not stop at the jerk's tolerance.
    @test record.residual < 3e-12
    @test record.jerk_residual < 3e-10
    @test only(particle_state(du, p)) == (tr.v, tr.a)
    f = only(EB.accepted_forces(p, u, 0.))
    @test dyn.scratch.last === record
    @test f.a == tr.a
    external = force(tr.z, tr.v)
    @test f.total ≈ f.scalar + external - tr.v*dot(tr.v, external)
    @test f.total ≈ f.mass * EB.lorentz_factor(tr.v) * tr.a atol=3e-10

    # Restricting the trial projection must leave both grid moments
    # bitwise identical, even where the support crosses a block corner.
    plan = EB.instant_plan(p, state)
    trial = EB.trial_plan(p, plan)
    @test trial !== nothing
    @test length(trial.shared.blocks) < length(p.shared.blocks)
    base = similar(field_state(u, p))
    wave_rhs!(base, field_state(u, p), wave, 0.)
    full = reference_rates!(similar(base), base, p, state)
    localrate = EB.sourced_rates!(fill(NaN, length(base)), base, p, state, plan, trial)
    @test EB.grid_moments(p, localrate, state, 1) == EB.grid_moments(p, full, state, 1)
    @test field_state(du, p) == full

    # Differentiate along the returned grid rate. Dropping either source
    # from the jerk solve changes this derivative even at zero residual.
    function residual(h)
        shifted = EB.displace(state, h)
        field = field_state(u, p) .+ h .* field_state(du, p)
        mt = EB.grid_moments(p, field, shifted, 1)
        return EB.instant_equation(p, shifted, 1, h, past.path(h), mt)
    end
    h = 2.5e-5
    @test norm((residual(h) - residual(-h))/(2h)) < 1e-8

    # The jerk's start may change the iteration, not the equation: a
    # start that leaked into the acceleration or was never corrected
    # would leave the two solves apart by more than their tolerance.
    @test split.jerk_start === :proxy
    guess = only(EB.proxy_fields(split.proxy, state)).ȧ
    @test first(record.jerk_steps) >= .5maximum(abs, guess - tr.ȧ)
    rate(start, tol) = (r = similar(base);
        s = EB.solve_instant!(r, base, p, u, 0.; jerk_start=start, tol); (r, only(s)))
    r1, s1 = rate(:proxy, 1e-10)
    r2, s2 = rate(:past, 1e-10)
    r3, s3 = rate(:proxy, 1e-12)
    @test r1 == field_state(du, p) && s1.ȧ == tr.ȧ
    @test s1.a == s2.a
    @test maximum(abs, s1.ȧ - s3.ȧ) < 2e-10
    @test maximum(abs, s2.ȧ - s3.ȧ) < 2e-10
    @test maximum(abs, r1 - r2) < 1e-9
    @test_throws ArgumentError Instantaneous(dyn, HarmonicProxy(.16); jerk_start=:last)
end

@testset "The degree exchange preserves quadratics in both directions" begin
    # A transposed face, a missing subface area or a gradient sent along
    # the wrong axis can pass a constant-field check.
    low, high = Element(Float64, 3), Element(Float64, 5)
    function nodes(offset, n)
        FaceNodes(ntuple(i -> offset+i, n), ntuple(i -> offset+i+n, n))
    end
    poly(x, y) = 1 + 2x - y + x*y + 3y^2
    outer = vec([poly(x, y) for x in low.nodes, y in low.nodes])
    for r in (1, 2), gradient in (false, true)
        f = InterfaceFace(2, nodes(0, 16), nodes(32, 16), InteriorTrace[])
        lo = zeros(64)
        hi = ntuple(_ -> zeros(144*r^2), 3)
        out = gradient ? f.normal : f.field
        inner = gradient ? hi[2] : hi[1]
        lo[collect(out.own)] .= outer
        for j in 0:r-1, i in 0:r-1
            offset = 144 * (i+r*j)
            P, R = face_maps(low, high, r, i, j)
            ch = InteriorTrace(nodes(offset, 36), nodes(offset+72, 36), P, R)
            push!(f.children, ch)
            into = gradient ? ch.normal : ch.field
            xs(q) = [(x+1+2q)/r-1 for x in high.nodes]
            inner[collect(into.own)] .= vec([poly(x,y) for x in xs(i), y in xs(j)])
        end
        exchange_degree!([f], lo, gradient ? hi : inner, Val(gradient))
        @test lo[collect(out.ghost)] ≈ outer atol=1e-13
        for ch in f.children
            into = gradient ? ch.normal : ch.field
            @test inner[collect(into.ghost)] ≈ inner[collect(into.own)] atol=1e-13
        end
    end
end

@testset "The M7 step is preserved and unsafe quintic steps are rejected" begin
    # Scaling only by the cubic degree underestimates the inner CFL.
    brick(k) = (; wave=WaveProblem(wave_forest(Float64, Val(3), k, 2; roots=2, L=4.),
                                  Element(Float64, k)))
    s = (; outer=brick(3), inner=brick(5))
    @test enriched_timestep(s, .5) == oldg_timestep(s.outer.wave; cfl=.5)
    @test_throws ArgumentError enriched_timestep(s, 1.3)
end
