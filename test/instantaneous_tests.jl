using ForwardDiff
using LinearAlgebra: norm, tr
using StaticArrays: SVector

@testset "Independent field and momentum sources" begin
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

@testset "Relative binary predictor" begin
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
