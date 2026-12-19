include(joinpath(@__DIR__,"prescribed.jl"))
using LinearAlgebra: tr
const TW = TreeWaveOLDG

# A second harmonic displaces the particle in a fixed direction.
function control_path(c, eps2)
    circle = circular_motion(c,0.5,0.2)
    function path(t)
        s = only(circle.path(t))
        axis = SVector(0.6,0.8,0.0)
        shift(n) = eps2*0.8^n*cos(0.8*t+n*π/2+0.3)*axis
        return (Trajectory(; z=s.z+shift(0),v=s.v+shift(1),a=s.a+shift(2),
                           ȧ=s.ȧ+shift(3),ä=s.ä+shift(4),a⃛=s.a⃛+shift(5),a⃜=s.a⃜+shift(6)),)
    end
    return Prescribed(path)
end

function source_control()
    c = SVector(0.,0.,0.)
    m = ParticleModel(;Q=sqrt(.005),ℓ=.001,M=1.)
    w = Window(c,1.25,2.5;continuity=4)
    for amplitude in (0.,0.08)
        motion = control_path(c,amplitude)
        split = TW.Instantaneous(motion,TW.HarmonicProxy(.4^2))
        p = (;motion=split,models=(m,),window=w)
        t = 0.27
        state = motion.path(t)
        s1,s2 = TW.instant_sources(p,state)
        h(x,t) = w(x)*particle_field(m,x,only(TW.proxy_fields(split.proxy,motion.path(t))))
        function k(x,t)
            a = only(motion.path(t))
            vector = only(TW.proxy_fields(split.proxy,(a,)))
            return w(x)*ForwardDiff.derivative(zero(t)) do dt
                jet = only(TW.proxy_fields(split.proxy,TW.displace((vector,),dt)))
                particle_field(m,x,jet)
            end
        end
        for x in (only(state).z+SVector(.00037,.0001,.00006),c+SVector(.63,.12,.31),
                  c+SVector(1.8,.02,.31),c+SVector(3.,0.,0.))
            a = only(state)
            A = k(x,t)-ForwardDiff.derivative(t -> h(x,t),t)
            # Evaluate the reference with high-precision parameters too:
            # the rest profile, angular frequency and the two cancelling
            # core terms all take their constants from their input types.
            xb = BigFloat.(x)
            tb = BigFloat(t)
            mb = ParticleModel(;Q=BigFloat(m.Q),ℓ=BigFloat(m.ℓ),M=big"1.0")
            wb = Window(BigFloat.(c),big"1.25",big"2.5";continuity=4)
            hb(x,t) = wb(x)*particle_field(mb,x,only(TW.proxy_fields(split.proxy,motion.path(t))))
            function kb(x,t)
                nominal = TW.proxy_fields(split.proxy,motion.path(t))
                return wb(x)*ForwardDiff.derivative(zero(t)) do dt
                    j = only(TW.proxy_fields(split.proxy,TW.displace(nominal,dt)))
                    particle_field(mb,x,j)
                end
            end
            ab = only(motion.path(tb))
            B = Float64(tr(ForwardDiff.hessian(y -> hb(y,tb),xb))-
                        particle_density(mb,xb,ab.z,ab.v)-ForwardDiff.derivative(t -> kb(xb,t),tb))
            B64 = tr(ForwardDiff.hessian(x -> h(x,t),x))-particle_density(m,x,a.z,a.v)-
                ForwardDiff.derivative(t -> k(x,t),t)
            println(join(("source",amplitude,norm(x-a.z),A,s1(x),B,s2(x),B64),'\t'))
            @assert isapprox(A,s1(x);atol=2e-11,rtol=1e-9)
            @assert isapprox(B,s2(x);atol=2e-8,rtol=2e-8)
            if iszero(amplitude)
                @assert abs(s1(x)) < 2e-11
                @assert isapprox(s2(x),-ParticleSource((m,),w,state)(x);atol=2e-8,rtol=2e-8)
            end
        end
    end
end


# The particle crosses the y face through the box centre at exactly
# t=1/4 on every mesh. The two splittings start with the same physical
# data and use the same RK stages, averaging, limiter and quadrature.
function crossing_control(hdiv,amplitude; dtdiv=1, ell=.001, truncate_first=false, scheme="both",
                          fine_quadrature=false, uniform=false)
    scheme in ("both","instant","exact") || throw(ArgumentError("unknown scheme $scheme"))
    dtdiv > 0 || throw(ArgumentError("dtdiv must be positive"))
    forest,L = box(hdiv,1,4.0)
    c = SVector(L/2,L/2,L/2)
    makepath(o) = uniform ? uniform_motion((o + SVector(.5,0.,0.),),(SVector(.12,.16,0.),)) :
                            control_path(o,amplitude)
    offset = only(makepath(zero(c)).path(0.25)).z[2]
    path = makepath(c+SVector(.031,-offset,.069))
    m = ParticleModel(;Q=sqrt(.005),ℓ=ell,M=1.)
    w = Window(c,1.25,2.5;continuity=4)
    wx = Window(c,9.,10.;continuity=4)
    rule = SupportRule(Float64)
    tables = fine_quadrature ? TransferTables(Float64,3; q=9, nsinh=64, nmid=24,
        ninner=36, graded=((1,20),(2,16),(3,12),(4,10))) : TransferTables(Float64,3)
    motion = TW.Instantaneous(path,TW.HarmonicProxy(.4^2); truncate_first)
    for (name,split) in (("exact",path),("instant",motion))
        scheme in ("both",name) || continue
        wave = WaveProblem(forest,Element(Float64,3))
        p = InspiralProblem(wave,(m,),w,split; tables)
        # Uniform translation has an exact boosted finite-density field everywhere
        # in the causal domain of the probes. Keep the harmonic proxy as a mismatch.
        u = inspiral_initial_state(p;retarded=uniform ? nothing : wx)
        trajectory = uniform ? "uniform" : amplitude
        # Dyadic common output times and the crossing time are exact.
        dt = 1/(32*hdiv*dtdiv)
        integ = inspiral_integrator(p,u,0.,.5;dt)
        while true
            if integ.nstep % (hdiv*dtdiv) == 0
                t = integ.t
                state = path.path(t)
                tr = only(state)
                j = only(TW.nominal_state(motion.proxy,state))
                analytic = split isa Prescribed ? own_force(m,tr,rule)[1] :
                           TW.instant_analytic_force(p,state,1,rule)[1]
                force = analytic+only(particle_forces(p,integ.u,t))
                println(join(("force",trajectory,hdiv,name,t,tr.z[2]-c[2],force...),'\t'))
                for (i,x) in enumerate((c+SVector(.37,.26,.13),c+SVector(1.72,.15,.18)))
                    ref = uniform ? (particle_field(m,x,tr),particle_rate(m,x,tr)) :
                                    retarded_field(path.path,1,m.Q,x,t)
                    G = particle_field(m,x,j)
                    for var in 1:2
                        A = split isa Prescribed ?
                            (var==1 ? particle_field(m,x,tr) : particle_rate(m,x,tr)) :
                            (var==1 ? TW.val(G) : TW.part(G))
                        field = reconstruct(wave,p.tables,field_state(integ.u,p),x;var)+w(x)*A
                        println(join(("field",trajectory,hdiv,name,t,i,var,field,ref[var]),'\t'))
                    end
                end
                flush(stdout)
            end
            integ.nstep == integ.nsteps && break
            step!(integ)
        end
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    if "--crossing" in ARGS
        crossing_control(parse(Int,option("hdiv","4")),parse(Float64,option("amplitude","0.08"));
                         dtdiv=parse(Int,option("dtdiv","1")), ell=parse(Float64,option("ell",".001")),
                         truncate_first="--truncate-first" in ARGS, scheme=option("scheme","both"),
                         fine_quadrature="--fine-quadrature" in ARGS, uniform="--uniform" in ARGS)
    else
        source_control()
    end
end
