# Manufactured checks for both types of interface. Run on a CPU node
# with julia -t N,0 --project=. bin/check_enriched_ball.jl [hdiv] [--timing]
include("binary.jl")
using Test
include(joinpath(@__DIR__, "instantaneous_reference.jl"))

function check_ball_problem(h,width;finest=4.)
    wave = ball_wave(h,3,4.;R1=100.,hshell=1.,align=width,finest)
    ms = ntuple(k->ParticleModel(;Q=(-1)^(k-1)*sqrt(.005),ℓ=.001,M=1.),2)
    f,past = newtonian_binary(ms,1.,.2;centre=OFFSET,past=30.,ramp=10.,inspiral=true)
    dyn = Dynamic((NoForce(),NoForce()),past;interaction=f,onset=.125)
    motion = Instantaneous(dyn,RelativeForceProxy();truncate_first=true)
    p = InspiralProblem(wave,ms,Window(OFFSET,1.25,2.25;continuity=4),motion)
    return enriched_ball(p,width,h,finest)
end

function manufactured(s,f)
    u = initial_state(s.inner.wave,f)
    resize!(u,s.start+s.blocksize*length(s.blocks))
    fill!(view(u,(s.start-11):s.start),0.)
    low = initial_state(s.outer.wave,EB.at_physical(s.outer.wave,f))
    transfer_outer!(s,u,low,Val(true))
    return u
end

# Only the Cartesian blocks are nonzero in the test functions. Sum
# the GLL products with the physical Jacobian on both sides.
function laplace_product(s,u,v)
    enriched_wave!(s,v,0.)
    function product(p,field,rate,blocks)
        w = p.wave
        N = w.fs.forest.N
        mask = EB.frame_blocks(w.fs.forest,p.frame)
        a,b = statearray(field,w.fs),statearray(rate,w.fs)
        terms = zeros(length(blocks))
        Threads.@threads for k in eachindex(blocks)
            l = blocks[k]
            mask[l] || continue
            dx = p.sourceball.spacings[l]
            terms[k] = sum(CartesianIndices((N,N,N))) do I
                @inbounds a[I,1,l]*b[I,2,l]*EB.node_weight(I,dx,w.element,Val(3))
            end
        end
        return sum(terms)
    end
    inside = product(s.inner,field_state(u,s.inner),s.base,eachindex(s.inner.sourceball.origins))
    transfer_outer!(s,u,s.low,Val(false))
    return inside + product(s.outer,s.low,s.rate,s.blocks)
end

function check_map(s)
    q(x,v) = v==1 ? x[1]^2-2x[2]^2+4x[3]^2+x[1]*x[2]-3x[2]*x[3]+x[1] : 0.
    u = manufactured(s,q)
    enriched_wave!(s,u,0.)
    f = statearray(s.base,s.inner.wave.fs)
    gap = maximum(x->abs(x-6),view(f,:,:,:,2,:))
    g = statearray(s.rate,s.outer.wave.fs)
    n = size(g,1)
    sb = s.outer.sourceball
    mask = EB.frame_blocks(s.outer.wave.fs.forest,s.outer.frame)
    for b in s.blocks
        mask[b] || continue
        maximum(abs,x+n*sb.spacings[b]/2 for x in sb.origins[b]) <= s.width+2 || continue
        gap = max(gap,maximum(x->abs(x-6),view(g,:,:,:,2,b)))
    end
    field(x,v) = sin(1.3*x[1]+.9*x[2]-.31*x[3]) * (maximum(abs,x)<6 && v==1)
    other(x,v) = cos(.4*x[2]-1.6*x[1]+.87*x[3]+.3) * (maximum(abs,x)<6 && v==1)
    a,b = manufactured(s,field),manufactured(s,other)
    ab,ba = laplace_product(s,a,b),laplace_product(s,b,a)
    defect = abs(ab-ba)/max(1.,abs(ab),abs(ba))
    println("face check\t",s.width,"\t",length(s.faces),"\t",gap,"\t",defect)
    # The packed limiter must use the same metric tables and active
    # blocks as unpacking, truncating the entire ball and packing again.
    raw = similar(u)
    Threads.@threads for i in eachindex(raw)
        raw[i] = mod(i, 37)
    end
    old = copy(raw)
    truncate_state!(field_state(old, s.inner), s.inner.wave)
    transfer_outer!(s, old, s.low, Val(false))
    truncate_state!(s.low, s.outer.wave)
    transfer_outer!(s, old, s.low, Val(true))
    enriched_limit!(raw, nothing, s, 0.)
    @test raw == old
    @test gap < 1e-8
    @test defect < 1e-10
end

function check_force(s)
    u = Base.invokelatest(enriched_initial,s,Window(OFFSET,200.,210.;continuity=4))
    p = s.inner
    rate = similar(u)
    dyn = p.motion.motion
    # Evaluate a free-stage RHS on the initial state. This tests the
    # complete closure off the prescribed path, without a warm start.
    t = .25
    Base.invokelatest(enriched_rhs!,rate,u,s,t)
    last = dyn.scratch.last
    state = last.trajs
    fresh = Base.invokelatest(accepted_forces,p,u,t)
    @test dyn.scratch.last === last
    @test all(k->fresh[k].a==state[k].a,1:2)
    # Compare a full closure solve, including every trial at both bodies.
    reference = similar(s.base)
    scratch = projection_scratch(p.wave, p.tables)
    dense!(r, b, problem, jets) = reference_rates!(r, b, problem, jets, scratch)
    refstate = EB.solve_instant!(reference, s.base, p, u, t, dense!)
    @test refstate == state
    @test reference == field_state(rate, p)
    if "--timing" in ARGS
        # Warm both paths on the same arrays. The wave RHS in s.base
        # stays fixed, so these times cover just the force closure.
        run!(assembly) = EB.solve_instant!(reference, s.base, p, u, t, assembly)
        run!(EB.sourced_rates!)
        run!(dense!)
        for _ in 1:3
            fast = @elapsed run!(EB.sourced_rates!)
            dense = @elapsed run!(dense!)
            println("closure seconds\t", fast, "\t", dense)
            @test reference == field_state(rate, p)
        end
    end
    function residual(h)
        shifted = EB.displace(state,h)
        fu = field_state(u,p) .+ h .* field_state(rate,p)
        return reduce(vcat,ntuple(2) do k
            mt = EB.grid_moments(p,fu,shifted,k)
            EB.instant_equation(p,shifted,k,t+h,dyn.past.path(t+h),mt)
        end)
    end
    errors = [norm((residual(h)-residual(-h))/(2h)) for h in (1e-4,5e-5,2.5e-5)]
    println("force check\t",s.width,"\t",last.residual,"\t",last.jerk_residual,"\t",errors)
    @test maximum((last.residual,last.jerk_residual)) < 3e-10
    @test errors[end]<1e-8
    # Placing the state by owner, and a step with the owner partition
    # rather than an even one, change no bit.
    @test Base.invokelatest(placed_state, s, u) == u
    dt = Base.invokelatest(enriched_timestep, s, .5)
    owned = Base.invokelatest(enriched_integrator, s, copy(u), dt, dt)
    even = EB.init(EB.IMEXProblem(enriched_rhs!, nothing, copy(u), (0., dt), s), EB.RK4();
                   dt, stage_limiter=enriched_limit!, step_limiter=enriched_limit!,
                   alias_u0=true, partition=:even)
    Base.invokelatest(EB.step!, owned)
    Base.invokelatest(EB.step!, even)
    @test owned.u == even.u
end

function check_enrichment(h)
    for w in (3.,4.)
        println(stderr,"constructing h=1/$h, width=$w"); flush(stderr)
        s = Base.invokelatest(check_ball_problem,h,w)
        @testset "The M7 interface preserves the operator at h=1/$h, width $w" begin
            # Detect missing subfaces, a wrong metric slot or a changed force closure.
            println(stderr,"testing manufactured data"); flush(stderr)
            Base.invokelatest(check_map,s)
            println(stderr,"finished manufactured data"); flush(stderr)
            w==3 && Base.invokelatest(check_force,s)
        end
        flush(stdout)
    end
end
if abspath(PROGRAM_FILE) == (@__FILE__)
    hs = filter(!=("--timing"), ARGS)
    check_enrichment(isempty(hs) ? 4 : parse(Int, only(hs)))
end
