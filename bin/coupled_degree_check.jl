# Short, freely evolving equal-mass binary with the same relative-state
# predictor and H,K split as M7. Only the two grid remainders and z,v advance.
include(joinpath(@__DIR__,"local_degree_arc.jl"))
include(joinpath(@__DIR__,"local_degree_space.jl"))
using Serialization: serialize, deserialize

function coupled_check(mode,hdiv,offset; stop=1., dtdiv=1, L=8., halfwidth=3.,
                       taper_start=2.75, taper_end=3.75, continuity=6,
                       first_sample=0, last_sample=round(Int,64stop),
                       checkpoint_dir="", checkpoint_every=0, check_native=false)
    println(stderr,"building spatial problem"); flush(stderr)
    h=1/hdiv
    degree=mode=="native3" ? 3 : 5
    wave=WaveProblem(wave_forest(Float64,Val(3),degree,2;roots=Int(L*hdiv/2),L),
                     Element(Float64,degree))
    models=ntuple(k->ParticleModel(;Q=(-1)^(k-1)*sqrt(.005),ℓ=.001,M=1.),2)
    centre=SVector(L/2,L/2,L/2)
    makepast(c)=newtonian_binary(models,1.,.2;centre=c,past=30.,ramp=10.,inspiral=true)
    _,origin=makepast(zero(centre))
    tc,dx,dz=((.5,.031,.069),(.75,.104,.110))[offset]
    o=centre+SVector(dx,-origin.path(tc)[1].z[2],dz)
    interaction,past=makepast(o)
    dyn=Dynamic((NoForce(),NoForce()),past;interaction,onset=.25,tol=1.e-12)
    motion=Instantaneous(dyn,BinaryProxy(.16);truncate_first=true)
    p=InspiralProblem(wave,models,Window(o,1.25,2.5;continuity=4),motion)
    storage=mode in ("native3","uniform5") ? nothing : arc_storage(p,mode,hdiv;halfwidth)
    if mode=="local"
        # Blocks contain two elements per axis. Reject a requested interface
        # that the block-centre mask would silently round to another width.
        0 < halfwidth < L/2 || error("enrichment must fit inside the box")
        isinteger((L/2-halfwidth)*hdiv/2) || error("interface must lie on block faces")
        count(storage.high)==Int(halfwidth*hdiv)^3 || error("wrong enriched volume")
    end
    retarded=Window(o,9.,10.;continuity=4)
    cutoff=Window(o,taper_start,taper_end;continuity)
    p.window.R₂ <= cutoff.R₁ < cutoff.R₂ <= retarded.R₁ ||
        error("initial taper must be outside the source window and inside the retarded data")
    norm(o-centre,Inf)+cutoff.R₂ < L/2 || error("initial taper touches the periodic face")
    stop+.51<cutoff.R₁ || error("initial taper would enter the force comparison")
    initial=past.path(0.)
    data=TW.split_initial_data(motion,p,initial,0.;retarded)
    println(stderr,"projecting data"); flush(stderr)
    field=initial_state(wave,(x,var)->cutoff(SVector{3}(x))*data(x,var))
    packed=storage===nothing ? field : compress_initial!(storage,field)
    n=length(packed)
    nf=length(field)
    u=vcat(packed,zeros(12))
    full=vcat(field,zeros(12))
    TW.set_particle_states!(full,p,map(s->s.z,initial),map(s->s.v,initial))
    copyto!(u,n+1,full,nf+1,12)
    base=similar(field)
    rates=similar(field)
    packed_rate=similar(packed)
    max_res=zeros(2)
    maxiter=Ref(0)
    function assemble!(r,base,p,state)
        TW.sourced_rates!(r,base,p,state)
        if storage!==nothing
            compress_arc_rate!(packed_rate,storage,r)
            arc_transform!(storage,packed_rate,r,Val(:expand))
        end
        return r
    end
    # Compile the spatial assembly, nested AD closure, and diagnostics on
    # their concrete runtime types. Inferring all three through the RK
    # driver before the first call is particularly expensive on Julia 1.14.
    function stage(u,t)
        copyto!(full,1,expand_arc!(storage,view(u,1:n)),1,nf)
        copyto!(full,nf+1,u,n+1,12)
        wave_rhs!(base,field_state(full,p),wave,t)
        state=Base.invokelatest(TW.solve_instant!,rates,base,p,full,t,assemble!)
        if t>0
            last=dyn.scratch.last
            max_res[1]=max(max_res[1],last.residual)
            max_res[2]=max(max_res[2],last.jerk_residual)
            maxiter[]=max(maxiter[],last.iterations)
        end
        return state
    end
    function rhs!(du,u,_,t)
        state=Base.invokelatest(stage,u,t)
        copyto!(du,1,storage===nothing ? rates : packed_rate,1,n)
        for k in 1:2
            j=n+6*(k-1)
            du[j+1:j+3].=state[k].v
            du[j+4:j+6].=state[k].a
        end
        return nothing
    end
    # Independently difference the unsolved equation along the computed grid
    # and particle rates. This re-evaluates the full moving-support pairing.
    function derivative_check(state,t,δ)
        function displaced_residual(s)
            moved=TW.displace(state,s)
            displaced=field_state(full,p).+s.*rates
            return reduce(vcat,ntuple(2) do k
                mt=TW.grid_moments(p,displaced,moved,k)
                TW.instant_equation(p,moved,k,t+s,past.path(t+s),mt)
            end)
        end
        return norm((displaced_residual(δ)-displaced_residual(-δ))/(2δ))
    end
    function sample(u,t)
        state=Base.invokelatest(stage,u,t)
        if check_native && t in (0.,.25,.375,.5)
            storage===nothing || error("canonical RHS comparison requires a native space")
            canonical=similar(full)
            Base.invokelatest(inspiral_rhs!,canonical,full,p,t)
            field_gap=maximum(i->abs(canonical[i]-rates[i]),eachindex(rates))
            body_gap=maximum(ntuple(2) do k
                j=nf+6*(k-1)
                max(norm(canonical[j+1:j+3]-state[k].v),norm(canonical[j+4:j+6]-state[k].a))
            end)
            println(join(("native_rhs",t,field_gap,body_gap),'\t'))
            max(field_gap,body_gap)<1e-12 || error("canonical RHS mismatch")
        end
        zs,vs=map(s->s.z,state),map(s->s.v,state)
        od=orbit_diagnostics(models,interaction,zs,vs,map(s->s.a,state),map(s->s.ȧ,state))
        mechanical=sum(k->models[k].M*(TW.lorentz_factor(vs[k])-1),1:2)-
                   interaction.G*models[1].M*models[2].M/od.d
        scalarpower=0.
        forces=ntuple(2) do k
            tr=state[k]
            gamma=TW.lorentz_factor(tr.v)
            phi,pi=TW.grid_moments(p,field_state(full,p),state,k)
            Fa,Qa=TW.instant_analytic_force(p,state,k,dyn.rule)
            F=Fa+SVector(phi[1],phi[2],phi[3])-tr.v*pi
            mass=models[k].M₀+Qa+gamma*phi[4]
            scalarpower+=gamma^2*dot(tr.v,F)+(models[k].M-mass)*gamma^3*dot(tr.v,tr.a)
            F
        end
        all(s->norm(s.z-o)+models[1].ℓ+stop<cutoff.R₁,state) || error("past cone reaches taper")
        if t in (.375,.5,.75,1.)
            for δ in (1.e-4,5.e-5,2.5e-5)
                println(join(("derivative",t,δ,derivative_check(state,t,δ)),'\t'))
            end
        end
        row=(t,od.phase,od.d,mechanical,od.energy,scalarpower,max_res...,maxiter[],
             reduce(vcat,forces)...,reduce(vcat,zs)...,reduce(vcat,vs)...)
        all(isfinite,row) || error("nonfinite measurement at $t")
        println(join(("coupled",row...),'\t'))
        flush(stdout)
    end
    println(stderr,"integrating"); flush(stderr)
    dt=h/(32dtdiv)
    width=mode=="local" ? halfwidth : 0.
    println(join(("config",mode,hdiv,offset,stop,dt,n,L,dyn.onset,tc,o...,
                  width,taper_start,taper_end,continuity),'\t'))
    # One fixed mesh of RK steps, common dyadic observations at 1/64.
    # Match the requested maximum dt and use an integral number per sample.
    steps_per_sample=ceil(Int,(1/64)/dt)
    nout=round(Int,64stop)
    nout/64==stop || error("stop must be an integer multiple of 1/64")
    prob=IMEXProblem(rhs!,nothing,u,(0.,stop),wave)
    integ=init(prob,RK4();dt=1/(64steps_per_sample),alias_u0=true,partition=:even)
    @assert integ.nsteps==nout*steps_per_sample
    0 <= first_sample <= last_sample <= nout || error("invalid sample interval")
    original=(;mode=String(mode),hdiv,offset,stop,dtdiv,L)
    signature=(;original...,width,taper_start,taper_end,continuity)
    checkpoint(i)=joinpath(checkpoint_dir,"sample-$i.bin")
    if first_sample>0
        saved=deserialize(checkpoint(first_sample))
        old_defaults=halfwidth==3. && taper_start==2.75 && taper_end==3.75 && continuity==6
        valid=saved.signature==signature || (old_defaults && saved.signature==original)
        valid && saved.step==first_sample*steps_per_sample ||
            error("checkpoint parameters or step do not match")
        TW.resume_integrator!(integ,saved.u,saved.step)
        max_res.=saved.max_res
        maxiter[]=saved.maxiter
    end
    for i in first_sample:last_sample
        Base.invokelatest(sample,integ.u,i/64)
        periodic=checkpoint_every>0 && i>first_sample && i%checkpoint_every==0
        if (i==last_sample || periodic) && !isempty(checkpoint_dir) && i<nout
            mkpath(checkpoint_dir)
            file=checkpoint(i)
            temporary=tempname(checkpoint_dir)
            serialize(temporary,(;signature,step=integ.nstep,u=integ.u,max_res,maxiter=maxiter[]))
            mv(temporary,file;force=true)
        end
        if i<last_sample
            for _ in 1:steps_per_sample
                step!(integ)
            end
        end
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    println(stderr,"loaded driver"); flush(stderr)
    stop=parse(Float64,option("stop","1"))
    coupled_check(option("mode","local"),parse(Int,option("hdiv","2")),parse(Int,option("offset","1"));
                  stop,dtdiv=parse(Int,option("dtdiv","1")),
                  L=parse(Float64,option("box","8")),
                  halfwidth=parse(Float64,option("halfwidth","3")),
                  taper_start=parse(Float64,option("taper-start","2.75")),
                  taper_end=parse(Float64,option("taper-end","3.75")),
                  continuity=parse(Int,option("taper-continuity","6")),
                  checkpoint_every=parse(Int,option("checkpoint-every","0")),
                  first_sample=parse(Int,option("first-sample","0")),
                  last_sample=parse(Int,option("last-sample",string(round(Int,64stop)))),
                  checkpoint_dir=option("checkpoint-dir",""),check_native="--check-native" in ARGS)
end
