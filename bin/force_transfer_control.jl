# A prescribed-motion experiment with a discrete change of split for the
# first equation and an exact finite-support correction to the force transfer.
include(joinpath(@__DIR__,"finite_retarded_force.jl"))
include(joinpath(@__DIR__,"translation_defect_helpers.jl"))
using IMEXRungeKutta: IMEXProblem, init, RK4

function lift_data(p,state,kind)
    m=only(p.models)
    function coefficients(proxy)
        TW.field_coefficients(m,only(TW.mixed_fields(proxy,state)))
    end
    active=coefficients(p.motion.proxy)
    anchor=coefficients(HarmonicProxy(0.))
    function data(x,var)
        X=SVector{3}(x)
        W=p.window(X)
        iszero(W) && return zero(W)
        G=TW.coefficient_field(active,X)-TW.coefficient_field(anchor,X)
        if kind === :first_rate
            return var == 1 ? W*TW.part(TW.val(G)) : W*TW.val(TW.part(G))
        end
        return W*(var == 1 ? TW.val(TW.val(G)) : TW.val(TW.part(G)))
    end
    return initial_state(p.wave,data)
end

function first_source!(dest,p,state,src,scratch)
    supports=map(ParticleSupport,p.models,state)
    project_source!(dest,p.wave,p.tables,src,supports;ball=(p.window.centre,p.window.R₂),
                    rnear=p.rnear,sourceball=p.sourceball,scratch,var=1,factor=1)
    if p.continuous
        TW.average_shared!(TW.statearray(dest,p.wave.fs),p.shared,1,Val(TW.order(p.wave.element)+1))
    end
    TW.truncate_variable!(dest,p.wave,1)
end

function boosted_initial_state(ref,model,tr,uniform)
    u=inspiral_initial_state(ref)
    d=TW.dual_actual(0.,1.)
    static=TW.field_coefficients(model,trajectory_at(uniform,d))
    jet=TW.field_coefficients(model,trajectory_at(tr,d))
    function data(x,var)
        X=SVector{3}(x)
        g=TW.coefficient_field(static,X)-ref.window(X)*TW.coefficient_field(jet,X)
        return var==1 ? TW.val(g) : TW.part(g)
    end
    copyto!(field_state(u,ref),initial_state(ref.wave,data))
    return u
end

function force_transfer(hdiv,phase,accelerated; corrected=true,dtdiv=1,degree=3,exact=false,curved=false)
    # Keep this uniform box and all force sampling identical to translation_defect.jl.
    L=curved ? 8. : 6.
    ne=Int(L)*hdiv
    E=first(e for e in (4,2) if ne%e==0)
    forest=wave_forest(Float64,Val(3),degree,E;roots=ne÷E,L)
    wave=WaveProblem(forest,Element(Float64,degree))
    centre=SVector(L/2,L/2,L/2)+SVector(phase[1],0.,phase[2])/hdiv
    v=SVector(.12,.16,0.)
    path=if curved
        centre=SVector(L/2,L/2,L/2)
        off=only(control_path(zero(centre),.08).path(.25)).z[2]
        control_path(centre+SVector(.031,-off,.069),.08)
    elseif accelerated
        axial_path(centre)
    else
        uniform_motion((centre-CROSS_TIME*v,),(v,))
    end
    if curved
        at_face=only(path.path(.25)).z
        phase=(mod(at_face[1]*hdiv,1.),mod(at_face[3]*hdiv,1.))
    end
    model=ParticleModel(;Q=sqrt(.005),ℓ=.001,M=1.)
    w=Window(centre,1.25,2.5;continuity=4)
    problem(proxy)=InspiralProblem(wave,(model,),w,Instantaneous(path,proxy;truncate_first=true))
    p=problem(HarmonicProxy(.16))
    anchor=problem(HarmonicProxy(0.))
    state=path.path(0.)
    # The physical Cauchy data are the exactly translating body's data.
    # The numerical split includes its own K even when a=0 at onset.
    tr=only(state)
    uniform=(Trajectory(;tr.z,tr.v),)
    stop=curved ? .5 : 2CROSS_TIME
    dt=1/((curved ? 32 : 64)*hdiv*dtdiv)
    stride=curved ? hdiv*dtdiv : hdiv*dtdiv÷2
    if exact
        ref=InspiralProblem(wave,(model,),w,path)
        u=if curved
            inspiral_initial_state(ref;retarded=Window(centre,9.,10.;continuity=4))
        else
            boosted_initial_state(ref,model,tr,only(uniform))
        end
        integ=inspiral_integrator(ref,u,0.,stop;dt)
        rule=SupportRule(Float64)
        while true
            if integ.nstep % stride == 0
                t=integ.t
                tr=only(path.path(t))
                f=only(particle_forces(ref,integ.u,t))+first(own_force(model,tr,rule))
                println(join(("exactjet",hdiv,phase...,degree,t,f...), '\t'))
                flush(stdout)
            end
            integ.nstep==integ.nsteps && break
            step!(integ)
        end
        return
    end
    u=if curved
        physical=inspiral_initial_state(p;retarded=Window(centre,9.,10.;continuity=4))
        collect(field_state(physical,p))
    else
        translation_reference(p,uniform,false)
    end
    scratch = corrected ? projection_scratch(wave,p.tables) : nothing
    function rhs!(du,u,_,t)
        state=path.path(t)
        base=similar(u)
        wave_rhs!(base,u,wave,t)
        TW.sourced_rates!(du,base,p,state)
        if corrected
            # The zero-proxy anchor supplies an instantaneous lift of just
            # the higher-coefficient increment. Replace only the first source.
            g1=gridvar(du,wave,1)
            fill!(g1,0.)
            first_source!(du,anchor,state,first(TW.instant_sources(anchor,state)),scratch)
            C=lift_data(p,state,:first_rate)
            g1 .+= gridvar(base,wave,1) .+ gridvar(C,wave,2) .- gridvar(C,wave,1)
        end
    end
    integ=init(IMEXProblem(rhs!,nothing,u,(0.,stop),wave),RK4();
               dt,stage_limiter=truncate_stage!,step_limiter=truncate_stage!,
               partition=TW.state_partition(wave.fs,u))
    rule=SupportRule(Float64)
    while true
        if integ.nstep % stride == 0
            t=integ.t
            state=path.path(t)
            fgrid=grid_force(p,integ.u,state)
            f=fgrid+first(TW.instant_analytic_force(p,state,1,rule))
            C=lift_data(p,state,:value)
            # Exact force of the analytic higher-coefficient increment is
            # replaced by its grid moment, cancelling the same term's
            # representation error in the negative remainder.
            fitted=fgrid+grid_force(p,C,state)+first(TW.instant_analytic_force(anchor,state,1,rule))
            println(join((curved ? "curved" : "transfer",hdiv,phase...,accelerated || curved,corrected,t,f...,fitted...), '\t'))
            flush(stdout)
        end
        integ.nstep == integ.nsteps && break
        step!(integ)
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    force_transfer(parse(Int,option("hdiv","4")),parse.(Float64,split(option("phase",".23,.43"),',')),
                   "--accelerated" in ARGS;corrected=!("--original" in ARGS),
                   dtdiv=parse(Int,option("dtdiv","1")),degree=parse(Int,option("degree","3")),
                   exact="--exact-jet" in ARGS,curved="--curved" in ARGS)
end
