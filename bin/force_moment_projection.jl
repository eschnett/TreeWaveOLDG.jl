# Enforce the known continuum support moments of the two initial remainders.
# For a prescribed motion, propagate the initial correction with the homogeneous
# wave operator. Its force adds to the existing evolution at each sample.
include(joinpath(@__DIR__,"force_transfer_control.jl"))
using LinearAlgebra: cond

function moment_vector(p,u,state)
    a,b=TW.grid_moments(p,u,state,1)
    return SVector(a...,b)
end

function initial_moment_projection(hdiv,phase,curved,accelerated; width=2.)
    h=1/hdiv
    L=curved ? 8. : 6.
    forest,_=box(hdiv,1,L/2)
    wave=WaveProblem(forest,Element(Float64,3))
    centre=SVector(L/2,L/2,L/2)
    if curved
        off=only(control_path(zero(centre),.08).path(.25)).z[2]
        path=control_path(centre+SVector(.031,-off,.069),.08)
        at_face=only(path.path(.25)).z
        phase=(mod(at_face[1]*hdiv,1.),mod(at_face[3]*hdiv,1.))
    else
        centre+=SVector(phase[1],0.,phase[2])*h
        v=SVector(.12,.16,0.)
        path=accelerated ? axial_path(centre) : uniform_motion((centre-CROSS_TIME*v,),(v,))
    end
    m=ParticleModel(;Q=sqrt(.005),ℓ=.001,M=1.)
    w=Window(centre,1.25,2.5;continuity=4)
    p=InspiralProblem(wave,(m,),w,Instantaneous(path,HarmonicProxy(.16);truncate_first=true))
    state=path.path(0.)
    tr=only(state)
    data=if curved
        TW.split_initial_data(p.motion,p,state,0.;retarded=Window(centre,9.,10.;continuity=4))
    else
        translation_data(p,(Trajectory(;tr.z,tr.v),),false)
    end
    u=initial_state(wave,data)
    function target(rule)
        pot,pi,grad=TW.support_integrals(m,tr,rule,x->(data(x,1),data(x,2)))
        return SVector(grad...,pot,pi)
    end
    wanted=target(SupportRule(Float64))
    refined=target(SupportRule(Float64;n_r=24,n_θ=16))
    deficit=refined-moment_vector(p,u,state)
    # Five compact nodal modes give four moments of phi and one of pi.
    # The same averaged readout and momentum projector define every column.
    function basis(x,var,k)
        var==(k==5 ? 2 : 1) || return 0.
        y=(SVector{3}(x)-tr.z)/h
        r=dot(y,y)/width^2
        r>=1 && return 0.
        return (1-r)^4*(k<=3 ? y[k] : 1.)
    end
    M=hcat((moment_vector(p,initial_state(wave,(x,v)->basis(x,v,k)),state) for k in 1:5)...)
    coeff=M\deficit
    corr=initial_state(wave,(x,v)->sum(k->coeff[k]*basis(x,v,k),1:5))
    mismatch=norm(moment_vector(p,corr,state)-deficit)
    mismatch<3e-13 || error("initial moment mismatch: $mismatch")
    println(join(("constraint",hdiv,width,norm(wanted-refined),cond(M),mismatch),'\t'))
    stop=curved ? .5 : 2CROSS_TIME
    integ=wave_integrator(wave,corr,0.,stop;dt=h/(curved ? 32 : 64))
    stride=curved ? hdiv : hdiv÷2
    while true
        if integ.nstep%stride==0
            t=integ.t
            f=grid_force(p,integ.u,path.path(t))
            println(join(("initial_moments",hdiv,phase...,curved,accelerated,width,t,f...),'\t'))
            flush(stdout)
        end
        integ.nstep==integ.nsteps && break
        step!(integ)
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    initial_moment_projection(parse(Int,option("hdiv","4")),parse.(Float64,split(option("phase",".23,.43"),',')),
                              "--curved" in ARGS,"--accelerated" in ARGS;
                              width=parse(Float64,option("width","2.")))
end
