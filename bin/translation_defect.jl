# Propagate each semidiscrete defect of an exact translating finite body.
include(joinpath(@__DIR__, "instantaneous_control.jl"))
using IMEXRungeKutta: IMEXProblem, init, RK4

include(joinpath(@__DIR__, "translation_defect_helpers.jl"))

function translation_defect(hdiv, phase; dtdiv=1, omega2=.16)
    forest,L = box(hdiv,1,3.)
    wave = WaveProblem(forest,Element(Float64,3))
    c = SVector(L/2,L/2,L/2)
    # Shift the orbit and window together. The support touches a y face
    # at the same time and with the same within-face phase at every width.
    origin = c + SVector(phase[1],0.,phase[2])/hdiv
    v = SVector(.12,.16,0.)
    tface = 1/16
    path = uniform_motion((origin-tface*v,),(v,))
    m = ParticleModel(;Q=sqrt(.005),ℓ=.001,M=1.)
    p = InspiralProblem(wave,(m,),Window(origin,1.25,2.5;continuity=4),
                        Instantaneous(path,HarmonicProxy(omega2);truncate_first=true))
    U = translation_reference(p,path.path(0.),false)
    n = length(U)
    # The third block is a direct evolution. The first two start from zero.
    blocks(u,k) = view(u,(k-1)*n+1:k*n)
    function rhs!(du,u,_,t)
        state = path.path(t)
        ref = translation_reference(p,state,false)
        refdot = translation_reference(p,state,true)
        base = similar(ref)
        wave_rhs!(base,ref,wave,t)
        src = similar(ref)
        TW.sourced_rates!(src,zero(base),p,state)
        defect = base .+ src
        TW.truncate_state!(defect,wave)
        defect .-= refdot
        for k in 1:3
            dest = blocks(du,k)
            wave_rhs!(dest,blocks(u,k),wave,t)
            if k <= 2
                gridvar(dest,wave,k) .+= gridvar(defect,wave,k)
            else
                dest .+= src
            end
        end
    end
    function limit!(u,integ,_,t)
        for k in 1:3
            TW.truncate_state!(blocks(u,k),wave)
        end
    end
    integ = init(IMEXProblem(rhs!,nothing,vcat(zero(U),zero(U),U),(0.,2tface),p),RK4();
                 dt=1/(64*hdiv*dtdiv),stage_limiter=limit!,step_limiter=limit!)
    rule = SupportRule(Float64)
    while true
        if integ.nstep % (hdiv*dtdiv ÷ 2) == 0
            t = integ.t
            state = path.path(t)
            analytic = first(TW.instant_analytic_force(p,state,1,rule))
            frozen = analytic+grid_force(p,translation_reference(p,state,false),state)
            f1,f2 = (grid_force(p,blocks(integ.u,k),state) for k in 1:2)
            total = analytic+grid_force(p,blocks(integ.u,3),state)
            println(join(("translation",hdiv,phase...,omega2,t,frozen...,f1...,f2...,total...,
                          norm(total-frozen-f1-f2)), '\t'))
            flush(stdout)
        end
        integ.nstep == integ.nsteps && break
        step!(integ)
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    phase = parse.(Float64,split(option("phase",".23,.43"),','))
    translation_defect(parse(Int,option("hdiv","4")),phase;
                       dtdiv=parse(Int,option("dtdiv","1")),omega2=parse(Float64,option("omega2",".16")))
end
