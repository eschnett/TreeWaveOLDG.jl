# Evaluate the force error of the interpolated analytic change of split
# without evolving the wave. Match the element phase of crossing_control.
include(joinpath(@__DIR__, "instantaneous_control.jl"))

function frozen_force(hdiv, ell; phase=nothing, label="trajectory")
    h = 1/hdiv
    # Only support-adjacent elements and the neighbours used by the shared
    # nodal average enter the force. A translated periodic patch suffices.
    2ell < h || error("force transfer needs a support diameter smaller than one element")
    forest,L = box(hdiv,1,4h)
    wave = WaveProblem(forest,Element(Float64,3))
    c = SVector(L/2,L/2,L/2)
    m = ParticleModel(;Q=sqrt(.005),ℓ=ell,M=1.)
    proxy = HarmonicProxy(.4^2)
    amplitude=.08
    offset = only(control_path(zero(c),amplitude).path(.25)).z[2]
    path = control_path(SVector(.031,-offset,.069),amplitude)
    # The readout uses only the wave's transfer tables and density kernels.
    window = Window(c,h,2h;continuity=4)
    p = InspiralProblem(wave,(m,),window,path)
    wphysical = Window(zero(c),1.25,2.5;continuity=4)
    rule = SupportRule(Float64)
    samples = isnothing(phase) ? (0:16) : (8:8)
    for i in samples
        t = i/32
        original=only(path.path(t))
        z = isnothing(phase) ? c+mod.(original.z,h) : c+h*phase
        tr=Trajectory(;z, original.v,original.a,
                      original.ȧ,original.ä,original.a⃛,original.a⃜)
        nominal=only(TW.nominal_state(proxy,(tr,)))
        for order in (2,3)
            function correction(x)
                # Uniform-motion terms cancel exactly from both differences.
                g=TW.own_field(m,x,nominal,order)
                exact=ForwardDiff.derivative(0.) do dt
                    TW.own_field(m,x,trajectory_at(tr,dt),order)
                end
                w = wphysical(x+(original.z-tr.z))
                return w*(TW.own_field(m,x,tr,order)-TW.val(g)),w*(exact-TW.part(g))
            end
            nodal=TW.initial_state(wave,(x,var)->correction(SVector{3}(x))[var])
            phi,pi=TW.grid_moments(p,nodal,(tr,),1)
            _,pi_exact,grad_exact=TW.support_integrals(m,tr,rule,correction)
            ephi=SVector(phi[1],phi[2],phi[3])-grad_exact
            epi=-tr.v*(pi-pi_exact)
            kind = isnothing(phase) ? "frozen" : "phase-$label"
            println(join((kind,hdiv,ell,order,t,ephi...,epi...),'\t'))
        end
    end
end
if abspath(PROGRAM_FILE)==(@__FILE__)
    for h in (2,4,8,16,32,64)
        if "--fixed-phase" in ARGS
            for (label, phase) in (("interior",SVector(.23,.37,.43)),
                                   ("face",SVector(.23,0.,.43)),
                                   ("edge",SVector(.23,0.,0.)),
                                   ("corner",SVector(0.,0.,0.)))
                frozen_force(h,.001;phase,label=label*"-fixed-radius")
                frozen_force(h,1/(32h);phase,label=label*"-fixed-ratio")
            end
        else
            frozen_force(h,.001)
        end
    end
end
