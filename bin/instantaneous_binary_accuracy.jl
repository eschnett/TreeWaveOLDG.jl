# Prescribed M7 inspiralling past, displaced to put body 1 on a face at
# t=1/4. Each force includes both analytic bodies and the grid remainder.
include(joinpath(@__DIR__,"instantaneous_control.jl"))

function binary_control(hdiv; projected=false)
    forest,L=box(hdiv,1,4.0)
    c=SVector(L/2,L/2,L/2)
    ms=ntuple(k -> ParticleModel(;Q=(-1)^(k-1)*sqrt(.005),M=1.,ℓ=.001),2)
    path(o)=last(newtonian_binary(ms,1.,.2;centre=o,past=30.,ramp=10.,inspiral=true))
    off=path(zero(c)).path(.25)[1].z[2]
    motion=path(c+SVector(.031,-off,.069))
    w,wx=Window(c,1.25,2.5;continuity=4),Window(c,9.,10.;continuity=4)
    rule=SupportRule(Float64)
    base = Instantaneous(motion,BinaryProxy(.16); truncate_first=projected)
    fit = Instantaneous(motion,RelativeForceProxy(); truncate_first=projected)
    modes = projected ? (("baseline-projected",base),("relative-projected",fit)) :
                        (("exact",motion),("baseline",base),("relative",fit))
    for (name,split) in modes
        wave=WaveProblem(forest,Element(Float64,3))
        p=InspiralProblem(wave,ms,w,split)
        u=inspiral_initial_state(p;retarded=wx)
        integ=inspiral_integrator(p,u,0.,.5;dt=1/(32hdiv))
        while true
            if integ.nstep % hdiv == 0
                t=integ.t
                jets=motion.path(t)
                grid=particle_forces(p,integ.u,t)
                for k in 1:2
                    other=3-k
                    analytic=if split isa Instantaneous
                        TW.instant_analytic_force(p,jets,k,rule)[1]
                    else
                        own_force(ms[k],jets[k],rule)[1]+
                            other_force(ms[k],jets[k],ms[other],jets[other],rule)[1]
                    end
                    jerr=split isa Instantaneous ? norm(TW.proxy_fields(split.proxy,jets)[k].ȧ-jets[k].ȧ) : 0.
                    println(join(("binary_force",hdiv,name,t,k,jets[k].z[2]-c[2],
                                  jerr,(analytic+grid[k])...),'\t'))
                end
                flush(stdout)
            end
            integ.nstep==integ.nsteps && break
            step!(integ)
        end
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && binary_control(parse(Int,option("hdiv","4")); projected="--truncate-first" in ARGS)
