# Compare two discretizations of the same H,K split after the M7 hand-over.
# Read a serial M7 checkpoint and report the full scalar force at accepted steps.
include(joinpath(@__DIR__,"check_m7_accepted_jerk.jl"))

function evolve_segment(c,wave,h,projected)
    p = m7_checkpoint_problem(wave;projected)
    dt = oldg_timestep(wave;cfl=.5)
    integ = inspiral_integrator(p,copy(c.u),0.,96.5;dt)
    TreeWaveOLDG.resume_integrator!(integ,c.u,c.nstep)
    integ.t == c.t || error("Restart time mismatch")
    count = round(Int,.375/integ.dt)
    label = projected ? "projected" : "baseline"
    for i in 0:count
        jets = TreeWaveOLDG.trajectories(p,integ.u,integ.t)
        grid = particle_forces(p,integ.u,integ.t)
        dyn = p.motion.motion
        od = orbit_diagnostics(p.models,dyn.interaction,map(s->s.z,jets),map(s->s.v,jets))
        for k in 1:2
            s = jets[k]
            analytic = TreeWaveOLDG.instant_analytic_force(p,jets,k,dyn.rule)[1]
            println(join(("segment",h,label,integ.nstep,integ.t,k,od.d,od.phase,
                          s.z...,s.v...,s.a...,s.ȧ...,(grid[k]+analytic)...),'\t'))
        end
        flush(stdout)
        i < count && step!(integ)
    end
end

function run_segment(h,file)
    c = read_m7_checkpoint(h,file)
    wave = ball_wave(h,3,4.;R1=100.,hshell=1.)
    for projected in (false,true)
        evolve_segment(c,wave,h,projected)
        GC.gc()
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && run_segment(parse(Int,ARGS[1]),ARGS[2])
