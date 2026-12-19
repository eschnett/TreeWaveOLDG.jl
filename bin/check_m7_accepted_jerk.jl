# Re-evaluate a saved M7 state using its production solver. The original
# instantaneous snapshot also saved the last stage's diagnostic for comparison.
using TreeWaveOLDG
using Serialization: deserialize
include(joinpath(pkgdir(TreeWaveOLDG),"bin","prescribed.jl"))

function read_m7_checkpoint(h,file)
    expected = sort(["--levels=3","--w0=4","--R1=100","--hshell=1","--rx1=200",
                     "--rx2=210","--tend=96.5","--every=1","--inspiral","--hdiv=$h",
                     "--instantaneous"])
    c = deserialize(file)
    c.args == expected || error("Unexpected M7 configuration in $file: $(c.args)")
    return c
end

function m7_checkpoint_problem(wave;tol=1e-10,projected=false)
    models = (ParticleModel(;Q=sqrt(.005),ℓ=.001,M=1.),ParticleModel(;Q=-sqrt(.005),ℓ=.001,M=1.))
    pair,past = newtonian_binary(models,1.,.2;centre=OFFSET,past=30.,ramp=10.,inspiral=true)
    proxy = TreeWaveOLDG.BinaryProxy(.4^2)
    dyn = Dynamic((NoForce(),NoForce()),past;interaction=pair,onset=2pi/.4,tol)
    split = projected ? TreeWaveOLDG.Instantaneous(dyn,proxy;truncate_first=true) :
                        TreeWaveOLDG.Instantaneous(dyn,proxy)
    return InspiralProblem(wave,models,Window(OFFSET,1.25,2.5;continuity=4),split)
end

function accepted_jerk(h, files)
    wave = ball_wave(h,3,4.;R1=100.,hshell=1.)
    p = m7_checkpoint_problem(wave)
    tight = m7_checkpoint_problem(wave;tol=1e-12)
    for file in files
        c = read_m7_checkpoint(h,file)
        c.solve !== nothing || error("Expected a production checkpoint that contains a last-stage diagnostic")
        stage = c.solve.last
        isapprox(stage.t,c.t;rtol=0.,atol=1e-12) || error("Stage time mismatch in $file")
        actual = TreeWaveOLDG.trajectories(p,c.u,c.t)
        precise = TreeWaveOLDG.trajectories(tight,c.u,c.t)
        predicted = TreeWaveOLDG.proxy_fields(p.motion.proxy,actual)
        record = p.motion.motion.scratch.last
        for k in 1:2
            a,j = actual[k].a,actual[k].ȧ
            println(join(("accepted",h,c.nstep,c.t,k,norm(a-stage.trajs[k].a),
                          norm(j-stage.trajs[k].ȧ),norm(j-predicted[k].ȧ),
                          record.residual,record.jerk_residual,norm(a-precise[k].a),
                          norm(j-precise[k].ȧ)),'\t'))
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && accepted_jerk(parse(Int,first(ARGS)),ARGS[2:end])
