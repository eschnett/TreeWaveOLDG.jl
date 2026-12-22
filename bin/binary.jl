# The Newtonian binary of INSPIRAL.md's "Parameters for a first run",
# INSPIRAL-PLAN.md's M6b ("A short binary run"), at the thread count Julia
# was started with:
#
#     julia -t N,0 --project=. bin/binary.jl [--hdiv=4] [--levels=3] \
#         [--w0=4] [--R1=50] [--hshell=1] [--order=3] [--tend=32] \
#         [--cfl=0.5] [--v=0.2] [--T=30] [--ramp=10] [--n=4] [--onset=2π/Ω] \
#         [--n2=4] [--rx1=100] [--rx2=110] [--every=1] [--jevery=0.125] \
#         [--source-tol=0.1] [--flux=FILE] [--fradii=4,6,8,12] [--prescribed] \
#         [--ell=1e-3] [--source-addot=solved] [--tau=2] [--window=1.25,2.5] \
#         [--q2=0.005] [--oz=0.0093] [--predictor-drag=0] [--mpi] \
#         [--checkpoint=DIR] [--restart-from=DIR] [--walltime=SECONDS] \
#         [--ckevery=7200] [--stop-at-step=N] [--inspiral] [--instantaneous]
#         [--truncate-first] [--relative-proxy] [--accepted-forces]
#         [--degree-width=0] [--finest=w0] [--m7-baseline]
#         [--jerk-start=proxy] [--solve-tol=1e-10]
#
# For new inspirals start with --m7-baseline (bin/m7_baseline.jl).
# This selects the five-period instantaneous method on one CPU rank.
# Explicit values override the baseline, e.g. --hdiv=8 or --v=0.25.
# Give flux and checkpoint paths for each run.
#
# Two particles of `M = 1`, `Q = ±√0.005`, `ℓ = 10⁻³`, at separation 1, each
# at speed `v`, on `binary_circular_motion`'s circle about the centre
# `o = (1.23, 0.71, 0.93)·10⁻²`, off the element faces of the orbit's
# plane (`bin/prescribed.jl`'s `OFFSET`), held there by Newton's force
# with the `G` that makes the predictor's force centripetal
# (`newtonian_binary`). The data are the retarded field, out to `rx1`,
# of a past at rest before `−T − ramp` and spun up with the smoothstep of
# order `n` to the orbit at `−T` (`CODE.md`, "Assumed pasts"), and the
# force takes over from that past over `onset`, one orbit by default, with
# `n2` (`Dynamic`). The layout is `bin/prescribed.jl`'s `--ball`
# (`bin/ball.jl`): `levels` nested cubes, the finest of half-width `w0` at
# `hₑ = 1/hdiv`, in the seven-patch ball's cube, shells of radial width
# about `hshell` to a Sommerfeld sphere at `R1`; the window `R₁ = 1.25`,
# `R₂ = 2.5`, about `o` (`--window=R₁,R₂`). `--prescribed` runs the past's
# circle instead, on the same grid and steps.
#
# `--inspiral` gives the past the inspiral's radial velocity
# (`INSPIRAL-PLAN.md`'s M7): `newtonian_binary(…; inspiral = true)`, the
# same circle at `t = 0` and the same spin-up, the separation falling at
# `circular_orbit`'s `ḋ` and `Ω` rising with it, so that the force takes
# over from a motion that already inspirals and the release's
# eccentricity of `0.039q²` is not made (`CODE.md`, "Initial data").
#
# Two options are experiments on the solved `ä`'s jumps where a support
# straddles an element face (`CODE.md`, "The binary" under "Measured
# results"): `--ell` sets the particles' size `ℓ`, and
# `--source-addot=predicted` writes the source with the predictor's `ä` in
# place of the solved one (`Dynamic`'s `source_addot`), which the rows
# still record. `--source-addot=corrected` adds to it the running mean over
# `--tau` of its bias against the solved `ä` (`source_tau`).
# `--predictor-drag=κ` gives the predictor alone, not the solve, a
# `DipoleDrag` of `κ` times the dipole's radiation reaction (`Dynamic`'s
# `predictor_external`), so that its `ä`, `a⃛` and `a⃜`, which the source
# takes, follow the inspiral (`CODE.md`, "The predictor's drag").
#
# Two more serve the instability of the dynamic binary at large charge
# (`CODE.md`, "The breathing instability" under "Measured results",
# `jobs/instability.jl`): `--q2` sets `Q² = q²` of both particles, and
# `--oz` the orbit's plane `z = o_z`, which for `ℓ` near `hₑ/4` is best
# halfway between element faces, `1/(2 hdiv)`, as `bin/inspiral_movie.jl`
# puts it, since a support that meets the elements on both sides of a
# face doubles the solve's projections.
#
# Every `every` steps it prints one row per quantity, `bin/dynamic.jl`'s
# columns:
#
# - the orbit (`orbit_diagnostics`, with last-stage `a` and `ȧ`): `d`,
#   `ddot`, `phase`, `omega`, `energy`, its order `v⁴` (`energy4`), the
#   centre of mass's distance from `o` (`com`) and the momentum's norm
#   (`momentum`);
# - per particle `k`, the remainder's force along the inward radius
#   (`Fr<k>`, toward the centre of mass), the velocity (`Ft<k>`) and their
#   normal (`Fn<k>`);
# - per particle, the jets as solved at the step's last stage, at `t`,
#   `a`, `ȧ`, `ä` (`a<k>x`, …,
#   `ad<k>x`, …, `add<k>x`, …), and the predictor's `a⃛` and `a⃜`
#   (`a3<k>x`, …, `a4<k>x`, …), the instabilities in the higher
#   derivatives that self-force schemes have reported showing first there;
#   and `jerkgap<k>`, `|(ä(t) − ä(t − Δt))/Δt − (a⃛(t) + a⃛(t − Δt))/2|`
#   over `|a⃛(t)|`, the solved `ä`'s rate against the predictor's `a⃛`
#   across the step;
# - per particle, the position and velocity (`z<k>x`, …, `v<k>x`, …) and
#   the predictor's `ä` blended as `a⃛` is (`addp<k>x`, …), which the source
#   takes with `--source-addot=predicted`, for `bin/addot_error.jl`'s
#   estimate of what that choice costs; and the bias of the predictor's
#   `ä` as the step's last solve fitted it (`alpha<k>`, `beta<k>`, along
#   the predictor's `ä` and `ȧ`) and its running mean (`malpha<k>`,
#   `mbeta<k>`), which `--source-addot=corrected` adds;
# - for the instantaneous split, `projections` counts jerk trials.
#   `projection_seconds` includes planning and the final full assembly
#   when the trials were local. `--accepted-forces` adds scalar and total
#   force components, acceleration and effective mass at the accepted state.
# - what the step's last solve did: `iterations`, `projections`,
#   `residual`, and `dmh<k>`, `‖J_ää − MγI‖/M` of particle `k` with the
#   Jacobian it used, which may have been kept; every `jevery` in time the
#   step's first solve finds it afresh (`renew_jacobian!`), and that
#   step's row is `dmhfresh<k>`, with `dmhcross`, the coupling of the two
#   `ä` blocks, and `dmhgrid<k>`, `‖J_ää − mI‖/M` with the mass the
#   equation has besides the grid's, `m = σ(M + Q_b)γ + (1 − σ)M` at the
#   hand-over's `σ`, `Q_b` the other charge's potential (`other_force`):
#   the grid's self-inertia, which `dmhfresh<k>` holds beside `γQ_b`
#   (`CODE.md`, "The binary" under "Measured results");
# - the wall-clock seconds since the start.
#
# - what the step cost, in wall-clock seconds: `step_seconds` in all, and
#   of it `solve_seconds`, the jets' solves at the step's stages
#   (`solve_seconds`), split into `laplacian_seconds`, `projection_seconds`,
#   `residual_seconds` and `jacobian_seconds` (the last a part of the
#   residuals'); the rest is the field's right-hand side and the source.
#   For the instantaneous split `assembly_seconds` is the part of
#   `projection_seconds` that the full assemblies at convergence took,
#   when the trials were local. With `--degree-width` the stages' phases
#   (`ENRICHED_PARTS` in `bin/enriched_ball.jl`): `rhs_seconds`, the
#   enriched right-hand sides in all, and of it `unpack_seconds`,
#   `outer_exchange_seconds` and `inner_exchange_seconds` (u's),
#   `degree_seconds` (both degree exchanges), `outer_gradient_seconds`
#   and `inner_gradient_seconds` (with their exchanges),
#   `outer_laplacian_seconds`, `inner_laplacian_seconds`, `pack_seconds`
#   and `solve_seconds`; then `limiter_seconds`, the stage limiters. What
#   `step_seconds` has beyond `rhs_seconds` and `limiter_seconds` is the
#   stage arithmetic.
#   `report_seconds` is the last report's, these rows' own cost.
#
# At `t = 0` also `G`, `K`, the leading-order `ddot0` (`dipole_ddot`),
# the circular orbit's `ddotc` to all orders in `v` and its radial
# frequency `Omega_r`, at which to fit the eccentricity (`circular_orbit`),
# `nodes`, `steps`, `dt`, `ranks` and `setup_seconds`.
#
# With `--mpi` it runs over MPI under `mpiexec`, in an environment that
# has MPI.jl (SimLaunch's `mpi` kind): the ball's forest takes
# `MPI.COMM_WORLD`, and rank 0 alone prints and writes the flux
# ("Running distributed" in `CODE.md`). Every rank solves the jets, on
# the same numbers, so the run is the serial one to the bit. With `--flux=FILE` the flux
# through spheres in the cube about `o` of radii `--fradii`, every
# `--fluxevery` (`bin/waves_io.jl`), with the retarded field's beside it
# only with `--prescribed`.

include(joinpath(@__DIR__, "m7_baseline.jl"))
abspath(PROGRAM_FILE)==(@__FILE__) && expand_m7_baseline!(ARGS)
include(joinpath(@__DIR__, "prescribed.jl"))
include(joinpath(@__DIR__, "enriched_ball.jl"))
using TreeWaveOLDG: lorentz_factor, other_force, rank_reduce, resume_integrator!,
                    solve_state, solve_state!
using LinearAlgebra: I, cross, opnorm
using Serialization: serialize, deserialize

const PROCESS_START = time()
const MPI_RUN = "--mpi" in ARGS
MPI_RUN && @eval using MPI

# `MPI.COMM_WORLD`, initialized, under `--mpi`; otherwise a serial run.
function binary_comm()
    MPI_RUN || return nothing
    MPI.Init()
    QUIET[] = MPI.Comm_rank(MPI.COMM_WORLD) != 0
    return MPI.COMM_WORLD
end

using TreeWaveOLDG: accepted_forces

function binary_main()
    withbackend((backend, _) -> binary_evolve(backend), option("backend", "cpu"), "f64")
    return nothing
end

function binary_evolve(backend)
    hdiv = parse(Int, option("hdiv", "4"))
    levels = parse(Int, option("levels", "3"))
    w0 = parse(Float64, option("w0", "4"))
    R1 = parse(Float64, option("R1", "50"))
    hs = option("hshell", "1")
    order = parse(Int, option("order", "3"))
    tend = parse(Float64, option("tend", "32"))
    cfl = parse(Float64, option("cfl", "0.5"))
    v = parse(Float64, option("v", "0.2"))
    d0 = 1.0
    Ω = 2v / d0
    T = parse(Float64, option("T", "30"))
    ramp = parse(Float64, option("ramp", "10"))
    n = parse(Int, option("n", "4"))
    onset = parse(Float64, option("onset", string(2π / Ω)))
    n2 = parse(Int, option("n2", "4"))
    rx1 = parse(Float64, option("rx1", "100"))
    rx2 = parse(Float64, option("rx2", "110"))
    every = parse(Int, option("every", "1"))
    jevery = parse(Float64, option("jevery", "0.125"))
    source_tol = parse(Float64, option("source-tol", "0.1"))
    prescribed = "--prescribed" in ARGS
    inspiral = "--inspiral" in ARGS
    ℓ = parse(Float64, option("ell", "1e-3"))
    source_addot = Symbol(option("source-addot", "solved"))
    source_tau = parse(Float64, option("tau", "2"))
    κ = parse(Float64, option("predictor-drag", "0"))
    wR₁, wR₂ = parse.(Float64, split(option("window", "1.25,2.5"), ','))
    comm = binary_comm()
    start = time()
    P = 3
    width = parse(Float64,option("degree-width","0"))
    finest = parse(Float64,option("finest",string(w0)))
    width>=0 || error("negative enrichment width")
    if width>0
        backend isa TreeWaveOLDG.CPU && comm===nothing && !prescribed && onset>0 &&
            "--instantaneous" in ARGS && "--truncate-first" in ARGS ||
            error("degree enrichment requires a single-rank CPU instantaneous projected binary with hand-over")
    end
    wave = ball_wave(hdiv, levels, w0; R1, hshell=parse(Float64, hs), P, backend, comm,
                     align=width, finest)
    o = SVector(OFFSET[1], OFFSET[2], parse(Float64, option("oz", string(OFFSET[3]))))
    q2 = parse(Float64, option("q2", "0.005"))
    q = sqrt(q2)
    ms = (ParticleModel(; Q=q, ℓ, M=1.0), ParticleModel(; Q=-q, ℓ, M=1.0))
    f, past = newtonian_binary(ms, d0, v; centre=o, past=T, ramp, n, inspiral)
    # The tolerance of a dynamic motion's solve, the instantaneous
    # split's of its jerk alone, and where that split's jerk iteration
    # starts, `proxy` or `past`.
    solve_tol = parse(Float64, option("solve-tol", "1e-10"))
    jerk_start = Symbol(option("jerk-start", "proxy"))
    motion = prescribed ? past :
             Dynamic((NoForce(), NoForce()), past; interaction=f, onset, n2, source_tol,
                     tol=solve_tol,
                     source_addot, source_tau,
                     predictor_external=κ == 0 ? (NoForce(), NoForce()) :
                                        (DipoleDrag(o, q2, κ), DipoleDrag(o, q2, κ)))
    instant = "--instantaneous" in ARGS
    if instant
        order == 3 && κ == 0 && source_addot === :solved || error(
            "--instantaneous uses its own order-three binary predictor")
    end
    truncate_first = "--truncate-first" in ARGS
    relative = "--relative-proxy" in ARGS
    accepted = "--accepted-forces" in ARGS
    accepted && (!instant || prescribed) && error("--accepted-forces needs dynamic --instantaneous")
    (truncate_first || relative) && !instant && throw(ArgumentError(
        "--truncate-first and --relative-proxy require --instantaneous"))
    proxy = relative ? RelativeForceProxy() : BinaryProxy(Ω^2*d0^3)
    particle_motion = instant ? Instantaneous(motion, proxy; truncate_first, jerk_start) : motion
    outer = InspiralProblem(wave, ms, Window(o, wR₁, wR₂; continuity=P + 1), particle_motion; order)
    space = iszero(width) ? nothing : enriched_ball(outer,width,hdiv,finest)
    p = space===nothing ? outer : space.inner
    dt = space === nothing ? oldg_timestep(wave; cfl) : enriched_timestep(space, cfl)
    retarded = Window(o, rx1, rx2; continuity=4)
    ck = checkpoint_options(comm)
    resumed = read_checkpoint(ck, p.wave.fs)
    # The enriched integrator takes `u0` as its state: a state read from a
    # checkpoint is copied by owner first (`placed_state`).
    u0 = resumed !== nothing ? (space===nothing ? resumed.u : placed_state(space,resumed.u)) :
         space!==nothing ? enriched_initial(space,retarded) :
         prescribed ? inspiral_initial_state(p; retarded) :
         dynamic_initial_state(p; retarded)
    integ = space===nothing ? inspiral_integrator(p, u0, 0.0, tend; dt) :
            enriched_integrator(space,u0,tend,dt)
    if resumed !== nothing
        resume_integrator!(integ, resumed.u, resumed.nstep)
        (prescribed || instant) || solve_state!(motion, resumed.solve)
    end
    label = prescribed ? "circle" : "binary"
    instant && (label *= "-instantaneous")
    relative && (label *= "-relative")
    truncate_first && (label *= "-projected")
    width>0 && (label *= "-quintic$width")
    tag = (label, hdiv, levels, w0, order)
    QUIET[] || println(join(("threads", "motion", "hdiv", "levels", "w0", "order", "t",
                             "quantity", "value"), '\t'))
    emit(tag..., 0.0, "G", f.G)
    emit(tag..., 0.0, "K", binding_constant(ms, f))
    emit(tag..., 0.0, "ddot0", dipole_ddot(ms, f, d0))
    orbit0 = circular_orbit(ms, f, d0)
    emit(tag..., 0.0, "ddotc", orbit0.ddot)
    emit(tag..., 0.0, "Omega_r", orbit0.omega_r)
    emit(tag..., 0.0, "Omega", Ω)
    emit(tag..., 0.0, "onset", onset)
    emit(tag..., 0.0, "ell", ℓ)
    emit(tag..., 0.0, "q2", q2)
    emit(tag..., 0.0, "inspiral", Int(inspiral))
    emit(tag..., 0.0, "oz", o[3])
    emit(tag..., 0.0, "windowR1", wR₁)
    emit(tag..., 0.0, "windowR2", wR₂)
    emit(tag..., 0.0, "source_addot_predicted", source_addot === :predicted ? 1 : 0)
    emit(tag..., 0.0, "source_addot_corrected", source_addot === :corrected ? 1 : 0)
    emit(tag..., 0.0, "source_tau", source_tau)
    prescribed || emit(tag..., 0.0, "solve_tol", solve_tol)
    instant && emit(tag..., 0.0, "jerk_start_proxy", jerk_start === :proxy ? 1 : 0)
    emit(tag..., 0.0, "predictor_drag", κ)
    emit(tag..., 0.0, "nodes", rank_reduce(+, p.wave.fs, (length(u0)-12) ÷ 2))
    width>0 && emit(tag...,0.0,"degree_width",width)
    finest!=w0 && emit(tag...,0.0,"finest",finest)
    emit(tag..., 0.0, "ranks", comm === nothing ? 1 : MPI.Comm_size(comm))
    emit(tag..., 0.0, "steps", integ.nsteps)
    emit(tag..., 0.0, "dt", integ.dt)
    emit(tag..., 0.0, "setup_seconds", time() - start)
    resumed === nothing || emit(tag..., integ.t, "resumed_step", integ.nstep)
    fluxes = space===nothing ? flux_writer(p, o, prescribed ? retarded : nothing) :
             enriched_flux_writer(space,o)
    save_flux() = space===nothing ? write_flux(fluxes,p,integ.u,integ.t,prescribed ? retarded : nothing) :
                  write_enriched_flux(fluxes,space,integ.u,integ.t)
    kf = max(1, round(Int, parse(Float64, option("fluxevery", "0.0625")) / integ.dt))
    resumed === nothing &&
        save_flux()
    # The last report's time and jets, and the time of the next fresh
    # Jacobian: a checkpoint carries them.
    previous = Ref{Any}(resumed === nothing ? nothing : resumed.previous)
    nextfresh = Ref(resumed === nothing ? 0.0 : resumed.nextfresh)
    renewed = Ref(false)                # the step's Jacobian was found afresh
    spent = prescribed ? nothing : solve_seconds(motion)
    assembled = Ref(prescribed ? 0.0 : motion.scratch.seconds[:assembly])
    phases = space === nothing ? nothing : copy(space.seconds)
    step_seconds = Ref(0.0)
    report_seconds = Ref(0.0)
    function report(u, t)
        t0 = time()
        zv = particle_state(u, p)
        zs, vs = map(first, zv), map(last, zv)
        jets = prescribed ? past.path(t) :
               (motion.scratch.last === nothing ? past.path(t) : motion.scratch.last.trajs)
        # E4 needs both a and jerk. Keep the pair from one stage, since
        # the separate accepted-state solve supplies only a.
        od = orbit_diagnostics(ms, f, zs, vs, map(j -> j.a, jets), map(j -> j.ȧ, jets))
        for (name, value) in (("d", od.d), ("ddot", od.ddot), ("phase", od.phase),
                              ("omega", od.omega), ("energy", od.energy),
                              ("energy4", od.energy4), ("com", norm(od.centre - o)),
                              ("momentum", norm(od.momentum)))
            emit(tag..., t, name, value)
        end
        Fg = particle_forces(p, u, t)
        for k in 1:2
            ρ = (od.centre - zs[k]) / norm(od.centre - zs[k])
            τ = vs[k] / norm(vs[k])
            emit(tag..., t, "Fr$k", dot(Fg[k], ρ))
            emit(tag..., t, "Ft$k", dot(Fg[k], τ))
            emit(tag..., t, "Fn$k", dot(Fg[k], cross(ρ, τ)))
        end
        if accepted
            forces = accepted_forces(p,u,t)
            for k in 1:2
                emit(tag...,t,"mass$k",forces[k].mass)
                for name in (:scalar,:total,:a), (j,axis) in enumerate("xyz")
                    emit(tag...,t,"accepted_$(name)$k$axis",getproperty(forces[k],name)[j])
                end
            end
        end
        jet_columns = instant ? (("a", :a), ("ad", :ȧ)) :
                      (("a", :a), ("ad", :ȧ), ("add", :ä), ("a3", :a⃛), ("a4", :a⃜))
        for k in 1:2, (name, s) in jet_columns
            x = getfield(jets[k], s)
            for (i, xyz) in enumerate("xyz")
                emit(tag..., t, "$name$k$xyz", x[i])
            end
        end
        if !instant && previous[] !== nothing
            t₋, jets₋ = previous[]
            for k in 1:2
                rate = (jets[k].ä - jets₋[k].ä) / (t - t₋)
                gap = norm(rate - (jets[k].a⃛ + jets₋[k].a⃛) / 2) / norm(jets[k].a⃛)
                emit(tag..., t, "jerkgap$k", gap)
            end
        end
        instant || (previous[] = (t, jets))
        for k in 1:2, (name, x) in (("z", zs[k]), ("v", vs[k]))
            for (i, xyz) in enumerate("xyz")
                emit(tag..., t, "$name$k$xyz", x[i])
            end
        end
        if !instant && !prescribed && motion.scratch.last !== nothing
            for k in 1:2, (i, xyz) in enumerate("xyz")
                emit(tag..., t, "addp$k$xyz", motion.scratch.last.addot_predicted[k][i])
            end
            for k in 1:2
                emit(tag..., t, "alpha$k", motion.scratch.last.fit[k][1])
                emit(tag..., t, "beta$k", motion.scratch.last.fit[k][2])
                emit(tag..., t, "malpha$k", motion.scratch.bias[k][1])
                emit(tag..., t, "mbeta$k", motion.scratch.bias[k][2])
            end
        end
        if !instant && !prescribed && motion.scratch.last !== nothing
            l = motion.scratch.last
            emit(tag..., t, "iterations", l.iterations)
            emit(tag..., t, "projections", l.projections)
            emit(tag..., t, "residual", l.residual)
            # A Jacobian found afresh at the step's first stage is kept
            # through its others, as the chord iteration converges with it.
            J = l.jacobian
            fresh = renewed[]
            for (k, blk) in ((1, 7:9), (2, 16:18))
                γ = lorentz_factor(vs[k])
                dmh = opnorm(J[blk, blk] - ms[k].M * γ * I) / ms[k].M
                emit(tag..., t, fresh ? "dmhfresh$k" : "dmh$k", dmh)
            end
            fresh && emit(tag..., t, "dmhcross", opnorm(J[7:9, 16:18]) / ms[1].M)
            # The mass the equation of motion has besides the grid's:
            # `M` and the other charge's potential `Q_b`, through the
            # hand-over's blend `σ`.
            if fresh
                σ = l.σ
                for (k, b, blk) in ((1, 2, 7:9), (2, 1, 16:18))
                    γ = lorentz_factor(vs[k])
                    Qb = other_force(ms[k], l.trajs[k], ms[b], l.trajs[b], motion.rule;
                                     order)[2]
                    mass = σ * (ms[k].M + Qb) * γ + (1 - σ) * ms[k].M
                    emit(tag..., t, "dmhgrid$k", opnorm(J[blk, blk] - mass * I) / ms[k].M)
                end
            end
        end
        if instant && !prescribed && motion.scratch.last !== nothing
            record = motion.scratch.last
            for key in (:iterations, :projections, :residual, :jerk_residual)
                emit(tag..., t, string(key), getproperty(record, key))
            end
        end
        emit(tag..., t, "step_seconds", step_seconds[])
        if !prescribed
            now = solve_seconds(motion)
            for k in keys(now)
                emit(tag..., t, "$(k)_seconds", now[k] - spent[k])
            end
            spent = now
        end
        if instant && !prescribed
            now = motion.scratch.seconds[:assembly]
            emit(tag..., t, "assembly_seconds", now - assembled[])
            assembled[] = now
        end
        if space !== nothing
            for k in ENRICHED_PARTS
                emit(tag..., t, "$(k)_seconds", space.seconds[k] - phases[k])
            end
            phases = copy(space.seconds)
        end
        emit(tag..., t, "report_seconds", report_seconds[])
        emit(tag..., t, "seconds", time() - start)
        report_seconds[] = time() - t0
        return nothing
    end
    resumed === nothing && report(integ.u, integ.t)
    loop = time()
    lastck = time()
    steps = 0
    while integ.nstep < integ.nsteps
        renewed[] = !instant && !prescribed && integ.t >= nextfresh[]
        if renewed[]
            renew_jacobian!(motion)
            nextfresh[] += jevery
        end
        t0 = time()
        step!(integ)
        step_seconds[] = time() - t0
        (integ.nstep % kf == 0 || integ.nstep == integ.nsteps) &&
            save_flux()
        if integ.nstep % every == 0 || integ.nstep == integ.nsteps
            report(integ.u, integ.t)
        end
        steps += 1
        ck.dir === nothing && continue
        integ.nstep == integ.nsteps && break
        # Since the process started, with two steps' margin beyond
        # SimLaunch's for the checkpoint; the ranks agree, so that they
        # stop and write together.
        now = time()
        stop, due = rank_reduce((a, b) -> (a[1] | b[1], a[2] | b[2]), p.wave.fs,
                                (now - PROCESS_START + 2 * (now - loop) / steps >
                                 ck.walltime, now - lastck > ck.every))
        stop |= integ.nstep == ck.stopat
        if stop || due
            # The instantaneous closure is recomputed from u. Its last
            # stage diagnostics are not restart state.
            saved_solve = (prescribed || instant) ? nothing : solve_state(motion)
            write_checkpoint(ck, integ, saved_solve,
                             previous[], nextfresh[])
            lastck = time()
            emit(tag..., integ.t, "checkpoint_step", integ.nstep)
        end
        if stop
            fluxes === nothing || fluxes.io === devnull || close(fluxes.io)
            exit(STOPPED)
        end
    end
    fluxes === nothing || fluxes.io === devnull || close(fluxes.io)
    return nothing
end

# The checkpoint, SimLaunch's restart contract (`SPEC.md`, "Restarts"):
# `--checkpoint=DIR` writes one into `DIR` every `--ckevery` seconds of
# wall clock (7200), and before `--walltime` seconds since the start have
# passed since the script started, after which the run exits with
# `STOPPED`, as it does after step `--stop-at-step`, for a test of the
# resumed run (`jobs/binary_restart.toml`); `--restart-from=DIR`
# resumes from the newest whole one in `DIR`, read only. A checkpoint is
# one file per rank, `step<n>-rank<r>-of-<R>.jls`, each written under a
# temporary name and renamed when whole; it holds the rank's state
# vector, the step, the solve's state (`solve_state`) and the driver's
# own, so that the resumed run is the uninterrupted one to the bit (the
# test "A binary resumed from a checkpoint …" in `test/dynamic_tests.jl`).
# A resumed run needs the same options and rank count, and writes its
# rows and its flux from the step after the checkpoint on; the initial
# data are not computed again.
const STOPPED = 3

function checkpoint_options(comm)
    rank, nranks = comm === nothing ? (0, 1) : (MPI.Comm_rank(comm), MPI.Comm_size(comm))
    dir, from = option("checkpoint", ""), option("restart-from", "")
    return (; dir=isempty(dir) ? nothing : dir, from=isempty(from) ? nothing : from,
            walltime=parse(Float64, option("walltime", "Inf")),
            every=parse(Float64, option("ckevery", "7200")),
            stopat=parse(Int, option("stop-at-step", "-1")), rank, nranks)
end

checkpoint_name(ck, nstep) = "step$(nstep)-rank$(ck.rank)-of-$(ck.nranks).jls"

function write_checkpoint(ck, integ, solve, previous, nextfresh)
    mkpath(ck.dir)
    file = joinpath(ck.dir, checkpoint_name(ck, integ.nstep))
    tmp = file * ".tmp"
    serialize(tmp, (; u=copy(integ.u), nstep=integ.nstep, t=integ.t, solve, previous,
                    nextfresh, args=checkpoint_args()))
    mv(tmp, file; force=true)
    # This rank's older checkpoints, but the one before this: the newest
    # may not be whole on another rank if the run is killed now.
    keep = previous_checkpoint(ck.dir, ck, integ.nstep)
    for (n, f) in checkpoint_steps(ck.dir, ck)
        n < keep && rm(joinpath(ck.dir, f); force=true)
    end
    return nothing
end

# This rank's checkpoint files in `dir`, by step.
function checkpoint_steps(dir, ck)
    isdir(dir) || return Tuple{Int,String}[]
    suffix = "-rank$(ck.rank)-of-$(ck.nranks).jls"
    return [(parse(Int, chopsuffix(chopprefix(f, "step"), suffix)), f)
            for f in readdir(dir) if startswith(f, "step") && endswith(f, suffix)]
end

previous_checkpoint(dir, ck, nstep) =
    maximum((n for (n, _) in checkpoint_steps(dir, ck) if n < nstep); init=-1)

# The options that must be the same in a resumed run: all but those of the
# checkpoint itself and the flux's file.
checkpoint_args() = sort([a for a in ARGS if !any(o -> startswith(a, "--$o"),
                                                 ("checkpoint=", "restart-from=",
                                                  "walltime=", "ckevery=", "flux=",
                                                  "stop-at-step="))])

# The newest checkpoint in `ck.from` that every rank has whole, or
# `nothing` without `--restart-from`.
function read_checkpoint(ck, fs)
    ck.from === nothing && return nothing
    have = Set(n for (n, _) in checkpoint_steps(ck.from, ck))
    # The ranks' newest ones may differ if a run was killed while writing:
    # the least of them, which every rank also has.
    n = rank_reduce(min, fs, isempty(have) ? -1 : maximum(have))
    rank_reduce(&, fs, n >= 0 && n in have) || error(
        "no checkpoint in $(ck.from) that every rank of $(ck.nranks) has whole")
    c = deserialize(joinpath(ck.from, checkpoint_name(ck, n)))
    c.args == checkpoint_args() || error(
        "the checkpoint was written by a run with the options $(join(c.args, ' ')), " *
        "not $(join(checkpoint_args(), ' '))")
    return c
end

abspath(PROGRAM_FILE)==(@__FILE__) && binary_main()
