# Where a jerk trial of the instantaneous M7 closure spends its time, on
# the --m7-baseline enriched ball, from a production checkpoint. Run on a
# CPU node:
#
#     julia -t 192,0 --project=. bin/profile_trial.jl CHECKPOINT [HDIV] [REPEATS] [PROFILE]
#
# It times each piece of one local trial and of the full assembly the
# same way `sourced_rates!` runs them, with the median over REPEATS (5)
# of the wall clock, the GC time and the bytes allocated, the sizes of
# the element lists and the whole closure solve; with a PROFILE path it
# also writes a flat sampling profile of the trials there.
include(joinpath(@__DIR__, "binary.jl"))
using Serialization, Statistics, Profile

const TW = TreeWaveOLDG

function baseline_ball(hdiv)
    w0, width = 4.0, 3.0
    wave = ball_wave(hdiv, 3, w0; R1=100.0, hshell=1.0, P=3, align=width, finest=w0)
    q, ℓ, v = sqrt(0.005), 1e-3, 0.2
    ms = (ParticleModel(; Q=q, ℓ, M=1.0), ParticleModel(; Q=-q, ℓ, M=1.0))
    f, past = newtonian_binary(ms, 1.0, v; centre=OFFSET, past=30.0, ramp=10.0, n=4,
                               inspiral=true)
    dyn = Dynamic((NoForce(), NoForce()), past; interaction=f, onset=2π/(2v), n2=4,
                  source_tol=0.1, source_addot=:solved, source_tau=2.0)
    motion = Instantaneous(dyn, RelativeForceProxy(); truncate_first=true)
    outer = InspiralProblem(wave, ms, Window(OFFSET, 1.25, 2.5; continuity=4), motion;
                            order=3)
    return enriched_ball(outer, width, hdiv, w0)
end

# The same enriched ball, its workspaces shared, with another start and
# tolerance of the jerk solve and a solver record of its own.
function with_solver(s, jerk_start, tol)
    p = s.inner
    m = p.motion.motion
    dyn = Dynamic(m.external, m.past; m.interaction, m.onset, m.n2, m.rule, tol,
                  m.source_tol, m.source_addot, m.source_tau, m.predictor_external)
    motion = Instantaneous(dyn, p.motion.proxy; p.motion.truncate_first, jerk_start)
    inner = InspiralProblem(p.wave, p.models, p.window, motion; p.order)
    return EnrichedBall(s.outer, inner, s.width, s.faces, s.blocks, s.low, s.rate, s.base,
                        s.start, s.blocksize, Dict(k => 0.0 for k in ENRICHED_PARTS))
end

# The median over `n` calls of `f()`, after one to warm up: seconds, GC
# seconds and bytes.
function measure(f, n)
    f()
    rs = [@timed(f()) for _ in 1:n]
    return (median(r.time for r in rs), median(r.gctime for r in rs),
            median(r.bytes for r in rs))
end

row(name, (s, gc, bytes)) =
    println(rpad(name, 34), lpad(string(round(1e3s; digits=2)), 10), " ms",
            lpad(string(round(1e3gc; digits=2)), 10), " ms GC",
            lpad(string(round(bytes / 2^20; digits=1)), 10), " MiB")

function pieces(label, rates, base, p, state, plan, shared, n)
    println("== ", label)
    a = statearray(rates, p.wave.fs)
    P1 = TW.order(p.wave.element) + 1
    E = p.wave.fs.forest.N ÷ P1
    blocks = shared.blocks
    one_ = one(eltype(a))
    row("instant_sources", measure(() -> TW.instant_sources(p, state), n))
    S = TW.paired_source(first(TW.instant_sources(p, state)))
    row("zero the blocks", measure(n) do
        Threads.@threads for b in blocks
            fill!(selectdim(a, 5, b), 0.0)
        end
    end)
    row("far rule", measure(() -> TW.project_far_list!(a, plan, p.tables, S,
                                                         p.scratch.points, one_,
                                                         Val(:both)), n))
    row("graded rule", measure(() -> TW.project_graded!(a, plan, p.tables, S, one_,
                                                          Val(:both)), n))
    row("near: segments only", measure(() -> TW.near_segments(plan, p.tables, Val(3)), n))
    row("near rule (with segments)", measure(() -> TW.project_near!(a, plan, p.tables, S,
                                                                      one_, Val(:both)), n))
    row("average_shared! u and v", measure(n) do
        for i in 1:2
            TW.average_shared!(a, shared, i, Val(P1))
        end
    end)
    row("truncate u's rate", measure(() -> TW.launch_truncation!(plan.backend, a,
                                                                 p.wave.element, p.wave, E,
                                                                 1, blocks), n))
    ua = statearray(base, p.wave.fs)
    row("add the wave rate", measure(n) do
        Threads.@threads for b in blocks
            selectdim(a, 5, b) .+= selectdim(ua, 5, b)
        end
    end)
    row("truncate v's rate", measure(() -> TW.launch_truncation!(plan.backend, a,
                                                                 p.wave.element, p.wave, E,
                                                                 2, blocks), n))
    row("grid_moments, both bodies", measure(() -> map(k -> TW.grid_moments(p, rates, state, k),
                                                       (1, 2)), n))
    return nothing
end

function profile_trial(path; hdiv=4, n=5, profile=nothing)
    t0 = time()
    s = baseline_ball(hdiv)
    println("setup ", round(time() - t0; digits=1), " s, threads ", Threads.nthreads())
    ck = deserialize(path)
    u = placed_state(s, ck.u)
    t = ck.t
    p = s.inner
    dyn = p.motion.motion
    du = placed_state(s, zero(u))
    rates = field_state(du, p)
    enriched_wave!(s, u, t)
    base = s.base
    # The stage's converged jets, which every timed piece below reads.
    state = TW.solve_instant!(rates, base, p, u, t)
    rec = dyn.scratch.last
    println("t ", t, ", step ", ck.nstep, ", trials ", rec.projections, ", iterations ",
            rec.iterations)
    row("whole closure solve", measure(() -> TW.solve_instant!(rates, base, p, u, t), n))
    plan = TW.instant_plan(p, state)
    trial = TW.trial_plan(p, plan)
    trial === nothing && error("no local trials on this problem")
    row("instant_plan", measure(() -> TW.instant_plan(p, state), n))
    row("trial_plan", measure(() -> TW.trial_plan(p, plan), n))
    sub = trial.subset
    for (name, q) in (("full", plan), ("trial", sub))
        segments, items = TW.near_segments(q, p.tables, Val(3))
        println(name, ": far ", length(q.far), ", graded ", map(length, q.graded),
                ", near ", length(q.near), " (", length(segments), " segments, ",
                length(items), " outer points)")
    end
    println("shared blocks: full ", length(p.shared.blocks), ", trial ",
            length(trial.shared.blocks))
    row("trial sourced_rates!", measure(() -> TW.sourced_rates!(rates, base, p, state, plan,
                                                                trial), n))
    row("full sourced_rates!", measure(() -> TW.sourced_rates!(rates, base, p, state, plan), n))
    row("differentiated_moments, both", measure(() -> map(k -> TW.differentiated_moments(
        p, field_state(u, p), state, k), (1, 2)), n))
    pieces("a trial, by piece", rates, base, p, state, sub, trial.shared, n)
    pieces("the full assembly, by piece", rates, base, p, state, plan, p.shared, n)
    if profile !== nothing
        Profile.init(n=10^7, delay=0.002)
        Profile.clear()
        @profile for _ in 1:20
            TW.sourced_rates!(rates, base, p, state, plan, trial)
        end
        open(profile, "w") do io
            Profile.print(IOContext(io, :displaysize => (100000, 300)); format=:flat,
                          sortedby=:count, mincount=20)
        end
        println("profile written to ", profile)
    end
    return nothing
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    profile_trial(ARGS[1]; hdiv=length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 4,
                  n=length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 5,
                  profile=length(ARGS) >= 4 ? ARGS[4] : nothing)
end
