# What starting the instantaneous closure's jerk from the proxy saves.
# Evolves the --m7-baseline binary with the jerk started from the past's,
# and at each sampled stage solves the same stage twice more: from the
# proxy's jerk, and from it to a tolerance of 1e-12, the reference for
# both errors. The extra solves write their own buffer, so the evolution
# is that of the past's start.
#
#     julia -t 192,0 --project=. bin/jerk_start.jl CHECKPOINT|start HDIV STEPS EVERY OUT
#
# From CHECKPOINT, or from the initial data with `start`, it takes STEPS
# steps and samples every stage of each EVERY-th, and every stage at which
# a particle is within 2ℓ of an element face. OUT gets a row per sampled
# stage; a summary goes to stdout, the stages by hand-over and crossing.
include(joinpath(@__DIR__, "profile_trial.jl"))
using TreeWaveOLDG: resume_integrator!

const COLUMNS = ("t", "sigma", "face", "e_past", "e_proxy", "gap_past", "gap_proxy",
                 "rate_gap", "n_past", "n_proxy", "n_tight", "s_past", "s_proxy",
                 "s_tight", "steps_past", "steps_proxy", "steps_tight")

struct Probe{S,F}
    space::S
    rates::Vector{Float64}
    sample::F
    rows::Vector{NamedTuple}
end

jerk_gap(a, b) = maximum(k -> maximum(abs, a[k].ȧ - b[k].ȧ), eachindex(a))

# The largest difference of two state vectors, by chunks on the threads.
function largest_gap(a, b)
    parts = collect(Iterators.partition(eachindex(a), cld(length(a), Threads.nthreads())))
    gaps = zeros(length(parts))
    Threads.@threads for i in eachindex(parts)
        gaps[i] = maximum(j -> abs(a[j] - b[j]), parts[i])
    end
    return maximum(gaps)
end

# The least distance of a particle's coordinate from an element face of
# the quintic cube, whose faces are the multiples of the element width.
function face_distance(p, u, hdiv)
    return minimum(particle_state(u, p)) do (z, _)
        minimum(x -> abs(x - round(x * hdiv) / hdiv), z)
    end
end

function probed_rhs!(du, u, probe, t)
    s = probe.space
    p = s.inner
    m = p.motion.motion
    before = m.scratch.seconds[:solve]
    enriched_rhs!(du, u, s, t)
    face = face_distance(p, u, inv(p.sourceball.hₑ))
    (t > 0 && probe.sample(t, face)) || return nothing
    s_past = m.scratch.seconds[:solve] - before
    rec = m.scratch.last
    # The proxy's jerk at the solved acceleration, where its start is.
    guess = TW.proxy_fields(p.motion.proxy, rec.trajs)
    function solve(; kwargs...)
        try
            sec = @elapsed TW.solve_instant!(probe.rates, s.base, p, u, t;
                                             jerk_start=:proxy, kwargs...)
            return m.scratch.last, sec
        catch err
            err isa ErrorException || rethrow()
            println("no convergence at t = ", t, ": ", err.msg)
            return nothing, NaN
        end
    end
    proxy, s_proxy = solve()
    gap = proxy === nothing ? NaN :
          largest_gap(probe.rates, field_state(du, p))
    tight, s_tight = solve(tol=1e-12)
    m.scratch.last = rec
    (proxy === nothing || tight === nothing) && return nothing
    push!(probe.rows, (; t, sigma=TW.handover(m, t), face,
                       e_past=jerk_gap(m.past.path(t), tight.trajs),
                       e_proxy=jerk_gap(guess, tight.trajs),
                       gap_past=jerk_gap(rec.trajs, tight.trajs),
                       gap_proxy=jerk_gap(proxy.trajs, tight.trajs), rate_gap=gap,
                       n_past=rec.projections, n_proxy=proxy.projections,
                       n_tight=tight.projections, s_past, s_proxy, s_tight,
                       steps_past=join(rec.jerk_steps, ','),
                       steps_proxy=join(proxy.jerk_steps, ','),
                       steps_tight=join(tight.jerk_steps, ',')))
    return nothing
end

quantiles(x) = join((string(round(quantile(x, q); sigdigits=3)) for q in (0.0, 0.5, 0.9, 1.0)),
                    "  ")
counts(x) = join(("$n:$(count(==(n), x))" for n in sort(unique(x))), " ")

function summarize(rows, ℓ)
    groups = ("hand-over" => r -> r.sigma < 1, "free" => r -> r.sigma == 1,
              "crossing" => r -> r.face < ℓ)
    for (name, f) in groups
        g = filter(f, rows)
        isempty(g) && continue
        println("== ", name, ": ", length(g), " stages; least, median, 90 %, largest")
        for key in (:e_past, :e_proxy, :gap_past, :gap_proxy, :rate_gap)
            println("  ", rpad(key, 12), quantiles(getproperty.(g, key)))
        end
        for (n, s) in ((:n_past, :s_past), (:n_proxy, :s_proxy), (:n_tight, :s_tight))
            println("  ", rpad(n, 12), counts(getproperty.(g, n)), "; mean ",
                    round(mean(getproperty.(g, n)); digits=3), ", mean solve ",
                    round(1e3mean(getproperty.(g, s)); digits=1), " ms, median ",
                    round(1e3median(getproperty.(g, s)); digits=1), " ms")
        end
    end
    return nothing
end

function jerk_start(from, hdiv, steps, every, out)
    tend = 96.5
    s = with_solver(baseline_ball(hdiv), :past, 1e-10)
    dt = enriched_timestep(s, 0.5)
    ck = from == "start" ? nothing : deserialize(from)
    u = ck === nothing ? enriched_initial(s, Window(OFFSET, 200.0, 210.0; continuity=4)) :
        placed_state(s, ck.u)
    ℓ = maximum(m -> m.ℓ, s.inner.models)
    step = Ref(0)
    probe = Probe(s, similar(s.base), (t, face) -> step[] % every == 0 || face < 2ℓ,
                  NamedTuple[])
    limit!(u, integ, probe, t) = enriched_limit!(u, integ, probe.space, t)
    integ = EB.init(EB.IMEXProblem(probed_rhs!, nothing, u, (0.0, tend), probe), EB.RK4();
                    dt, stage_limiter=limit!, step_limiter=limit!, alias_u0=true,
                    partition=enriched_partition(s))
    ck === nothing || resume_integrator!(integ, ck.u, ck.nstep)
    println("hdiv ", hdiv, ", t ", integ.t, ", dt ", integ.dt, ", steps ", steps)
    open(out, "w") do io
        println(io, join(COLUMNS, '\t'))
        written = 0
        for n in 0:(steps - 1)
            step[] = n
            EB.step!(integ)
            for r in probe.rows[(written + 1):end]
                println(io, join((getproperty(r, Symbol(c)) for c in COLUMNS), '\t'))
            end
            written = length(probe.rows)
            flush(io)
        end
    end
    println("reached t ", integ.t)
    summarize(probe.rows, ℓ)
    return nothing
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    jerk_start(ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3]), parse(Int, ARGS[4]), ARGS[5])
end
