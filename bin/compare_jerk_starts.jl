# Two comparisons of the instantaneous closure's jerk start and tolerance
# on the --m7-baseline enriched ball:
#
#     julia -t 192,0 --project=. bin/compare_jerk_starts.jl fields HDIV REF OTHER...
#     julia -t 192,0 --project=. bin/compare_jerk_starts.jl time HDIV CHECKPOINT STEPS
#
# `fields` takes checkpoints of one step from runs that differ in the
# solver, and compares each OTHER with REF: the reconstructed field and
# momentum, the grid's remainder and `W Σ_k Ψ̂_k` with its rate, at every
# node of the quintic cube, and the remainders outside it, where the
# window is zero. `time` steps every solver from one checkpoint on one
# node, a step of each in turn, so that they share the node's speed.
include(joinpath(@__DIR__, "profile_trial.jl"))
using TreeWaveOLDG: resume_integrator!

# The analytic field and momentum at a cube's node, along `jets`.
function analytic_at(p, jets, x)
    W = p.window(x)
    iszero(W) && return SVector(0.0, 0.0)
    G = sum(k -> TW.field_of_order(p.models[k], x, jets[k], 3), eachindex(jets))
    return W * SVector(TW.val(G), TW.part(G))
end

function accepted_jets(p, u, t)
    state = TW.solve_instant!(nothing, nothing, p, u, t; acceleration_only=true)
    return TW.nominal_state(p.motion.proxy, state)
end

function compare_fields(hdiv, ref, others)
    s = baseline_ball(hdiv)
    p = s.inner
    fs, el = p.wave.fs, p.wave.element
    N = fs.forest.N
    r = deserialize(ref)
    jets = accepted_jets(p, r.u, r.t)
    a = statearray(field_state(r.u, p), fs)
    dx = p.sourceball.spacings
    println("t ", r.t, ", step ", r.nstep, ", particles ", particle_state(r.u, p))
    for file in others
        o = deserialize(file)
        o.nstep == r.nstep && length(o.u) == length(r.u) || error("$file is not at REF's step")
        ojets = accepted_jets(p, o.u, o.t)
        b = statearray(field_state(o.u, p), fs)
        parts = Vector{Any}(undef, TW.nblocks(fs))
        Threads.@threads for l in 1:TW.nblocks(fs)
            top, at, sq, norm2 = zero(SVector{2,Float64}), zeros(2), zeros(2), zeros(2)
            for I in CartesianIndices((N, N, N))
                x = SVector{3}(TW.node_coordinates(fs, el, l, Tuple(I)))
                A, B = analytic_at(p, jets, x), analytic_at(p, ojets, x)
                w = TW.node_weight(I, dx[l], el, Val(3))
                for v in 1:2
                    d = abs((b[I, v, l] - a[I, v, l]) + (B[v] - A[v]))
                    if d > top[v]
                        top = Base.setindex(top, d, v)
                        at[v] = minimum(k -> norm(x - SVector(map(TW.val, jets[k].z))),
                                        eachindex(jets))
                    end
                    sq[v] += w * d^2
                    norm2[v] += w * (a[I, v, l] + A[v])^2
                end
            end
            parts[l] = (; top, at, sq, norm2)
        end
        println(basename(dirname(dirname(file))), " against REF")
        for (v, name) in ((1, "field"), (2, "momentum"))
            q = parts[argmax(map(x -> x.top[v], parts))]
            l2, whole = (sqrt(sum(x -> getproperty(x, f)[v], parts)) for f in (:sq, :norm2))
            println("  ", rpad(name, 10), "cube: largest ", q.top[v], " at ", q.at[v],
                    " from a particle; L2 ", l2, " of ", whole, ", relative ", l2 / whole)
        end
        tail = (s.start + 1):length(r.u)
        n = s.blocksize ÷ 2
        for (v, name) in ((1, "field"), (2, "momentum"))
            inside(i) = isodd((i - s.start - 1) ÷ n) == (v == 2)
            d = sqrt(sum(i -> inside(i) ? (o.u[i] - r.u[i])^2 : 0.0, tail))
            m = maximum(i -> inside(i) ? abs(o.u[i] - r.u[i]) : 0.0, tail)
            whole = sqrt(sum(i -> inside(i) ? r.u[i]^2 : 0.0, tail))
            println("  ", rpad(name, 10), "outside: largest ", m, "; relative rms ", d / whole)
        end
    end
    return nothing
end

const SOLVERS = (("past 1e-10", :past, 1e-10), ("proxy 1e-10", :proxy, 1e-10),
                 ("proxy 1e-12", :proxy, 1e-12))

function time_solvers(hdiv, file, steps)
    s = baseline_ball(hdiv)
    ck = deserialize(file)
    runs = map(SOLVERS) do (name, start, tol)
        r = with_solver(s, start, tol)
        integ = enriched_integrator(r, placed_state(r, ck.u), 96.5, enriched_timestep(r, 0.5))
        resume_integrator!(integ, ck.u, ck.nstep)
        (; name, space=r, integ, step=Float64[], solve=Float64[], count=Int[])
    end
    ck = nothing
    for n in 1:(steps + 2), j in 1:3
        r = runs[mod1(n + j, 3)]                    # each solver goes first in turn
        scratch = r.space.inner.motion.motion.scratch
        before = scratch.seconds[:solve]
        sec = @elapsed EB.step!(r.integ)
        n <= 2 && continue
        push!(r.step, sec)
        push!(r.solve, scratch.seconds[:solve] - before)
        push!(r.count, scratch.last.projections)
    end
    # The acceleration's solve alone, to the old and the new tolerance.
    q, integ = s.inner, first(runs).integ
    for tol in (1e-10, 1e-12)
        sec, _, _ = measure(() -> TW.solve_instant!(nothing, nothing, q, integ.u, integ.t;
                                acceleration_only=true, acceleration_tol=tol), 20)
        println("acceleration to ", tol, ": ", round(1e3sec; digits=2), " ms a stage")
    end
    println("hdiv ", hdiv, ", ", steps, " steps of each to t ", first(runs).integ.t)
    for r in runs
        println("  ", rpad(r.name, 12), " step median ", round(median(r.step); digits=4),
                " mean ", round(mean(r.step); digits=4), " s; solve median ",
                round(median(r.solve); digits=4), " mean ", round(mean(r.solve); digits=4),
                " s; evaluations in the last stage ", round(mean(r.count); digits=2))
    end
    return nothing
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    hdiv = parse(Int, ARGS[2])
    if ARGS[1] == "fields"
        compare_fields(hdiv, ARGS[3], ARGS[4:end])
    elseif ARGS[1] == "time"
        time_solvers(hdiv, ARGS[3], parse(Int, ARGS[4]))
    else
        error("usage: fields HDIV REF OTHER... | time HDIV CHECKPOINT STEPS")
    end
end
