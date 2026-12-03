# What a source written with a wrong `ä` does to the forces: the open
# item at the end of "What the predictor's `ä` costs" in `CODE.md`, and
# the question that decides whether a closure's forces should read the
# source's `ä` (the field that is evolved) or the actual one, at the
# thread count Julia was started with:
#
#     julia -t N,0 --project=. bin/addot_mismatch.jl [--hdiv=2] [--levels=3] \
#         [--w0=4] [--order=3] [--tend=6] [--cfl=0.5] [--v=0.2] [--d=1] \
#         [--q2=0.005] [--ell=1e-3] [--eps=1] [--direction=a|adot|drag] \
#         [--window=1.25,2.5] [--fevery=1]
#
# Two runs of the binary's prescribed circle (`binary_circular_motion`,
# separation `d`, each particle at speed `v`, charges `±√q2`, `M = 1`,
# about `bin/prescribed.jl`'s offset centre, the window `--window` about
# it) step side by side on one grid from the retarded field of the circle
# (inside the whole box). Run A writes the source with the path's exact
# jets. Run B writes it with a misstated `ä`, `δä = ä − ä_B` of size
# `eps |ä|`: with `--direction=a`, the default, `ä`, `a⃛` and `a⃜` scaled
# by `1 + eps`, so `δä = −eps ä`; with `--direction=adot`, `eps Ω` times
# `ȧ`, `ä` and `a⃛` added to them, so `δä = −eps Ω ȧ`, along `−ȧ` as the
# predictor's bias toward `ȧ` is. On the circle `|ä| = Ω|ȧ|`, and either
# way `ä_B` is a smooth function of time whose rates are `a⃛_B` and `a⃜_B`,
# as the predictor's are: the source then misstates only how `ȧ` changes,
# as a closure's source does with the predictor's `ä`. Its total field
# obeys the field equation with the extra source
# `σ = W(∂ₜ² − 𝒟²)Ψ̂ ≈ W ∂Ψ/∂a·(ä − ä_B)`. With `--direction=drag` the
# three take `eps Ω`, `4 eps Ω` and `13.5 eps Ω` times `ȧ`, `ä` and `a⃛`,
# the pattern of the predictor's missing drag (`−0.035q²`, `−0.14q²`,
# `−0.45q²` in "The predictor's drag" in `CODE.md`). Their rates are then
# not each other's, as the predictor's are not the motion's, and `σ`
# gains the parts through `∂Ψ/∂ä`. The wide window, `2.5,5`, needs a
# finest cube that holds its ball, `--w0=8`.
#
# The particles' paths are the same in both runs, so the force each
# should feel is run A's, `F_A = grid_A + cf(J)`, with `cf` the own and
# the other particle's closed forms (`own_force`, `other_force`) along
# jets `J`. In run B a closure can read
#
# - the actual `ä` (the present closure, which reads the solved `ä`):
#   `grid_B + cf(J)`, off from `F_A` by `Dgrid = grid_B − grid_A`;
# - the source's `ä` (the proposal): `grid_B + cf(J_B)`, off by
#   `Fsig = Dgrid − dF`, with `dF = cf(J) − cf(J_B)`.
#
# At `t = 0` both runs hold the same total field, so `Dgrid ≈ dF` and
# `Fsig ≈ 0`. If the remainder of run B keeps the near field of
# `ä − ä_B` (`Φ⁽³⁾[ä − ä_B]`, "left to the remainder"), `Fsig` stays near
# zero and the source's `ä` is the right one to read. If instead the
# total field relaxes to the near field of the source's `ä`, `Fsig`
# goes to about `−dF` (plus what the window's edge adds) within a light
# crossing of the window, and the actual `ä` is the one to read. Neither
# holds: along `ä`, `Fsig` settles at about `1.6 dF`, and along `ȧ` at
# about `3.9 dF`. In the drag pattern the parts of `σ` through `a⃛` and
# `a⃜` nearly cancel `ä`'s with the standard window (`Fsig ≈ −0.08 dF`)
# and swamp them with the wide one (`Fsig ≈ −38 dF`) ("Which `ä` the
# forces should read" in `CODE.md`).
#
# Prints a header row, then one tab-separated row per quantity:
#
#     threads hdiv levels w0 order eps direction window t quantity value
#
# At `t = 0`: `nodes`, `steps`, `dt`, `rr` (the radiation reaction
# `(q2/12π)|ȧ|` of one particle, which normalizes every force below),
# `Omega`. Every `fevery` steps, for particle `k` and the component `c`
# along its acceleration (`r`, inward), velocity (`t`) and their normal
# (`n`), each over `rr`: `FA_<c><k>` (run A's total force), `Dgrid_<c><k>`,
# `dF_<c><k>` with its own and other parts `dFown_<c><k>` and
# `dFoth_<c><k>`, and `Fsig_<c><k>`.

using TreeWaveOLDG
using TreeWaveOLDG: SVector, step!, statelength
using LinearAlgebra: dot, norm

include(joinpath(@__DIR__, "prescribed.jl"))   # `box`, `OFFSET`, `option`, `emit`

# A path whose `ä`, `a⃛` and `a⃜` are `s` times another path's plus `k₀`,
# `k₁` and `k₂` times its `ȧ`, `ä` and `a⃛`. With `k₀ = k₁ = k₂` they stay
# each other's rates.
struct MisstatedJets{P,T}
    path::P
    s::T
    k₀::T
    k₁::T
    k₂::T
end

(p::MisstatedJets)(t) =
    map(j -> Trajectory(; z=j.z, v=j.v, a=j.a, ȧ=j.ȧ, ä=p.s * j.ä + p.k₀ * j.ȧ,
                        a⃛=p.s * j.a⃛ + p.k₁ * j.ä, a⃜=p.s * j.a⃜ + p.k₂ * j.a⃛),
        p.path(t))

# The own and the other particle's closed-form forces on each particle
# along the jets `trs`.
function closed_forms(ms, trs, rule, order)
    own = map((m, tr) -> own_force(m, tr, rule; order)[1], ms, trs)
    oth = ntuple(k -> sum(other_force(ms[k], trs[k], ms[b], trs[b], rule; order)[1]
                          for b in eachindex(ms) if b != k), length(ms))
    return own, oth
end

function components(F, tr)
    r̂ = tr.a / norm(tr.a)
    t̂ = tr.v / norm(tr.v)
    n̂ = SVector(r̂[2] * t̂[3] - r̂[3] * t̂[2], r̂[3] * t̂[1] - r̂[1] * t̂[3],
                r̂[1] * t̂[2] - r̂[2] * t̂[1])
    return (r=dot(F, r̂), t=dot(F, t̂), n=dot(F, n̂))
end

function main_mismatch()
    hdiv = parse(Int, option("hdiv", "2"))
    levels = parse(Int, option("levels", "3"))
    w0 = parse(Float64, option("w0", "4"))
    order = parse(Int, option("order", "3"))
    tend = parse(Float64, option("tend", "6"))
    cfl = parse(Float64, option("cfl", "0.5"))
    v = parse(Float64, option("v", "0.2"))
    d = parse(Float64, option("d", "1"))
    q2 = parse(Float64, option("q2", "0.005"))
    ℓ = parse(Float64, option("ell", "1e-3"))
    ε = parse(Float64, option("eps", "1"))
    direction = option("direction", "a")
    direction in ("a", "adot", "drag") ||
        error("--direction is a, adot or drag, got $direction")
    window = option("window", "1.25,2.5")
    R₁, R₂ = parse.(Float64, split(window, ","))
    fevery = parse(Int, option("fevery", "1"))
    P = 3

    forest, L = box(hdiv, levels, w0)
    wave = WaveProblem(forest, Element(Float64, P))
    c = SVector(L / 2, L / 2, L / 2)
    o = c + OFFSET
    q = sqrt(q2)
    ms = (ParticleModel(; Q=q, ℓ, M=1.0), ParticleModel(; Q=-q, ℓ, M=1.0))
    base = binary_circular_motion(o, d / 2, v).path
    w = Window(o, R₁, R₂; continuity=P + 1)
    Ω = 2v / d
    s, k₀, k₁, k₂ = direction == "a" ? (1 + ε, 0.0, 0.0, 0.0) :
                    direction == "adot" ? (1.0, ε * Ω, ε * Ω, ε * Ω) :
                    (1.0, ε * Ω, 4ε * Ω, 13.5ε * Ω)
    # Both runs share the wave problem: every right-hand side scatters
    # into its field sets anew.
    pA = InspiralProblem(wave, ms, w, Prescribed(base); order)
    pB = InspiralProblem(wave, ms, w, Prescribed(MisstatedJets(base, s, k₀, k₁, k₂));
                         order)
    # The retarded field of the circle in the whole box.
    retarded = Window(c, L, 1.2L; continuity=4)
    dt = oldg_timestep(wave; cfl)
    integA = inspiral_integrator(pA, inspiral_initial_state(pA; retarded), 0.0, tend; dt)
    integB = inspiral_integrator(pB, inspiral_initial_state(pB; retarded), 0.0, tend; dt)
    rule = SupportRule(Float64)

    tag = (hdiv, levels, w0, order, ε, direction, window)
    println(join(("threads", "hdiv", "levels", "w0", "order", "eps", "direction", "window",
                  "t", "quantity", "value"), '\t'))
    emit(tag..., 0.0, "nodes", statelength(wave.fs) ÷ 2)
    emit(tag..., 0.0, "steps", integA.nsteps)
    emit(tag..., 0.0, "dt", integA.dt)
    tr0 = base(0.0)[1]
    rr = q2 / 12π * norm(tr0.ȧ)
    emit(tag..., 0.0, "rr", rr)
    emit(tag..., 0.0, "Omega", Ω)

    function record(t)
        J, JB = base(t), pB.motion.path(t)
        gA = particle_forces(pA, integA.u, t)
        gB = particle_forces(pB, integB.u, t)
        ownA, othA = closed_forms(ms, J, rule, order)
        ownB, othB = closed_forms(ms, JB, rule, order)
        for k in eachindex(ms)
            parts = ("FA" => gA[k] + ownA[k] + othA[k],
                     "Dgrid" => gB[k] - gA[k],
                     "dF" => ownA[k] + othA[k] - ownB[k] - othB[k],
                     "dFown" => ownA[k] - ownB[k],
                     "dFoth" => othA[k] - othB[k],
                     "Fsig" => (gB[k] - gA[k]) - (ownA[k] + othA[k] - ownB[k] - othB[k]))
            for (name, F) in parts
                C = components(F, J[k])
                for (cn, value) in pairs(C)
                    emit(tag..., t, "$(name)_$(cn)$k", value / rr)
                end
            end
        end
        return nothing
    end

    record(integA.t)
    while integA.nstep < integA.nsteps
        step!(integA)
        step!(integB)
        integA.t == integB.t || error("the runs' times differ: $(integA.t), $(integB.t)")
        (integA.nstep % fevery == 0 || integA.nstep == integA.nsteps) && record(integA.t)
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main_mismatch()
