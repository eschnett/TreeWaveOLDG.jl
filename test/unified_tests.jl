# Every stored state is unified (TreeAMR's rule of 2026-12-01, its
# `docs/src/unified.md`; "A unified state" in `CODE.md`): every copy of
# a shared point holds the value the fill would give it. This package's
# sets are element-centered, which have no shared points: the two face
# nodes at one position are two elements' own nodes, whose jump is the
# scheme's. So TreeAMR's `unify!` must change no bit of any state the
# package stores, on every kind of face it uses, and the right-hand side
# needs no `unify!(du, …)` at its end. These tests hold that.
#
# The check is TreeAMR's `isunified` (0.3.3), which is
# `isequal(u, unify!(copy(u), fs, schedule))` without the copy.

using IMEXRungeKutta: step!

# The seven-patch ball's Dirichlet data: zero for `u` and its derivatives.
zero_ball_data(x, t) = (0.0, 0.0, 0.0, 0.0)

isunified_state(u, p::WaveProblem) = isunified(u, p.fs, p.schedule)

# Steps `p` from `u0` and asserts after each step that the state and its
# rate are unified.
function check_unified_steps(p::WaveProblem, u0; steps=4)
    dt = oldg_timestep(p; cfl=1 // 2)
    integ = wave_integrator(p, u0, 0.0, steps * dt; dt=dt)
    du = similar(u0)
    ok = isunified_state(u0, p)
    for _ in 1:steps
        step!(integ)
        wave_rhs!(du, integ.u, p, integ.t)
        ok &= isunified_state(integ.u, p) && isunified_state(du, p)
    end
    return ok
end

# A deterministic irregular state of `p`, `v` truncated.
function irregular_state(p::WaveProblem)
    u = statevector(p.fs)
    u .= sin.(0.7 .* (1:length(u)) .+ 0.3)
    return truncate_state!(u, p)
end

@testset "unify! changes no bit of a state on any kind of face the package uses" begin
    # Guards the claim that the package keeps TreeAMR's unified-state rule
    # without calling `unify!`: a set that is not element-centered, or a
    # TreeAMR that took an element set's face nodes as shared points, would
    # give a state whose copies `unify!` rewrites, and its readers (norms,
    # the indicator, outputs) would read drifted copies.
    el = Element(Float64, 3)
    @testset "$name" for (name, p) in (
        ("refined brick, 2D", WaveProblem(wave_forest(Float64, Val(2), 3, 2; roots=3,
                                                      refined=true), el)),
        ("refined brick, 3D", WaveProblem(wave_forest(Float64, Val(3), 3, 2; roots=3,
                                                      refined=true), el)),
        ("reflecting refined box", WaveProblem(wave_forest(Float64, Val(2), 3, 2; roots=3,
                                                           refined=true, reflecting=true),
                                               el)),
        ("annulus",
         let (forest, geo) = annulus_forest(Float64, 3, 2; roots=(2, 1))
             WaveProblem(forest, el; geometry=geo)
         end),
        ("seven-patch ball, Dirichlet",
         let (forest, geo) = sevenpatch_forest(Float64, 3, 2; roots=(2, 2))
             WaveProblem(forest, el; geometry=geo, boundary=zero_ball_data)
         end),
        ("seven-patch ball, radiative",
         let (forest, geo) = sevenpatch_forest(Float64, 3, 2; roots=(2, 2))
             WaveProblem(forest, el; geometry=geo, boundary=RadiativeBoundary())
         end))
        @test check_unified_steps(p, irregular_state(p))
    end
end

@testset "A state gathered after a regrid is unified without a fill" begin
    # Guards the regrid recipe ("The driver"): TreeAMR's own recipe fills
    # or unifies the working array before `gather!`, which an element set
    # does not need, since the transfer writes owned nodes only and a
    # fill writes ghosts. A coarsening or refinement that left a block's
    # face nodes out of step would show here.
    el = Element(Float64, 3)
    for reflecting in (false, true)
        forest = wave_forest(Float64, Val(2), 3, 2; roots=4, reflecting=reflecting)
        p = WaveProblem(forest, el)
        scatter!(p.fs, irregular_state(p))
        flags = flag_blocks(forest) do b, k
            ext = block_extent(forest, k)
            all(d -> 1 / 4 < (ext[d][1] + ext[d][2]) / 2 < 3 / 4, 1:2) ? Refine : Keep
        end
        @test regrid!(forest, p.fs => p.schedule; flags=flags)
        rebuilt = WaveProblem(p.fs, el)
        u = statevector(rebuilt.fs)
        gather!(u, rebuilt.fs)
        truncate_state!(u, rebuilt)
        @test check_unified_steps(rebuilt, u)
    end
end
