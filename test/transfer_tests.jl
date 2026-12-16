# The transfer between particles and grid: the projection of a source onto
# the nodes, its adjoint pairing, the reconstruction of a grid function at
# a point, and the quadrature rules under them. A source the projection
# integrates wrongly near a particle drives the remainder with the wrong
# force, and a pairing that is not the projection's adjoint makes the
# particle's energy exchange with the field inconsistent, so the
# references here are independent of the rules they check.

using ForwardDiff
using LinearAlgebra: dot, norm
using StaticArrays

const TWT = TreeWaveOLDG

# A deterministic, irregular grid function, standing in for a random one.
irregular(n) = [sinpi(0.1 + 0.7548776662 * i^2) for i in 1:n]

# `⟨a, b⟩_w` over variable `var`, through TreeAMR's fold.
function weighted_inner(p::WaveProblem{T,D}, a, b, var) where {T,D}
    el = p.element
    return mesh_fold((acc, q) -> acc + TWT.node_weight(q.I, q.h, el, Val(D)) * q.u[1], +,
                     zero(T), p.fs, a .* b; vars=var)
end

# The elements of a problem as `(block, zero-based element, lo, hi)`.
function all_elements(p::WaveProblem{T,D}) where {T,D}
    P1 = TWT.order(p.element) + 1
    E = p.fs.forest.N ÷ P1
    list = []
    for b in 1:nblocks(p.fs), J in CartesianIndices(ntuple(_ -> E, D))
        key = blockkey(p.fs, b)
        e = Tuple(J) .- 1
        lo, hi = TWT.element_box(block_origin(p.fs.forest, key),
                                 spacing(T, p.fs.forest, key), e, Val(P1), Val(D))
        push!(list, (b, e, lo, hi))
    end
    return list
end

# An independent reference for `∫ f` over a box: composite Gauss–Legendre
# one dimension at a time, with breakpoints graded geometrically toward
# the peak `z` on the length `scale` and, where the line crosses a bump of
# radius `ℓ` (`nothing` for none), at the crossing and graded toward it.
# No sinh rule, no substitution.
const REF_X, REF_W = let (x, w) = gauss_nodes_weights(16)
    Float64.(x), Float64.(w)
end

function composite(g, a, b, breaks)
    pts = sort!(unique!([a; filter(x -> a < x < b, breaks); b]))
    acc = 0.0
    for k in 1:(length(pts) - 1)
        half = (pts[k + 1] - pts[k]) / 2
        for (x, w) in zip(REF_X, REF_W)
            acc += w * half * g(pts[k] + half * (1 + x))
        end
    end
    return acc
end

function reference_integral(f, lo, hi, z, scale, grades, ℓ, prefix=())
    d = length(prefix) + 1
    D = length(lo)
    breaks = [z[d] + s * scale * 2.0^k for k in grades for s in (-1, 1)]
    r² = sum((prefix[j] - z[j])^2 for j in 1:(d - 1); init=0.0)
    if ℓ !== nothing && r² < ℓ^2
        c = sqrt(ℓ^2 - r²)
        append!(breaks, [z[d] + s * c * (1 - 2.0^-k) for k in 0:12 for s in (-1, 1)])
    end
    g = d == D ? (x -> f(SVector((prefix..., x)...))) :
        (x -> reference_integral(f, lo, hi, z, scale, grades, ℓ, (prefix..., x)))
    return composite(g, lo[d], hi[d], breaks)
end

# A compact bump of radius ℓ in D dimensions, `C³` at its edge like ρ₀.
bump(r², ℓ) = r² < ℓ^2 ? (1 - r² / ℓ^2)^4 : zero(r²)

@testset "The tables are the BigFloat ones, rounded once" begin
    # Guards against building the transfer tables in the run's type, which
    # would lose digits in the irrational Gauss nodes and Lagrange values,
    # and against a Gauss rule that is not exact to degree 2n - 1.
    for n in (1, 2, 5, 12)
        x, w = gauss_nodes_weights(n)
        for k in 0:(2n - 1)
            @test sum(w .* x .^ k) ≈ (iseven(k) ? 2 / big(k + 1) : 0) atol = 1e-60
        end
        @test sum(w .* x .^ 2n) - 2 / big(2n + 1) < -1e-10
        @test Float64.(x) == -reverse(Float64.(x))
    end
    tb = TransferTables(BigFloat, 3)
    t32 = TransferTables(Float32, 3)
    rounded(v::Number) = Float32(v)
    rounded(v::Tuple) = map(rounded, v)
    fields(v) = map(f -> getfield(v, f), fieldnames(typeof(v)))
    for f in fieldnames(typeof(tb))
        a, b = getfield(t32, f), getfield(tb, f)
        @test (b isa Tuple{Vararg{TWT.GaussRule}} ? map(fields, a) == map(rounded ∘ fields, b) :
               a == rounded(b))
    end
    # The contraction table is the Lagrange table weighted, so the far rule
    # projects a polynomial of degree P - 1 onto its nodal values.
    t = TransferTables(Float64, 3)
    for i in 1:4, k in 1:6
        @test t.contract[i][k] ≈ t.gaussweights[k] * t.lagrange[k][i] / t.weights[i]
    end
end

@testset "The projection is consistent at order P" begin
    # Guards the far rule's points, its contraction one dimension at a
    # time, and the division by the node weight: for a smooth source,
    # `(P S)ₙ - S(xₙ)` falls at the scheme's order, as the lumped mass does.
    function projection_error(D, P, roots)
        forest = wave_forest(Float64, Val(D), P, 2; roots=roots)
        el = Element(Float64, P)
        p = WaveProblem(forest, el)
        t = TransferTables(Float64, P)
        # A product over a tuple, not a range: `S` runs in a kernel.
        S(x) = sinpi(2x[1]) * prod(ntuple(d -> d == 1 ? 1.0 : cospi(2x[d]),
                                          Val(length(x)))) + 0.3
        du = statevector(p.fs)
        du .= 0
        project_source!(du, p, t, S, (); ball=(SVector(ntuple(_ -> 0.5, D)), 2.0),
                        factor=1.0)
        fill_at_nodes!((x, v) -> v == 2 ? S(SVector(x)) : 0.0, p.fs, el)
        ref = statevector(p.fs)
        gather!(ref, p.fs)
        return quadrature_norm(p.fs, el, du .- ref; vars=2:2)
    end
    @tier_each dim_tier(D) @testset "$(D)D, P = $P" for D in (1, 2), P in (2, 3, 4)
        errs = [projection_error(D, P, roots) for roots in (2, 4, 8)]
        @test convergence_rate([1 / 2, 1 / 4, 1 / 8], errs) > P - 0.1
    end
    @tier :gate @testset "3D, P = 2" begin
        errs = [projection_error(3, 2, roots) for roots in (2, 4)]
        @test log2(errs[1] / errs[2]) > 2 - 0.2
    end
end

@testset "The projection is adjoint to the reconstruction" begin
    # Guards the identity the particle's energy exchange rests on,
    # `⟨P S, g⟩_w = ∫ S g_h`, for a source with a compact bump straddling
    # an element face (the nested rule split at its support), a
    # Lorentzian peak (the sinh rule), and a smooth part (the far rule
    # where the elements are far), against a graded composite rule.
    for (D, roots, ε, grades, tol) in ((1, 8, 0.1, -12:6, 1e-13),
                                       (2, 4, 0.1, -10:4, 1e-12),
                                       (3, 1, 0.25, -2:1, 1e-12))
        P = 3
        forest = wave_forest(Float64, Val(D), P, 2; roots=roots)
        el = Element(Float64, P)
        p = WaveProblem(forest, el)
        t = TransferTables(Float64, P)
        hₑ = minimum_spacing(forest) * (P + 1)
        ℓ = 0.05hₑ
        z = SVector(ntuple(d -> 0.5 + (d == 1 ? 0.3ℓ : 0.11d * hₑ), D))
        bumpD = D < 3                    # in 3D the reference is too slow for the bump
        S(x) = (r² = sum(abs2, x - z);
                cos(x[1]) + (bumpD ? bump(r², ℓ) / ℓ^D : 0.0) +
                ε * hₑ / (r² + (ε * hₑ)^2)^(D == 3 ? 1 : 1 / 2))
        du = statevector(p.fs)
        du .= 0
        s = ParticleSupport(z, zero(z), ℓ)
        project_source!(du, p, t, S, (s,); ball=(z, 10.0), factor=1.0)
        g = irregular(length(du))
        lhs = weighted_inner(p, du, g, 2)
        rhs = sum(all_elements(p)) do (b, e, lo, hi)
            gv = TWT.element_values(statearray(g, p.fs), b, e, 2, Val(P + 1))
            reference_integral(x -> S(x) * dot(gv, TWT.element_basis(t, lo, hi, x)), lo,
                               hi, z, bumpD ? ℓ : ε * hₑ, grades,
                               bumpD ? ℓ : nothing)
        end
        @test lhs ≈ rhs rtol = tol
    end
end

@testset "The near rule integrates the particle to 1e-12, at any size" begin
    # Guards the split at the support: the profile is only C³ at its edge,
    # where Gauss and sinh rules alike converge algebraically (5e-5 at
    # 128 points for ℓ/hₑ = 1e-3). Split there, `∫ ρ φₙ` is exact up to
    # the inner rule's order whatever ℓ/hₑ, for a particle at rest and a
    # moving one whose support straddles an element corner. The reference
    # is the ball rule in the rest frame, exact for `ρ` times a polynomial
    # of degree `P` per dimension, which is what the pairing of `P ρ` with
    # a polynomial `g` integrates; `g = 1` gives `Q/γ`.
    P = 3
    forest = wave_forest(Float64, Val(3), P, 2; roots=1)
    el = Element(Float64, P)
    p = WaveProblem(forest, el)
    t = TransferTables(Float64, P)
    hₑ = minimum_spacing(forest) * (P + 1)
    ys, ws = ball_rule(Float64, 12, 12)
    poly(x) = 1 + x[1] - 2x[2]^2 * x[3] + x[1]^3 * x[2]^3 * x[3]^3
    g = (fill_at_nodes!((x, v) -> poly(SVector(x)), p.fs, el);
         u = statevector(p.fs);
         gather!(u, p.fs);
         u)
    for ratio in (1e-1, 1e-2, 1e-3, 1e-4),
        v in (SVector(0.0, 0.0, 0.0), SVector(0.1, -0.15, 0.05))
        ℓ = ratio * hₑ
        m = ParticleModel(; Q=1e-3, ℓ=ℓ, M=1.0)
        z = SVector(0.5, 0.5, 0.5) + ℓ * SVector(0.3, -0.2, 0.1)
        γ = 1 / sqrt(1 - dot(v, v))
        Λinv(y) = y - (γ / (γ + 1) * dot(v, y)) * v       # Λ(v)⁻¹ y
        exact(f) = sum(w * m.Q * TWT._rho0(ℓ^2 * dot(y, y), ℓ) *
                       f(z + Λinv(ℓ * y)) * ℓ^3 for (y, w) in zip(ys, ws)) / γ
        s = ParticleSupport(m, Trajectory(; z=z, v=v))
        ρ(x) = particle_density(m, x, z, v)
        du = statevector(p.fs)
        du .= 0
        project_source!(du, p, t, ρ, (s,); ball=(z, 2ℓ), factor=1.0, var=1)
        unit = statevector(p.fs)
        unit .= 1
        @test weighted_inner(p, du, unit, 1) ≈ m.Q / γ rtol = 1e-12
        @test weighted_inner(p, du, g, 1) ≈ exact(poly) rtol = 1e-12
        @test pairing(p, t, g, ρ, s) ≈ exact(poly) rtol = 1e-12
        @test length(support_elements(p, s)) == 8
    end
end

@testset "Near a particle the sinh rule's points grow like log(hₑ/ℓ)" begin
    # Guards the sinh rule's scale and its projection onto each line: for
    # the field of a particle of size ℓ just outside an element face, a
    # rule of 16 + 8·log₁₀(hₑ/ℓ) points per line reaches 1e-12 from ℓ/hₑ =
    # 1e-1 to 1e-4, where a Gauss rule on the element would need ever
    # more.
    P = 3
    lo = SVector(0.0, 0.0, 0.0)
    hi = SVector(1.0, 1.0, 1.0)
    tref = TransferTables(Float64, P; nsinh=80)
    for ratio in (1e-1, 1e-2, 1e-3, 1e-4)
        ℓ = ratio
        z = SVector(1 + 1.01ℓ, 0.3, 0.6)
        s = ParticleSupport(z, zero(z), ℓ)
        f(t) = x -> (r² = sum(abs2, x - z);
                     (r² < ℓ^2 ? (3 - r² / ℓ^2) / 2ℓ : 1 / sqrt(r²)) *
                     TWT.element_basis(t, lo, hi, x))
        rule(t) = TWT.nested_rule(f(t), zero(SVector{64,Float64}), s, t, lo, hi,
                                  SVector{0,Float64}(), Val(3), false)
        ref = rule(tref)
        n = 16 + 8 * round(Int, log10(1 / ratio))
        @test maximum(abs, rule(TransferTables(Float64, P; nsinh=n)) - ref) <
              1e-12 * maximum(abs, ref)
    end
end

@testset "The transfer is smooth in z across faces and r_near" begin
    # Guards against a jump as the particle moves: where the support
    # crosses an element face, an edge or a corner, the pairing with a
    # polynomial follows the exact value to 1e-12, so its second
    # differences in z have no jump above that; and where an element
    # switches between the far and the near rule, or the support's split
    # appears, the projection of a source that does not move stays put to
    # 1e-12, so the switch is invisible.
    P = 3
    forest = wave_forest(Float64, Val(3), P, 2; roots=1)
    el = Element(Float64, P)
    p = WaveProblem(forest, el)
    t = TransferTables(Float64, P)
    hₑ = minimum_spacing(forest) * (P + 1)
    ℓ = 1e-3
    m = ParticleModel(; Q=0.07, ℓ=ℓ, M=1.0)
    ys, ws = ball_rule(Float64, 12, 12)
    poly(x) = 1 + x[1] - 2x[2]^2 * x[3] + x[1]^3 * x[2]^3 * x[3]^3
    g = (fill_at_nodes!((x, v) -> poly(SVector(x)), p.fs, el);
         u = statevector(p.fs);
         gather!(u, p.fs);
         u)
    # Across a face, an edge and a corner.
    for (start, dir) in ((SVector(0.5, 0.3, 0.2), SVector(1.0, 0.0, 0.0)),
                         (SVector(0.5, 0.5, 0.2), SVector(1.0, 1.0, 0.0) / sqrt(2)),
                         (SVector(0.5, 0.5, 0.5), SVector(1.0, 1.0, 1.0) / sqrt(3)))
        zs = [start + (k * ℓ / 4) * dir for k in -6:6]
        num = [pairing(p, t, g, x -> particle_density(m, x, z, zero(z)),
                       ParticleSupport(z, zero(z), ℓ)) for z in zs]
        exact = [sum(w * m.Q * TWT._rho0(ℓ^2 * dot(y, y), ℓ) * poly(z + ℓ * y) * ℓ^3
                     for (y, w) in zip(ys, ws)) for z in zs]
        Δ²(f) = [f[k - 1] - 2f[k] + f[k + 1] for k in 2:(length(f) - 1)]
        @test maximum(abs, Δ²(num) - Δ²(exact)) < 4e-12 * maximum(abs, exact)
    end
    # A source that does not move, projected with a particle that does:
    # across r_near (here 1.5 hₑ) and across the face the support meets.
    # The source is entire, so that the far rule integrates it to roundoff
    # too.
    S(x) = cos(x[1] - x[2] / 2) * exp(x[3] / 2)
    project(z) = (du = statevector(p.fs);
                  du .= 0;
                  project_source!(du, p, t, S, (ParticleSupport(z, zero(z), ℓ),);
                                  ball=(SVector(0.5, 0.5, 0.5), 2.0), rnear=1.5,
                                  factor=1.0);
                  du)
    base = project(SVector(5.0, 5.0, 5.0))    # every element far
    for z in (SVector(0.5 + 1.5hₑ + 1e-6, 0.3, 0.2),
              SVector(0.5 + 1.5hₑ - 1e-6, 0.3, 0.2),
              SVector(0.5 - 0.3ℓ, 0.3, 0.2), SVector(0.5 + 0.3ℓ, 0.5 - 0.2ℓ, 0.2))
        @test maximum(abs, project(z) - base) < 1e-12 * maximum(abs, base)
    end
end

@testset "The threaded near pass is the nested rule over each element" begin
    # Guards `project_near!`, which threads over the points of each near
    # element's outermost line and sums them afterwards: a point missed or
    # counted twice, or an item given to the wrong element, would change
    # the projection. The reference is the nested rule over each element,
    # serially; the two sum in the same order and differ by an ulp where the
    # compiler fuses a `muladd` in one and not the other.
    @tier_each dim_tier(D) @testset "$(D)D, P = $P" for (D, P) in ((1, 3), (2, 2), (3, 3))
        forest = wave_forest(Float64, Val(D), P, 2; roots=2)
        p = WaveProblem(forest, Element(Float64, P))
        t = TransferTables(Float64, P)
        P1 = P + 1
        z = SVector(ntuple(d -> 0.5 + 0.03d, D))
        s = ParticleSupport(z, SVector(ntuple(d -> 0.1 / d, D)), 0.01)
        S(x) = 1 / (dot(x - z, x - z) + 1e-4) + x[1]
        plan = TWT.projection_plan(p, t, (s,), (z, 1.0), 1.5)
        @test length(plan.near) > 2^D
        du = statevector(p.fs)
        du .= 0
        dua = statearray(du, p.fs)
        TWT.project_near!(dua, plan, t, S, 1.0, 2)
        ref = zero(dua)
        wₙ = TWT.element_weights(t, plan.hₑ, Val(D))
        for (b, e, _) in plan.near
            lo, hi = TWT.element_box(plan.origins[b], plan.spacings[b], e, Val(P1), Val(D))
            vals = TWT.nested_rule(x -> S(x) * TWT.element_basis(t, lo, hi, x), zero(wₙ),
                                   s, t, lo, hi, SVector{0,Float64}(), Val(D), false)
            for (n, K) in enumerate(CartesianIndices(ntuple(_ -> P1, D)))
                ref[ntuple(d -> e[d] * P1 + K[d], D)..., 2, b] += vals[n] / wₙ[n]
            end
        end
        @test maximum(abs, dua - ref) <= 1e-15 * maximum(abs, ref)
    end
end

@testset "The graded rule is the tensor Gauss rule, contracted" begin
    # Guards the graded rule's contraction one dimension at a time as the
    # points are visited, in the state's node order, against the tensor
    # Gauss rule applied point by point with the element's basis.
    @tier_each dim_tier(D) @testset "$(D)D, P = $P" for (D, P) in ((1, 4), (2, 3), (3, 3))
        t = TransferTables(Float64, P)
        g = t.graded[2]
        lo = SVector(ntuple(d -> 0.1d, D))
        hi = lo .+ 0.3
        S(x) = exp(x[1]) * prod(d -> cos(3x[d] + d), 1:D)
        gt = TransferTables(Float64, P; q=length(g.nodes))
        ref = TWT.gauss_rule(x -> S(x) * TWT.element_basis(gt, lo, hi, x),
                             zero(SVector{(P + 1)^D,Float64}), gt, lo, hi) ./
              TWT.element_weights(gt, 0.3, Val(D))
        @test TWT.tensor_rule(S, g, lo, hi, lo, Val(D)) ≈ ref rtol = 1e-14
    end
end

@testset "Each rule meets 1e-12 from where it applies, on the first run's source" begin
    # Guards the graded rule's bands and r_far, which are measurements: on
    # the source of INSPIRAL.md's first run (hₑ = d/8, orders 1–3), an
    # element whose nearest point is at the inner edge of a band, or at
    # r_far for the far rule, integrates `S φₙ` to 1e-12 of `∫|S|` against
    # a 32-point tensor Gauss rule, in 24 directions spread over the sphere
    # (elements within hₑ of the window's spheres left out, where the far
    # rule is limited by the window). Where one fails, a band's points or
    # its distance must change, and "Quadrature" in CODE.md with them.
    P = 3
    hₑ = 1 / 8
    q = sqrt(0.005)
    Ω = 0.4
    m₁ = ParticleModel(; Q=q, ℓ=1e-3, M=1.0)
    m₂ = ParticleModel(; Q=-q, ℓ=1e-3, M=1.0)
    r = SVector(0.5, 0.0, 0.0)
    v = SVector(0.0, Ω / 2, 0.0)
    tr₁ = Trajectory(; z=r, v=v, a=-Ω^2 * r, ȧ=-Ω^2 * v, ä=Ω^4 * r, a⃛=Ω^4 * v,
                     a⃜=-Ω^6 * r)
    tr₂ = Trajectory(; z=-r, v=-v, a=Ω^2 * r, ȧ=Ω^2 * v, ä=-Ω^4 * r, a⃛=-Ω^4 * v,
                     a⃜=Ω^6 * r)
    R₁, R₂ = 1.25, 2.5
    S = ParticleSource((m₁, m₂), Window(zero(r), R₁, R₂; continuity=P + 1), (tr₁, tr₂))
    t = TransferTables(Float64, P)
    ref = TransferTables(Float64, P; q=32, graded=((0, 32),))
    far = TransferTables(Float64, P; graded=((0, P + 3),))
    @test far.graded[1].nodes == t.gauss
    w = TWT.element_weights(t, hₑ, Val(3))
    distance(lo, hi, z) = sqrt(TWT.box_distance2(z, lo, hi, 1:3))
    rules = (zip(t.gradedfrom, t.graded)..., (t.rfar, far.graded[1]))
    for (δ, g) in rules, k in 1:24
        # A direction on the golden spiral, the point δ hₑ from z₁ along it,
        # and the element on the far side of that point, offset across.
        c = 1 - (2k - 1) / 24
        φ = 2π * 0.618034 * k
        n = SVector(sqrt(1 - c^2) * cos(φ), sqrt(1 - c^2) * sin(φ), c)
        pt = tr₁.z + δ * hₑ * n
        lo = SVector(ntuple(d -> abs(n[d]) < 0.2 ? pt[d] - mod(0.618034 * (k + d), 1) * hₑ :
                                 n[d] > 0 ? pt[d] : pt[d] - hₑ, 3))
        hi = lo .+ hₑ
        min(distance(lo, hi, tr₁.z), distance(lo, hi, tr₂.z)) >= (δ - 0.05) * hₑ || continue
        rmin, rmax = distance(lo, hi, zero(r)), sqrt(sum(max.(abs.(lo), abs.(hi)) .^ 2))
        any(R -> rmin - hₑ < R < rmax + hₑ, (R₁, R₂)) && continue
        exact = TWT.tensor_rule(S, ref.graded[1], lo, hi, lo, Val(3))
        absS = TWT.gauss_rule(x -> abs(S(x)), 0.0, ref, lo, hi)
        @test maximum(abs, w .* (TWT.tensor_rule(S, g, lo, hi, lo, Val(3)) - exact)) <
              1e-12 * absS
    end
end

@testset "The pairing over the support equals the fold over the mesh" begin
    # Guards the host-side pairing, which finds the support's elements
    # from z alone and reads the state directly, against the reference it
    # replaces: a projection of the kernel over the whole mesh, folded
    # with the grid function, for `ρ` and for `∇ρ` (a vector), at rest
    # and moving.
    P = 3
    forest = wave_forest(Float64, Val(3), P, 2; roots=1)
    el = Element(Float64, P)
    p = WaveProblem(forest, el)
    t = TransferTables(Float64, P)
    hₑ = minimum_spacing(forest) * (P + 1)
    m = ParticleModel(; Q=0.07, ℓ=0.01hₑ, M=1.0)
    g = irregular(length(statevector(p.fs)))
    for v in (SVector(0.0, 0.0, 0.0), SVector(0.2, 0.1, 0.0))
        z = SVector(0.5, 0.5 + 0.004hₑ, 0.3)
        s = ParticleSupport(m, Trajectory(; z=z, v=v))
        ρ(x) = particle_density(m, x, z, v)
        ∇ρ(x) = ForwardDiff.gradient(ρ, x)
        fold(K) = (du = statevector(p.fs);
                   du .= 0;
                   project_source!(du, p, t, K, (s,); ball=(z, 2m.ℓ), factor=1.0, var=1);
                   weighted_inner(p, du, g, 1))
        @test pairing(p, t, g, ρ, s) ≈ fold(ρ) rtol = 1e-13
        ∇fold = SVector(ntuple(d -> fold(x -> ∇ρ(x)[d]), 3))
        @test pairing(p, t, g, ∇ρ, s) ≈ ∇fold rtol = 1e-12
    end
end

@testset "The continuous pairing reads a continuous field as it is, and no face jump" begin
    # Guards `pairing(…; continuous = true)`: the averaging over shared
    # nodes must find the neighbours across faces, edges and corners and
    # across blocks, leave a field filled at the nodes (continuous already)
    # as it is, take away the `Q[g_h]/ℓ` term of a jump across a face that
    # the support straddles, and refuse to look across the domain's faces.
    P = 3
    forest = wave_forest(Float64, Val(3), P, 2; roots=4)
    el = Element(Float64, P)
    p = WaveProblem(forest, el)
    t = TransferTables(Float64, P)
    hₑ = TWT.minimum_spacing(forest) * (P + 1)
    m = ParticleModel(; Q=0.07, ℓ=0.01hₑ, M=1.0)
    smooth(x) = sinpi(2x[1] + 0.3) * cospi(3x[2] - 0.1) + x[3]^2
    g = (fill_at_nodes!((x, v) -> v * smooth(SVector(x)), p.fs, el);
         u = statevector(p.fs);
         gather!(u, p.fs);
         u)
    # A face between blocks and an element face, then a corner.
    for z in (SVector(0.5 + 0.3m.ℓ, 0.375 - 0.4m.ℓ, 0.6),
              SVector(0.5 - 0.2m.ℓ, 0.5 + 0.3m.ℓ, 0.625 + 0.1m.ℓ))
        s = ParticleSupport(m, Trajectory(; z=z, v=zero(z)))
        ρ(x) = particle_density(m, x, z, zero(z))
        ∇ρ(x) = ForwardDiff.gradient(ρ, x)
        for (K, var) in ((ρ, 1), (∇ρ, 1), (ρ, 2))
            @test pairing(p, t, g, K, s; var, continuous=true) ≈
                  pairing(p, t, g, K, s; var) rtol = 1e-12
        end
        # A unit jump: one of the support's elements raised by 1.
        b, e = first(TWT.support_elements(p, s))
        g2 = copy(g)
        ua = TWT.statearray(g2, p.fs)
        for K in CartesianIndices(ntuple(_ -> P + 1, 3))
            ua[(e .* (P + 1) .+ Tuple(K))..., 1, b] += 1
        end
        Δ(continuous) = pairing(p, t, g2, ∇ρ, s; continuous) -
                        pairing(p, t, g, ∇ρ, s; continuous)
        @test norm(Δ(false)) > 0.1m.Q / m.ℓ
        @test norm(Δ(true)) < 0.15 * norm(Δ(false))
        @test norm(Δ(true)) < 10m.Q / hₑ
    end
    z = SVector(0.5, 0.125 - 0.4m.ℓ, 0.6)
    s = ParticleSupport(m, Trajectory(; z=z, v=zero(z)))
    @test_throws "does not look for periodic images" pairing(p, t, g, x -> 1.0, s;
                                                             continuous=true)
end

@testset "The source's pairing without a field is the projection's, paired" begin
    # Guards `source_pairing`, the local `⟨K, A P S⟩` that the dynamic
    # particle's solve reads the source's force through: it must project
    # the source on the support's elements and on every element sharing a
    # node with them, as `project_source!` does there, and average and
    # pair as the continuous pairing does, for `ρ` and `∇ρ`, with a
    # support straddling element faces.
    P = 3
    forest = wave_forest(Float64, Val(3), P, 2; roots=4)
    p = WaveProblem(forest, Element(Float64, P))
    t = TransferTables(Float64, P)
    hₑ = TWT.minimum_spacing(forest) * (P + 1)
    m = ParticleModel(; Q=0.07, ℓ=0.02hₑ, M=1.0)
    c = SVector(0.5, 0.5, 0.5)
    # On a circle about an element corner, its support across the faces.
    tr = circular_motion(c + SVector(0.003, -0.002, 0.004) * hₑ, 0.01hₑ, 0.2).path(0.0)[1]
    S = ParticleSource((m,), Window(c, 0.1, 0.2; continuity=4), (tr,); order=3)
    s = ParticleSupport(m, tr)
    ρ(x) = particle_density(m, x, tr.z, tr.v)
    ∇ρ(x) = ForwardDiff.gradient(ρ, x)
    du = statevector(p.fs)
    du .= 0
    project_source!(du, p, t, S, (s,); ball=(tr.z, 3hₑ), factor=1.0, var=1)
    for continuous in (false, true), K in (ρ, ∇ρ)
        ref = pairing(p, t, du, K, s; continuous)
        @test source_pairing(p, t, S, K, s; continuous) ≈ ref rtol = 1e-12
    end
end

@testset "The source is averaged as the pairing reads, and self-adjointly" begin
    # Guards `average_shared!`, through which the inspiral writes its
    # source: one dimension at a time it must give each node the mean over
    # all the elements that share it, the same values the continuous
    # pairing reads, across faces, edges, corners and blocks; it must be
    # self-adjoint in `⟨,⟩_w` for functions that vanish where the ball's
    # blocks end, as the source does, so that the force read through it is
    # the gradient of the interaction energy; and it must leave the other
    # variable and the blocks outside the ball alone.
    P = 3
    forest = wave_forest(Float64, Val(3), P, 2; roots=4)
    p = WaveProblem(forest, Element(Float64, P))
    sn = SharedNodes(p.fs, ((0.5, 0.5, 0.5), 0.3))
    n = length(statevector(p.fs))
    f, g = irregular(n), reverse(irregular(n))
    fa = TWT.statearray(f, p.fs)
    Af = copy(f)
    Afa = TWT.statearray(Af, p.fs)
    average_shared!(Afa, sn, 1, Val(P + 1))
    inside = 0
    for b in sn.blocks, J in CartesianIndices((2, 2, 2))
        e = Tuple(J) .- 1
        key = blockkey(p.fs, b)
        lo, hi = TWT.element_box(block_origin(Float64, forest, key),
                                 spacing(Float64, forest, key), e, Val(P + 1), Val(3))
        # Only elements whose 26 neighbours are in the ball's blocks.
        all(Iterators.product(-1:1, -1:1, -1:1)) do s
            x = (lo + hi) / 2 + SVector(s) .* (hi - lo)
            all(0 .< x .< 1) && locate_point(forest, Tuple(x)) in sn.blocks
        end || continue
        @test TWT.element_values(Afa, b, e, 1, Val(P + 1)) ≈
              TWT.continuous_values(p.fs, fa, b, e, 1, Val(P + 1)) rtol = 1e-14
        inside += 1
    end
    @test inside >= 8
    # Both cut off at radius 0.2, inside the blocks of the ball of 0.3.
    fill_at_nodes!((x, v) -> (r = norm(SVector(x) .- 0.5); r < 0.2 ? cospi(2.5r)^2 : 0.0),
                   p.fs, p.element)
    bump = statevector(p.fs)
    gather!(bump, p.fs)
    fb, gb = f .* bump, g .* bump
    Afb, Agb = copy(fb), copy(gb)
    average_shared!(TWT.statearray(Afb, p.fs), sn, 1, Val(P + 1))
    average_shared!(TWT.statearray(Agb, p.fs), sn, 1, Val(P + 1))
    @test weighted_inner(p, Afb, gb, 1) ≈ weighted_inner(p, fb, Agb, 1) rtol = 1e-13
    @test Afb != fb
    @test selectdim(Afa, 4, 2) == selectdim(fa, 4, 2)
    outside = setdiff(1:nblocks(p.fs), sn.blocks)
    @test all(b -> selectdim(Afa, 5, b) == selectdim(fa, 5, b), outside)
end

@testset "The reconstruction is the element's polynomial" begin
    # Guards `reconstruct`'s element lookup and Lagrange evaluation away
    # from the nodes: exact on polynomials of degree P per dimension, with
    # its gradient, and equal to the stored value at a node.
    @tier_each dim_tier(D) @testset "$(D)D, P = $P" for (D, P) in ((1, 4), (2, 3), (3, 2))
        forest = wave_forest(Float64, Val(D), P, 2; roots=2)
        el = Element(Float64, P)
        p = WaveProblem(forest, el)
        t = TransferTables(Float64, P)
        poly(x) = prod(ntuple(d -> 1 + d * x[d] - x[d]^P, Val(length(x))))
        fill_at_nodes!((x, v) -> poly(x), p.fs, el)
        u = statevector(p.fs)
        gather!(u, p.fs)
        for k in 1:20
            x = SVector(ntuple(d -> mod(0.3 + 0.618k * d, 1.0), D))
            @test reconstruct(p, t, u, x) ≈ poly(x) rtol = 1e-13
            @test reconstruct_gradient(p, t, u, x) ≈ ForwardDiff.gradient(poly, x) rtol =
                1e-12
        end
        w = irregular(length(u))
        ua = statearray(w, p.fs)
        for b in (1, nblocks(p.fs)), I in CartesianIndices(ntuple(_ -> forest.N, D))
            x = SVector(node_coordinates(p.fs, el, b, Tuple(I)))
            # A face node's position is also the next element's first node,
            # and a point on a face reconstructs the upper element.
            any(i -> (i - 1) % (P + 1) == P, Tuple(I)) && continue
            @test reconstruct(p, t, w, x; var=2) ≈ ua[Tuple(I)..., 2, b] atol = 1e-14
        end
    end
end

@testset "The ball rule is exact on what it should be" begin
    # Guards the ball rule's radial weight and its product rule on the
    # sphere: the volume and the moments of the unit ball, and the
    # charge of the particle profile.
    ys, ws = ball_rule(Float64, 8, 8)
    @test sum(ws) ≈ 4π / 3 rtol = 1e-14
    @test sum(w * y[1]^2 for (y, w) in zip(ys, ws)) ≈ 4π / 15 rtol = 1e-14
    @test sum(w * y[1]^2 * y[2]^2 * y[3]^2 for (y, w) in zip(ys, ws)) ≈ 4π / 945 rtol =
        1e-13
    @test abs(sum(w * y[1]^3 * y[2] for (y, w) in zip(ys, ws))) < 1e-15
    ℓ = 1e-3
    charge = sum(w * TWT._rho0(ℓ^2 * dot(y, y), ℓ) * ℓ^3 for (y, w) in zip(ys, ws))
    @test charge ≈ 1 rtol = 1e-14
end
