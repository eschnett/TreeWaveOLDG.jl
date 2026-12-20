# The transfer between the particles and the grid (INSPIRAL.md, "The
# transfer operator" and "Quadrature"): the projection of a source onto
# the nodes, its adjoint pairing of a particle kernel with a grid
# function, the reconstruction of a grid function at a point, and the
# quadrature rules they need. Generic in the number of dimensions `D`;
# the particle physics on top is three-dimensional. See "The transfer"
# and "Quadrature" in `CODE.md`.
#
# Within an element, `φₙ` is the tensor-product Lagrange polynomial of
# Gauss–Lobatto node `n` and `wₙ` its quadrature weight. The projection is
#
#     (P S)ₙ = (1/wₙ) ∫_{element(n)} S φₙ,
#
# so that `⟨P S, g⟩_w = ∫ S g_h` for every grid function `g`, with
# `g_h = Σₙ gₙ φₙ` its reconstruction. It is element-local and needs no
# exchange.
#
# Four rules integrate over an element, chosen per element:
#
# - Far from every particle, beyond `r_far`, tensor Gauss–Legendre with
#   `q = P + 3` points per dimension, in two kernels: one evaluates `S` at
#   the points, the other contracts them against the Lagrange table one
#   dimension at a time.
# - Between `r_near` and `r_far`, the graded rule: tensor Gauss–Legendre
#   with more points the closer the element is, on the host, contracted
#   as the points are visited.
# - Within `r_near` of a particle, a nested rule: one dimension at a
#   time, each line split where it crosses the particle's support, with
#   Gauss–Legendre inside the support and Johnston and Elliott's sinh rule
#   outside, scaled by the line's distance from the particle. The profile
#   is only `C³` at the support's edge, where no Gauss rule converges
#   faster than algebraically, so the edge is a breakpoint.
# - The pairing over the elements that meet a particle's support uses the
#   same nested rule, without the parts outside the support.

"""
    gauss_nodes_weights(n; precision=512)

The `n` Gauss–Legendre nodes on `[-1, 1]` in ascending order, and their
weights, as `BigFloat` vectors: Newton's iteration on `L_n` from the
Chebyshev nodes, then symmetrized, so that `x[i] == -x[n+1-i]` holds bit
for bit after rounding to any type.
"""
function gauss_nodes_weights(n::Integer; precision::Integer=512)
    n >= 1 || throw(ArgumentError("a Gauss rule needs at least one point, got n = $n"))
    return setprecision(BigFloat, precision) do
        x = [-cospi((big(4i) - 1) / (4n + 2)) for i in 1:n]
        tol = ldexp(one(BigFloat), 8 - precision)
        legendre_and_derivative(ξ) = (L = legendre_all(n, ξ);
                                      (L[n + 1], n * (ξ * L[n + 1] - L[n]) / (ξ^2 - 1)))
        for _ in 1:200
            delta = map(ξ -> (Lξ = legendre_and_derivative(ξ); Lξ[1] / Lξ[2]), x)
            x .-= delta
            maximum(abs, delta) <= tol && break
        end
        x = [(x[i] - x[n + 1 - i]) / 2 for i in 1:n]
        w = [2 / ((1 - ξ^2) * legendre_and_derivative(ξ)[2]^2) for ξ in x]
        x, w
    end
end

"""
    GaussRule{T,P1,Q}

A tensor Gauss–Legendre rule of `Q` points per dimension for elements of
order `P = P1 - 1`: the points `nodes` on `[-1, 1]`, their `weights`, and
`contract[i+1][k] = wₖ φᵢ(ξₖ)/ŵᵢ`, its one-dimensional factor of the
projection `P`.
"""
struct GaussRule{T,P1,Q}
    nodes::NTuple{Q,T}
    weights::NTuple{Q,T}
    contract::NTuple{P1,NTuple{Q,T}}
end

"""
    TransferTables{T,P1,Q,NS,NM,NI,K,G}

The reference data of the transfer for elements of order `P = P1 - 1`,
built in `BigFloat` and rounded once to `T`, as tuples, so that the
tables are `isbits` and travel as a kernel argument beside the
[`Element`](@ref):

- `nodes`, `weights`: the element's Gauss–Lobatto nodes and weights;
  `bary[i+1] = 1/∏_{j≠i}(ξᵢ - ξⱼ)`, so that
  `φᵢ(ξ) = bary[i+1] ∏_{j≠i}(ξ - ξⱼ)` anywhere.
- `gauss`, `gaussweights`: the far rule, `Q = P + 3` Gauss–Legendre
  points on `[-1, 1]`.
- `lagrange[k][i+1] = φᵢ(ξᴳₖ)`, the `Q × (P+1)` Lagrange table at the
  far rule's points, and `contract[i+1][k] = wᴳₖ φᵢ(ξᴳₖ)/ŵᵢ`, the same
  divided by the node weight: the one-dimensional factor of `P` under the
  far rule. The element's Jacobian cancels between the integral and `wₙ`.
- `sinhnodes`, `sinhweights`: the `NS` reference Gauss points that the
  sinh rule transforms ([`sinh_rule`](@ref)) on a line closer to the
  particle than half its length, and `midnodes`, `midweights`, the `NM`
  it transforms on a line farther away.
- `innernodes`, `innerweights`: the `NI` Gauss points used inside a
  particle's support.
- `graded`, `gradedfrom`: the graded rule, `K` [`GaussRule`](@ref)s, of
  which an element at least `gradedfrom[i]·hₑ` from every particle and
  less than `rfar·hₑ` takes the last one that applies, and the first one
  when none does. Beyond `rfar·hₑ` the far rule applies.

The defaults are what "Quadrature" in `CODE.md` measured to give
`10⁻¹²` relative.
"""
struct TransferTables{T,P1,Q,NS,NM,NI,K,G}
    nodes::NTuple{P1,T}
    weights::NTuple{P1,T}
    bary::NTuple{P1,T}
    gauss::NTuple{Q,T}
    gaussweights::NTuple{Q,T}
    lagrange::NTuple{Q,NTuple{P1,T}}
    contract::NTuple{P1,NTuple{Q,T}}
    sinhnodes::NTuple{NS,T}
    sinhweights::NTuple{NS,T}
    midnodes::NTuple{NM,T}
    midweights::NTuple{NM,T}
    innernodes::NTuple{NI,T}
    innerweights::NTuple{NI,T}
    graded::G
    gradedfrom::NTuple{K,T}
    rfar::T
end

order(::TransferTables{T,P1}) where {T,P1} = P1 - 1

"""
    TransferTables(T, P; q = P + 3, graded = ((1, 14), (2, 10), (3, 8), (4, 7)),
                   rfar = 9, nsinh = 48, nmid = 16, ninner = 24,
                   precision = 512)

The transfer tables for elements of order `P` in type `T`. `graded` holds
the graded rule as `(distance, points)` pairs, the distance from the
nearest particle in units of `hₑ` from which each applies, increasing,
and `rfar` the distance from which the far rule's `q` points apply. See
[`TransferTables`](@ref) for what they hold.
"""
function TransferTables(::Type{T}, P::Integer; q::Integer=P + 3,
                        graded::Tuple=((1, 14), (2, 10), (3, 8), (4, 7)), rfar::Real=9,
                        nsinh::Integer=48, nmid::Integer=16, ninner::Integer=24,
                        precision::Integer=512) where {T}
    issorted(first.(graded); lt=<=) && all(r -> 0 <= first(r) < rfar, graded) ||
        throw(ArgumentError("the graded rule's distances must increase from 0 and stay " *
                            "below rfar = $rfar, got $graded"))
    ξ, ŵ = gll_nodes_weights(P; precision=precision)
    P1 = P + 1
    xg, wg = gauss_nodes_weights(q; precision=precision)
    xs, ws = gauss_nodes_weights(nsinh; precision=precision)
    xm, wm = gauss_nodes_weights(nmid; precision=precision)
    xi, wi = gauss_nodes_weights(ninner; precision=precision)
    bary = setprecision(BigFloat, precision) do
        [1 / prod(ξ[i] - ξ[j] for j in 1:P1 if j != i) for i in 1:P1]
    end
    # The Lagrange table at the points `x` and the contraction `wₖ φᵢ(xₖ)/ŵᵢ`.
    tables(x, w) = setprecision(BigFloat, precision) do
        φ = [bary[i] * prod(xk - ξ[j] for j in 1:P1 if j != i) for xk in x, i in 1:P1]
        φ, [w[k] * φ[k, i] / ŵ[i] for i in 1:P1, k in eachindex(x)]
    end
    tup(v) = ntuple(i -> T(v[i]), length(v))
    rows(M) = ntuple(i -> tup(M[i, :]), size(M, 1))
    lag, con = tables(xg, wg)
    rules = map(graded) do (_, n)
        x, w = gauss_nodes_weights(n; precision=precision)
        GaussRule{T,P1,n}(tup(x), tup(w), rows(tables(x, w)[2]))
    end
    return TransferTables{T,P1,q,nsinh,nmid,ninner,length(graded),typeof(rules)}(
        tup(ξ), tup(ŵ), tup(bary), tup(xg), tup(wg), rows(lag), rows(con), tup(xs), tup(ws),
        tup(xm), tup(wm), tup(xi), tup(wi), rules, map(r -> T(first(r)), graded), T(rfar))
end

# The Lagrange polynomials of the element's nodes at reference coordinate
# `ξ`, and their derivatives, in the product form: a polynomial in `ξ`
# everywhere, with no division by `ξ - ξⱼ`.
@inline function lagrange_values(t::TransferTables{T,P1}, ξ) where {T,P1}
    return ntuple(Val(P1)) do i
        acc = t.bary[i] * one(ξ)
        for j in 1:P1
            j == i || (acc *= ξ - t.nodes[j])
        end
        acc
    end
end

@inline function lagrange_derivatives(t::TransferTables{T,P1}, ξ) where {T,P1}
    return ntuple(Val(P1)) do i
        acc = zero(ξ)
        for k in 1:P1
            k == i && continue
            term = t.bary[i] * one(ξ)
            for j in 1:P1
                (j == i || j == k) || (term *= ξ - t.nodes[j])
            end
            acc += term
        end
        acc
    end
end

# `kron(a, b)` for static vectors, `b`'s index running fastest.
@inline skron(a::SVector{M}, b::SVector{N}) where {M,N} =
    SVector{M * N}(ntuple(j -> a[(j - 1) ÷ N + 1] * b[(j - 1) % N + 1], Val(M * N)))

# `fs[D] ⊗ … ⊗ fs[1]`, the first factor's index running fastest. A `foldl`
# over the tuple, whose partial products differ in type, allocated each
# one.
@inline kron_all(fs::Tuple{Any}) = fs[1]
@inline kron_all(fs::Tuple) = skron(last(fs), kron_all(Base.front(fs)))

# `φₙ(x)` for every node `n` of the element `[lo, hi]`, as one static
# vector in the state's order (dimension 1 fastest), with dimension `d`'s
# factor replaced by its derivative in `x_d` when `d == deriv`.
@inline function element_basis(t::TransferTables, lo::SVector{D}, hi::SVector{D},
                               x::SVector{D}, deriv::Int=0) where {D}
    φ = ntuple(Val(D)) do d
        ξ = (2x[d] - lo[d] - hi[d]) / (hi[d] - lo[d])
        d == deriv ?
        SVector(lagrange_derivatives(t, ξ)) * (2 / (hi[d] - lo[d])) :
        SVector(lagrange_values(t, ξ))
    end
    return kron_all(φ)
end

# The quadrature weight `wₙ` of every node of an element `hₑ` wide, in
# the order of `element_basis`.
@inline function element_weights(t::TransferTables{T,P1}, hₑ, ::Val{D}) where {T,P1,D}
    w = ntuple(_ -> SVector(t.weights) * (hₑ / 2), Val(D))
    return kron_all(w)
end

# Johnston and Elliott's transformation of `[-1, 1]` onto itself for a
# near-singularity at `ξc + iε`: `ξ = ξc + ε sinh(μu - η)`, with `μ` and
# `η` chosen so that `u = ±1` maps to `ξ = ±1`. It is smooth in `ξc`, also
# where `ξc` leaves the interval.
@inline function sinh_parameters(ξc, ε)
    lo, hi = asinh((1 + ξc) / ε), asinh((1 - ξc) / ε)
    return (hi + lo) / 2, (lo - hi) / 2
end

"""
    sinh_rule(ξc, ε, n)

Johnston and Elliott's sinh rule ("A sinh transformation for evaluating
nearly singular boundary element integrals", 2005): `n` Gauss–Legendre
points on `[-1, 1]`, transformed by `ξ = ξc + ε sinh(μu - η)` so that they
cluster about `ξc` on the scale `ε`. Returns the nodes and weights. The
number of points a near-singularity at distance `ε` needs grows only like
`log(1/ε)`, and the rule is a smooth function of `ξc`, including where
`ξc` lies outside `[-1, 1]`.
"""
function sinh_rule(ξc::Real, ε::Real, n::Integer)
    T = float(promote_type(typeof(ξc), typeof(ε)))
    u, w = gauss_nodes_weights(n)
    μ, η = sinh_parameters(T(ξc), T(ε))
    nodes = [T(ξc) + T(ε) * sinh(μ * T(uk) - η) for uk in u]
    weights = [T(wk) * T(ε) * μ * cosh(μ * T(uk) - η) for (uk, wk) in zip(u, w)]
    return nodes, weights
end

"""
    ParticleSupport(z, v, ℓ)
    ParticleSupport(m::ParticleModel, traj::Trajectory)

Where a particle is, for the transfer: its centre `z`, its velocity `v`
and its size `ℓ`, as `D`-vectors. Its support is the ellipsoid
`|Λ(v)(x - z)| ≤ ℓ`, the rest-frame ball of radius `ℓ` contracted along
`v`, and the scale on which sources near it vary is `ℓ`.
"""
struct ParticleSupport{D,T}
    z::SVector{D,T}
    v::SVector{D,T}
    ℓ::T
end

function ParticleSupport(z::SVector{D}, v::SVector{D}, ℓ) where {D}
    T = float(promote_type(eltype(z), eltype(v), typeof(ℓ)))
    return ParticleSupport{D,T}(z, v, ℓ)
end

ParticleSupport(m::ParticleModel, traj::Trajectory) = ParticleSupport(traj.z, traj.v, m.ℓ)

# The squared distance from `x` to the box `[lo, hi]`, over dimensions
# `dims`.
@inline function box_distance2(x, lo, hi, dims)
    acc = zero(eltype(x))
    for d in dims
        δ = max(lo[d] - x[d], x[d] - hi[d], zero(eltype(x)))
        acc += δ^2
    end
    return acc
end

# Where the line along dimension `d = F + 1` through the fixed coordinates
# `prefix` (dimensions `1:F`) needs a breakpoint in `(lo[d], hi[d])`, and
# the extent of the support's section along it.
#
# The support is `rᵀMr ≤ ℓ²`, `r = x - z`, `M = I + γ²vvᵀ`. Fixing some
# coordinates and minimizing over the free ones leaves the quadratic form
# `|r_K|² + c(v_K·r_K)²` on the fixed set `K`, with `c = γ²/(1 + γ²|v_free|²)`
# (Sherman–Morrison). The extent of the section along `d` is where that
# form, with `r_d` free and `1:F` fixed, equals `ℓ²`. An integral over the
# remaining dimensions `d+1:D` changes character, as a function of `x_d`,
# also where the section starts to cross a face of the element in those
# dimensions: there one of them is fixed at the face. So each of the
# remaining dimensions is free, at its low face, or at its high face, and
# every combination contributes the two roots of a quadratic. Assignment 0,
# all free, is the extent.
function support_breaks(s::ParticleSupport{D,T}, prefix::SVector{F}, lo, hi) where {D,T,F}
    d = F + 1
    γ² = 1 / (1 - dot(s.v, s.v))
    r²F = zero(T)
    vrF = zero(T)
    for j in 1:F
        r²F += (prefix[j] - s.z[j])^2
        vrF += s.v[j] * (prefix[j] - s.z[j])
    end
    breaks = T[]
    extent = nothing
    for code in 0:(3^(D - d) - 1)
        r² = r²F
        vr = vrF
        vfree = zero(T)
        c = code
        for j in (d + 1):D
            c, k = divrem(c, 3)
            if k == 0
                vfree += s.v[j]^2
            else
                f = (k == 1 ? lo[j] : hi[j]) - s.z[j]
                r² += f^2
                vr += s.v[j] * f
            end
        end
        cc = γ² / (1 + γ² * vfree)
        A = 1 + cc * s.v[d]^2
        B = cc * vr * s.v[d]
        C = r² + cc * vr^2 - s.ℓ^2
        disc = B^2 - A * C
        disc > 0 || continue
        q = sqrt(disc)
        x₁ = s.z[d] + (-B - q) / A
        x₂ = s.z[d] + (-B + q) / A
        code == 0 && (extent = (x₁, x₂))
        lo[d] < x₁ < hi[d] && push!(breaks, x₁)
        lo[d] < x₂ < hi[d] && push!(breaks, x₂)
    end
    sort!(breaks)
    return breaks, extent
end

# The nested rule over the box `[lo, hi]`: `Σ w f(x)` over its points.
# `f` returns anything with `+` and multiplication by a weight, and `init`
# is its zero. One dimension at a time, `Val(n)` dimensions remaining;
# each line is split at `support_breaks`. A segment inside the support's
# extent gets the inner Gauss rule, under the substitution
# `x = a + (b - a)(1 - cos θ)/2` except on the innermost line, because the
# integral over the remaining dimensions behaves like a half-integer
# power of the distance to the segment's ends there. A segment outside
# gets the sinh rule toward the particle's centre, projected onto the
# segment, with the scale its distance from the line. `compact` skips the
# segments outside, for a kernel that vanishes there.
@inline nested_rule(f, init, s::ParticleSupport, t::TransferTables, lo, hi,
                    prefix::SVector, ::Val{0}, compact::Bool) = f(prefix)

# The segments of one line of the nested rule, along dimension
# `d = F + 1`: `acc = op(acc, xs, ws)` for each segment's points `xs` and
# weights `ws`, tuples, in order along the line.
const LINE_FOLD = quote
    d = F + 1
    breaks, extent = support_breaks(s, prefix, lo, hi)
    # The squared distance from the particle's centre to the line, outside
    # dimension `d`: through the fixed coordinates, and to the box in the
    # remaining ones.
    off² = box_distance2(s.z, lo, hi, (d + 1):D)
    for j in 1:F
        off² += (prefix[j] - s.z[j])^2
    end
    a = lo[d]
    for k in 1:(length(breaks) + 1)
        b = k <= length(breaks) ? breaks[k] : hi[d]
        if b > a
            mid = (a + b) / 2
            if extent !== nothing && extent[1] < mid < extent[2]
                acc = op(acc, inner_points(t, a, b, innermost)...)::A
            elseif !compact
                c = clamp(s.z[d], a, b)
                β = max(sqrt(off² + (s.z[d] - c)^2), eps(T) * (b - a))
                # `NM` points when `β` is at least half the segment's
                # length, where they reach `10⁻¹⁶` on the first run's
                # source, and `NS` closer. Both are converged at the
                # switch, so it moves the result by roundoff only.
                acc = β >= (b - a) / 2 ?
                      op(acc, sinh_points(t.midnodes, t.midweights, a, b, c, β)...)::A :
                      op(acc, sinh_points(t.sinhnodes, t.sinhweights, a, b, c, β)...)::A
            end
        end
        a = b
    end
    return acc
end

# The nested rule, one level per remaining dimension `n`: its line's
# segments by `line_fold`, each summed by `rule_sum` over `inner(x)`, the
# integral over the remaining dimensions at `x_d = x`, which is the next
# level. Each of the three has a method per level, so that no method
# recurs from one level to the next: inference widens such a recursion,
# the next level was then dispatched dynamically, and every accumulator,
# `(P+1)^D` numbers in the projection, was boxed. `f` is specialized on
# (`::G`), since it is only passed on. Up to four dimensions.
for n in 1:4
    @eval @inline function line_fold(op::O, acc::A, s::ParticleSupport{D,T},
                                     t::TransferTables, lo, hi, prefix::SVector{F},
                                     innermost::Bool, compact::Bool,
                                     ::Val{$n}) where {O,A,D,T,F}
        $LINE_FOLD
    end
    @eval @inline function rule_sum(g::G, init::A, xs, ws, ::Val{$n}) where {G,A}
        acc::A = init
        for k in eachindex(xs, ws)
            acc += ws[k] * g(xs[k])
        end
        return acc
    end
    @eval function nested_rule(f::G, init::A, s::ParticleSupport, t::TransferTables, lo,
                               hi, prefix::SVector, ::Val{$n}, compact::Bool) where {G,A}
        inner(x) = nested_rule(f, init, s, t, lo, hi, push(prefix, x), Val($(n - 1)),
                               compact)::A
        return line_fold((acc, xs, ws) -> acc + rule_sum(inner, init, xs, ws, Val($n)),
                         init, s, t, lo, hi, prefix, $(n == 1), compact, Val($n))
    end
end

# The inner Gauss rule's points and weights on `[a, b]`, plain on the
# innermost line and under `x = a + (b - a)(1 - cos θ)/2` on the others.
# Both are `ntuple`s of a static length, since `map` over a tuple of more
# than 32 elements allocates.
@inline function inner_points(t::TransferTables{T,P1,Q,NS,NM,NI}, a, b,
                              plain::Bool) where {T,P1,Q,NS,NM,NI}
    half = (b - a) / 2
    u, w = t.innernodes, t.innerweights
    θ(k) = T(π) * (1 + u[k]) / 2
    xs = ntuple(k -> plain ? a + half * (1 + u[k]) : a + half * (1 - cos(θ(k))), Val(NI))
    ws = ntuple(k -> plain ? w[k] * half : w[k] * T(π) / 2 * half * sin(θ(k)), Val(NI))
    return xs, ws
end

# The sinh rule's points and weights on `[a, b]` toward `c` at distance
# `β`, from the reference Gauss points `nodes` and `weights`.
@inline function sinh_points(nodes::NTuple{N}, weights::NTuple{N}, a, b, c, β) where {N}
    half = (b - a) / 2
    mid = (a + b) / 2
    ξc = (c - mid) / half
    ε = β / half
    μ, η = sinh_parameters(ξc, ε)
    xs = ntuple(k -> mid + half * (ξc + ε * sinh(μ * nodes[k] - η)), Val(N))
    ws = ntuple(k -> weights[k] * ε * μ * cosh(μ * nodes[k] - η) * half, Val(N))
    return xs, ws
end

# The far rule over the box `[lo, hi]`, on the host: the tensor product of
# the `Q`-point Gauss rule. The kernels below apply the same rule.
function gauss_rule(f, init, t::TransferTables{T,P1,Q}, lo::SVector{D},
                    hi::SVector{D}) where {T,P1,Q,D}
    acc = init
    for K in CartesianIndices(ntuple(_ -> Q, Val(D)))
        x = SVector(ntuple(d -> lo[d] + (hi[d] - lo[d]) * (1 + t.gauss[K[d]]) / 2, Val(D)))
        w = prod(ntuple(d -> t.gaussweights[K[d]] * (hi[d] - lo[d]) / 2, Val(D)))
        acc += w * f(x)
    end
    return acc
end

# A scalar source contributes to one variable. The instantaneous CPU
# source returns both components at each point. Preserve the order of
# every scalar contraction, including the nested support quadrature.
projection_type(S, ::Type{T}) where T = T
@inline weight_source(x, weights) = x * weights
@inline weight_source(x::SVector{2}, weights) = map(w -> x * w, weights)
@inline function add_projection!(a, node, var, b, value)
    @inbounds a[node..., var, b] += value
end
@inline function add_projection!(a, node, ::Val{:both}, b, value)
    @inbounds for v in 1:2
        a[node..., v, b] += value[v]
    end
end

# The graded rule over the box `[lo, hi]`: `P S` at the element's nodes,
# in the order of `element_basis`, by the tensor product of `g`'s points,
# contracted one dimension at a time as they are visited. Dimension `d`
# is integrated here and `1:d-1` inside, with `x` holding the coordinates
# of `d+1:D`; `x` keeps its type, so that inference follows the recursion.
@inline function tensor_rule(S, g::GaussRule{T,P1,Q}, lo, hi, x::SVector,
                             ::Val{d}) where {T,P1,Q,d}
    acc = zero(SVector{P1^d,projection_type(S, T)})
    for k in 1:Q
        xk = setindex(x, lo[d] + (hi[d] - lo[d]) * (1 + g.nodes[k]) / 2, d)
        column = SVector(ntuple(i -> g.contract[i][k], Val(P1)))
        acc += d == 1 ? weight_source(S(xk), column) :
               skron(column, tensor_rule(S, g, lo, hi, xk, Val(max(d - 1, 1))))
    end
    return acc
end

# What the projection does with an element: nothing when it misses the
# source's ball, the far rule in the kernels, or one of the host's rules
# when it lies within `rfar` of a particle.
const SKIP_ELEMENT = 0
const FAR_ELEMENT = 1
const HOST_ELEMENT = 2

@inline function element_class(lo, hi, ball, particles::Tuple, rfar)
    D = length(lo)
    box_distance2(ball[1], lo, hi, 1:D) >= ball[2]^2 && return SKIP_ELEMENT
    near = any(p -> box_distance2(p.z, lo, hi, 1:D) < rfar^2, particles)
    return near ? HOST_ELEMENT : FAR_ELEMENT
end

# The box of element `e` (zero-based, per dimension) of a block. Both
# faces are computed as `origin + h·(multiple of P+1)`, so neighbouring
# elements of a block share their faces bit for bit. Since TreeAMR 0.3
# `nodeposition` forms a face node from the patch's low corner and the
# block's integer corner in one rounding, so a box's face and the node on
# it may differ in the last bit, as may two blocks' boxes at their common
# face; nothing reads either to the bit.
@inline function element_box(origin, h, e, ::Val{P1}, ::Val{D}) where {P1,D}
    lo = SVector(ntuple(d -> origin[d] + h * (e[d] * P1), Val(D)))
    hi = SVector(ntuple(d -> origin[d] + h * ((e[d] + 1) * P1), Val(D)))
    return lo, hi
end

# The far rule, pass 1: `S` at every Gauss point of every far element, one
# work item per point, into `scratch`, whose extent per dimension is `E·Q`.
# Other elements' points are not written. The launch runs over the blocks
# in `active`, those the source's ball meets, and not over every block of
# the forest: on nested boxes the ball's blocks are a few percent of the
# forest's and belong to a few threads, which would do all the work.
@kernel function source_points_kernel!(scratch, S, @Const(origins), @Const(spacings),
                                       @Const(active), t::TransferTables, ball,
                                       particles, rfar, ::Val{D},
                                       ::Val{P1}) where {D,P1}
    I = @index(Global, NTuple)                 # (j1..jD, active block)
    Q = length(t.gauss)
    @inbounds begin
        b = active[I[D + 1]]
        h = spacings[b]
        e = ntuple(d -> (I[d] - 1) ÷ Q, Val(D))
        lo, hi = element_box(origins[b], h, e, Val(P1), Val(D))
        if element_class(lo, hi, ball, particles, rfar) == FAR_ELEMENT
            x = gauss_point(lo, hi, t, ntuple(d -> (I[d] - 1) % Q + 1, Val(D)))
            scratch[ntuple(d -> I[d], Val(D))..., b] = S(x)
        end
    end
end

# The Gauss point `j` (one-based per dimension) of the element `[lo, hi]`.
@inline gauss_point(lo, hi, t::TransferTables, j) =
    SVector(ntuple(d -> lo[d] + (hi[d] - lo[d]) * (1 + t.gauss[j[d]]) / 2,
                   Val(length(lo))))

# The far rule, pass 2, one work item per far element: the values at its
# `Q^D` points are contracted with `contract` one dimension at a time, in
# place in `scratch` (each line is read into a tuple before its first
# `P + 1` entries are overwritten), until its first `(P+1)^D` entries are
# `P S` at the element's nodes. `factor` times that is added to variable
# `var` of `du`.
@kernel function contract_kernel!(du, scratch, @Const(origins), @Const(spacings),
                                  @Const(active), t::TransferTables, ball, particles,
                                  rfar, factor, var, ::Val{D}, ::Val{P1}) where {D,P1}
    J = @index(Global, NTuple)                 # (e1..eD, active block)
    Q = length(t.gauss)
    @inbounds begin
        b = active[J[D + 1]]
        e = ntuple(d -> J[d] - 1, Val(D))
        lo, hi = element_box(origins[b], spacings[b], e, Val(P1), Val(D))
        if element_class(lo, hi, ball, particles, rfar) == FAR_ELEMENT
            contract_element!(du, scratch, b, e, t, factor, var, Val(D), Val(P1))
        end
    end
end

# The contraction of far element `e` (zero-based) of block `b`, in place in
# `scratch`, and its `factor` times `P S` added to variable `var` of `du`.
@inline contract_element!(du, scratch, b, e, t::TransferTables, factor, var, ::Val{D},
                          ::Val{P1}) where {D,P1} =
    contract_points!(du, scratch, b, ntuple(d -> e[d] * length(t.gauss), Val(D)), b, e,
                     t.contract, factor, var, Val(D), Val(P1))

# The same for any rule whose one-dimensional factor of `P` is `contract`,
# `Q` points per dimension: element `e` of block `b`, whose values sit in
# `scratch[base .+ j..., slot]`.
@inline function contract_points!(du, scratch, slot, base, b, e,
                                  contract::NTuple{P1,NTuple{Q}}, factor, var, ::Val{D},
                                  ::Val{P1}) where {D,P1,Q}
    @inbounds begin
        for d in 1:D
            lines = ntuple(k -> k < d ? P1 : (k == d ? 1 : Q), Val(D))
            for K in CartesianIndices(lines)
                at(j) = ntuple(k -> base[k] + (k == d ? j : K[k]), Val(D))
                line = ntuple(j -> scratch[at(j)..., slot], Val(Q))
                for i in 1:P1
                    acc = zero(eltype(scratch))
                    for j in 1:Q
                        acc += contract[i][j] * line[j]
                    end
                    scratch[at(i)..., slot] = acc
                end
            end
        end
        for K in CartesianIndices(ntuple(_ -> P1, Val(D)))
            node = ntuple(d -> e[d] * P1 + K[d], Val(D))
            local_ = ntuple(d -> base[d] + K[d], Val(D))
            add_projection!(du, node, var, b, factor * scratch[local_..., slot])
        end
    end
    return nothing
end

# The far rule on a device, over the far elements alone: `far[f]` is the
# block and the zero-based element of far element `f`, which the plan
# lists on the host. One work item per Gauss point, `(j, f)` with `j`
# the point's linear index in its element, and then one per element. On
# the CPU the launch runs over the ball's blocks and classifies each
# element there (`source_points_kernel!`); on a device that launched a work
# item for every point of those blocks, a fifth of them idle, each
# classifying its element again, about 40 % of the far rule's time on an
# H200 ("On a device" in `CODE.md`). Point `i` is the far rule's point
# `j` of far element `f`, `i - 1 = (f - 1)Q^D + (j - 1)`, as
# `launch_points!` runs it.
@inline function far_point!(i, scratch, S, origins, spacings, far,
                            t::TransferTables{T,P1,Q}, ::Val{D}) where {T,P1,Q,D}
    f, j = divrem(i - 1, Q^D) .+ 1
    @inbounds begin
        b, e = far[f]
        lo, hi = element_box(origins[b], spacings[b], e, Val(P1), Val(D))
        J = Tuple(CartesianIndices(ntuple(_ -> Q, Val(D)))[j])
        x = gauss_point(lo, hi, t, J)
        scratch[ntuple(d -> e[d] * Q + J[d], Val(D))..., b] = S(x)
    end
    return nothing
end

# The passes that evaluate the source on a device, one work item per
# point: `body(i, args...)` for `i` in `1:n`, which recovers its point
# from `i` itself. One linear index, where KernelAbstractions forms a
# multi-dimensional one with run-time divisions per axis, saves a tenth
# of the far rule's source pass on an H200, as TreeAMR found for its
# copy kernels.
@kernel function points_kernel!(body, args)
    i = @index(Global, Linear)
    body(i, args...)
end

launch_points!(backend, body, n, args) =
    n == 0 ? nothing : points_kernel!(backend)(body, args; ndrange=n)

@kernel function far_contract_kernel!(du, scratch, @Const(far), t::TransferTables,
                                      factor, var, ::Val{D}, ::Val{P1}) where {D,P1}
    f = @index(Global, Linear)
    @inbounds b, e = far[f]
    contract_element!(du, scratch, b, e, t, factor, var, Val(D), Val(P1))
end

# The graded rule on a device, one band's `GaussRule` over its list of
# elements, as the far rule runs there: the source at every point into
# `scratch`, `Q` points per dimension and element `f` of the list, then
# the contraction one dimension at a time. The points are `tensor_rule`'s,
# and the contraction takes the same products in the same order, so on
# the CPU the result is the host rule's to the bit (a test); a device
# fuses some of the multiply-adds.
@inline function graded_point!(i, scratch, S, origins, spacings, list,
                               g::GaussRule{T,P1,Q}, ::Val{D}) where {T,P1,Q,D}
    f, j = divrem(i - 1, Q^D) .+ 1
    @inbounds begin
        b, e = list[f]
        lo, hi = element_box(origins[b], spacings[b], e, Val(P1), Val(D))
        J = Tuple(CartesianIndices(ntuple(_ -> Q, Val(D)))[j])
        x = SVector(ntuple(d -> lo[d] + (hi[d] - lo[d]) * (1 + g.nodes[J[d]]) / 2, Val(D)))
        scratch[J..., f] = S(x)
    end
    return nothing
end

@kernel function graded_contract_kernel!(du, scratch, @Const(list), g::GaussRule, factor,
                                         var, ::Val{D}, ::Val{P1}) where {D,P1}
    f = @index(Global, Linear)
    @inbounds b, e = list[f]
    contract_points!(du, scratch, f, ntuple(_ -> 0, Val(D)), b, e, g.contract, factor, var,
                     Val(D), Val(P1))
end

"""
    projection_scratch(p::WaveProblem, t::TransferTables)

The scratch array [`project_source!`](@ref) evaluates the source into:
`E·Q` points per dimension and block, on the field sets' backend. Pass it
as `scratch` to reuse it across calls.
"""
function projection_scratch(p::WaveProblem{T,D}, t::TransferTables{T,P1,Q},
                            ::Type{V}=T) where {T,D,P1,Q,V}
    E = p.fs.forest.N ÷ P1
    return allocate(get_backend(p.fs.work), V, ntuple(_ -> E * Q, D)..., nblocks(p.fs))
end

"""
    ParticleFrame(p::WaveProblem)

Where the particles' transfer runs, and how its positions are physical:
on a brick in flat space the whole forest, whose coordinates are
physical; on a [`FullGeometry`](@ref) its one patch whose map is affine
and the same along every dimension, `x = origin + scale ⋅ ξ`
([`affine_map`](@ref TreeWaveOLDG.affine_map)), the seven-patch and the
thirteen-patch balls' cube. Anything else is refused.

The transfer maps every block origin and spacing it reads through the
frame and locates a position in the frame's patch, so that its element
boxes, the distances `rnear`, `rfar` and the graded bands, the
quadratures and the pairing's integrals are all physical. `P S` needs no
factor, since the Jacobian cancels between `∫ S φₙ` and `wₙ`. The
source's ball and every particle's support must lie inside the patch.
On a brick the frame is the identity and changes no bit. See "Particles
in the ball" in `CODE.md`.
"""
struct ParticleFrame{D,T}
    patch::Int                      # 0 on a brick
    origin::SVector{D,T}
    scale::T
end

ParticleFrame(fs::FieldSet{T,D}) where {T,D} =
    TreeAMR.ispatched(fs.forest) ? throw(ArgumentError(
        "the forest has patches, and the particles' frame needs the geometry that maps " *
        "them: take it from the WaveProblem, ParticleFrame(wave)")) :
    ParticleFrame{D,T}(0, zero(SVector{D,T}), one(T))

function ParticleFrame(p::WaveProblem{T,D}) where {T,D}
    if p.metric === nothing
        TreeAMR.ispatched(p.fs.forest) && throw(ArgumentError(
            "the particles run on a brick in flat space or in the affine patch of a full " *
            "geometry, and this wave problem has a forest of patches without a geometry " *
            "(\"Particles in the ball\" in CODE.md)"))
        return ParticleFrame(p.fs)
    end
    geo = p.metric.geometry
    geo isa FullGeometry || throw(ArgumentError(
        "the particles run on a brick in flat space or in the affine patch of a full " *
        "geometry, and this wave problem has the diagonal geometry " *
        "$(nameof(typeof(geo))), whose patches are not affine (\"Particles in the " *
        "ball\" in CODE.md)"))
    forest = p.fs.forest
    patches = filter(q -> affine_patch(geo, q), 1:TreeAMR.npatches(forest))
    length(patches) == 1 || throw(ArgumentError(
        "the particles run in the one patch of a full geometry whose map is affine, " *
        "and $(nameof(typeof(geo))) has $(length(patches)): $patches"))
    q = only(patches)
    origin, scale = affine_map(geo, q)
    return ParticleFrame{D,T}(q, SVector{D,T}(origin), T(scale))
end

# A position of the frame's patch, logical `ξ`, in physical coordinates.
# On a brick `ξ` itself, so that the frame changes no bit there.
@inline frame_point(f::ParticleFrame{D,T}, ξ) where {D,T} =
    f.patch == 0 ? SVector{D,T}(Tuple(ξ)) :
    SVector{D,T}(ntuple(d -> f.origin[d] + f.scale * ξ[d], Val(D)))

# Every block's origin and spacing in physical coordinates, as TreeAMR's
# `block_origins` and `block_spacings` give them in logical ones. Blocks
# outside the frame's patch get numbers too, which mean nothing:
# `frame_blocks` says which are in it.
frame_origins(forest, f::ParticleFrame{D,T}) where {D,T} =
    NTuple{D,T}[Tuple(frame_point(f, o)) for o in block_origins(forest, T)]
frame_spacings(forest, f::ParticleFrame{D,T}) where {D,T} =
    f.scale .* block_spacings(forest, T)
frame_blocks(forest, f::ParticleFrame) =
    f.patch == 0 ? block_patches(forest) .> 0 : block_patches(forest) .== f.patch
# Whether the leaf `key`, of any rank, is in the frame's patch.
frame_has(forest, f::ParticleFrame, key) =
    f.patch == 0 ? patch(forest, key) > 0 : patch(forest, key) == f.patch

# One block's origin, spacing and extent, by its key.
frame_origin(forest, f::ParticleFrame{D,T}, key) where {D,T} =
    frame_point(f, block_origin(T, forest, key))
frame_spacing(forest, f::ParticleFrame{D,T}, key) where {D,T} =
    f.scale * spacing(T, forest, key)
function frame_extent(forest, f::ParticleFrame, key)
    lo = frame_origin(forest, f, key)
    return lo, lo .+ frame_spacing(forest, f, key) * forest.N
end

# The finest element width, in physical units.
frame_hₑ(forest, f::ParticleFrame{D,T}, P1) where {D,T} =
    f.scale * minimum_spacing(T, forest) * P1

# The domain the transfer works in: the brick's extents, or the patch's
# box in physical coordinates, as `(lo, hi)` per dimension.
function frame_domain(forest, f::ParticleFrame{D,T}) where {D,T}
    f.patch == 0 && return ntuple(d -> (T(forest.extents[d][1]), T(forest.extents[d][2])), D)
    ext = TreeAMR.patch_extents(forest, f.patch)
    lo = frame_point(f, ntuple(d -> ext[d][1], D))
    hi = frame_point(f, ntuple(d -> ext[d][2], D))
    return ntuple(d -> (lo[d], hi[d]), D)
end

# The leaf that holds the physical position `x`, as `locate_point` finds
# it: on a brick at `x`, folded into the domain; in a patch at the logical
# position `(x - origin)/scale` of the patch, or `nothing` outside it,
# since the transfer looks across no glue. It is the forest's global leaf
# index, which under MPI is a local block only on the rank that owns it
# (`local_block`); serially the two coincide.
function frame_locate(forest, f::ParticleFrame{D,T}, x) where {D,T}
    f.patch == 0 && return locate_point(forest, Tuple(x))
    dom = frame_domain(forest, f)
    all(d -> dom[d][1] <= x[d] <= dom[d][2], 1:D) || return nothing
    ξ = ntuple(d -> (x[d] - f.origin[d]) / f.scale, D)
    return locate_point(forest, PatchPoint(ξ, f.patch))
end

# In a patch the source's ball has to lie inside it, since the transfer
# works in the patch alone; a brick's ball is the check of the faces'
# own ("The transfer" in `CODE.md`).
function check_in_patch(forest, f::ParticleFrame{D}, lo, hi, what, thing) where {D}
    f.patch == 0 && return nothing
    dom = frame_domain(forest, f)
    all(d -> dom[d][1] <= lo[d] && hi[d] <= dom[d][2], 1:D) && return nothing
    throw(ArgumentError(
        "$what needs $thing inside patch $(f.patch), where the particles' transfer " *
        "runs, $(map(collect, dom)) in physical coordinates, and it reaches from " *
        "$(Tuple(lo)) to $(Tuple(hi)): the transfer works in that patch alone"))
end

# The transfer measures its distances (`rnear`, `rfar` and the graded
# bands) in units of the finest element width `hₑ`, classifies its near
# and graded elements in it, and divides by its weights, so every element
# it touches has to be on the finest level: those of every block the
# source's ball meets, and of every block that holds part of a particle's
# support. On a coarser element every one of them would be off by the
# ratio of the spacings, and the quadrature chosen for it silently too
# coarse. The forest may be refined elsewhere ("Nested boxes" in
# `CODE.md`). In a patch, ball and support have to lie inside it, and
# only its blocks are looked at. Both checks read the forest's leaves, not
# a rank's blocks, so that under MPI every rank refuses or none does.
function check_finest(fs::FieldSet{T,D}, ball, what,
                      frame::ParticleFrame=ParticleFrame(fs)) where {T,D}
    forest = fs.forest
    top = maxlevel(forest)
    c, R = SVector{D,T}(Tuple(ball[1])), T(ball[2])
    check_in_patch(forest, frame, c .- R, c .+ R, what, "the source's ball of radius $R " *
                   "about $(Tuple(c))")
    for key in forest.leaves
        level(key) == top && continue
        frame_has(forest, frame, key) || continue
        lo, hi = frame_extent(forest, frame, key)
        r² = box_distance2(c, lo, hi, 1:D)
        r² < R^2 || continue
        r = sqrt(r²)
        throw(ArgumentError(
            "$what needs the finest level, $top, under the source's ball of radius " *
            "$R about $(Tuple(c)), and a block of level $(level(key)) reaches to " *
            "$r from the ball's centre, $(R - r) inside it: the transfer measures " *
            "its distances in the finest element width hₑ, and would integrate a " *
            "coarser element with a rule chosen for a finer one"))
    end
    return nothing
end

function check_finest(fs::FieldSet{T,D}, s::ParticleSupport{D}, what,
                      frame::ParticleFrame=ParticleFrame(fs)) where {T,D}
    forest = fs.forest
    top = maxlevel(forest)
    check_in_patch(forest, frame, s.z .- s.ℓ, s.z .+ s.ℓ, what,
                   "the support of radius $(s.ℓ) about z = $(Tuple(s.z))")
    for corner in CartesianIndices(ntuple(_ -> 2, D))
        x = ntuple(d -> s.z[d] + (corner[d] == 1 ? -s.ℓ : s.ℓ), D)
        g = frame_locate(forest, frame, x)
        # Past the domain's faces, which `support_elements` refuses.
        g === nothing && continue
        key = forest.leaves[g]
        level(key) == top && continue
        lo, hi = frame_extent(forest, frame, key)
        r = sqrt(box_distance2(s.z, lo, hi, 1:D))
        throw(ArgumentError(
            "$what needs the finest level, $top, under every particle's support, and " *
            "the support of radius $(s.ℓ) about z = $(Tuple(s.z)) reaches a block of " *
            "level $(level(key)), $r from z: the transfer measures its distances in " *
            "the finest element width hₑ, and would integrate a coarser element with " *
            "a rule chosen for a finer one"))
    end
    return nothing
end

function check_tables(p::WaveProblem, t::TransferTables)
    order(t) == order(p.element) || throw(ArgumentError(
        "the transfer tables are for order P = $(order(t)), the problem's element for " *
        "P = $(order(p.element))"))
    return nothing
end

"""
    project_source!(du, p::WaveProblem, t::TransferTables, S, particles; ball,
                    rnear = 1, factor = -1, var = 2, scratch = nothing,
                    sourceball = nothing)

Add `factor · (P S)` to variable `var` of the state vector `du`, where
`(P S)ₙ = (1/wₙ) ∫_{element(n)} S φₙ` is the projection of the source `S`
onto the nodes (INSPIRAL.md, "The transfer operator"). The defaults
subtract it from `v`'s rate, as the remainder equations want.

- `S(x)` takes an `SVector{D}` and returns a number. It is a kernel
  argument, so it must be `isbits`.
- `particles` is a tuple of [`ParticleSupport`](@ref)s: where `S` is
  sharply peaked.
- `ball = (centre, R)` holds `S`'s support; elements that miss it are
  skipped, and blocks that miss it are left out of the launch.
- `rnear` is in units of the element width `hₑ`: elements closer than
  `rnear·hₑ` to a particle use the nested rule, those closer than
  `t.rfar·hₑ` the graded rule, and the others the far one. At the
  defaults the rules agree to `10⁻¹²` relative where they meet
  ("Quadrature" in `CODE.md`).
- `sourceball`, a [`SourceBall`](@ref TreeWaveOLDG.SourceBall) built for
  this `ball` once, saves building it at every call: what the
  projection reads of the forest that does not move with the particles.
  One built for another ball is refused.

The forest may be refined, but every block the ball meets, and every
block that holds part of a particle's support, must be on the finest
level, whose element width the distances are measured in; anything else
is refused, naming the block's level and how far into the ball it reaches
("Nested boxes" in `CODE.md`).

The far elements run as two kernels, one over the quadrature points and
one over the elements. The others, several hundred per particle, run on
the host, threaded over elements; each writes only its own nodes, so the
result does not depend on the thread count. An element near two
particles takes its rule from the nearer; one that two particles'
supports meet is refused.
"""
function project_source!(du, p::WaveProblem{T,D}, t::TransferTables, S, particles::Tuple;
                         ball, rnear::Real=1, factor=-one(T), var::Int=2,
                         scratch=nothing, sourceball=nothing) where {T,D}
    check_tables(p, t)
    plan = projection_plan(p, t, particles, ball, rnear; sourceball)
    scratch === nothing && (scratch = projection_scratch(p, t))
    dua = statearray(du, p.fs)
    project_far!(dua, plan, t, S, scratch, T(factor), var)
    project_graded!(dua, plan, t, S, T(factor), var)
    project_near!(dua, plan, t, S, T(factor), var)
    synchronize(plan.backend)
    return du
end

"""
    SourceBall(p::WaveProblem, ball; what = "project_source!")

What a projection reads of the forest that does not move with the
particles, for the source's ball `ball = (centre, R)`: the particles'
frame, the finest element width, every block's origin and spacing in
physical coordinates, on the host and on the problem's backend, and the
blocks the ball meets. Building it checks that the ball lies on the
finest level, naming `what` if not. [`project_source!`](@ref) takes one as `sourceball` and
then builds only what the particles' positions decide, the elements near
them; [`InspiralProblem`](@ref) builds one for its window's ball. Without
it every call builds these again, which at `4·10⁴` blocks costs half the
projection ("Particles on a device" in `PLAN.md`).
"""
struct SourceBall{D,T,O,S,A}
    frame::ParticleFrame{D,T}
    hₑ::T
    region::Tuple{SVector{D,T},T}
    origins::Vector{NTuple{D,T}}
    spacings::Vector{T}
    mask::Vector{Bool}
    dev_origins::O
    dev_spacings::S
    active::A
end

function SourceBall(p::WaveProblem{T,D}, ball; what="project_source!") where {T,D}
    fs = p.fs
    forest = fs.forest
    frame = ParticleFrame(p)
    check_finest(fs, ball, what, frame)
    backend = get_backend(fs.work)
    hₑ = frame_hₑ(forest, frame, order(p.element) + 1)
    region = (SVector{D,T}(ball[1]), T(ball[2]))
    origins = frame_origins(forest, frame)
    spacings = frame_spacings(forest, frame)
    inpatch = frame_blocks(forest, frame)
    mask = map(eachindex(origins)) do b
        lo = SVector(origins[b])
        inpatch[b] &&
            box_distance2(region[1], lo, lo .+ spacings[b] * forest.N, 1:D) < region[2]^2
    end
    return SourceBall(frame, hₑ, region, origins, spacings, mask,
                      to_backend(backend, origins), to_backend(backend, spacings),
                      to_backend(backend, Int32.(findall(mask))))
end

# Where a projection's work is: the blocks' geometry on the host and on
# the kernels' backend, which blocks meet the source's ball (both from
# `sourceball`, built here when none is given), and the host's elements,
# nested and graded, which the particles' positions decide.
# `bin/projection.jl` times the passes that read it separately.
function projection_plan(p::WaveProblem{T,D}, t::TransferTables{T,P1}, particles, ball,
                         rnear; sourceball=nothing) where {T,D,P1}
    0 <= rnear <= t.rfar || throw(ArgumentError(
        "rnear = $rnear must lie between 0 and the far rule's distance rfar = $(t.rfar)"))
    fs = p.fs
    region = (SVector{D,T}(ball[1]), T(ball[2]))
    if sourceball === nothing
        sourceball = SourceBall(p, region)
    elseif sourceball.region != region
        throw(ArgumentError(
            "the source's ball is $(Tuple(region[1])) of radius $(region[2]), and the " *
            "sourceball was built for $(Tuple(sourceball.region[1])) of radius " *
            "$(sourceball.region[2])"))
    end
    (; frame, hₑ, origins, spacings, mask) = sourceball
    foreach(s -> check_finest(fs, s, "project_source!", frame), particles)
    backend = get_backend(fs.work)
    rn = T(rnear) * hₑ
    rf = t.rfar * hₑ
    # Two supports in one element are found in a rank's own blocks; over
    # MPI every rank refuses with the one that found it.
    near, graded, far = agree_refusal(fs) do
        host_elements(fs, t, origins, spacings, mask, region, particles, rn, rf, hₑ,
                      Val(P1))
    end
    return (; fs, backend, hₑ, rn, rf, region, particles, origins, spacings,
            sourceball.dev_origins, sourceball.dev_spacings, sourceball.active, near,
            graded,
            dev_graded=map(list -> to_backend(backend, map(x -> (Int32(x[1]), Int32.(x[2])),
                                                           list)), graded),
            far=to_backend(backend, far))
end

# The far elements: the source at their Gauss points, then the
# contraction into `dua`. Both run over the ball's blocks only, which the
# launch splits evenly over the threads rather than giving each block to
# its owner: the ball's blocks are contiguous runs in the forest's order,
# owned by a few threads. Each block's results are those of the same
# arithmetic whichever thread runs it.
function project_far!(dua, plan, t::TransferTables{T,P1,Q}, S, scratch, factor,
                      var) where {T,P1,Q}
    (; fs, backend) = plan
    D = length(plan.region[1])
    E = fs.forest.N ÷ P1
    n = length(plan.active)
    # On a device the source's coefficient tables go into an array of
    # their own, so that the kernel's argument is small; on the CPU it is
    # `S` itself.
    S = S isa ParticleSource ? device_source(S, backend) : S
    backend isa CPU || return project_far_list!(dua, plan, t, S, scratch, factor, var)
    TreeAMR.launch_by_owner!(source_points_kernel!, backend, scratch, S, plan.dev_origins,
                             plan.dev_spacings, plan.active, t, plan.region,
                             plan.particles, plan.rf, Val(D), Val(P1);
                             ndrange=(ntuple(_ -> E * Q, D)..., n))
    synchronize(backend)
    TreeAMR.launch_by_owner!(contract_kernel!, backend, dua, scratch, plan.dev_origins,
                             plan.dev_spacings, plan.active, t, plan.region,
                             plan.particles, plan.rf, factor, var, Val(D), Val(P1);
                             ndrange=(ntuple(_ -> E, D)..., n))
    synchronize(backend)
    return nothing
end

# The far rule over the plan's list of far elements, as a device runs it:
# the same points and the same contraction as `project_far!`'s launch over
# the ball's blocks, so on any backend the same `du` (a test runs both on
# the CPU). It does not wait for the device: the host's rules run while
# it works, and what they add is launched after it on the same stream.
function project_far_list!(dua, plan, t::TransferTables{T,P1,Q}, S, scratch, factor,
                           var) where {T,P1,Q}
    backend = plan.backend
    D = length(plan.region[1])
    nf = length(plan.far)
    nf == 0 && return nothing
    launch_points!(backend, far_point!, Q^D * nf,
                   (scratch, S, plan.dev_origins, plan.dev_spacings, plan.far, t, Val(D)))
    far_contract_kernel!(backend)(dua, scratch, plan.far, t, factor, var, Val(D), Val(P1);
                                  ndrange=nf)
    return nothing
end

# The graded elements, one band at a time: on the CPU threaded over
# elements, on a device as the far rule runs there, in two kernels per
# band. `S` is the host's source.
function project_graded!(dua, plan, t::TransferTables, S, factor, var)
    if plan.backend isa CPU
        foreach((g, list) -> project_tensor!(dua, plan, t, g, list, S, factor, var),
                t.graded, plan.graded)
    else
        Sd = S isa ParticleSource ? device_source(S, plan.backend) : S
        foreach((g, list) -> project_graded_list!(dua, plan, g, list, Sd, factor, var),
                t.graded, plan.dev_graded)
    end
    return nothing
end

# One band of the graded rule in kernels, on any backend, over `list`, the
# band's elements as `(block, element)` in `Int32` on the backend. It does
# not wait for a device.
function project_graded_list!(dua, plan, g::GaussRule{T,P1,Q}, list, S, factor,
                              var) where {T,P1,Q}
    n = length(list)
    n == 0 && return nothing
    D = ndims(dua) - 2
    backend = plan.backend
    scratch = allocate(backend, T, ntuple(_ -> Q, D)..., n)
    launch_points!(backend, graded_point!, Q^D * n,
                   (scratch, S, plan.dev_origins, plan.dev_spacings, list, g, Val(D)))
    graded_contract_kernel!(backend)(dua, scratch, list, g, factor, var, Val(D), Val(P1);
                                     ndrange=n)
    return nothing
end

function project_tensor!(dua, plan, t::TransferTables{T,P1}, g::GaussRule, list, S, factor,
                         var) where {T,P1}
    isempty(list) && return nothing    # and the loop is not compiled
    D = ndims(dua) - 2                 # from the type, so that `Val(D)` is static
    # Formed here, where `D` is a constant. The loop's closure holds `D`
    # as a number, and a `Val(D)` formed there dispatched at run time:
    # every call boxed its source, kilobytes, and its result.
    vD, vP1 = Val(D), Val(P1)
    values = Vector{SVector{P1^D,projection_type(S, T)}}(undef, length(list))
    Threads.@threads :dynamic for i in eachindex(list)
        b, e = list[i]
        lo, hi = element_box(plan.origins[b], plan.spacings[b], e, vP1, vD)
        values[i] = factor * tensor_rule(S, g, lo, hi, lo, vD)
    end
    add_elements!(dua, plan.backend, list, values, var)
    return nothing
end

# What the host's rules found, added to `dua` on its backend: element
# `list[i] = (b, e, …)` gets `values[i]`, its nodes in the order of
# `CartesianIndices`, in one launch. No two items write one node, since
# no element is on two of the host's lists and its nodes are its own.
function add_elements!(dua, backend, list, values::Vector{SVector{M,T}}, var) where {M,T}
    isempty(list) && return nothing
    D = ndims(dua) - 2
    P1 = round(Int, M^(1 / D))
    elements = to_backend(backend, [(Int32(x[1]), Int32.(x[2])) for x in list])
    element_add_kernel!(backend)(dua, elements, to_backend(backend, values), var, Val(D),
                                 Val(P1); ndrange=(M, length(list)))
    return nothing
end

@kernel function element_add_kernel!(dua, @Const(elements), @Const(values), var,
                                     ::Val{D}, ::Val{P1}) where {D,P1}
    m, i = @index(Global, NTuple)
    @inbounds b, e = elements[i]
    K = CartesianIndices(ntuple(_ -> P1, Val(D)))[m]
    node = ntuple(d -> e[d] * P1 + K[d], Val(D))
    @inbounds add_projection!(dua, node, var, b, values[i][m])
end

# The near elements, on the host. One element, the one holding the
# particle, takes about a third of the near work, so threading over
# elements left it on one thread whatever the thread count. The work is
# threaded over the points of each element's outermost line instead: each
# point's integral over the other dimensions is one item, and the items
# are summed per segment and the segments per element in the order the
# nested rule sums them, so the result does not depend on the thread
# count, and is the serial nested rule's to roundoff (the compiler may fuse
# a `muladd` in one and not in the other). The items are handed out one at
# a time (`:greedy`): `:dynamic` cuts the list into one contiguous chunk
# per thread, the items near a particle lie together in it and cost
# hundreds of times the others, and with the lab slice's source one chunk
# held most of the work, 0.96 s where the evaluations take about 0.2 s on
# 64 threads (CODE.md, "Prescribed paths" under "Measured results").
#
# On a device the host plans the nested rule's points and the device
# evaluates and sums them (`project_near_points!`).
function project_near!(dua, plan, t::TransferTables{T,P1}, S, factor, var) where {T,P1}
    isempty(plan.near) && return nothing
    plan.backend isa CPU && return project_near_host!(dua, plan, t, S, factor, var)
    Sd = S isa ParticleSource ? device_source(S, plan.backend) : S
    return project_near_points!(dua, plan, t, Sd, factor, var)
end

# The outermost line's segments of every near element, as `(element, xs,
# ws)`, in the order of `plan.near`, and its points as `(segment, point)`.
function near_segments(plan, t::TransferTables{T,P1}, ::Val{D}) where {T,P1,D}
    near = plan.near
    segments = Tuple{Int,Vector{T},Vector{T}}[]
    for i in eachindex(near)
        lo, hi = near_box(plan, i, Val(P1), Val(D))
        line_fold((list, xs, ws) -> push!(list, (i, collect(T, xs), collect(T, ws))),
                  segments, plan.particles[near[i][3]], t, lo, hi, SVector{0,T}(), D == 1,
                  false, Val(D))
    end
    items = [(j, k) for j in eachindex(segments) for k in eachindex(segments[j][2])]
    return segments, items
end

@inline near_box(plan, i, ::Val{P1}, ::Val{D}) where {P1,D} =
    element_box(plan.origins[plan.near[i][1]], plan.spacings[plan.near[i][1]],
                plan.near[i][2], Val(P1), Val(D))

function project_near_host!(dua, plan, t::TransferTables{T,P1}, S, factor,
                            var) where {T,P1}
    near = plan.near
    D = ndims(dua) - 2                 # from the type, so that `Val(D)` is static
    # Formed here, as in `project_tensor!`: inside the loop's closure they
    # dispatched at run time, and every outer point boxed its integrand,
    # tens of kilobytes with the source, and the rule's result.
    vD, vD1, vP1 = Val(D), Val(D - 1), Val(P1)
    particles = plan.particles
    box(i) = near_box(plan, i, vP1, vD)
    segments, items = near_segments(plan, t, vD)
    wₙ = element_weights(t, plan.hₑ, vD)
    init = zero(SVector{P1^D,projection_type(S, T)})
    values = Vector{typeof(init)}(undef, length(items))
    Threads.@threads :greedy for n in eachindex(items)
        j, k = items[n]
        i = segments[j][1]
        lo, hi = box(i)
        integrand(x) = weight_source(S(x), element_basis(t, lo, hi, x))
        values[n] = nested_rule(integrand, init, particles[near[i][3]], t, lo, hi,
                                SVector{1,T}(segments[j][2][k]), vD1, false)
    end
    sums = fill(init, length(near))
    n = 0
    for (i, xs, ws) in segments
        acc = init
        for k in eachindex(xs, ws)
            acc += ws[k] * values[n += 1]
        end
        sums[i] += acc
    end
    add_elements!(dua, plan.backend, near, map(s -> factor .* s ./ wₙ, sums), var)
    return nothing
end

# The nested rule as a device runs it, on any backend. The host lists
# every point of the rule with its weight, the product of its lines'
# weights, threaded over the outermost lines' points as the host's rule
# is; the backend evaluates the source at each point, one work item per
# point, sums each chunk of up to `NEAR_CHUNK` of an element's points per
# node, and each element's chunks in order, and adds the result to its
# nodes. The points are the host rule's, and the sums are in another
# order, so the result is the host's to rounding (a test).
const NEAR_CHUNK = 256

function project_near_points!(dua, plan, t::TransferTables{T,P1}, S, factor,
                              var) where {T,P1}
    near = plan.near
    D = ndims(dua) - 2
    xs, ws, first = nested_points(plan, t, Val(D))
    n = length(xs)
    n == 0 && return nothing
    # The chunks, `(first point, last point)`, and each element's.
    chunks = Tuple{Int32,Int32}[]
    elements = Tuple{Int32,NTuple{D,Int32},Int32,Int32}[]
    boxes = Tuple{SVector{D,T},SVector{D,T}}[]
    for i in eachindex(near)
        c₁ = length(chunks) + 1
        for a in first[i]:NEAR_CHUNK:(first[i + 1] - 1)
            push!(chunks, (a, min(a + NEAR_CHUNK - 1, first[i + 1] - 1)))
            push!(boxes, near_box(plan, i, Val(P1), Val(D)))
        end
        push!(elements, (Int32(near[i][1]), Int32.(near[i][2]), c₁, length(chunks)))
    end
    backend = plan.backend
    dxs, dws = to_backend(backend, xs), to_backend(backend, ws)
    values = allocate(backend, T, n)
    launch_points!(backend, near_point!, n, (values, S, dxs))
    M = P1^D
    partials = allocate(backend, T, M, length(chunks))
    near_partials_kernel!(backend)(partials, values, dxs, dws, to_backend(backend, chunks),
                                   to_backend(backend, boxes), t, Val(D), Val(P1);
                                   ndrange=(M, length(chunks)))
    near_finish_kernel!(backend)(dua, partials, to_backend(backend, elements),
                                 element_weights(t, plan.hₑ, Val(D)), factor, var, Val(D),
                                 Val(P1); ndrange=(M, length(elements)))
    return nothing
end

# Every point of the nested rule over the plan's near elements, `xs[p]`
# with weight `ws[p]`, element `i`'s from `first[i]` to `first[i + 1] - 1`.
# Threaded over the outermost lines' points, in two passes: one counts
# each one's points, the other writes them at their offsets. Collecting
# them into a vector per point allocated 200 MB at `d/8` and spent most
# of its time in the garbage collector.
function nested_points(plan, t::TransferTables{T,P1}, ::Val{D}) where {T,P1,D}
    near = plan.near
    segments, items = near_segments(plan, t, Val(D))
    function visit(sink, n)
        j, k = items[n]
        i = segments[j][1]
        lo, hi = near_box(plan, i, Val(P1), Val(D))
        collect_points!(sink, plan.particles[near[i][3]], t, lo, hi,
                        SVector{1,T}(segments[j][2][k]), segments[j][3][k], Val(D - 1))
        return sink.n
    end
    counts = zeros(Int, length(items))
    Threads.@threads :greedy for n in eachindex(items)
        counts[n] = visit(PointSink{SVector{D,T},T}(nothing, nothing, 0), n)
    end
    offsets = cumsum(vcat(0, counts))
    xs = Vector{SVector{D,T}}(undef, offsets[end])
    ws = Vector{T}(undef, offsets[end])
    Threads.@threads :greedy for n in eachindex(items)
        visit(PointSink{SVector{D,T},T}(xs, ws, offsets[n]), n)
    end
    perelement = zeros(Int, length(near))
    for n in eachindex(items)
        perelement[segments[items[n][1]][1]] += counts[n]
    end
    return xs, ws, cumsum(vcat(1, perelement))
end

# Where `collect_points!` puts the points: it counts them in `n`, and
# writes them from `n + 1` on into `xs` and `ws` unless they are `nothing`.
mutable struct PointSink{X,W,XS<:Union{Nothing,Vector{X}},WS<:Union{Nothing,Vector{W}}}
    xs::XS
    ws::WS
    n::Int
end

PointSink{X,W}(xs, ws, n) where {X,W} = PointSink{X,W,typeof(xs),typeof(ws)}(xs, ws, n)

@inline function sink_point!(s::PointSink, x, w)
    s.n += 1
    if s.xs !== nothing
        @inbounds s.xs[s.n] = x
        @inbounds s.ws[s.n] = w
    end
    return nothing
end

# The points of the nested rule's remaining `n` dimensions through
# `prefix`, each with `w` times its lines' weights, into `sink`. A method
# per level, as `nested_rule` has.
@inline collect_points!(sink, s, t, lo, hi, prefix, w, ::Val{0}) =
    sink_point!(sink, prefix, w)

for n in 1:4
    @eval function collect_points!(sink::PointSink, s::ParticleSupport, t::TransferTables,
                                   lo, hi, prefix::SVector, w, ::Val{$n})
        op = (acc, lxs, lws) -> begin
            for k in eachindex(lxs, lws)
                collect_points!(sink, s, t, lo, hi, push(prefix, lxs[k]), w * lws[k],
                                Val($(n - 1)))
            end
            acc
        end
        line_fold(op, nothing, s, t, lo, hi, prefix, $(n == 1), false, Val($n))
        return nothing
    end
end

@inline function near_point!(p, values, S, xs)
    @inbounds values[p] = S(xs[p])
    return nothing
end

# Work item `(m, c)`: chunk `c`'s points summed for node `m` of their
# element, `Σ w S φ_m`, with `φ_m` as `element_basis` forms it.
@kernel function near_partials_kernel!(partials, @Const(values), @Const(xs), @Const(ws),
                                       @Const(chunks), @Const(boxes), t::TransferTables,
                                       ::Val{D}, ::Val{P1}) where {D,P1}
    m, c = @index(Global, NTuple)
    @inbounds begin
        a, b = chunks[c]
        lo, hi = boxes[c]
        K = CartesianIndices(ntuple(_ -> P1, Val(D)))[m]
        acc = zero(eltype(partials))
        for p in a:b
            x = xs[p]
            φ = one(eltype(partials))
            for d in 1:D
                ξ = (2x[d] - lo[d] - hi[d]) / (hi[d] - lo[d])
                φ = lagrange_values(t, ξ)[K[d]] * φ
            end
            acc += ws[p] * (values[p] * φ)
        end
        partials[m, c] = acc
    end
end

# Work item `(m, i)`: element `i`'s chunks summed in order for node `m`,
# and `factor` times that over `wₙ[m]` added to its node.
@kernel function near_finish_kernel!(du, @Const(partials), @Const(elements), wₙ, factor,
                                     var, ::Val{D}, ::Val{P1}) where {D,P1}
    m, i = @index(Global, NTuple)
    @inbounds begin
        b, e, c₁, c₂ = elements[i]
        acc = zero(eltype(partials))
        for c in c₁:c₂
            acc += partials[m, c]
        end
        K = CartesianIndices(ntuple(_ -> P1, Val(D)))[m]
        node = ntuple(d -> e[d] * P1 + K[d], Val(D))
        du[node..., var, b] += factor * acc / wₙ[m]
    end
end

# The host's elements of the projection, found on the host: the nested
# rule's as `(block, element, particle)`, and the graded rule's as
# `(block, element)`, one list per band. The nested rule clusters toward
# one particle, the nearest: another particle within `rnear` is then at
# least about half their separation away, where the rule's 16 to 48 points
# per line resolve its field better than the graded rule's do. Only an
# element that two supports meet is refused, since the rule splits at one.
# The graded rule's band is chosen by the distance to the nearest
# particle.
function host_elements(fs::FieldSet{T,D}, t::TransferTables, origins, spacings, mask,
                       region, particles, rn, rf, hₑ, ::Val{P1}) where {T,D,P1}
    E = fs.forest.N ÷ P1
    near = Tuple{Int,NTuple{D,Int},Int}[]
    graded = map(_ -> Tuple{Int,NTuple{D,Int}}[], t.graded)
    far = Tuple{Int32,NTuple{D,Int32}}[]
    for b in 1:nblocks(fs)
        mask[b] || continue
        for J in CartesianIndices(ntuple(_ -> E, D))
            e = Tuple(J) .- 1
            lo, hi = element_box(origins[b], spacings[b], e, Val(P1), Val(D))
            class = element_class(lo, hi, region, particles, rf)
            class == FAR_ELEMENT && push!(far, (Int32(b), Int32.(e)))
            class == HOST_ELEMENT || continue
            dist² = map(s -> box_distance2(s.z, lo, hi, 1:D), particles)
            if minimum(dist²) >= rn^2
                δ = sqrt(minimum(dist²)) / hₑ
                band = something(findlast(<=(δ), t.gradedfrom), 1)
                push!(graded[band], (b, e))
                continue
            end
            count(k -> dist²[k] < particles[k].ℓ^2, eachindex(particles)) <= 1 ||
                throw(ArgumentError(
                    "the supports of two particles meet the element at $(Tuple(lo)), " *
                    "and the near rule splits at one: the particles are closer than an " *
                    "element"))
            push!(near, (b, e, argmin(dist²)))
        end
    end
    return near, graded, far
end

# The leaf and element that hold the physical point `x`, and the
# element's box, in the frame. A point on a face between elements belongs
# to the upper one, as `locate_point` gives a point on a face between
# blocks to the upper block. The leaf is the forest's global index
# (`frame_locate`), the same on every rank.
function locate_element(fs::FieldSet{T,D}, ::Val{P1}, x,
                        frame::ParticleFrame=ParticleFrame(fs)) where {T,D,P1}
    b = frame_locate(fs.forest, frame, x)
    b === nothing && throw(ArgumentError(
        "the point $(Tuple(x)) is outside the domain" *
        (frame.patch == 0 ? "" : " of patch $(frame.patch), where the particles run")))
    key = fs.forest.leaves[b]
    origin = frame_origin(fs.forest, frame, key)
    h = frame_spacing(fs.forest, frame, key)
    E = fs.forest.N ÷ P1
    e = ntuple(d -> clamp(floorint((x[d] - origin[d]) / (h * P1)), 0, E - 1), D)
    lo, hi = element_box(origin, h, e, Val(P1), Val(D))
    return b, e, lo, hi
end

# The element's nodal values of variable `var`, in the order of
# `element_basis`.
function element_values(ua, b, e::NTuple{D}, var, ::Val{P1}) where {D,P1}
    return SVector{P1^D}(ntuple(Val(P1^D)) do n
        K = CartesianIndices(ntuple(_ -> P1, Val(D)))[n]
        @inbounds ua[ntuple(d -> e[d] * P1 + K[d], Val(D))..., var, b]
    end)
end

# The same, with every node on the element's boundary replaced by the
# average over the elements that share it, two on a face, four on an edge
# and eight at a corner in 3D: the paper's averaging, which makes the
# reconstruction continuous, as `average_shared!` does to the source. The
# neighbours must be on the element's level, where coincident nodes have
# equal weights and the averaging is the `⟨,⟩_w`-orthogonal projection
# onto continuous fields. `b` is a global leaf, and `ua` indexed by
# global leaves: the state array serially, `BlockCopies` otherwise.
function continuous_values(fs::FieldSet{T,D}, ua, b, e::NTuple{D}, var, ::Val{P1},
                           frame::ParticleFrame=ParticleFrame(fs)) where {T,D,P1}
    read(bn, en, Kn) = ua[ntuple(d -> en[d] * P1 + Kn[d], Val(D))..., var, bn]
    return continuous_values(fs, read, b, e, Val(P1), frame)
end

# The same for values that `read(leaf, element, node)` gives, the node a
# tuple of one-based indices within the element, which may be any numbers
# that add and divide: a state's, or a source's projection
# ([`source_pairing`](@ref)).
function continuous_values(fs::FieldSet{T,D}, read, b, e::NTuple{D}, ::Val{P1},
                           frame::ParticleFrame=ParticleFrame(fs)) where {T,D,P1}
    E = fs.forest.N ÷ P1
    key = fs.forest.leaves[b]
    lo, hi = element_box(frame_origin(fs.forest, frame, key),
                         frame_spacing(fs.forest, frame, key), e, Val(P1), Val(D))
    dom = frame_domain(fs.forest, frame)
    function neighbour(s)
        en = e .+ s
        all(d -> 0 <= en[d] < E, 1:D) && return b, en
        x = (lo + hi) / 2 + SVector(s) .* (hi - lo)
        all(d -> dom[d][1] < x[d] < dom[d][2], 1:D) ||
            throw(ArgumentError(
                "the element at $(Tuple(lo)) is on the domain's face; the continuous " *
                "reconstruction, like the transfer, does not look for periodic images" *
                (frame.patch == 0 ? "" : " or across the glue of patch $(frame.patch)")))
        bn, en, lon, hin = locate_element(fs, Val(P1), x, frame)
        hin - lon ≈ hi - lo || throw(ArgumentError(
            "the element at $(Tuple(lo)) has a neighbour on another level; the " *
            "continuous reconstruction needs the same level across every face"))
        return bn, en
    end
    return SVector{P1^D}(ntuple(Val(P1^D)) do n
        K = CartesianIndices(ntuple(_ -> P1, Val(D)))[n]
        dirs = ntuple(d -> K[d] == 1 ? -1 : K[d] == P1 ? 1 : 0, Val(D))
        acc = read(b, e, Tuple(K))
        count = 1
        for J in Iterators.drop(CartesianIndices(ntuple(d -> dirs[d] == 0 ? 1 : 2, Val(D))),
                                1)
            s = ntuple(d -> J[d] == 1 ? 0 : dirs[d], Val(D))
            bn, en = neighbour(s)
            Kn = ntuple(d -> s[d] == 0 ? K[d] : s[d] < 0 ? P1 : 1, Val(D))
            acc += read(bn, en, Kn)
            count += 1
        end
        acc / count
    end)
end

"""
    SharedNodes(fs::FieldSet, ball, frame = ParticleFrame(fs))

Where [`average_shared!`](@ref) averages: the blocks that the source's
`ball = (centre, R)` meets in the [`ParticleFrame`](@ref
TreeWaveOLDG.ParticleFrame)'s patch, the ones [`project_source!`](@ref)
writes,
and for each of them and each dimension the block across its upper face,
or 0 where that block is not among them or not on the same level (the
ball's blocks are all on the finest level, [`check_finest`](@ref)). No
periodic images are looked for. Built once, since the ball does not
move, and held on the host and, for the kernels, on the field set's
backend.

Over MPI `blocks` are this rank's, as local block indices, and a face
whose block across is another rank's is a *remote pair*: `upper` is 0
there, and `remote` lists it, as `(d, peer, lower, b, side)`, the
dimension, the other block's rank, the global leaf of the pair's lower
block, this rank's block and `+1` if it is the lower one, `-1` if the
upper, sorted so that both ranks list their common pairs in one order.
Serially `remote` is empty.
"""
struct SharedNodes{D,B,U}
    blocks::Vector{Int}
    upper::Vector{NTuple{D,Int}}
    dev_blocks::B                   # `blocks` as `Int32`, on the backend
    dev_upper::U                    # `upper` likewise
    remote::Vector{NTuple{5,Int}}   # `(d, peer, lower, b, side)`
    comm::TreeAMR.Communicator
end

function SharedNodes(fs::FieldSet{T,D}, ball,
                     frame::ParticleFrame=ParticleFrame(fs)) where {T,D}
    forest = fs.forest
    N = forest.N
    origins = frame_origins(forest, frame)
    spacings = frame_spacings(forest, frame)
    inpatch = frame_blocks(forest, frame)
    dom = frame_domain(forest, frame)
    centre, R = SVector{D,T}(ball[1]), T(ball[2])
    meets(b) = inpatch[b] && box_distance2(centre, SVector(origins[b]),
                                           SVector(origins[b]) .+ spacings[b] * N, 1:D) < R^2
    # The same test for a leaf of any rank, from its key: TreeAMR's
    # `block_origins` is `block_origin` of each key, so the two agree to
    # the bit.
    function meets_leaf(g)
        key = forest.leaves[g]
        frame_has(forest, frame, key) || return false
        lo, hi = frame_extent(forest, frame, key)
        return box_distance2(centre, lo, hi, 1:D) < R^2
    end
    blocks = filter(meets, collect(1:nblocks(fs)))
    member = falses(nblocks(fs))
    member[blocks] .= true
    remote = NTuple{5,Int}[]
    # The block across face `σ` of dimension `d` of block `b`, or 0: a
    # local block index, or, for another rank's block, 0 with the pair in
    # `remote`.
    function across(b, d, σ)
        lo, h = SVector(origins[b]), spacings[b]
        x = ntuple(k -> k != d ? lo[k] + h * N / 2 :
                        σ > 0 ? lo[k] + h * (N + 1 // 2) : lo[k] - h / 2, D)
        all(k -> dom[k][1] < x[k] < dom[k][2], 1:D) || return 0
        g = frame_locate(forest, frame, x)
        g === nothing && return 0
        bn = local_block(forest, g)
        if bn !== nothing
            return σ > 0 && member[bn] && spacings[bn] == h ? bn : 0
        end
        meets_leaf(g) && frame_spacing(forest, frame, forest.leaves[g]) == h ||
            return 0
        lower = σ > 0 ? global_leaf(forest, b) : g
        push!(remote, (d, TreeAMR.leafowner(forest, g), lower, b, σ))
        return 0
    end
    upper = map(blocks) do b
        ntuple(d -> across(b, d, 1), Val(D))
    end
    if TreeAMR.isdistributed(forest)
        foreach(b -> foreach(d -> across(b, d, -1), 1:D), blocks)
    end
    sort!(remote)
    backend = get_backend(fs.work)
    dev_blocks = to_backend(backend, Int32.(blocks))
    dev_upper = to_backend(backend, map(u -> Int32.(u), upper))
    return SharedNodes{D,typeof(dev_blocks),typeof(dev_upper)}(blocks, upper, dev_blocks,
                                                                dev_upper, remote,
                                                                forest.comm)
end

"""
    average_shared!(ua, sn::SharedNodes, var, ::Val{P1})

Variable `var` of the block array `ua`, in the blocks of `sn`, with every
node that elements share replaced by the mean over them: two on a face,
four on an edge and eight at a corner in 3D, the paper's averaging,
which makes the reconstruction continuous. One dimension at a time, each
pair of coincident nodes across a face along it takes their mean; since
the elements' weights at coincident nodes are equal, the passes together
give the mean over each group, the `⟨,⟩_w`-orthogonal projection onto
continuous fields, which [`pairing`](@ref)`(…; continuous = true)` reads
through. A face to a block outside `sn` is left alone, so at the ball's
outermost blocks a node some of whose sharers are outside gets no exact
mean; the ball's source has fallen to zero there with the window.

Each pass is one launch, on `ua`'s backend, of a work item per pair of
coincident nodes: a block's inner faces along the dimension, and its
upper face with the block across it, whose lower face no other block
writes in that pass. No two items write one node, so the result does
not depend on the order.

Over MPI a face shared with another rank's block is averaged on both
ranks: before the pass each sends the other its face, and after it each
writes the mean, lower block's value first, into its own nodes, the
serial pass's numbers to the bit. The messages are point to point
between the two ranks, and a rank with no blocks in the ball sends
none.
"""
function average_shared!(ua, sn::SharedNodes{D}, var, ::Val{P1}) where {D,P1}
    N = size(ua, 1)
    E = N ÷ P1
    backend = get_backend(ua)
    nb = length(sn.blocks)
    nb == 0 && return ua
    for d in 1:D
        pending = isempty(sn.remote) ? nothing : send_faces(ua, sn, var, d, backend)
        TreeAMR.launch_by_owner!(average_kernel!, backend, ua, sn.dev_blocks, sn.dev_upper,
                                 var, Val(d), Val(D), Val(P1);
                                 ndrange=(ntuple(_ -> N, D - 1)..., E, nb))
        pending === nothing || average_remote!(ua, sn, var, d, backend, pending)
    end
    synchronize(backend)
    return ua
end

# The face of block `b` that a remote pair along `d` shares: node `N`
# along `d` where the block is the lower one (`side = 1`), node 1 where it
# is the upper, as an index tuple into the state array.
remote_face(N, d, b, side, var, ::Val{D}) where {D} =
    (ntuple(k -> k == d ? (side > 0 ? N : 1) : (1:N), Val(D))..., var, b)

# The message tag of pass `d`'s faces. The messages travel on TreeAMR's
# own duplicate of the application's communicator, between its exchanges,
# each of which completes before it returns.
const SHARED_TAG = 0x5a00

# Pass `d`'s messages: to every peer this rank's faces of their common
# pairs, in `remote`'s order, and from it the peer's, into buffers of
# their own. Started before the pass's kernel, which writes none of these
# nodes; `own` keeps this rank's values for the means.
function send_faces(ua, sn::SharedNodes{D}, var, d, backend) where {D}
    synchronize(backend)
    N = size(ua, 1)
    T = eltype(ua)
    pairs = filter(r -> r[1] == d, sn.remote)
    peers = unique!(map(r -> r[2], pairs))
    own = Dict(q => T[] for q in peers)
    for (_, q, _, b, side) in pairs
        append!(own[q], vec(Array(ua[remote_face(N, d, b, side, var, Val(D))...])))
    end
    got = Dict(q => similar(own[q]) for q in peers)
    requests = Any[]
    for q in peers
        push!(requests, TreeAMR.irecv(sn.comm, got[q], q, SHARED_TAG + d))
        push!(requests, TreeAMR.isend(sn.comm, own[q], q, SHARED_TAG + d))
    end
    return (; pairs, own, got, requests)
end

# After pass `d`'s kernel: each remote pair's mean, the lower block's value
# first as the kernel takes it, written into this rank's face.
function average_remote!(ua, sn::SharedNodes{D}, var, d, backend, pending) where {D}
    (; pairs, own, got, requests) = pending
    TreeAMR.waitall(sn.comm, requests)
    synchronize(backend)
    N = size(ua, 1)
    n = N^(D - 1)
    at = Dict(q => 0 for q in keys(own))
    for (_, q, _, b, side) in pairs
        r = (at[q] + 1):(at[q] + n)
        at[q] += n
        mine, theirs = view(own[q], r), view(got[q], r)
        mean = side > 0 ? (mine .+ theirs) ./ 2 : (theirs .+ mine) ./ 2
        face = view(ua, remote_face(N, d, b, side, var, Val(D))...)
        face .= to_backend(backend, reshape(mean, size(face)))
    end
    return ua
end

# Work item `(J, k, i)` of pass `d`: in block `blocks[i]` the nodes `kP1`
# and `kP1 + 1` along `d` for `k < E`, or for `k = E` its node `N` and node
# 1 of the block across its upper face, with `J` the other dimensions.
@kernel function average_kernel!(ua, @Const(blocks), @Const(upper), var, ::Val{d},
                                 ::Val{D}, ::Val{P1}) where {d,D,P1}
    I = @index(Global, NTuple)
    k, i = I[D], I[D + 1]
    N = size(ua, 1)
    E = N ÷ P1
    at(x) = ntuple(m -> m == d ? x : m < d ? I[m] : I[m - 1], Val(D))
    @inbounds b = Int(blocks[i])
    if k < E
        I₁, I₂ = at(k * P1), at(k * P1 + 1)
        @inbounds mean = (ua[I₁..., var, b] + ua[I₂..., var, b]) / 2
        @inbounds ua[I₁..., var, b] = mean
        @inbounds ua[I₂..., var, b] = mean
    else
        @inbounds bn = Int(upper[i][d])
        if bn != 0
            I₁, I₂ = at(N), at(1)
            @inbounds mean = (ua[I₁..., var, b] + ua[I₂..., var, bn]) / 2
            @inbounds ua[I₁..., var, b] = mean
            @inbounds ua[I₂..., var, bn] = mean
        end
    end
end

"""
    support_elements(p::WaveProblem, s::ParticleSupport)

The elements that meet the box `[z - ℓ, z + ℓ]` around the particle's
support, at most `2^D` since `2ℓ < hₑ`, as `(block, element)` pairs with
zero-based element indices. Found from the box's corners through
`TreeAMR.locate_point` and the element arithmetic of
[`node_coordinates`](@ref), with no pass over the mesh. The box must lie
inside the domain: periodic images are not looked for. On a refined
forest every block that holds part of the support must be on the finest
level, and anything else is refused.
"""
function support_elements(p::WaveProblem{T,D}, s::ParticleSupport{D},
                          frame::ParticleFrame=ParticleFrame(p)) where {T,D}
    P1 = order(p.element) + 1
    forest = p.fs.forest
    hₑ = frame_hₑ(forest, frame, P1)
    2s.ℓ < hₑ || throw(ArgumentError(
        "the particle's support, 2ℓ = $(2s.ℓ) across, is not smaller than an " *
        "element, hₑ = $hₑ"))
    check_in_patch(forest, frame, s.z .- s.ℓ, s.z .+ s.ℓ, "the pairing",
                   "the support of radius $(s.ℓ) about z = $(Tuple(s.z))")
    dom = frame_domain(forest, frame)
    inside(d) = dom[d][1] <= s.z[d] - s.ℓ && s.z[d] + s.ℓ < dom[d][2]
    all(inside, 1:D) || throw(ArgumentError(
        "the particle's support around z = $(Tuple(s.z)) reaches past the domain's " *
        "faces; the transfer does not look for periodic images"))
    check_finest(p.fs, s, "the pairing", frame)
    list = Tuple{Int,NTuple{D,Int}}[]
    for corner in CartesianIndices(ntuple(_ -> 2, D))
        x = SVector(ntuple(d -> s.z[d] + (corner[d] == 1 ? -s.ℓ : s.ℓ), D))
        b, e, _, _ = locate_element(p.fs, Val(P1), x, frame)
        (b, e) in list || push!(list, (b, e))
    end
    return list
end

"""
    pairing(p::WaveProblem, t::TransferTables, u, K, s::ParticleSupport; var = 1)

`∫ K g_h`, the adjoint pairing `⟨P K, g⟩_w` of a particle kernel `K`
with variable `var` of the state vector `u` (INSPIRAL.md, "The transfer
operator"), over the elements that meet the particle's support
([`support_elements`](@ref)). `K(x)` vanishes outside the support and may
return a number or a static vector, for `K = ρ` and `K = ∇ρ`.

Each element is integrated by the nested rule split at the support, which
is exact up to the inner Gauss rule's order inside it, on the host. The
state is read there directly, or, from a device, through copies of
variable `var` of the blocks that hold the elements and their
neighbours, a few tens of kilobytes each ([`BlockCopies`](@ref
TreeWaveOLDG.BlockCopies)). A `mesh_fold` of `wₙ (P K)ₙ gₙ` over every
node gives the same, at the cost of a pass over the mesh; the tests keep
it as the reference.

With `continuous = true` the field is first made continuous by averaging
the nodes that elements share (the paper's averaging post-processing),
so that a support straddling a face no longer reads the jump `[g_h]`
there (CODE.md, "The averaging"). It is the adjoint of the transfer
followed by the same averaging, [`average_shared!`](@ref), as
[`inspiral_rhs!`](@ref) writes the source.

Over MPI every rank gets the blocks it reads from the ranks that own
them, and returns the serial number to the bit: the call is collective.
"""
function pairing(p::WaveProblem{T,D}, t::TransferTables{T,P1}, u, K,
                 s::ParticleSupport{D}; var::Int=1,
                 continuous::Bool=false) where {T,D,P1}
    check_tables(p, t)
    frame = ParticleFrame(p)
    elements = support_elements(p, s, frame)
    ua = statearray(u, p.fs)
    direct(p.fs) || (ua = BlockCopies(p.fs, ua, elements, var, Val(P1), frame))
    acc = zero(K(s.z))
    for (b, e) in elements
        key = p.fs.forest.leaves[b]
        lo, hi = element_box(frame_origin(p.fs.forest, frame, key),
                             frame_spacing(p.fs.forest, frame, key), e, Val(P1), Val(D))
        g = continuous ? continuous_values(p.fs, ua, b, e, var, Val(P1), frame) :
            element_values(ua, b, e, var, Val(P1))
        acc += nested_rule(x -> K(x) * dot(g, element_basis(t, lo, hi, x)), zero(acc), s,
                           t, lo, hi, SVector{0,T}(), Val(D), true)
    end
    return acc
end

"""
    source_pairing(p::WaveProblem, t::TransferTables, S, K, s::ParticleSupport;
                   continuous = true, rnear = 1)

`⟨K, A P S⟩`: the [`pairing`](@ref) of a particle kernel `K` with the
projection `P S` of a source `S(x)` ([`project_source!`](@ref)),
followed with `continuous = true` by the averaging over shared nodes
`A` ([`average_shared!`](@ref)), as [`inspiral_rhs!`](@ref) writes the
source and [`particle_forces`](@ref) reads the field; without a field.
The source is projected on the elements that meet the support
([`support_elements`](@ref)) and, for the averaging, on those that share
a node with them, each by the rule the projection takes there with the
same `rnear` (the nested rule split at the support within `rnear·hₑ` of
it, a graded one beyond), and paired there. `S`
and `K` may return dual numbers, but not of two different tags, and `K`
a static vector. It reads no state and is the same on every rank.
"""
function source_pairing(p::WaveProblem{T,D}, t::TransferTables{T,P1}, S, K,
                        s::ParticleSupport{D}; continuous::Bool=true,
                        rnear::Real=1) where {T,D,P1}
    return pair_projected(t, projected_source(p, t, S, s; continuous, rnear), K, s)
end

# `A P S` (or `P S`) on the elements that meet the support, as
# `(lo, hi, values)` per element, for [`pair_projected`](@ref
# TreeWaveOLDG.pair_projected): the projection of `source_pairing`, which
# several kernels then read without projecting again.
function projected_source(p::WaveProblem{T,D}, t::TransferTables{T,P1}, S,
                          s::ParticleSupport{D}; continuous::Bool=true,
                          rnear::Real=1) where {T,D,P1}
    check_tables(p, t)
    frame = ParticleFrame(p)
    forest = p.fs.forest
    elements = support_elements(p, s, frame)
    box(b, e) = element_box(frame_origin(forest, frame, forest.leaves[b]),
                            frame_spacing(forest, frame, forest.leaves[b]), e, Val(P1),
                            Val(D))
    hₑ = frame_hₑ(forest, frame, P1)
    # The rule the projection takes there (`host_elements`): the nested
    # one within `rnear·hₑ` of the particle, a graded one beyond.
    distance(b, e) = (bx = box(b, e); sqrt(box_distance2(s.z, bx[1], bx[2], 1:D)) / hₑ)
    nested(b, e) = distance(b, e) < rnear
    function graded(b, e)
        lo, hi = box(b, e)
        band = something(findlast(<=(distance(b, e)), t.gradedfrom), 1)
        return tensor_rule(S, t.graded[band], lo, hi, lo, Val(D))
    end
    integrand(lo, hi) = x -> S(x) * element_basis(t, lo, hi, x)
    # The elements to project: the support's, and for the averaging every
    # element that shares a node with one of them.
    needed = copy(elements)
    if continuous
        dom = frame_domain(forest, frame)
        for (b, e) in elements
            lo, hi = box(b, e)
            for o in CartesianIndices(ntuple(_ -> -1:1, D))
                x = (lo + hi) / 2 + SVector(Tuple(o)) .* (hi - lo)
                all(d -> dom[d][1] < x[d] < dom[d][2], 1:D) || continue
                be = locate_element(p.fs, Val(P1), x, frame)[1:2]
                be in needed || push!(needed, be)
            end
        end
    end
    # In parallel: a graded element whole, a nested one point by point of
    # its outermost line's rule, as `project_near_host!` does, since the
    # support's own element costs far more than all the others together.
    # The points' integrals are summed per segment and the segments in
    # order, as `nested_rule` sums them.
    lo₁, hi₁ = box(needed[1]...)
    init = zero(integrand(lo₁, hi₁)((lo₁ + hi₁) / 2))
    A = typeof(init)
    segments = Tuple{Int,Vector{T},Vector{T}}[]
    for (i, be) in enumerate(needed)
        nested(be...) || continue
        lo, hi = box(be...)
        line_fold((list, xs, ws) -> push!(list, (i, collect(T, xs), collect(T, ws))),
                  segments, s, t, lo, hi, SVector{0,T}(), D == 1, false, Val(D))
    end
    items = Tuple{Int,Int,Int}[]        # (segment or 0 if graded, element, point)
    for (i, be) in enumerate(needed)
        nested(be...) || push!(items, (0, i, 0))
    end
    for (j, (i, xs, _)) in enumerate(segments), k in eachindex(xs)
        push!(items, (j, i, k))
    end
    parts = Vector{A}(undef, length(items))
    Threads.@threads :greedy for n in eachindex(items)
        j, i, k = items[n]
        if j == 0
            parts[n] = graded(needed[i]...)
        else
            lo, hi = box(needed[i]...)
            parts[n] = nested_rule(integrand(lo, hi), init, s, t, lo, hi,
                                   SVector{1,T}(segments[j][2][k]), Val(D - 1), false)
        end
    end
    values = Vector{A}(undef, length(needed))
    sums = fill(init, length(needed))
    for (n, (j, i, _)) in enumerate(items)
        j == 0 && (values[i] = parts[n])
    end
    n = count(it -> it[1] == 0, items)  # the graded items come first
    for (i, _, ws) in segments
        acc = init
        for k in eachindex(ws)
            acc += ws[k] * parts[n += 1]
        end
        sums[i] += acc
    end
    for (i, be) in enumerate(needed)
        nested(be...) || continue
        lo, hi = box(be...)
        values[i] = sums[i] ./ element_weights(t, hi[1] - lo[1], Val(D))
    end
    cache = Dict(zip(needed, values))
    nodes = LinearIndices(ntuple(_ -> P1, Val(D)))
    read(b, e, K) = cache[(b, e)][nodes[K...]]
    return map(elements) do (b, e)
        lo, hi = box(b, e)
        g = continuous ? continuous_values(p.fs, read, b, e, Val(P1), frame) : cache[(b, e)]
        (lo, hi, g)
    end
end

# `⟨K, A P S⟩` from [`projected_source`](@ref
# TreeWaveOLDG.projected_source), as the pairing reads a field.
function pair_projected(t::TransferTables{T}, proj, K, s::ParticleSupport{D}) where {T,D}
    acc = zero(K(s.z) * zero(eltype(proj[1][3])))
    for (lo, hi, g) in proj
        acc += nested_rule(x -> K(x) * dot(g, element_basis(t, lo, hi, x)), zero(acc), s,
                           t, lo, hi, SVector{0,T}(), Val(D), true)
    end
    return acc
end

# Whether the pairing and the reconstruction read the state array itself,
# indexed by global leaf: on the CPU of a serial forest, where local and
# global coincide. Otherwise they read `BlockCopies`.
direct(fs::FieldSet) = get_backend(fs.work) isa CPU && !TreeAMR.isdistributed(fs.forest)

"""
    BlockCopies(fs, ua, elements, var, Val(P1))

What [`pairing`](@ref) reads of a state on a device or over MPI: variable
`var` of each block that holds one of `elements`, `(leaf, element)`
pairs, or an element across one of their faces, edges or corners, copied
to the host, one copy per block. Indexed as the state array is,
`c[i..., var, g]`, by global leaf `g`, for those blocks and that variable
only. Over MPI each rank copies the blocks it owns, and every rank gets
all of them ([`gather_blocks`](@ref TreeWaveOLDG.gather_blocks)), so the
pairing is the serial one on every rank: collective.
"""
struct BlockCopies{T,D}
    blocks::Dict{Int,Array{T,D}}
    var::Int
end

function BlockCopies(fs::FieldSet{T,D}, ua, elements, var, ::Val{P1},
                     frame::ParticleFrame=ParticleFrame(fs)) where {T,D,P1}
    needed = Set{Int}()
    dom = frame_domain(fs.forest, frame)
    for (b, e) in elements
        key = fs.forest.leaves[b]
        lo, hi = element_box(frame_origin(fs.forest, frame, key),
                             frame_spacing(fs.forest, frame, key), e, Val(P1), Val(D))
        for s in CartesianIndices(ntuple(_ -> -1:1, D))
            x = (lo + hi) / 2 + SVector(Tuple(s)) .* (hi - lo)
            all(d -> dom[d][1] < x[d] < dom[d][2], 1:D) || continue
            push!(needed, locate_element(fs, Val(P1), x, frame)[1])
        end
    end
    return BlockCopies{T,D}(gather_blocks(fs, ua, needed, var), var)
end

@inline function Base.getindex(c::BlockCopies{T,D}, I::Vararg{Integer}) where {T,D}
    I[D + 1] == c.var || throw(ArgumentError(
        "variable $(I[D + 1]) of a block was read, and only $(c.var) was copied"))
    return c.blocks[I[D + 2]][ntuple(d -> I[d], Val(D))...]
end

"""
    reconstruct(p::WaveProblem, t::TransferTables, u, x; var = 1)

`g_h(x) = Σₙ gₙ φₙ(x)`, variable `var` of the state vector `u` at the
point `x`: the element's polynomial, so that the result is exact for a
`g` that is a polynomial of degree `P` in each dimension and equals the
stored value at a node. On a face between elements the upper element's
polynomial is used. Over MPI it is collective, and every rank gets the
value.
"""
function reconstruct(p::WaveProblem{T,D}, t::TransferTables{T,P1}, u, x;
                     var::Int=1) where {T,D,P1}
    check_tables(p, t)
    xs = SVector{D,T}(Tuple(x))
    b, e, lo, hi = locate_element(p.fs, Val(P1), xs, ParticleFrame(p))
    g = element_values(leaf_values(p.fs, u, b, var), b, e, var, Val(P1))
    return dot(g, element_basis(t, lo, hi, xs))
end

# The state array, or on a device or over MPI a copy of variable `var` of
# global leaf `b` alone, for `element_values`: collective over MPI.
leaf_values(fs, u, b, var) =
    direct(fs) ? statearray(u, fs) :
    BlockCopies(gather_blocks(fs, statearray(u, fs), (b,), var), var)

"""
    reconstruct_gradient(p::WaveProblem, t::TransferTables, u, x; var = 1)

`∇g_h(x)`, the gradient of [`reconstruct`](@ref)'s polynomial, as an
`SVector{D}`.
"""
function reconstruct_gradient(p::WaveProblem{T,D}, t::TransferTables{T,P1}, u, x;
                              var::Int=1) where {T,D,P1}
    check_tables(p, t)
    xs = SVector{D,T}(Tuple(x))
    b, e, lo, hi = locate_element(p.fs, Val(P1), xs, ParticleFrame(p))
    g = element_values(leaf_values(p.fs, u, b, var), b, e, var, Val(P1))
    return SVector(ntuple(d -> dot(g, element_basis(t, lo, hi, xs, d)), Val(D)))
end

"""
    ball_rule(T, n_r, n_θ; precision = 512)

A cubature for the unit ball in three dimensions: `n_r` Gauss–Legendre
points in the radius, with the volume element `r²` in the weights, times
a product rule on the sphere of `n_θ` Gauss–Legendre points in `cos θ`
and `2n_θ` equally spaced points in `φ`. Returns the points as
`SVector{3,T}`s and the weights. It integrates `r^k Y_lm` exactly for
`k ≤ 2n_r - 3` (`k` even, or any `k` with the `r²` included) and
`l ≤ 2n_θ - 1`. For the averages over a particle's ball in its rest
frame (INSPIRAL.md, "Quadrature"), scaled by `ℓ`.
"""
function ball_rule(::Type{T}, n_r::Integer, n_θ::Integer; precision::Integer=512) where {T}
    xr, wr = gauss_nodes_weights(n_r; precision=precision)
    xμ, wμ = gauss_nodes_weights(n_θ; precision=precision)
    n_φ = 2n_θ
    points = SVector{3,T}[]
    weights = T[]
    setprecision(BigFloat, precision) do
        for i in 1:n_r, j in 1:n_θ, k in 1:n_φ
            r = (1 + xr[i]) / 2
            sθ = sqrt(1 - xμ[j]^2)
            φ = 2big(π) * (k - 1) / n_φ
            push!(points, SVector{3,T}(r * sθ * cos(φ), r * sθ * sin(φ), r * xμ[j]))
            push!(weights, T(wr[i] / 2 * r^2 * wμ[j] * 2big(π) / n_φ))
        end
    end
    return points, weights
end
