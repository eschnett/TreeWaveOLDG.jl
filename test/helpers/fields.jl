# Field-set and state helpers that several test files use: deterministic
# irregular data, the owned nodes of a set, the quadrature weights, a
# state built from given arrays, the metric's inner product, the energy's
# rate on a full geometry and its radiative boundary term, and how far a
# state is from truncated. A helper, not a test: every test process
# includes it before any test file (`TEST_HELPERS` in `test_groups.jl`), so
# that each file runs on its own.

using LinearAlgebra: norm

# A deterministic, irregular sequence, standing in for a random one: the
# assertions follow from the setup and not from a draw.
scrambled(n, s) = [sinpi(s + 0.7548776662 * i^2 + 0.5698402910 * i) for i in 1:n]

# The owned part of the working array of a one-variable set, `(N…, block)`.
owned(fs::FieldSet{T,D}) where {T,D} =
    fs.work[ntuple(d -> (1:(fs.forest.N)) .+ fs.G[d], D)..., 1, :]

# The quadrature weight of every owned node, `(N…, block)`, from the
# element's weights and each block's own spacing.
function node_weights(fs::FieldSet{T,D}, el::Element{T,P1}) where {T,D,P1}
    N = fs.forest.N
    w = zeros(T, ntuple(_ -> N, D)..., nblocks(fs))
    for b in 1:nblocks(fs)
        h = spacing(T, fs.forest, blockkey(fs, b))
        for I in CartesianIndices(ntuple(_ -> N, D))
            w[I, b] = prod(d -> h * P1 / 2 * el.weights[(I[d] - 1) % P1 + 1], 1:D)
        end
    end
    return w
end

# A state vector of `p` with `a` in variable 1 and `c` in variable 2.
function state_of(p::WaveProblem{T,D}, a, c=zero(a)) where {T,D}
    s = statevector(p.fs)
    sa = statearray(s, p.fs)
    selectdim(sa, D + 1, 1) .= a
    selectdim(sa, D + 1, 2) .= c
    return s
end

# `Σ w √g a b` over the owned nodes of `p`'s state set.
function metric_inner(p::WaveProblem{T,D}, a, b) where {T,D}
    w = node_weights(p.fs, p.element)
    J = selectdim(p.metric.coef, D + 1, 1)
    return sum(w .* J .* a .* b)
end

# Variable `var` of the state vector `u`, `(N…, block)`.
statevar(p::WaveProblem{T,D}, u, var) where {T,D} =
    copy(selectdim(statearray(u, p.fs), D + 1, var))

# Dirichlet data that are zero everywhere.
struct ZeroData end
(::ZeroData)(x, t) = (0.0, 0.0, 0.0, 0.0)

# The owned part of every variable of a field set's working array,
# `(N…, var, block)`.
ownedvars(fs::FieldSet{T,D}) where {T,D} =
    fs.work[ntuple(d -> (1:(fs.forest.N)) .+ fs.G[d], D)..., :, :]

# The rate `Σ w √g v v̇ + Σ w √g ∇u ⋅ ∇v` of the energy of state `u`, and
# the same sum of absolute values, its scale.
function energy_rate(p::WaveProblem, u)
    du = similar(u)
    wave_rhs!(du, u, p, 0.0)
    Vu = ownedvars(p.cartgrad)
    v, vdot = statevar(p, u, 2), statevar(p, du, 2)
    TreeWaveOLDG.fill_gradient!(p, state_of(p, v), 0.0)
    Vv = ownedvars(p.cartgrad)
    dot3(A, B) = sum(selectdim(A, 4, i) .* selectdim(B, 4, i) for i in 1:3)
    J = selectdim(p.metric.coef, 4, 1)
    w = node_weights(p.fs, p.element)
    rate = metric_inner(p, v, vdot) + sum(w .* J .* dot3(Vu, Vv))
    scale = metric_inner(p, abs.(v), abs.(vdot)) + sum(w .* J .* abs.(dot3(Vu, Vv)))
    return rate, scale
end

# `-Σ w |S[d]| (κ v² + u v/R)` over the outer faces' nodes, `w` the face's
# quadrature weight, written out independently of the problem's own loop.
function radiative_rate(p::WaveProblem, u, κ)
    forest, el = p.fs.forest, p.element
    N, P1 = forest.N, length(el.weights)
    ua = statearray(u, p.fs)
    rate = 0.0
    for (b, d, σ) in p.boundary.faces
        h = spacing(Float64, forest, blockkey(p.fs, Int(b)))
        for I in CartesianIndices((N, N, N))
            I[d] == (σ > 0 ? N : 1) || continue
            w = prod(q -> q == d ? 1.0 : h * P1 / 2 * el.weights[(I[q] - 1) % P1 + 1], 1:3)
            S = [p.metric.coef[I, 1 + 3(d - 1) + i, b] for i in 1:3]
            v = ua[I, 2, b]
            rate -= w * sqrt(sum(abs2, S)) * (κ * v^2 + p.boundary.invR * ua[I, 1, b] * v)
        end
    end
    return rate
end

# The largest change truncation would make to the `v` of state `u`.
function untruncated(u, p)
    w = truncate_state!(copy(u), p)
    return norm(w .- u, Inf)
end
