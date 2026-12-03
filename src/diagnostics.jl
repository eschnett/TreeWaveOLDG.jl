# The binary's diagnostics (INSPIRAL.md, "Diagnostics"; INSPIRAL-PLAN.md,
# M6b): its orbit from the particles' positions and velocities, its
# energy and centre of mass, the leading-order inspiral, and the
# eccentricity from the separation's oscillation. The flux through
# spheres is the extraction's (`sphere_flux`). See "Diagnostics" in
# `CODE.md`.

"""
    binding_constant(models, interaction)

`K = G M₁M₂ + Q₁Q₂/4π` of two particles of `models` under `interaction`,
a [`NewtonianForce`](@ref) or [`NoInteraction`](@ref): the attraction is
`K/d²` and the potential energy `-K/d` (INSPIRAL.md, "Diagnostics"). Like
charges attract in a scalar field.
"""
function binding_constant(models::NTuple{2,ParticleModel}, interaction)
    G = interaction isa NewtonianForce ? interaction.G : zero(models[1].M)
    return G * models[1].M * models[2].M + models[1].Q * models[2].Q / 4π
end

# The scalar interaction's Lagrangian at order `v⁴`, per `Q₁Q₂/4π`, of two
# particles at `p`, `v`, `a`: the fourth order of the time-symmetric
# action `∬ dτ₁dτ₂ δ((t₁ - t₂)² - r²)` expanded about `t₁ = t₂`, up to
# total time derivatives (`CODE.md`, "The energy's velocity terms").
function _lagrangian4(p₁, v₁, a₁, p₂, v₂, a₂)
    rv = p₁ - p₂
    r = norm(rv)
    n = rv / r
    nv₁, nv₂, na₁, na₂ = dot(n, v₁), dot(n, v₂), dot(n, a₁), dot(n, a₂)
    v₁², v₂², v₁₂ = dot(v₁, v₁), dot(v₂, v₂), dot(v₁, v₂)
    w₁, w₂ = v₁² - nv₁^2, v₂² - nv₂^2
    L = -(v₁² - v₂²)^2 / 8r - (v₁² + v₂²) * (v₁₂ - nv₁ * nv₂) / 4r
    L += -nv₂ * dot(v₁, a₁) / 2 + nv₁ * dot(v₂, a₂) / 2
    L += (na₁ * w₂ - na₂ * w₁ - r * na₁ * na₂ - r * dot(a₁, a₂) -
          2nv₁ * dot(v₁, a₂) + 2nv₂ * dot(v₂, a₁) +
          (w₁ * w₂ + 2v₁₂^2 - 4nv₁ * nv₂ * v₁₂ + 2nv₁^2 * nv₂^2) / r) / 8
    return L
end

"""
    interaction_energy4(zs, vs, as, ȧs)

The scalar interaction's energy at order `v⁴`, per `Q₁Q₂/4π`, of two
particles at positions `zs` with velocities `vs`, accelerations `as` and
their rates `ȧs`. The Lagrangian at that order holds the accelerations,
so its energy is a second-order Lagrangian's,
`Σ [v⋅(∂L/∂v - d/dt ∂L/∂a) + a⋅∂L/∂a] - L`, and holds `ȧ`. On a circle of
diameter `d`, both particles at speed `v`, it is `(33/8)v⁴/d`, so that the
interaction's energy is `-(Q₁Q₂/4πd)(1 + 3v²/2 - 33v⁴/8)`.
"""
function interaction_energy4(zs, vs, as, ȧs)
    T = float(eltype(zs[1]))
    s(x) = SVector{3,T}(x)
    X = vcat(s(zs[1]), s(vs[1]), s(as[1]), s(zs[2]), s(vs[2]), s(as[2]))
    Ẋ = vcat(s(vs[1]), s(as[1]), s(ȧs[1]), s(vs[2]), s(as[2]), s(ȧs[2]))
    L(x) = _lagrangian4(x[SVector(1, 2, 3)], x[SVector(4, 5, 6)], x[SVector(7, 8, 9)],
                        x[SVector(10, 11, 12)], x[SVector(13, 14, 15)],
                        x[SVector(16, 17, 18)])
    g = ForwardDiff.gradient(L, X)
    # `d/dt ∂L/∂X` along the motion.
    ġ = ForwardDiff.derivative(σ -> ForwardDiff.gradient(L, X + σ * Ẋ), zero(T))
    E = -L(X)
    for o in (0, 9)
        v, a = Ẋ[SVector(1, 2, 3) .+ o], Ẋ[SVector(4, 5, 6) .+ o]
        Lv, La = g[SVector(4, 5, 6) .+ o], g[SVector(7, 8, 9) .+ o]
        E += dot(v, Lv - ġ[SVector(7, 8, 9) .+ o]) + dot(a, La)
    end
    return E
end

"""
    orbit_diagnostics(models, interaction, zs, vs; normal = (0, 0, 1))
    orbit_diagnostics(models, interaction, zs, vs, as, ȧs; normal = (0, 0, 1))

The orbit of two particles of `models` at positions `zs` and velocities
`vs`, as a named tuple:

- `d`, the separation `|z₁ - z₂|`, and `ddot`, its rate;
- `phase`, the angle of `z₁ - z₂` about `normal`, from the first of two
  axes normal to it, and `omega`, its rate, `((z₁ - z₂) × (v₁ - v₂))⋅n̂/d²`;
- `energy`, the orbital energy with the physical masses and the analytic
  interaction, `Σ M(γ - 1) - K/d - (Q₁Q₂/4πd) V` ([`binding_constant`](@ref)),
  where `V = ½(v₁² + v₂²) - ½(v₁⋅v₂ - (n⋅v₁)(n⋅v₂))`, `n = (z₁ - z₂)/d`, is
  the scalar interaction's dependence on the velocities to `O(v²)`: the
  energy of the Lagrangian `(Q₁Q₂/4πd)(1 - V)`, from each charge's `dτ`
  and the field's retardation. On a circle `V = 3v²/2`; without it the
  energy of an eccentric orbit swings by `O(v²q²e)` around the orbit.
  Given the accelerations `as` and their rates `ȧs`, it also holds the
  order `v⁴`, `Q₁Q₂/4π` times [`interaction_energy4`](@ref); without it
  a slowly shrinking circular orbit of charges `±Q` seems to lose energy
  too slowly, by `(99/8)(Q²/4π)v²/(Md)` of the rate;
- `energy4`, the order `v⁴`'s part of `energy`, zero without `as`;
- `centre`, the centre of mass `Σ γMz / Σ γM`, and `momentum`, `Σ γMv`.

The phase is in `(-π, π]`; unwrap it along a run.
"""
function orbit_diagnostics(models::NTuple{2,ParticleModel}, interaction, zs, vs,
                           as=nothing, ȧs=nothing; normal=(0, 0, 1))
    T = typeof(models[1].M)
    z1, z2 = SVector{3,T}(zs[1]), SVector{3,T}(zs[2])
    v1, v2 = SVector{3,T}(vs[1]), SVector{3,T}(vs[2])
    n̂ = SVector{3,T}(normal) / norm(SVector{3,T}(normal))
    a = abs(n̂[1]) < 0.9 ? SVector{3,T}(1, 0, 0) : SVector{3,T}(0, 1, 0)
    e₁ = a - dot(a, n̂) * n̂
    e₁ /= norm(e₁)
    e₂ = cross(n̂, e₁)
    r, w = z1 - z2, v1 - v2
    d = norm(r)
    γ1, γ2 = lorentz_factor(v1), lorentz_factor(v2)
    m1, m2 = γ1 * models[1].M, γ2 * models[2].M
    K = binding_constant(models, interaction)
    n = r / d
    V = (dot(v1, v1) + dot(v2, v2) - dot(v1, v2) + dot(n, v1) * dot(n, v2)) / 2
    C = models[1].Q * models[2].Q / 4π
    E4 = as === nothing ? zero(T) : C * interaction_energy4((z1, z2), (v1, v2), as, ȧs)
    E = models[1].M * (γ1 - 1) + models[2].M * (γ2 - 1) - K / d - C / d * V + E4
    return (; d, ddot=dot(r, w) / d, phase=atan(dot(r, e₂), dot(r, e₁)),
            omega=dot(cross(r, w), n̂) / d^2, energy=E, energy4=E4,
            centre=(m1 * z1 + m2 * z2) / (m1 + m2), momentum=m1 * v1 + m2 * v2)
end

"""
    dipole_ddot(models, interaction, d)

The leading-order rate of the separation of a circular orbit of
separation `d`, `ḋ = -Δq² K/(6π d²)` with `Δq = Q₁/M₁ - Q₂/M₂`, from the
dipole power `|d̈|²/12π` and the Newtonian orbital energy `-K/2d`
(INSPIRAL.md, "Diagnostics"); correct to `O(v²)`.
"""
function dipole_ddot(models::NTuple{2,ParticleModel}, interaction, d)
    Δq = models[1].Q / models[1].M - models[2].Q / models[2].M
    return -Δq^2 * binding_constant(models, interaction) / (6π * d^2)
end

"""
    eccentricity_fit(t, d, omega)

The eccentricity of an orbit from its separation `d` at times `t`: the
least-squares fit `d(t) = c₀ + c₁t + c₂t² + A cos(ωt) + B sin(ωt)` at the
orbital frequency `omega`, a secular trend and the radial oscillation
about it, gives `e = √(A² + B²)/c₀` at the fit's start. Returns
`(; e, amplitude, trend)`, the trend `(c₀, c₁, c₂)`. The samples should
cover two orbits or more, or the oscillation and the trend's curvature
cannot be told apart.
"""
function eccentricity_fit(t::AbstractVector, d::AbstractVector, omega::Real)
    length(t) == length(d) || throw(DimensionMismatch(
        "$(length(t)) times for $(length(d)) separations"))
    length(t) >= 5 || throw(ArgumentError(
        "the fit has five parameters, got $(length(t)) samples"))
    t0 = first(t)
    τ = t .- t0
    A = hcat(one.(τ), τ, τ .^ 2, cos.(omega .* τ), sin.(omega .* τ))
    c = A \ d
    amplitude = hypot(c[4], c[5])
    return (; e=amplitude / c[1], amplitude, trend=(c[1], c[2], c[3]))
end
