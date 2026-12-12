# Instantaneous analytic field and independent momentum. Only (φ,π,z,v)
# are integrated. The trajectory arguments below carry instantaneous
# coefficient values or directions for differentiation.
"""
    HarmonicProxy(omega2)

Use `j₀ = -omega2*v` and `b₀ = -omega2*a` in the order-three particle
field. For a single-frequency prescribed motion, pass its squared
angular frequency.
"""
struct HarmonicProxy{T}
    omega2::T
end

"""
    BinaryProxy(mu)

Local circular-frequency predictor for an equal-mass pair. With
`λ = mu/|z₁-z₂|³`, the first body's proxy jerk is `-λ*(v₁-v₂)/2`,
and the second body's is its negative. The next coefficient is the
chain derivative of that jerk. M7 uses `mu = Ω₀²*d₀³`.
"""
struct BinaryProxy{T}
    mu::T
end

function proxy_fields(p::HarmonicProxy, state)
    return map(state) do s
        Trajectory(; s.z, s.v, s.a, ȧ=-p.omega2*s.v, ä=-p.omega2*s.a)
    end
end

function proxy_fields(p::BinaryProxy, state::NTuple{2})
    s, b = state
    r, u, g = s.z-b.z, s.v-b.v, s.a-b.a
    λ = p.mu / norm(r)^3
    λdot = -3λ * dot(r,u) / dot(r,r)
    jerk = -λ*u/2
    snap = -(λ*g + λdot*u)/2
    return (Trajectory(; s.z, s.v, s.a, ȧ=jerk, ä=snap),
            Trajectory(; b.z, b.v, b.a, ȧ=-jerk, ä=-snap))
end

"""
    RelativeForceProxy()

Experimental equal-mass predictor for nonradial relative motion. Infer
the radial and tangential acceleration coefficients from the instantaneous
relative state. Use their local inverse-cube scaling to predict a jerk
and differentiate that whole prediction along its own direction for the
next coefficient. See "Leading errors in the instantaneous split" in
`CODE.md` for the model, measurements, and limitations.
"""
struct RelativeForceProxy end
struct RelativeCoefficientTime end

function relative_jerk(r, u, g)
    rr = dot(r, r)
    radial = dot(r, u) / rr
    transverse = u - radial*r
    speed2 = dot(transverse, transverse)
    iszero(speed2) && throw(DomainError(speed2, "the relative-force predictor needs transverse motion"))
    B = dot(g, transverse) / speed2
    L = -dot(g - B*u, r) / rr
    return -L*u + 3L*radial*r + B*g - 3B*radial*u
end

function proxy_fields(::RelativeForceProxy, state::NTuple{2})
    a, b = state
    r, u, g = a.z-b.z, a.v-b.v, a.a-b.a
    j = relative_jerk(r, u, g)
    # D₀(r,u,g) = (u,g,j) includes the inferred coefficients' derivatives.
    dual(x, dx) = ForwardDiff.Dual{RelativeCoefficientTime}(x, dx)
    snap = part.(relative_jerk(dual.(r,u), dual.(u,g), dual.(g,j)))
    return (Trajectory(; a.z, a.v, a.a, ȧ=j/2, ä=snap/2),
            Trajectory(; b.z, b.v, b.a, ȧ=-j/2, ä=-snap/2))
end

# First-order displacement in the indicated direction. Nesting the
# displacements differentiates the inner vector field as well.
function displace(state, t)
    return map(state) do s
        Trajectory(; z=s.z+t*s.v, v=s.v+t*s.a, a=s.a+t*s.ȧ)
    end
end

"""
    Instantaneous(motion, proxy; truncate_first=false)

Use independent analytic field and momentum subtractions for a
prescribed or dynamic `InspiralProblem`. The analytic field uses the
actual acceleration and the proxy's two higher coefficients. Its
derivative along the proxy motion supplies the analytic momentum.
With `truncate_first=true`, project the first source into the same
element space as the truncated momentum after shared-node averaging.
See "The instantaneous M7 split" in `CODE.md` for the two grid sources.
"""
struct Instantaneous{M,P}
    motion::M
    proxy::P
    truncate_first::Bool
end
Instantaneous(motion, proxy; truncate_first=false) = Instantaneous(motion, proxy, truncate_first)
retarded_path(m::Instantaneous) = retarded_path(m.motion)
kernel_trajectories(m::Instantaneous,p::InspiralProblem,u,t) =
    kernel_trajectories(m.motion,p,u,t)
trajectories(m::Instantaneous{<:Prescribed},p::InspiralProblem,u,t) = m.motion.path(t)

# First move along D at τ, then along D₀ at s. The s partial is K,
# the τ partial is DH and the mixed partial is DK, all at fixed x.
struct ActualTime end
struct ProxyTime end
dual_actual(x, dx) = ForwardDiff.Dual{ActualTime}(x, dx)
dual_proxy(x, dx) = ForwardDiff.Dual{ProxyTime}(x, dx)
part(x) = ForwardDiff.partials(x,1)
val(x) = ForwardDiff.value(x)

function mixed_fields(proxy, state)
    t = zero(eltype(first(state).z))
    actual = displace(state, dual_actual(t,one(t)))
    nominal = proxy_fields(proxy, actual)
    s = dual_proxy(dual_actual(t,zero(t)),dual_actual(one(t),zero(t)))
    return proxy_fields(proxy, displace(nominal,s))
end

# Cache every x-independent coefficient before entering a quadrature.
function field_coefficients(m, tr)
    v = tr.v
    rest = (v,rest_frame_derivatives(tr)...)
    constants = map(ij -> dot(rest[ij[1]],rest[ij[2]]),CONSTANT_PAIRS)
    Ct = ntuple(k -> _lab_coefficients(Val(k),Val(:term),m.ℓ,constants...),Val(3))
    L = map(w -> boost(v,w),rest)
    M = one(SMatrix{3,3,eltype(v)}) + v*v'/(1-dot(v,v))
    return (; m.Q,m.ℓ,tr.z,v,M,L,aa=constants[3],Ct)
end

@inline function coefficient_field(c,x)
    r = x-c.z
    return invariant_field(c,3,dot(r,c.M*r),map(l -> dot(r,l),c.L),c.aa,())
end

function spatial_coefficients(m,tr)
    c = field_coefficients(m,tr)
    rest = (tr.v,rest_frame_derivatives(tr)...)
    constants = map(ij -> dot(rest[ij[1]],rest[ij[2]]),CONSTANT_PAIRS)
    Cl = ntuple(k -> _lab_coefficients(Val(k),Val(:laplacian),m.ℓ,constants...),Val(3))
    return (;c...,Cl)
end

# ∆ₓΨ - ρ = ∆ᵧ(Ψ - Φ_static) + (v·∇ₓ)²Ψ. This cancels the
# finite boosted body's density analytically before projection.
@inline function spatial_bracket(c,x)
    r = x-c.z
    q,lin = dot(r,c.M*r),map(l -> dot(r,l),c.L)
    t = zero(eltype(x))
    d = dual_proxy(dual_actual(t,one(t)),dual_actual(one(t),t))
    uniform = coefficient_field(c,x+d*c.v)
    return invariant_laplacian(c,3,q,lin,c.aa) + part(part(uniform))
end

struct InstantSource{V,C,S,W}
    mixed::C
    spatial::S
    w::W
end

function instant_sources(p,state)
    proxy = p.motion.proxy
    mixed = map(field_coefficients,p.models,mixed_fields(proxy,state))
    spatial = map(spatial_coefficients,p.models,proxy_fields(proxy,state))
    return ntuple(v -> InstantSource{v,typeof(mixed),typeof(spatial),typeof(p.window)}(
                       mixed,spatial,p.window),Val(2))
end

@inline function instant_term(i,s::InstantSource{1},x,W,g,l)
    G = coefficient_field(s.mixed[i],x)
    return W*(val(part(G))-part(val(G)))
end
@inline function instant_term(i,s::InstantSource{2},x,W,g,l)
    c = s.spatial[i]
    G = coefficient_field(s.mixed[i],x)
    f = W*(spatial_bracket(c,x)-part(part(G)))
    iszero(g) && iszero(l) && return f
    d = dual_actual(zero(W),one(W))
    return f + l*val(val(G)) + 2part(coefficient_field(c,x+d*g))
end
@noinline function (s::InstantSource)(x)
    W,g,l = window_terms(s.w,x)
    iszero(W) && return zero(W)
    return _sum_particles(instant_term,Val(length(s.mixed)),s,x,W,g,l)
end

function nominal_state(proxy,state)
    t = zero(eltype(first(state).z))
    return proxy_fields(proxy,displace(proxy_fields(proxy,state),dual_proxy(t,one(t))))
end

# Add the old finite-particle split back to the original physical data
# and subtract the new one at the same node, before stage truncation.
struct ChangedSplit{F,M,J,N}
    old::F
    models::M
    old_jets::J
    nominal::N
end

function (data::ChangedSplit)(x,var)
    old = data.old
    u = old(x,var)
    x = SVector{3}(x)
    W = old.window(x)
    iszero(W) && return u
    for i in eachindex(data.models)
        m, tr = data.models[i],data.old_jets[i]
        G = field_of_order(m,x,data.nominal[i],3)
        oldpart = var == 1 ? field_of_order(m,x,tr,3) : rate_of_order(m,x,tr,3)
        u += W*(oldpart-(var == 1 ? val(G) : part(G)))
    end
    return u
end

function split_initial_data(m::Instantaneous,p,trajs,t;kwargs...)
    old_jets = retarded_path(m)(t)
    old = RemainderData(p,old_jets,t;kwargs...)
    # far=:uniform changes the data outside the window. The old split
    # to add back within it is still the accelerated analytic field.
    return ChangedSplit(old,p.models,old_jets,nominal_state(m.proxy,trajs))
end

ForwardDiff.:≺(::Type{ActualTime},::Type{ProxyTime}) = true
ForwardDiff.:≺(::Type{ProxyTime},::Type{ActualTime}) = false
ForwardDiff.:≺(::Type{<:ForwardDiff.Tag},::Type{ProxyTime}) = true
ForwardDiff.:≺(::Type{ProxyTime},::Type{<:ForwardDiff.Tag}) = false

function instant_analytic_force(p,state,k,rule)
    jets = nominal_state(p.motion.proxy,state)
    function field(x)
        G = zero(eltype(first(jets).z))
        for b in eachindex(jets)
            m, j = p.models[b], jets[b]
            G += b == k ? own_field(m,x,j,3) : field_of_order(m,x,j,3)
        end
        return val(G),part(G)
    end
    return field_force(p.models[k],state[k],rule,field)
end

# The finite density vanishes with its first derivatives at the support
# edge. Consequently differentiating its pairing at fixed x gives the
# moving-support derivative, including at crossings.
function grid_moments(p,field,state,k)
    m,tr = p.models[k],state[k]
    s = ParticleSupport(m,tr)
    kernel(x) = density_kernel(m,x,tr)
    read(i) = pairing(p.wave,p.tables,field,kernel,s;var=i,continuous=p.continuous)
    return read(1),read(2)[4]
end

function instant_equation(p,state,k,t,past,moments)
    m = p.motion.motion
    model,tr = p.models[k],state[k]
    phi,pi = moments
    F,Q = instant_analytic_force(p,state,k,m.rule)
    F += SVector(phi[1],phi[2],phi[3])-tr.v*pi
    γ = lorentz_factor(tr.v)
    Q += γ*phi[4]
    external = m.external[k](tr.z,tr.v) +
               pair_force(m.interaction,p.models,map(s -> s.z,state),k)
    residual = (model.M₀+Q)*γ*tr.a-F-external+tr.v*dot(tr.v,external)
    σ = handover(m,t)
    return σ*residual+(1-σ)*model.M*(tr.a-past[k].a)
end

# Project each source independently on the original support-split rules.
# Averaging and the momentum limiter act in the same order here and in
# the rate differentiated by the force closure.
function sourced_rates!(rates,base,p,state)
    sources = instant_sources(p,state)
    supports = map(ParticleSupport,p.models,state)
    fill!(rates,zero(eltype(rates)))
    for i in 1:2
        project_source!(rates,p.wave,p.tables,sources[i],supports;
                        ball=(p.window.centre,p.window.R₂),rnear=p.rnear,
                        sourceball=p.sourceball,scratch=p.scratch,var=i,factor=1)
        if p.continuous
            average_shared!(statearray(rates,p.wave.fs),p.shared,i,Val(order(p.wave.element)+1))
        end
    end
    p.motion.truncate_first && truncate_variable!(rates, p.wave, 1)
    rates .+= base
    truncate_state!(rates,p.wave)
    return rates
end

function differentiated_moments(p,fu,state,k)
    m,tr = p.models[k],state[k]
    support = ParticleSupport(m,tr)
    dt = dual_actual(zero(eltype(tr.z)),one(eltype(tr.z)))
    shifted = only(displace((tr,),dt))
    kernel(x) = part.(density_kernel(m,x,shifted))
    read(i) = pairing(p.wave,p.tables,fu,kernel,support;var=i,continuous=p.continuous)
    return read(1),read(2)[4]
end

# The diagonal physical inertia is a chord preconditioner. Evaluate the
# complete residual again after every correction, including both source
# projections for the jerk. No guesses or history from earlier stages.
# A restricted spatial discretization must supply the same projected grid
# rate to the differentiated force equation and to the time integrator.
function solve_instant!(rates,base,p,u,t,assemble_rates! = sourced_rates!;
                        acceleration_only=false)
    dyn = p.motion.motion
    past = dyn.past.path(t)
    zv = particle_state(u,p)
    state = map((s,b) -> Trajectory(;z=s[1],v=s[2],a=b.a,ȧ=b.ȧ),zv,past)
    if dyn.onset>0 && t<=0
        acceleration_only || assemble_rates!(rates,base,p,state)
        return state
    end
    fu = field_state(u,p)
    inds = ntuple(identity,length(state))
    moments = map(k -> grid_moments(p,fu,state,k),inds)
    σ = handover(dyn,t)
    inertia = map((m,s) -> m.M*(1-σ+σ*lorentz_factor(s.v)),p.models,state)
    function corrected(s,delta,jerk)
        return jerk ? Trajectory(;s.z,s.v,s.a,ȧ=s.ȧ-delta) :
                      Trajectory(;s.z,s.v,a=s.a-delta,ȧ=s.ȧ)
    end
    counts = Int[]
    residuals = eltype(u)[]
    for jerk in (false,true)
        # Diagnostics on accepted states need only the algebraic solve.
        jerk && acceleration_only && return state
        geometric = jerk ? map(k -> differentiated_moments(p,fu,state,k),inds) : nothing
        for iter in 1:24
            if jerk
                tally(() -> assemble_rates!(rates,base,p,state),dyn.scratch,:projection)
                rates_at_body = map(k -> grid_moments(p,rates,state,k),inds)
                errors = map(inds) do k
                    function equation(dt)
                        trajs = displace(state,dt)
                        dphi,dpi = geometric[k] .+ rates_at_body[k]
                        mt = (moments[k][1]+dt*dphi,moments[k][2]+dt*dpi)
                        return instant_equation(p,trajs,k,t+dt,
                                                map(b -> trajectory_at(b,dt),past),mt)
                    end
                    ForwardDiff.derivative(equation,zero(t))
                end
            else
                errors = map(k -> instant_equation(p,state,k,t,past,moments[k]),inds)
            end
            step = rank_agree(p.wave.fs,collect(reduce(vcat,map(/,errors,inertia))))
            if maximum(abs,step) <= dyn.tol
                push!(counts,iter)
                push!(residuals,maximum(s -> norm(s),errors))
                break
            end
            iter == 24 && error("instantaneous force solve failed at t=$t, jerk=$jerk, residual=$(maximum(abs,step))")
            state = map(k -> corrected(state[k],SVector{3}(step[3k-2:3k]),jerk),inds)
        end
    end
    dyn.scratch.last = (;trajs=state,t,iterations=sum(counts),projections=last(counts),
                        residual=first(residuals),jerk_residual=last(residuals))
    return state
end

function instant_rhs!(du,u,p,t)
    fu,fdu = field_state(u,p),field_state(du,p)
    wave_rhs!(fdu,fu,p.wave,t)
    m = p.motion.motion
    if m isa Dynamic
        sc = m.scratch
        sc.w === nothing && (sc.w=similar(fu))
        state = tally(() -> solve_instant!(sc.w,fdu,p,u,t),sc,:solve)
        copyto!(fdu,sc.w)
    else
        state = m.path(t)
        # The wave rate in fdu is needed until the two projections finish.
        base = copy(fdu)
        sourced_rates!(fdu,base,p,state)
    end
    set_particle_states!(du,p,map(last,particle_state(u,p)),map(s -> s.a,state))
    return nothing
end

function trajectories(m::Instantaneous{<:Dynamic},p::InspiralProblem,u,t)
    u === nothing && return retarded_path(m)(t)
    fu = field_state(u,p)
    sc = m.motion.scratch
    sc.du === nothing && (sc.du=similar(fu))
    sc.w === nothing && (sc.w=similar(fu))
    wave_rhs!(sc.du,fu,p.wave,t)
    return solve_instant!(sc.w,sc.du,p,u,t)
end

ForwardDiff.:≺(::Type{ActualTime},::Type{<:ForwardDiff.Tag}) = false
ForwardDiff.:≺(::Type{<:ForwardDiff.Tag},::Type{ActualTime}) = true
