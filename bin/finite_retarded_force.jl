# Independent finite-body retarded force for an axisymmetric two-frequency motion.
# The centre drifts along y. Before onset the whole density translates uniformly,
# so the boosted static field and momentum are exact physical initial data.
include(joinpath(@__DIR__,"instantaneous_control.jl"))

const DRIFT = .16
const AXIAL_FREQ = 2.
const AXIAL_AMP = .012
const CROSS_TIME = 1/16

function axial_jet(t)
    # (1-cos(wt))^2 = 3/2 - 2cos(wt) + cos(2wt)/2.
    w,A = AXIAL_FREQ,AXIAL_AMP
    t < 0 && return (DRIFT*t,DRIFT,0.,0.,0.,0.,0.)
    osc(n) = A*(-2*w^n*cos(w*t+n*π/2)+(2w)^n*cos(2w*t+n*π/2)/2)
    return (DRIFT*t+A*(2sin(w*t/2)^2)^2,DRIFT+osc(1),osc(2),osc(3),
            osc(4),osc(5),osc(6))
end

function axial_path(origin)
    axis = SVector(0.,1.,0.)
    zface = first(axial_jet(CROSS_TIME))
    return Prescribed(t -> begin
        z,v,a,j,b,c,d = axial_jet(t)
        (Trajectory(;z=origin+(z-zface)*axis,v=v*axis,a=a*axis,
                    ȧ=j*axis,ä=b*axis,a⃛=c*axis,a⃜=d*axis),)
    end)
end

# y-axis coordinates are relative to the observed centre at time t. At
# delay r, return lab-sliced squared rest radius and its fixed-x time rate.
@inline function cone_geometry(r,t,znow,xpar,xperp,mu,trans,tangent,vnow)
    s = t-r
    if tangent
        dz, v, a = -vnow*r,vnow,0.
    else
        w,A = AXIAL_FREQ,AXIAL_AMP
        if s < 0
            dz,v,a = DRIFT*s-znow,DRIFT,0.
        else
            sn,cs = sincos(w*s)
            h = 2sin(w*s/2)^2
            dz = DRIFT*s+A*h^2-znow
            v = DRIFT+2A*w*h*sn
            a = 2A*w^2*(sn^2+h*cs)
        end
    end
    dy = xpar+r*mu-dz
    transverse2 = xperp^2+2xperp*r*trans+r^2*(1-mu^2)
    g2 = inv(1-v^2)
    q = transverse2+g2*dy^2
    qt = 2g2*dy*(g2*v*a*dy-v)
    qr = 2*(xperp*trans+r*(1-mu^2)+g2*dy*mu)-qt
    return q,qt,qr,2g2*dy
end

# Integrate from the observer (inside the support) to the single exit of
# the ray. Bracketed Newton, separate exits for the two density profiles.
function integrate_density_ray(geom,m,rnodes,rweights)
    ell = m.ℓ
    low,high = 0.,4ell
    geom(high)[1] > ell^2 || error("unbracketed support exit")
    r = 2ell
    for i in 1:48
        q,_,qr = geom(r)
        abs(q-ell^2) < 3e-15*ell^2 && break
        if q > ell^2
            high=r
        else
            low=r
        end
        step = r-(q-ell^2)/qr
        r = low < step < high ? step : (low+high)/2
    end
    abs(geom(r)[1]-ell^2) < 1e-11*ell^2 || error("inaccurate support exit")
    pref = m.Q*3465/(512π*ell^3)
    field,rate,gradient = 0.,0.,0.
    for (xn,wn) in zip(rnodes,rweights)
        rr = r*xn
        q,qt,_,qy = geom(rr)
        h = max(0.,1-q/ell^2)
        field += wn*rr*h^4
        rate -= wn*rr*4h^3*qt/ell^2
        gradient -= wn*rr*4h^3*qy/ell^2
    end
    return (pref*r)*SVector(field,rate,gradient)
end

function ray_integral(m,rnodes,rweights,t,znow,xpar,xperp,mu,trans,tangent,vnow)
    geom(r) = cone_geometry(r,t,znow,xpar,xperp,mu,trans,tangent,vnow)
    return integrate_density_ray(geom,m,rnodes,rweights)
end

gauss(n) = map(x->Float64.(x),TW.gauss_nodes_weights(n))
function finite_force(m,t,ntarget,nangle,nrad)
    # Target azimuth integrates exactly by rotations around the velocity.
    x,w = gauss(ntarget)
    mu,wm = gauss(nangle)
    rn,rw = gauss(nrad)
    rn=(rn .+ 1)./2
    rw=rw./2
    z,v = axial_jet(t)[1:2]
    g=inv(sqrt(1-v^2))
    parts = fill(zero(SVector{2,Float64}),ntarget,ntarget)
    Threads.@threads for idx in CartesianIndices(parts)
        i,j = Tuple(idx)
        radius = (1+x[i])/2
        y = m.ℓ*radius
        xpar = y*x[j]/g
        xperp = y*sqrt(1-x[j]^2)
        # Integrate the tangent solution with the identical rule. Its
        # exact force is zero. Subtraction removes the large Coulomb term.
        delta = zero(SVector{3,Float64})
        for (u,wu) in zip(mu,wm), k in 1:2nangle
            transverse=sqrt(1-u^2)*cospi((k-.5)/nangle)
            args=(m,rn,rw,t,z,xpar,xperp,u,transverse)
            delta += wu*(ray_integral(args...,false,v)-ray_integral(args...,true,v))
        end
        delta *= -1/(4nangle) # wave Green function -1/(4π), azimuthal weight π/n
        edge=1-radius^2
        rho=m.Q*3465/(512π*m.ℓ^3)*edge^4
        drho=-8*m.Q*3465/(512π*m.ℓ^5)*g*y*x[j]*edge^3
        weight=π*m.ℓ^3/g*w[i]*w[j]*radius^2
        parts[idx]=weight*SVector(drho*delta[1]-v*rho*delta[2],
                                  -rho*(delta[3]+v*delta[2]))
    end
    return sum(parts)
end

# The code's effective self-force removes the instantaneous boosted static
# field. Its translating part has zero force; the velocity derivative of
# the boost contributes when v·a is nonzero. Check with the support rule
# independently of the light-cone integral.
function boost_force(m,t)
    _,v,a=axial_jet(t)
    axis=SVector(0.,1.,0.)
    tr=Trajectory(;z=zero(axis),v=v*axis,a=a*axis)
    field(x)=(0.,ForwardDiff.derivative(s->TW.boosted_static(m,x,tr.z,tr.v+s*tr.a),0.))
    direct=first(TW.field_force(m,tr,SupportRule(Float64),field))[2]
    analytic=-TW.self_inertia(m.Q,m.ℓ)*TW.lorentz_factor(tr.v)*v^2*a/2
    isapprox(direct,analytic;atol=5e-15) || error("boost force identity: $direct, $analytic")
    return direct
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    m=ParticleModel(;Q=sqrt(.005),ℓ=.001,M=1.)
    ns = parse.(Int,split(option("rule","8,12,10"),','))
    for i in 0:16
        t=i/128
        f=finite_force(m,t,ns...)
        println(join(("retarded",ns...,t,axial_jet(t)[2],f...,boost_force(m,t)),'\t'))
        flush(stdout)
    end
end
