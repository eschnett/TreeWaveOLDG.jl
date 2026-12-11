# The original two-frequency control, including its retarded initial-data prescription.
include(joinpath(@__DIR__,"finite_retarded_force.jl"))

function sphere_rule(n)
    mu,weights=gauss(n)
    return [(SVector(sqrt(1-u^2)*cospi((k-.5)/n),sqrt(1-u^2)*sinpi((k-.5)/n),u),
             w/(4n)) for (u,w) in zip(mu,weights) for k in 1:2n]
end

# Exact trigonometric displacement relative to the observation-time
# centre. sin²(theta)/(1+cos(theta)) resolves the small 1-cos(theta).
function backward_harmonic(omega,v,a,r)
    sn,cs=sincos(omega*r)
    shift=sn^2/(1+cs)
    return -sn/omega*v+shift/omega^2*a, cs*v-sn/omega*a, cs*a+omega*sn*v
end

function cone_state(parts::Tuple,r)
    v1,a1,v2,a2=parts
    return map(+,backward_harmonic(.4,v1,a1,r),backward_harmonic(.8,v2,a2,r))
end
cone_state(v::SVector,r)=(-r*v,v,zero(v))

function moving_ray(m,motion,dy,n,rnodes,rweights)
    function geom(r)
        dz,v,a=cone_state(motion,r)
        d=dy+r*n-dz
        g2=inv(1-dot(v,v))
        s=dot(v,d)
        q=dot(d,d)+g2*s^2
        qt=-2s+2g2*s*(dot(a,d)-dot(v,v))+2g2^2*dot(v,a)*s^2
        qr=2dot(d+g2*s*v,n)-qt
        return q,qt,qr,2(d[2]+g2*s*v[2])
    end
    ray=integrate_density_ray(geom,m,rnodes,rweights)
    return SVector(ray[1],ray[2])
end

# On the backward initial sphere the data difference from the exact point
# solution is the smooth finite-size correction to the particle field.
function initial_sphere(x,n,t,finite,point)
    function data(s)
        X=x+(t+s)*n
        G=TW.coefficient_field(finite,X)-TW.coefficient_field(point,X)
        return SVector(TW.val(G),TW.part(G))
    end
    u=data(0.)
    d=ForwardDiff.derivative(data,0.)
    d2=ForwardDiff.derivative(s->ForwardDiff.derivative(q->data(q)[1],s),0.)
    return SVector(u[1]+t*(d[1]+u[2]), 2d[1]+u[2]+t*(d2+d[2]))
end

# At t=0 the physical initial data subtract two point fields on the scale
# of the body. Evaluate this subtraction before rounding to grid precision.
function initial_curved_force(::Type{T}, target; centre=zero(SVector{3,T})) where {T}
    m=ParticleModel(;Q=T(sqrt(.005)),ℓ=T(.001),M=one(T))
    path=control_path(centre,.08)
    tr=only(path.path(zero(T)))
    dt=TW.dual_proxy(zero(T),one(T))
    pc=TW.field_coefficients(TW.point_model(m),trajectory_at(tr,dt))
    function correction(x)
        dot(x-tr.z,x-tr.z)<T(1e-12) && return (zero(T),zero(T))
        ret=retarded_field(path.path,1,m.Q,x,zero(T))
        G=TW.coefficient_field(pc,x)
        return ret[1]-TW.val(G),ret[2]-TW.part(G)
    end
    return first(own_force(m,tr,SupportRule(T)))+
           first(TW.field_force(m,tr,SupportRule(T;n_r=target,n_θ=target),correction))
end

function curved_reference(target,angle,rad; times=0:16)
    m=ParticleModel(;Q=sqrt(.005),ℓ=.001,M=1.)
    path=control_path(SVector(0.,0.,0.),.08)
    tr0=only(path.path(0.))
    point=TW.point_model(m)
    dt=TW.dual_proxy(0.,1.)
    finite_c=TW.field_coefficients(m,trajectory_at(tr0,dt))
    point_c=TW.field_coefficients(point,trajectory_at(tr0,dt))
    target_rule=SupportRule(Float64;n_r=target,n_θ=target)
    sphere=sphere_rule(angle)
    rr,rw=gauss(rad)
    rr=(rr.+1)./2
    rw=rw./2
    for i in times
        t=i/32
        tr=only(path.path(t))
        circle=only(circular_motion(zero(tr.z),.5,.2).path(t))
        harmonics=(circle.v,circle.a,tr.v-circle.v,tr.a-circle.a)
        if iszero(t)
            f=setprecision(BigFloat,128) do
                Float64.(initial_curved_force(BigFloat,target))
            end
            hom=zeros(3)
        else
            # After t>4ell, the current support's past cone encounters the
            # source only after time zero. Its homogeneous point-retarded
            # Cauchy contribution then vanishes by the 3-D Kirchhoff formula.
            t>4m.ℓ || error("initial cone intersects the support")
            function field(x)
                dy=x-tr.z
                forced=zero(SVector{2,Float64})
                free=zero(forced)
                for (n,w) in sphere
                    forced-=w*(moving_ray(m,harmonics,dy,n,rr,rw)-moving_ray(m,tr.v,dy,n,rr,rw))
                    free+=w*initial_sphere(x,n,t,finite_c,point_c)
                end
                return forced,free
            end
            # Average both pairs over identical target quadrature points
            # so the homogeneous force can be checked independently.
            gamma=TW.lorentz_factor(tr.v)
            vals=Vector{SVector{6,Float64}}(undef,length(target_rule.w))
            Threads.@threads for k in eachindex(vals)
                y=m.ℓ*target_rule.y[k]
                x=tr.z+y-(gamma/(gamma+1)*dot(tr.v,y))*tr.v
                kernel=TW.density_kernel(m,x,tr)
                grad=SVector(kernel[1],kernel[2],kernel[3])
                forced,free=field(x)
                read(pair)=grad*pair[1]-tr.v*kernel[4]*pair[2]
                vals[k]=target_rule.w[k]*m.ℓ^3/gamma*SVector(read(forced)...,read(free)...)
            end
            s=sum(vals)
            hom=SVector(s[4],s[5],s[6])
            boost=-TW.self_inertia(m.Q,m.ℓ)*gamma*dot(tr.v,tr.a)*tr.v/2
            f=SVector(s[1],s[2],s[3])+hom-boost
        end
        println(join(("curvedref",target,angle,rad,t,f...,hom...,tr.v...), '\t'))
        flush(stdout)
    end
end
if abspath(PROGRAM_FILE)==(@__FILE__)
    ns=parse.(Int,split(option("rule","6,8,8"),','))
    curved_reference(ns...;times=parse.(Int,split(option("times",join(0:16,',')),',')))
end
