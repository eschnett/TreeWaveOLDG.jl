# Radial order of the split differences in the matching region ell << r << 1.
include(joinpath(@__DIR__,"instantaneous_control.jl"))
using LinearAlgebra: normalize

function shell_errors()
    c=SVector(0.,0.,0.)
    path=control_path(c,.08)
    tr=only(path.path(.25))
    m=ParticleModel(;M=1.,Q=sqrt(.005),ℓ=.001)
    w=Window(c,1.25,2.5;continuity=4)
    motion=Instantaneous(path,HarmonicProxy(.16))
    s1,s2=TW.instant_sources((;motion,models=(m,),window=w),(tr,))
    old=ParticleSource((m,),w,(tr,))
    nominal=only(TW.nominal_state(motion.proxy,(tr,)))
    point=TW.point_model(m)
    delta_j=tr.ȧ-(-motion.proxy.omega2*tr.v)
    gamma=TW.lorentz_factor(tr.v)
    delta_B=gamma^3*TW.boost(tr.v,delta_j)
    function point_g2(r)
        y=TW.boost(tr.v,r)
        R=norm(y)
        n=y/R
        v_n=dot(tr.v,n)
        return m.Q/pi*R*dot(delta_B,n)*(v_n^3/24-v_n/8)
    end
    # Equal-area directions. Use the same directions on every sphere.
    for radius in (.004,.008,.016,.032,.064,.128)
        squares=zeros(5)
        differences=zeros(4)
        n=96
        for k in 1:n
            z=1-(2k-1)/n
            a=pi*(3-sqrt(5.))*k
            dir=SVector(sqrt(1-z*z)*cos(a),sqrt(1-z*z)*sin(a),z)
            x=tr.z+radius*dir
            g2=TW.own_field(m,x,nominal,2)
            g3=TW.own_field(m,x,nominal,3)
            exactrate=ForwardDiff.derivative(dt -> TW.own_field(m,x,trajectory_at(tr,dt),3),0.)
            dh2=TW.own_field(m,x,tr,2)-TW.val(g2)
            dh3=TW.own_field(m,x,tr,3)-TW.val(g3)
            terms=(dh2,dh3-dh2,exactrate-TW.part(g3),s1(x),s2(x)+old(x))
            for i in eachindex(terms)
                squares[i]+=terms[i]^2
            end
            r=x-tr.z
            nrest=normalize(TW.boost(tr.v,r))
            first_source=-m.Q/(8pi)*(1-dot(tr.v,nrest)^2)*
                         dot(gamma^2*TW.boost(tr.v,delta_j),nrest)
            k0=-dot(tr.v,ForwardDiff.gradient(point_g2,r))-first_source
            point_diff=TW.own_field(point,x,tr,2)-TW.val(TW.own_field(point,x,nominal,2))
            residuals=(point_diff-point_g2(r),dh2-point_g2(r),terms[3]-k0,terms[4]-first_source)
            for i in eachindex(residuals)
                differences[i]+=residuals[i]^2
            end
        end
        println(join(("shell",radius,sqrt.(squares/n)...),'\t'))
        println(join(("leading_residual",radius,sqrt.(differences/n)...),'\t'))
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && shell_errors()
