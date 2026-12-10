# Radial order of the split differences in the matching region ell << r << 1.
include(joinpath(@__DIR__,"instantaneous_control.jl"))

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
    # Equal-area directions. Use the same directions on every sphere.
    for radius in (.004,.008,.016,.032,.064,.128)
        squares=zeros(5)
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
        end
        println(join(("shell",radius,sqrt.(squares/n)...),'\t'))
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && shell_errors()
