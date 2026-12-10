# Compare instantaneous jerk predictors against the recorded force solve.
# Usage: julia --project=. bin/replay_m7_jerk.jl tmin tmax output.log ...
using TreeWaveOLDG
using TreeWaveOLDG: SVector, predicted_acceleration
using LinearAlgebra: norm, dot
using ForwardDiff
using Printf

function read_states(file, lo, hi)
    data = Dict{Float64,Dict{String,Float64}}()
    names = Set(q*string(k)*c for q in ("z","v","a","ad") for k in 1:2 for c in ("x","y","z"))
    G = NaN
    for line in eachline(file)
        f = split(line, '\t')
        length(f) == 9 && f[2] == "binary-instantaneous" || continue
        f[8] == "G" && (G=parse(Float64,f[9]))
        f[8] in names || continue
        t = parse(Float64,f[7])
        lo <= t <= hi && abs(16*t-round(16*t)) < 1e-9 || continue
        row = get!(() -> Dict{String,Float64}(), data, t)
        row[f[8]] = parse(Float64,f[9])
    end
    times = sort!(collect(keys(data)))
    expected = collect(ceil(Int,16lo):floor(Int,16hi)) ./ 16
    times == expected || error("missing times in $file")
    isfinite(G) || error("missing binding constant")
    states = map(times) do t
        v(q,k) = SVector(ntuple(i -> data[t][q*string(k)*("x","y","z")[i]],3))
        ntuple(k -> Trajectory(; z=v("z",k),v=v("v",k),a=v("a",k),ȧ=v("ad",k)),2)
    end
    return G,states
end

function estimates(s, models, force)
    r,u,g = s[1].z-s[2].z,s[1].v-s[2].v,s[1].a-s[2].a
    λ = 0.16/norm(r)^3
    radial = dot(r,u)/dot(r,r)
    jbase = -λ*u/2
    jcentral = jbase+3λ*radial*r/2
    jlocal = TreeWaveOLDG.relative_jerk(r,u,g)/2
    function point_jerk(k,drag)
        ForwardDiff.derivative(0.) do dt
            # Form the instantaneous relative state at this displacement.
            # Its two halves are the equal-mass COM-frame coordinates.
            y,w = (r+dt*u)/2,(u+dt*g)/2
            ss = (Trajectory(; z=y,v=w),Trajectory(; z=-y,v=-w))
            f = drag ? DipoleDrag(zero(y),.005,1.) : NoForce()
            predicted_acceleration(models,(f,f),ss;interaction=force)[k]
        end
    end
    return ((jbase,-jbase),(jcentral,-jcentral),(jlocal,-jlocal),
            ntuple(k -> point_jerk(k,false),2),ntuple(k -> point_jerk(k,true),2))
end

function main()
    lo,hi = parse.(Float64,ARGS[1:2])
    models = ntuple(k -> ParticleModel(;Q=(-1)^(k-1)*sqrt(.005),M=1.,ℓ=.001),2)
    for file in ARGS[3:end]
        G,states = read_states(file,lo,hi)
        sq=zeros(5); peak=zeros(5); jsq=0.
        for s in states
            jsq += sum(norm(tr.ȧ)^2 for tr in s)
            for (i,p) in enumerate(estimates(s,models,NewtonianForce(G))), k in 1:2
                e=norm(p[k]-s[k].ȧ)
                sq[i]+=e^2
                peak[i]=max(peak[i],e)
            end
        end
        println(file, " t=",lo,"..",hi," samples=",length(states))
        for (i,name) in enumerate(("baseline","central","radial-and-tangential","point","point+dipole"))
            @printf("%s rms=%.7e relative_rms=%.7e max=%.7e\n",
                    name,sqrt(sq[i]/(2length(states))),sqrt(sq[i]/jsq),peak[i])
        end
    end
end
main()
