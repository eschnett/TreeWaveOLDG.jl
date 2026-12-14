# One-period M7 comparison. All inputs are complete files or a directory
# of successive Slurm segments. Reuse the published mean and interpolation
# conventions. No extrapolation past the last measured retarded time.
include("orbits.jl")
using LinearAlgebra: norm, dot, cross
using TreeWaveOLDG: SVector, lorentz_factor, instant_analytic_force, pair_force
using Statistics: median

const RADII = (4,6,8,12)
line(io,args...) = println(io,join(args,'\t'))

function m7files(path)
    if isfile(path*".rows")
        return [(path*".rows",path*".flux")]
    end
    if isfile(path*".tsv")
        return [(path*".tsv",path*".flux")]
    end
    if isfile(joinpath(path,"output.log"))
        return [(joinpath(path,"output.log"),
                 only(filter(f->endswith(f,".tsv") && startswith(basename(f),"flux-"),
                             readdir(path;join=true))))]
    end
    segments = filter(p->isfile(joinpath(p,"rows.tsv")),readdir(path;join=true))
    isempty(segments) && error("no outputs at $path")
    sort!(segments;by=p->parse(Int,basename(p)))
    return [(joinpath(p,"rows.tsv"),joinpath(p,"flux.tsv")) for p in segments]
end

function period_data(label,path,stop)
    rows = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}()
    flux = Dict{String,Vector{Float64}}()
    meta = Dict{String,Float64}()
    timed = Set(["d","ddot","energy","phase","omega","seconds","step_seconds",
                 "report_seconds","projection_seconds","jerk_residual","residual"])
    for k in 1:2
        union!(timed,["Fr$k","Ft$k","Fn$k","mass$k"])
        for z in ("z","v","a","accepted_a","accepted_scalar","accepted_total"), i in "xyz"
            push!(timed,"$z$k$i")
        end
    end
    signature = nothing
    for (log,fx) in m7files(path)
        fields = split(first(l for l in eachline(log) if occursin("\tG\t",l)),'\t')
        sig = fields[2:6]
        signature===nothing || sig==signature || error("mesh or method changed in $log")
        signature = sig
        src = read_rows(log)
        for key in ("onset","Omega_r","G","dt","q2","ell","windowR1","windowR2","nodes",
                    "degree_width","finest")
            haskey(src,key) || continue
            value = constant(src,key)
            get!(meta,key,value)==value || error("$key changed in $log")
        end
        start = get(src,"resumed_step",([0.],[0.]))[1][1]
        if !isempty(rows)
            haskey(src,"resumed_step") || error("missing restart time")
            for (ts,ys) in values(rows)
                j = searchsortedlast(ts,start+1e-11)
                resize!(ts,j)
                resize!(ys,j)
            end
            j = searchsortedlast(flux["t"],start+1e-11)
            foreach(v->resize!(v,j),values(flux))
        end
        for key in intersect(timed,keys(src))
            ts,ys = get!(rows,key,(Float64[],Float64[]))
            t,y = src[key]
            j = searchsortedlast(t,stop+1e-11)
            append!(ts,t[1:j])
            append!(ys,y[1:j])
        end
        for (key,v) in read_flux(fx)
            append!(get!(flux,key,Float64[]),v)
        end
    end
    t = rows["d"][1]
    dt = meta["dt"]
    tt = collect(0:round(Int,stop/dt)).*dt
    length(t)==length(tt) && maximum(abs,t.-tt)<1.e-11 || error("incomplete time grid $label")
    for (key,(ts,y)) in rows
        key in ("residual","jerk_residual") && continue
        ts==t && all(isfinite,y) || error("incomplete $key $label")
    end
    tf = collect(0:round(Int,16stop))./16
    length(flux["t"])>=length(tf) || error("missing flux $label")
    for v in values(flux)
        length(v)>=length(tf) || error("short flux series $label")
        resize!(v,length(tf))
        all(isfinite,v) || error("nonfinite flux")
    end
    maximum(abs,flux["t"].-tf)<1e-11 || error("flux cadence changed for $label")
    h = parse(Int,signature[2])
    abs(32h*dt-1)<1e-11 || error("unexpected step")
    q = sqrt(meta["q2"])
    ms = ntuple(k->ParticleModel(;Q=k==1 ? q : -q,ℓ=get(meta,"ell",.001),M=1.),2)
    m = Dict(k=>y for (k,(ts,y)) in rows)
    m["phase"] = unwrap(m["phase"])
    a = meta["onset"]
    b = a+2π/meta["Omega_r"]
    return (; label,h,t,dt,meta,m,flux,ms,pair=NewtonianForce(meta["G"]),a,b,
            method=signature[1],accepted=haskey(rows,"accepted_total1x"))
end

function orbit_row(io,r)
    (; t,m,meta,ms,pair,a,b,flux) = r
    b+12 <= last(t) || error("missing R12 coverage for $(r.label)")
    rate = mean_over(t,m["ddot"],a,b)
    theory = mean_over(t,[circular_orbit(ms,pair,x).ddot for x in m["d"]],a,b)
    loss = (lagrange4(t,m["energy"],a)-lagrange4(t,m["energy"],b))/(b-a)
    balances = map(R->mean_over(flux["t"],flux["F_r$R"],a+R,b+R)/loss-1,RADII)
    function ecc(stop)
        j = findall(x->a<=x<=stop,t)
        return eccentricity_fit(t[j],m["d"][j],meta["Omega_r"]).e
    end
    # The short fit can trade curvature against the sinusoid. Also give
    # the result using the whole common post-release observation interval.
    # A second shrinkage estimate integrates d' exactly by its endpoints.
    endpoint = (lagrange4(t,m["d"],b)-lagrange4(t,m["d"],a))/(b-a)
    costs = haskey(m,"step_seconds") ?
        (meta["nodes"],length(t)-1,median(m["step_seconds"][3:end]),
         sum(m["step_seconds"][2:end]),sum(m["report_seconds"][2:end]),
         maximum(m["residual"]),maximum(m["jerk_residual"])) : ntuple(_->NaN,7)
    line(io,r.label,r.method,r.h,a,b,rate,theory,rate/theory-1,ecc(b),ecc(last(t)),
         loss,balances...,costs...,endpoint)
end

vecat(m,name,k,i) = SVector(ntuple(j->m["$name$k$("xyz"[j])"][i],3))

# Legacy output contains the vector grid force in an oblique basis
# and a last-stage acceleration. Undo the oblique projection and add
# the analytic and projected Newtonian contributions. This estimate
# uses the wrong stage for a. Measure the effect on new accepted logs.
function from_stage(r,p,rule,state,k,i)
    z,v = state[k].z,state[k].v
    er = state[3-k].z-z
    er /= norm(er)
    ev = v/norm(v)
    u = ev-dot(ev,er)*er
    n = cross(er,ev)
    fr,ft,fn = map(key->r.m["F$key$k"][i],("r","t","n"))
    fg = fr*er + ((ft-dot(er,ev)*fr)*u + fn*n)/dot(u,u)
    analytic,_ = instant_analytic_force(p,state,k,rule)
    external = pair_force(r.pair,r.ms,map(s->s.z,state),k)
    return fg + analytic + external - v*dot(v,external)
end

function force_components(r;stage_check=false)
    n = length(r.t)
    m = r.m
    proxy = r.accepted ? RelativeForceProxy() : BinaryProxy(.4^2)
    p = (; models=r.ms,motion=(;proxy))
    rule = SupportRule(Float64)
    force = zeros(n,2,2)
    power,mechanical = zeros(n),zeros(n)
    stage_gap = stage_check ? 0. : NaN
    closure = 0.
    for i in 1:n
        state = ntuple(k->Trajectory(;z=vecat(m,"z",k,i),v=vecat(m,"v",k,i),
                                       a=vecat(m,"a",k,i)),2)
        mechanical[i] = -r.meta["G"]/m["d"][i]
        for k in 1:2
            tr = state[k]
            v = tr.v
            rad = (state[3-k].z-tr.z)/m["d"][i]
            vel = v-state[3-k].v
            tan = vel-dot(vel,rad)*rad
            tan /= norm(tan)
            if r.accepted
                total = vecat(m,"accepted_total",k,i)
                scalar = vecat(m,"accepted_scalar",k,i)
                a = vecat(m,"accepted_a",k,i)
                γ = lorentz_factor(v)
                mass = m["mass$k"][i]
                mechanical[i] += γ-1
                power[i] += γ^2*dot(v,scalar)+(1-mass)*γ^3*dot(v,a)
                if r.a<=r.t[i]<=r.b
                    closure = max(closure,norm(mass*γ*a-total))
                end
                if stage_check && r.a<=r.t[i]<=r.b
                    stage_gap = max(stage_gap,norm(total-from_stage(r,p,rule,state,k,i)))
                end
            else
                total = from_stage(r,p,rule,state,k,i)
            end
            force[i,k,1] = dot(total,rad)
            force[i,k,2] = dot(total,tan)
        end
    end
    return (; r...,force,power,mechanical,stage_gap,closure)
end

function work_row(io,r)
    r.accepted || return
    a,b = max(r.a,first(r.t)),min(r.b,last(r.t))
    a<b || return
    i,j = searchsortedfirst(r.t,a),searchsortedlast(r.t,b)
    j -= (j-i)%2
    w,maxerr = 0.,0.
    for k in i+2:2:j
        w += r.dt/3*(r.power[k-2]+4r.power[k-1]+r.power[k])
        maxerr = max(maxerr,abs(r.mechanical[k]-r.mechanical[i]-w))
    end
    line(io,r.label,r.t[i],r.t[j],r.mechanical[j]-r.mechanical[i],w,maxerr,r.closure,r.stage_gap)
end

# Locate centre crossings on each accepted trajectory, including
# fine-only crossings. Compare at a common time, not two separate roots.
function crossings(r,a,b)
    events = Tuple{Float64,Int,Int,Int}[]
    for k in 1:2, (axis,c) in enumerate("xyz")
        z = r.m["z$k$c"]
        v = r.m["v$k$c"]
        for i in 1:length(z)-1
            face = max(floor(Int,r.h*z[i]),floor(Int,r.h*z[i+1]))
            floor(Int,r.h*z[i])==floor(Int,r.h*z[i+1]) && continue
            w = face/r.h
            f(x) = (1-x)^2*((1+2x)*z[i]+r.dt*x*v[i]) +
                   x^2*((3-2x)*z[i+1]-r.dt*(1-x)*v[i+1])-w
            l,u = 0.,1.
            for _ in 1:48
                x = (l+u)/2
                if signbit(f(x))==signbit(f(0.))
                    l=x
                else
                    u=x
                end
            end
            tc = r.t[i]+r.dt*(l+u)/2
            a<=tc<=b && push!(events,(tc,k,axis,face))
        end
    end
    return sort(events)
end

function compare_period(io,events,x,y,a,b;trace=nothing)
    # x sets the observation grid, the coarser mesh for a refinement pair.
    a>=0 && a<b<=min(x.t[end],y.t[end]) || error("outside common interval")
    ix = findall(t->a<=t<=b,x.t)
    shift(r,key,t) = lagrange4(r.t,r.m[key],t)
    phase = [x.m["phase"][i]-shift(y,"phase",x.t[i]) for i in ix]
    dp = shift(x,"phase",b)-shift(y,"phase",b)
    dd = maximum(i->abs(x.m["d"][i]-shift(y,"d",x.t[i])),ix)
    if !hasproperty(x,:force) || !hasproperty(y,:force)
        line(io,x.label,y.label,a,b,maximum(abs,phase),dp,dd,NaN,NaN,0,0,NaN,NaN)
        return nothing
    end
    function gap(t,k,axis)
        component(r) = lagrange4(r.t,view(r.force,:,k,axis),t)
        return component(x)-component(y)
    end
    peak = ntuple(d->maximum(abs(gap(x.t[i],k,d)) for k in 1:2 for i in ix),2)
    if trace!==nothing && x.h!=y.h
        for i in ix
            t = x.t[i]
            line(trace,x.label,t,t-a,x.m["phase"][i]-shift(y,"phase",t),
                 x.m["ddot"][i]-shift(y,"ddot",t),
                 maximum(abs(gap(t,k,1)) for k in 1:2),maximum(abs(gap(t,k,2)) for k in 1:2))
        end
    end
    crosspeak = zeros(2)
    counts = Int[]
    for r in (x,y)
        roots = crossings(r,a,b)
        push!(counts,length(roots))
        for (t,k,axis,face) in roots
            delta = ntuple(d->gap(t,k,d),2)
            crosspeak .= max.(crosspeak,abs.(delta))
            line(events,x.label,y.label,r.label,t,k,axis,face/r.h,delta...)
        end
    end
    if sum(counts)==0
        crosspeak .= NaN
    end
    line(io,x.label,y.label,a,b,maximum(abs,phase),dp,dd,peak...,counts...,crosspeak...)
    return nothing
end

function table(name,columns)
    io = open(name*".tsv","w")
    line(io,split(columns)...)
    return io
end

function compare_runs(root,study;mode="period")
    stats = table("period","run method hdiv from to d_rate circular relative e_one e_post loss R4 R6 R8 R12 nodes steps median_step step_s report_s peak_residual peak_jerk endpoint_rate")
    work = table("work","run from to mechanical_change integrated_work peak_defect peak_force_closure stage_estimator_gap")
    comparisons = table("differences","x y from to peak_phase endpoint_phase peak_d radial tangential nx ny crossing_r crossing_t")
    trace = table("trace","run t after_release phase d_rate radial tangential")
    events = table("crossings","x y source time particle axis face radial tangential")
    try
        if mode=="brief"
            paths = ["base4","wide4","fine4","win4"]
            runs = [force_components(period_data(n,joinpath(root,n),.25)) for n in paths]
            for r in runs
                work_row(work,r)
            end
            for r in runs[2:end], (a,b) in ((0.,.125),(.125,.25))
                compare_period(comparisons,events,runs[1],r,a,b)
            end
            return
        end
        runs = Dict{String,Any}()
        for h in (4,6)
            label = "published$h"
            r = period_data(label,joinpath(study,"analysis","original-h$h"),44.)
            orbit_row(stats,r)
            runs[label] = r
        end
        for h in (4,6), method in ("baseline","cubic","local")
            mode=="reference" && method!="baseline" && continue
            label = "$method$h"
            path = method=="baseline" ?
              joinpath(study,"instant_orbits_h$h-instant-orbits-h$h",h==4 ? "001-3068701" : "001-3068700") :
              joinpath(root,label)
            case = period_data(label,path,44.)
            expected = method=="baseline" ? "binary-instantaneous" :
                     "binary-instantaneous-relative-projected"*(method=="local" ? "-quintic3.0" : "")
            case.method==expected && case.h==h && case.meta["windowR1"]==1.25 &&
                case.meta["windowR2"]==2.5 && case.a==2π/.4 || error("wrong configuration in $path")
            orbit_row(stats,case)
            flush(stats)
            r = force_components(case;stage_check=true)
            work_row(work,r)
            runs[label] = r
        end
        for (l1,l2) in (("published4","published6"),
                        ("published4","local4"),("published6","local6"),
                        ("published4","baseline4"),("published6","baseline6"),
                        ("published4","cubic4"),("published6","cubic6"),
                        ("baseline4","baseline6"),("cubic4","cubic6"),("local4","local6"),
                        ("baseline4","cubic4"),("baseline6","cubic6"),("cubic4","local4"),
                        ("cubic6","local6"),("baseline4","local4"),("baseline6","local6"))
            haskey(runs,l1) && haskey(runs,l2) || continue
            x,y = runs[l1],runs[l2]
            abs(x.m["ddot"][1]-y.m["ddot"][1])<1e-16 || error("different initial separation rates")
            compare_period(comparisons,events,x,y,x.a,x.b;trace)
        end
        if mode=="period"
            ref = runs["local4"]
            if isdir(joinpath(root,"match4"))
                # A same-site reference separates a change of machine
                # from the three perturbations during hand-over.
                ref = force_components(period_data("match4",joinpath(root,"match4"),8.))
                compare_period(comparisons,events,runs["local4"],ref,0.,8.)
            end
            for label in ("wide4","outward4","window4")
                r = force_components(period_data(label,joinpath(root,label),8.))
                compare_period(comparisons,events,ref,r,0.,8.)
            end
        end
    finally
        foreach(close,(stats,work,comparisons,events,trace))
    end
end

abspath(PROGRAM_FILE)==(@__FILE__) && compare_runs(ARGS[1],ARGS[2];mode=get(ARGS,3,"period"))
