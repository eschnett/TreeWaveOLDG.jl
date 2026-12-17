# Run in a clean output directory on the cluster. See CODE.md, Five radial
# periods with local quintic elements. Only the force comparison samples
# each pair on its own coarser grid. Phase follows bin/orbits.jl throughout.
include("m7_period.jl")

const M7H = (4,6,8)
const TFINAL = 96.5
const LOCAL_MOTION = "binary-instantaneous-relative-projected-quintic3.0"
span(r,k) = (r.a+(k-1)*2π/r.meta["Omega_r"],r.a+k*2π/r.meta["Omega_r"])
interp(r,key,t) = lagrange4(r.t,r.m[key],t)
same_past(r,s) = r.a==s.a && r.meta["Omega_r"]==s.meta["Omega_r"] &&
                 abs(r.m["ddot"][1]-s.m["ddot"][1]) < 1.e-16

function series(io,fitio,r)
    (; t,m,ms,pair,meta,flux) = r
    formula = [circular_orbit(ms,pair,x).ddot for x in m["d"]]
    for k in 1:5
        a,b = span(r,k)
        b <= last(t) || break
        rate = mean_over(t,m["ddot"],a,b)
        theory = mean_over(t,formula,a,b)
        loss = (interp(r,"energy",a)-interp(r,"energy",b))/(b-a)
        endpoint = (interp(r,"d",b)-interp(r,"d",a))/(b-a)
        balances = map(R->b+R<=last(flux["t"]) ?
            mean_over(flux["t"],flux["F_r$R"],a+R,b+R)/loss-1 : NaN, RADII)
        isfinite(rate) && isfinite(theory) && loss>0 || error("invalid period")
        if last(t)==TFINAL
            all(isfinite.(balances) .== (k<=4)) || error("unexpected retarded coverage")
        end
        line(io,r.label,r.h,k,a,b,rate,theory,rate/theory-1,endpoint,loss,balances...)
    end
    last(t)==TFINAL || return
    i = searchsortedfirst(t,r.a):length(t)
    fit = eccentricity_fit(t[i],m["d"][i],meta["Omega_r"])
    theory = circular_orbit(ms,pair,fit.trend[1]).ddot
    line(fitio,r.label,r.h,t[first(i)],last(t),fit.e,fit.trend[2],
         fit.trend[2]/theory-1,m["ddot"][1],meta["Omega_r"],m["d"][end],m["phase"][end])
end

# The historical order used the last common d/4 sample in a period.
# Report the exact interpolated endpoint separately as a sensitivity check.
function phase_series(io,trace,sampling,name,runs)
    c = first(runs)
    all(r->same_past(r,c),runs) || error("mixed initial data in $name")
    order(x,y) = !isfinite(y) || iszero(y) ? NaN : order3(1 ./ collect(M7H),x/y)
    function gaps(t)
        p = map(r->interp(r,"phase",t),runs)
        return p[1]-p[2],length(p)==3 ? p[2]-p[3] : NaN
    end
    for k in 1:5
        a,b = span(c,k)
        b <= minimum(last(r.t) for r in runs) || break
        ts = filter(x->a<=x<=b,c.t)
        d = gaps.(ts)
        peaks = map(i->maximum(v->abs(v[i]),d),1:2)
        # The two non-nested grids intersect every 1/64. Check the
        # phase signal on those samples directly, without interpolation.
        for (i,(r,s)) in enumerate(zip(runs,Base.tail(runs)))
            step = gcd(r.h,s.h)
            ir = 1:div(r.h,step):length(r.t)
            is = 1:div(s.h,step):length(s.t)
            j = findall(t->a<=t<=b,r.t[ir])
            r.t[ir[j]]==s.t[is[j]] || error("misaligned common samples")
            δ = r.m["phase"][ir[j]] .- s.m["phase"][is[j]]
            line(sampling,name,r.h,s.h,k,length(j),maximum(abs,δ),peaks[i],δ[end])
        end
        x,y = last(d)
        u,v = gaps(b)
        line(io,name,k,last(ts),peaks...,x,y,order(x,y),b,u,v,order(u,v))
        for (t,(f,g)) in zip(ts,d)
            line(trace,name,k,t,t-c.a,f,g)
        end
    end
end

function check_repeat(io,r,prior)
    x = period_data("prior$(r.h)",joinpath(prior,"local$(r.h)"),44.)
    x.method==r.method && same_past(r,x) && r.t[1:length(x.t)]==x.t ||
        error("one-period control does not match $(r.label)")
    gap(x,y) = maximum(abs,x .- view(y,1:length(x)))
    ks = filter(k->!endswith(k,"seconds") && !endswith(k,"residual"),collect(keys(x.m)))
    diffs = [gap(x.m[k],r.m[k]) for k in ks]
    flux = maximum(gap(x.flux[k],r.flux[k]) for k in keys(x.flux))
    line(io,r.label,length(x.t),length(x.flux["t"]),gap(x.m["phase"],r.m["phase"]),
         gap(x.m["d"],r.m["d"]),maximum(diffs),ks[argmax(diffs)],flux)
end

# Keep full-precision published, same-past historical and new results
# separate. No surrogate for missing historical force records.
function five_periods(root,studies=nothing,prior=nothing;reference_only=false,pair=false)
    stats = table("periods","run hdiv orbit from to d_rate circular relative endpoint_rate loss R4 R6 R8 R12")
    fit = table("eccentricity","run hdiv from to e trend_rate relative_trend initial_rate Omega_r final_d final_phase")
    phase = table("phase","series orbit sample peak46 peak68 last46 last68 order endpoint end46 end68 endpoint_order")
    sampling = table("sampling","series x y orbit common_times peak_phase_common peak_phase_interpolated phase_at_last_common_time")
    trace = table("phase_trace","series orbit t after_release diff46 diff68")
    comparisons = table("differences","x y from to peak_phase endpoint_phase peak_d radial tangential nx ny crossing_r crossing_t")
    events = table("crossings","x y source time particle axis face radial tangential")
    repeat = table("repeat","run samples flux_samples phase d max_observable key flux")
    work = table("work","run from to mechanical_change integrated_work peak_defect peak_force_closure stage_estimator_gap")
    costs = table("costs","run nodes steps flux_rows median_step step_s report_s peak_residual peak_jerk")
    try
        published = map(h->period_data("published$h",joinpath(root,"reference","symmetry-h$h"),TFINAL),M7H)
        matched = map(studies===nothing ? () : M7H) do h
            path = h==8 ? joinpath(studies,"twoldg-f5ec52f","orbits_mpi-orbits-h8","001-3012577") :
                   joinpath(studies,"m7-instant-e9f3e07","analysis","original-h$h")
            period_data("matched$h",path,h==8 ? 52. : TFINAL)
        end
        for (name,runs) in (("published",published),("matched",matched))
            isempty(runs) && continue
            for (h,r) in zip(M7H,runs)
                r.h==h && r.method=="binary" || error("wrong historical file")
                series(stats,fit,r)
            end
            phase_series(phase,trace,sampling,name,runs)
        end
        reference_only && return
        runs = map(pair ? (4,6) : M7H) do h
            label = "local$h"
            path = joinpath(root,"joined",label)
            r = period_data(label,path,TFINAL)
            r.method==LOCAL_MOTION && r.h==h && r.accepted && r.meta["degree_width"]==3 &&
                r.meta["windowR1"]==1.25 && r.meta["windowR2"]==2.5 &&
                r.meta["ell"]==.001 && r.meta["q2"]==.005 && r.a==2π/.4 &&
                r.meta["G"]==published[1].meta["G"] &&
                abs(r.m["ddot"][1]+8.186164610243002e-5)<1.e-16 &&
                (isempty(matched) || same_past(r,matched[1])) ||
                error("unexpected configuration for $path")
            prior===nothing || h==8 || check_repeat(repeat,r,prior)
            series(stats,fit,r)
            m = r.m
            all(key->length(m[key])==length(r.t)-1 && all(isfinite,m[key]),
                ("residual","jerk_residual")) || error("missing stage residuals at $label")
            line(costs,label,r.meta["nodes"],length(r.t)-1,length(r.flux["t"]),
                 median(m["step_seconds"][3:end]),sum(m["step_seconds"][2:end]),
                 sum(m["report_seconds"][2:end]),maximum(m["residual"]),maximum(m["jerk_residual"]))
            s = force_components(merge(r,(; b=last(span(r,5)))))
            work_row(work,s)
            s
        end
        phase_series(phase,trace,sampling,"local",runs)
        # These absolute changes include the past change. Use the new
        # run's boundaries and never put them into the order estimate.
        for (x,y) in zip(runs,published), k in 1:5
            compare_period(comparisons,events,x,y,span(x,k)...)
        end
        for (x,y) in Iterators.flatten((zip(runs,matched),zip(runs,Base.tail(runs))))
            same_past(x,y) || error("different past")
            for k in 1:5
                a,b = span(x,k)
                b<=min(last(x.t),last(y.t)) || break
                compare_period(comparisons,events,x,y,a,b)
            end
        end
    finally
        foreach(close,(stats,fit,phase,trace,sampling,comparisons,events,repeat,work,costs))
    end
end

if abspath(PROGRAM_FILE)==(@__FILE__)
    args = filter(a->a ∉ ("--reference","--pair"),ARGS)
    length(args) in (1,3) || error("usage: m7_five.jl ROOT [STUDIES PRIOR] [--pair] [--reference]")
    five_periods(args...;reference_only="--reference" in ARGS,pair="--pair" in ARGS)
end
