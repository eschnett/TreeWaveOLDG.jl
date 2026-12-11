# Compare a local increase of the polynomial degree with uniform-degree
# controls on the curved path, using the finite-body retarded reference.
include(joinpath(@__DIR__, "curved_retarded_force.jl"))
include(joinpath(@__DIR__, "translation_defect_helpers.jl"))
using IMEXRungeKutta: IMEXProblem, init, RK4

function arc_geometry_origin()
    off=only(control_path(SVector(0.,0.,0.),.08).path(.25)).z[2]
    return SVector(.031,-off,.069)
end

function arc_geometry(offset,L=8.)
    centre = SVector(L/2,L/2,L/2)
    shift = (SVector(0.,0.,0.), SVector(.073,-.053,.041))[offset]
    return centre+shift,control_path(centre+shift+arc_geometry_origin(),.08)
end

function arc_root(f,lo,hi)
    fl,fh = f(lo),f(hi)
    iszero(fl) && return lo
    iszero(fh) && return hi
    signbit(fl) != signbit(fh) || error("root not bracketed")
    for _ in 1:52
        mid = (lo+hi)/2
        fm = f(mid)
        iszero(fm) && return mid
        if signbit(fm)==signbit(fl)
            lo=mid
        else
            hi=mid
        end
    end
    return (lo+hi)/2
end

# Split the trajectory at the stationary points of each moving coordinate,
# then locate every face on the resulting monotone intervals.
function arc_crossings(hdiv,offset,stop)
    _,path=arc_geometry(offset)
    times=Float64[]
    scan=range(0.,stop;length=ceil(Int,128stop)+1)
    for d in 1:2
        v(t)=only(path.path(t)).v[d]
        z(t)=only(path.path(t)).z[d]*hdiv
        stationary=Float64[0.]
        for (a,b) in zip(scan,Iterators.drop(scan,1))
            signbit(v(a)) != signbit(v(b)) && push!(stationary,arc_root(v,a,b))
        end
        push!(stationary,stop)
        for (a,b) in zip(stationary,Iterators.drop(stationary,1))
            low,high=minmax(z(a),z(b))
            for plane in ceil(Int,low):floor(Int,high)
                t=arc_root(s->z(s)-plane,a,b)
                0<t<stop && push!(times,round(t;digits=13))
            end
        end
    end
    return sort!(unique!(times))
end

function arc_samples(stop,cadence=64)
    t=collect(0.:1/cadence:stop)
    push!(t,stop)
    for h in (2,4), offset in (1,2), crossing in arc_crossings(h,offset,stop)
        for delta in (-1/128,0.,1/128)
            s=crossing+delta
            0<s<stop && push!(t,s)
        end
    end
    return sort!(unique!(t))
end

# Compact Cauchy data remove the initial jump at the periodic seam.
# Multiply both continuum data before projecting the momentum.
function arc_initial(p,c,path,stop,smooth)
    retarded=Window(c,9.,10.;continuity=4)
    if !smooth
        return collect(field_state(inspiral_initial_state(p;retarded),p))
    end
    cutoff=Window(c,3.75,5.8;continuity=6)
    bounds=TW.frame_domain(p.wave.fs.forest,p.frame)
    all(k->min(c[k]-bounds[k][1],bounds[k][2]-c[k])>cutoff.R₂,1:3) ||
        error("smooth outer data require room for the cutoff")
    # The trajectory is a circle of radius .5 and a harmonic of
    # amplitude .08 about its fixed centre.
    shift=arc_geometry_origin()
    stop+norm(shift)+.5+.08+only(p.models).ℓ < cutoff.R₁ ||
        error("initial taper would enter the physical past cone")
    state=path.path(0.)
    data=TW.split_initial_data(p.motion,p,state,0.;retarded)
    return initial_state(p.wave,(x,var)->cutoff(SVector{3}(x))*data(x,var))
end

function run_arc(mode,hdiv,offset,stop,dtdiv; L=8.,cadence=64,smooth=false,halfwidth=1.)
    c,path=arc_geometry(offset,L)
    degree=mode=="native3" ? 3 : 5
    wave=WaveProblem(wave_forest(Float64,Val(3),degree,2;roots=Int(L*hdiv/2),L),
                     Element(Float64,degree))
    model=ParticleModel(;Q=sqrt(.005),ℓ=.001,M=1.)
    motion=Instantaneous(path,HarmonicProxy(.16);truncate_first=true)
    p=InspiralProblem(wave,(model,),Window(c,1.25,2.5;continuity=4),motion)
    u=arc_initial(p,c,path,stop,smooth)
    base=similar(u)
    if mode in ("native3","uniform5")
        storage=nothing
        partition=TW.state_partition(wave.fs,u)
    else
        storage=arc_storage(p,mode,hdiv;halfwidth)
        u=compress_initial!(storage,u)
        partition=:even
    end
    function rhs!(du,u,_,t)
        field=expand_arc!(storage,u)
        wave_rhs!(base,field,wave,t)
        rate=arc_rate_buffer(storage,du)
        TW.sourced_rates!(rate,base,p,path.path(t))
        compress_arc_rate!(du,storage,rate)
        return nothing
    end
    rule=SupportRule(Float64)
    crossings=arc_crossings(hdiv,offset,stop)
    times=arc_samples(stop,cadence)
    dt=1/(32*hdiv*dtdiv)
    println(join(("layout",mode,hdiv,offset,length(u),length(base),dt,length(crossings),
                  L,cadence,smooth,halfwidth),'\t'))
    integ=nothing
    for (i,t) in enumerate(times)
        if i>1
            prob=IMEXProblem(rhs!,nothing,u,(times[i-1],t),wave)
            integ=init(prob,RK4();dt,alias_u0=true,reuse=integ,partition)
            while integ.nstep<integ.nsteps
                step!(integ)
            end
        end
        state=path.path(t)
        f=grid_force(p,expand_arc!(storage,u),state)+first(TW.instant_analytic_force(p,state,1,rule))
        all(isfinite,f) || error("nonfinite force at $t")
        println(join(("arc",mode,hdiv,offset,t,t in crossings,f...,only(state).v...),'\t'))
        flush(stdout)
    end
end

expand_arc!(::Nothing,u)=u
arc_rate_buffer(::Nothing,du)=du
compress_arc_rate!(du,::Nothing,rate)=du

if abspath(PROGRAM_FILE)==(@__FILE__)
    stop=parse(Float64,option("stop","3"))
    mode=option("mode","native3")
    if mode=="reference"
        cadence=parse(Int,option("cadence","64"))
        times=arc_samples(stop,cadence)
        if "--check-reference" in ARGS
            subset=collect(0.:.25:stop)
            for h in (2,4), offset in (1,2)
                append!(subset,arc_crossings(h,offset,stop))
            end
            times=sort!(unique!(subset))
        end
        chunk=parse(Int,option("chunk","1"))
        stride=parse(Int,option("chunks","1"))
        rule=parse.(Int,split(option("rule","12,16,12"),','))
        curved_reference(rule...;times=32 .* times[chunk:stride:end])
    else
        if !(mode in ("native3","uniform5"))
            include(joinpath(@__DIR__,"local_degree_space.jl"))
        end
        run_arc(mode,parse(Int,option("hdiv","2")),parse(Int,option("offset","1")),
                stop,parse(Int,option("dtdiv","1"));L=parse(Float64,option("box","8")),
                cadence=parse(Int,option("cadence","64")),smooth="--smooth-outer" in ARGS,
                halfwidth=parse(Float64,option("halfwidth",mode=="wide" ? "2" : "1")))
    end
end
