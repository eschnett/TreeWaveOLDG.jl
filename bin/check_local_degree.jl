# Manufactured and structural tests of the compact block transfers and
# both sides of the degree interface. Run on Symmetry.
include(joinpath(@__DIR__,"local_degree_arc.jl"))
include(joinpath(@__DIR__,"local_degree_space.jl"))
using LinearAlgebra: I

function check_space(hdiv)
    centre,path=arc_geometry(1)
    wave=WaveProblem(wave_forest(Float64,Val(3),5,2;roots=4hdiv,L=8.),Element(Float64,5))
    m=ParticleModel(;Q=sqrt(.005),ℓ=.001,M=1.)
    p=InspiralProblem(wave,(m,),Window(centre,1.25,2.5;continuity=4),
                      Instantaneous(path,HarmonicProxy(.16);truncate_first=true))
    sp=arc_storage(p,"local",hdiv)
    M=sp.matrices
    identity_gap=max(norm(M.R2*M.E2-I,Inf),norm(M.R3*M.E3-I,Inf))
    @assert identity_gap<2e-14
    times=arc_samples(3.)
    for offset in (1,2)
        _,motion=arc_geometry(offset)
        for t in times
            tr=only(motion.path(t))
            support=TW.ParticleSupport(m,tr)
            @assert all(be->sp.high[first(be)],TW.support_elements(wave,support))
        end
    end
    # The Laplacian of a global quadratic must equal six through the
    # interface. Exclude the two stencil layers adjacent to the periodic seam.
    quad=initial_state(wave,(x,var)->var==1 ? sum(abs2,x) : 0.)
    y=compress_initial!(sp,quad)
    field=expand_arc!(sp,y)
    qerr=maximum(abs,field-quad)
    wave_rhs!(sp.rate,field,wave,0.)
    dy=similar(y)
    compress_arc_rate!(dy,sp,sp.rate)
    projected=TW.statearray(expand_arc!(sp,dy),wave.fs)
    laperr=0.
    for b in axes(projected,5), node in CartesianIndices(size(projected)[1:3])
        x=TW.node_coordinates(wave.fs,wave.element,b,Tuple(node))
        all(z->2/hdiv<z<8-2/hdiv,x) || continue
        laperr=max(laperr,abs(projected[Tuple(node)...,2,b]-6))
    end
    @assert qerr<2e-12 && laperr<5e-9
    # The highest admissible modes of the fine state survive on enriched
    # blocks and are orthogonal to both spaces on cubic blocks.
    probe=similar(quad)
    a=TW.statearray(probe,wave.fs)
    nodes=wave.element.nodes
    phi=[last(TW.legendre_all(5,x)) for x in nodes]
    pi=[last(TW.legendre_all(4,x)) for x in nodes]
    for b in axes(a,5), idx in CartesianIndices(size(a)[1:3])
        i,j,k=Tuple(idx)
        a[i,j,k,1,b]=phi[mod1(i,6)]
        a[i,j,k,2,b]=pi[mod1(j,6)]
    end
    expanded=TW.statearray(expand_arc!(sp,compress_initial!(sp,probe)),wave.fs)
    mode_error=0.
    for b in axes(a,5)
        expected=sp.high[b] ? 1. : 0.
        mode_error=max(mode_error,maximum(abs,view(expanded,:,:,:,:,b).-expected.*view(a,:,:,:,:,b)))
    end
    @assert mode_error<2.e-14
    # Use independent non-polynomial field and velocity data. For the
    # restricted wave dE/dt = <pi,pi_dot> - <phi_dot,L phi> must vanish.
    data(x,v)=v==1 ? sinpi(x[1]/4+.3)*cospi(x[2]/2)*cospi(x[3]/4) :
                      cospi(x[1]/4)*sinpi(x[2]/2+.13)*cospi(3x[3]/4)
    y=compress_initial!(sp,initial_state(wave,data))
    field=copy(expand_arc!(sp,y))
    wave_rhs!(sp.rate,field,wave,0.)
    raw=TW.statearray(copy(sp.rate),wave.fs)
    TW.truncate_state!(sp.rate,wave)
    compress_arc_rate!(dy,sp,sp.rate)
    rhs=TW.statearray(expand_arc!(sp,dy),wave.fs)
    u=TW.statearray(field,wave.fs)
    change=0.
    scale=0.
    for b in axes(u,5), idx in CartesianIndices(size(u)[1:3])
        i=Tuple(idx)
        weight=prod(wave.element.weights[mod1(k,6)] for k in i)
        a=weight*u[i...,2,b]*rhs[i...,2,b]
        bterm=weight*rhs[i...,1,b]*raw[i...,2,b]
        change+=a-bterm
        scale+=abs(a)+abs(bterm)
    end
    energy_gap=abs(change)/scale
    @assert energy_gap<5e-13
    println(join(("spacecheck",hdiv,count(sp.high),length(sp.high),identity_gap,qerr,laperr,energy_gap,mode_error),'\t'))
end
if abspath(PROGRAM_FILE)==(@__FILE__)
    check_space(parse(Int,option("hdiv","2")))
end
