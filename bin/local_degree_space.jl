# Fixed, block-aligned Galerkin subspaces on a common P=5 GLL integration
# grid. The evolved vector stores only the active block's degrees of freedom.
# Temporary fine values assemble the existing OLDG gradient, face exchange,
# source projection, and adjoint particle readout on a common quadrature.
using LinearAlgebra: norm

struct ArcSpace{W,M}
    wave::W
    matrices::M
    high::BitVector
    starts::Vector{Int}
    field::Vector{Float64}
    rate::Vector{Float64}
    scratch1::Array{Float64,4}
    scratch2::Array{Float64,4}
end

function arc_storage(p,mode,hdiv;halfwidth=mode=="wide" ? 2. : 1.)
    mode in ("local","wide","embedded3","all5") || error("unknown space $mode")
    w=p.wave
    fine=w.element
    TW.order(fine)==5 || error("degree-five quadrature is required")
    # E evaluates a low polynomial on the common quadrature grid. R is
    # its Gauss-Lobatto mass-orthogonal left inverse, evaluated at low nodes.
    function maps(degree)
        low=Element(Float64,degree)
        V(element,p)=reduce(vcat, [permutedims(TW.legendre_all(p,x)) for x in element.nodes])
        duals=reduce(vcat,[permutedims(collect(fine.duals[k])) for k in 1:degree+1])
        return V(fine,degree)/V(low,degree), V(low,degree)*duals
    end
    E3,R3=maps(3)
    E2,R2=maps(2)
    # A truncated first source has the momentum's degree, sampled at
    # the field nodes. The field itself can initially have degree three.
    low3=Element(Float64,3)
    R23=reduce(vcat,[permutedims(TW.legendre_all(2,x)) for x in low3.nodes])*
        reduce(vcat,[permutedims(collect(fine.duals[k])) for k in 1:3])
    matrices=(;E3,R3,E2,R2,R23)
    E=w.fs.forest.N÷6
    bounds=TW.frame_domain(w.fs.forest,p.frame)
    centre=map(bound->(bound[1]+bound[2])/2,bounds)
    high=BitVector([mode=="all5" || (mode!="embedded3" &&
         all(k->abs(o[k]+E/(2hdiv)-centre[k])<halfwidth,1:3)) for o in p.sourceball.origins])
    starts=Int[1]
    for hi in high
        push!(starts,last(starts)+E^3*(hi ? 2*6^3 : 4^3+3^3))
    end
    n=TW.fieldlength(p)
    return ArcSpace(w,matrices,high,starts,zeros(n),zeros(n),
                    zeros(6,6,6,length(high)),zeros(6,6,6,length(high)))
end

# Separable interpolation or quadrature projection of a single element.
# Each thread writes the two work cubes belonging to its current block.
function arc_tensor!(dest,src,M,tmp1,tmp2)
    no,ni=size(M)
    @inbounds begin
        for k in 1:ni, j in 1:ni, i in 1:no
            f=0.
            @simd for s in 1:ni
                f+=M[i,s]*src[s,j,k]
            end
            tmp1[i,j,k]=f
        end
        for k in 1:ni, j in 1:no, i in 1:no
            f=0.
            @simd for s in 1:ni
                f+=M[j,s]*tmp1[i,s,k]
            end
            tmp2[i,j,k]=f
        end
        for k in 1:no, j in 1:no, i in 1:no
            f=0.
            @simd for s in 1:ni
                f+=M[k,s]*tmp2[i,j,s]
            end
            dest[i,j,k]=f
        end
    end
    return dest
end

function arc_transform!(sp,packed,full,op::Val{direction}) where {direction}
    E=sp.wave.fs.forest.N÷6
    a=TW.statearray(full,sp.wave.fs)
    highlen=2*(6E)^3
    Threads.@threads for b in eachindex(sp.high)
        first=sp.starts[b]
        if sp.high[b]
            finefirst=1+(b-1)*highlen
            if direction==:expand
                copyto!(full,finefirst,packed,first,highlen)
            else
                copyto!(packed,first,full,finefirst,highlen)
            end
            continue
        end
        tmp1=view(sp.scratch1,:,:,:,b)
        tmp2=view(sp.scratch2,:,:,:,b)
        for var in 1:2
            n=var==1 ? 4 : 3
            offset=first+(var==1 ? 0 : (4E)^3)
            small=reshape(view(packed,offset:offset+(n*E)^3-1),n,n,n,E,E,E)
            large=reshape(view(a,:,:,:,var,b),6,E,6,E,6,E)
            m=sp.matrices
            mat=if direction==:expand
                var==1 ? m.E3 : m.E2
            elseif direction==:initial
                var==1 ? m.R3 : m.R2
            else
                var==1 ? m.R23 : m.R2
            end
            for z in 1:E,y in 1:E,x in 1:E
                lo=view(small,:,:,:,x,y,z)
                hi=view(large,:,x,:,y,:,z)
                if direction==:expand
                    arc_tensor!(hi,lo,mat,tmp1,tmp2)
                else
                    arc_tensor!(lo,hi,mat,tmp1,tmp2)
                end
            end
        end
    end
end

function compress_initial!(sp::ArcSpace,u)
    packed=Vector{Float64}(undef,last(sp.starts)-1)
    arc_transform!(sp,packed,u,Val(:initial))
    return packed
end
function expand_arc!(sp::ArcSpace,packed)
    arc_transform!(sp,packed,sp.field,Val(:expand))
    return sp.field
end
arc_rate_buffer(sp::ArcSpace,du)=sp.rate
compress_arc_rate!(du,sp::ArcSpace,rate)=arc_transform!(sp,du,rate,Val(:rate))
