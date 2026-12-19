# Native cubic ball outside a Cartesian quintic cube. Each interface
# element has one exterior face and either one or four interior faces.
# Only the two OLDG ghost exchanges change. All physical boundaries,
# shell metrics and coarse-fine exchanges away from this cube stay native.
const EB = TreeWaveOLDG

struct FaceNodes{N}
    own::NTuple{N,Int}
    ghost::NTuple{N,Int}
end

struct InteriorTrace
    field::FaceNodes{36}
    normal::FaceNodes{36}
    prolong::Matrix{Float64}
    restrict::Matrix{Float64}
end

struct InterfaceFace
    d::Int
    field::FaceNodes{16}
    normal::FaceNodes{16}
    children::Vector{InteriorTrace}
end

# The normal direction goes out from the element to its ghost.
function trace_nodes(fs,b,e,d,sign,var,::Val{N}) where N
    a,c = filter(!=(d),(1,2,3))
    lin = LinearIndices(fs.work)
    face = ntuple(Val(N*N)) do k
        ij = CartesianIndices((N,N))[k]
        i = ntuple(3) do q
            j = q==d ? (sign==1 ? N : 1) : ij[q==a ? 1 : 2]
            fs.G[q]+N*e[q]+j
        end
        i[d]==fs.G[d]+(sign==1 ? fs.forest.N : 1) ||
            error("degree interface cuts a block")
        lin[i...,var,b]
    end
    return FaceNodes(face, map(i->i+sign*stride(fs.work,d),face))
end

# Evaluate the cubic on the fine face. The reverse map is its adjoint
# for the two physical GLL face norms. It reproduces through degree two
# on the exterior, even if the interface also changes element width.
function face_maps(low,high,r,i,j)
    function one_dim(q)
        xs = [(x+1+2q)/r-1 for x in high.nodes]
        return [prod((x-low.nodes[k])/(low.nodes[l]-low.nodes[k])
                     for k in 1:4 if k!=l) for x in xs,l in 1:4]
    end
    P = kron(one_dim(j),one_dim(i))
    wl = kron(collect(low.weights),collect(low.weights))
    wh = kron(collect(high.weights),collect(high.weights))/r^2
    R = (P' .* wh') ./ wl
    return P,R
end

function interface_faces(po,pi,width,hdiv)
    low,high = po.wave,pi.wave
    faces = InterfaceFace[]
    n = round(Int,2width*hdiv)
    maps = Dict{NTuple{3,Int},Tuple{Matrix{Float64},Matrix{Float64}}}()
    for d in 1:3, sign in (-1,1)
        a,c = filter(!=(d),(1,2,3))
        groups = Dict{Tuple{Int,NTuple{3,Int}},Int}()
        for j in 1:n,i in 1:n
            x = SVector(ntuple(q->q==d ? sign*width :
                                ((q==a ? i : j)-0.5)/hdiv-width,3))
            v = SVector(ntuple(q->q==d ? sign*0.25/hdiv : 0.,3))
            b,e,lo,hi = EB.locate_element(low.fs,Val(4),x+v,po.frame)
            f,g,_,_ = EB.locate_element(high.fs,Val(6),x-v,pi.frame)
            index = get!(groups,(b,e)) do
                push!(faces,InterfaceFace(d,trace_nodes(low.ufs,b,e,d,-sign,1,Val(4)),
                     trace_nodes(low.cartgrad,b,e,d,-sign,d,Val(4)),InteriorTrace[]))
                length(faces)
            end
            r = round(Int,(hi[d]-lo[d])*hdiv)
            r in (1,2) || error("unsupported refinement ratio $r")
            child(q) = floor(Int,(x[q]-lo[q])*hdiv)
            key = (r,child(a),child(c))
            P,R = get!(maps,key) do
                face_maps(low.element,high.element,key...)
            end
            push!(faces[index].children,InteriorTrace(
                trace_nodes(high.ufs,f,g,d,sign,1,Val(6)),
                trace_nodes(high.grads[d],f,g,d,sign,1,Val(6)),P,R))
        end
    end
    sum(f->length(f.children),faces)==6n^2 || error("missing interface faces")
    # Every exterior trace must receive its full area exactly once.
    for f in faces
        defect = sum(ch->ch.restrict*ones(36),f.children) .- 1
        maximum(abs,defect)<5e-14 || error("incomplete exterior face")
    end
    return faces
end

function exchange_degree!(faces,lo,hi,::Val{gradient}) where gradient
    Threads.@threads for k in eachindex(faces)
        @inbounds begin
            f = faces[k]
            out = gradient ? f.normal : f.field
            inner = gradient ? hi[f.d] : hi
            for i in out.ghost
                lo[i] = 0.
            end
            for child in f.children
                into = gradient ? child.normal : child.field
                P,R = child.prolong,child.restrict
                for i in into.ghost
                    inner[i] = 0.
                end
                for l in 1:16
                    y = lo[out.own[l]]
                    z = 0.
                    for m in 1:36
                        inner[into.ghost[m]] += P[m,l]*y
                        z += R[l,m]*inner[into.own[m]]
                    end
                    lo[out.ghost[l]] += z
                end
            end
        end
    end
    return nothing
end

struct EnrichedBall{O,H}
    outer::O
    inner::H
    width::Float64
    faces::Vector{InterfaceFace}
    blocks::Vector{Int}
    low::Vector{Float64}
    rate::Vector{Float64}
    base::Vector{Float64}
    start::Int
    blocksize::Int
end

function enriched_ball(po,width,hdiv,w0)
    width <= w0 || error("enrichment exceeds the finest cube")
    maximum(abs,po.window.centre)+po.window.R₂+1/hdiv < width ||
        error("leave a full element between the source and degree interface")
    E = po.wave.fs.forest.N÷4
    nr = 2width*hdiv/E
    isinteger(nr) || error("enrichment must be block aligned")
    forest = EB.Forest{Float64}(ntuple(_->Int(nr),3); N=6E,periodic=(true,true,true),
                               extents=ntuple(_->(-width,width),3))
    high = WaveProblem(forest,Element(Float64,5))
    pi = InspiralProblem(high,po.models,po.window,po.motion; order=po.order)
    low = po.wave
    faces = interface_faces(po,pi,width,hdiv)
    mask = EB.frame_blocks(low.fs.forest,po.frame)
    N = low.fs.forest.N
    sb = po.sourceball
    blocks = filter(eachindex(mask)) do b
        !mask[b] || any(x->abs(x+N*sb.spacings[b]/2)>width,sb.origins[b])
    end
    length(mask)-length(blocks)==Int(nr)^3 || error("inconsistent active block count")
    n = EB.fieldlength(po)
    return EnrichedBall(po,pi,width,faces,blocks,zeros(n),zeros(n),
                        zeros(EB.fieldlength(pi)),EB.fieldlength(pi)+12,2N^3)
end

# Only active blocks are in the RK state and the checkpoint. Its prefix
# holds the inner remainders and both particle states, as in InspiralProblem.
function transfer_outer!(s,packed,full,::Val{pack}) where pack
    n = s.blocksize
    Threads.@threads for j in eachindex(s.blocks)
        i = s.start+(j-1)*n+1
        b = 1+(s.blocks[j]-1)*n
        if pack
            copyto!(packed,i,full,b,n)
        else
            copyto!(full,b,packed,i,n)
        end
    end
    return full
end

# --cfl is defined on the outer ball. Keep M7's step exactly and check
# the actual inner spacing too. A cap of 2.25 (twice M7's inner CFL)
# leaves a margin below the uniform 3-D RK4 estimate of 5/√3.
function enriched_timestep(s, cfl)
    dt = oldg_timestep(s.outer.wave; cfl)
    inner = dt / oldg_timestep(s.inner.wave; cfl=1)
    0 < inner <= 2.25 * (1 + 8eps(Float64)) || throw(ArgumentError(
        "the quintic cube needs 0 < CFL ≤ 2.25, got $inner for --cfl=$cfl"))
    return dt
end

function enriched_initial(s,retarded)
    u = dynamic_initial_state(s.inner;retarded)
    resize!(u,s.start+s.blocksize*length(s.blocks))
    outer = dynamic_initial_state(s.outer;retarded)
    transfer_outer!(s,u,outer,Val(true))
    return u
end

function scatter_exchange!(w,u,t)
    EB.map_blocks!(EB.scatter_u_kernel!,w.ufs,w.ufs.work,statearray(u,w.fs),
                   w.valD,Val(w.ufs.G))
    EB.exchange!(w.ufs,w.uschedule,w,t,Val(:u))
    EB.radiative_u!(w,w.boundary)
end

function enriched_wave!(s,u,t)
    low,high = s.outer.wave,s.inner.wave
    a = transfer_outer!(s,u,s.low,Val(false))
    b = field_state(u,s.inner)
    scatter_exchange!(low,a,t)
    scatter_exchange!(high,b,t)
    exchange_degree!(s.faces,low.ufs.work,high.ufs.work,Val(false))
    EB.gradient_pass!(low,low.metric,t,statearray(a,low.fs))
    EB.gradient_pass!(high,high.metric,t,statearray(b,high.fs))
    exchange_degree!(s.faces,low.cartgrad.work,map(g->g.work,high.grads),Val(true))
    EB.laplacian_pass!(s.rate,a,low,low.metric)
    EB.laplacian_pass!(s.base,b,high,high.metric)
    return nothing
end

function enriched_rhs!(du,u,s,t)
    p = s.inner
    enriched_wave!(s,u,t)
    truncate_state!(s.rate,s.outer.wave)
    transfer_outer!(s,du,s.rate,Val(true))
    sc = p.motion.motion.scratch
    rates = field_state(du,p)
    state = EB.tally(()->EB.solve_instant!(rates,s.base,p,u,t),sc,:solve)
    EB.set_particle_states!(du,p,map(last,particle_state(u,p)),map(tr->tr.a,state))
    return nothing
end

function enriched_limit!(u,integ,s,t)
    truncate_state!(field_state(u,s.inner),s.inner.wave)
    wave = s.outer.wave
    wave.truncate || return nothing
    N = wave.fs.forest.N
    packed = reshape(view(u, s.start+1:length(u)), N, N, N, 2, length(s.blocks))
    EB.launch_truncation!(EB.CPU(), packed, wave.metric.truncation, wave,
                          N ÷ (EB.order(wave.element)+1), 2, s.blocks)
    return nothing
end

function enriched_integrator(s,u,tend,dt)
    prob = EB.IMEXProblem(enriched_rhs!,nothing,u,(0.,tend),s)
    return EB.init(prob,EB.RK4();dt,stage_limiter=enriched_limit!,step_limiter=enriched_limit!,
                   alias_u0=true,partition=:even)
end

# Some R=4 quadrature points lie inside the enriched cube, even at
# width 3. Keep the original rule and replace their stencils, including
# both the momentum and all three physical field derivatives.
function enriched_flux_writer(s,c)
    w = flux_writer(s.outer,c,nothing)
    w===nothing && return nothing
    ids = findall(x->maximum(abs,x)<s.width,w.ex.points)
    xs = Tuple.(w.ex.points[ids])
    idx,wt,grad,_ = EB.element_stencils(s.inner.wave.fs,xs;gradient=true)
    return (; w...,ids,idx,wt,grad)
end

function write_enriched_flux(w,s,u,t)
    w===nothing && return nothing
    a = transfer_outer!(s,u,s.low,Val(false))
    mom = EB.sphere_values(w.ex,s.outer.wave,a;var=2)
    g = EB.sphere_gradients(w.ex,s.outer.wave,a)
    m = s.inner.wave.fs.forest.N^3
    for (q,j) in enumerate(w.ids)
        mom[j] = sum(k->w.wt[k,q]*u[w.idx[k,q]+m],axes(w.idx,1))
        g[j] = SVector(ntuple(d->sum(k->w.grad[k,q,d]*u[w.idx[k,q]],axes(w.idx,1)),3))
    end
    println(w.io,join((t,sphere_flux(w.ex,mom,g)...),'\t'))
    flush(w.io)
end
