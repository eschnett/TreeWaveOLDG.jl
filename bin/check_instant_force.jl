# Independent directional derivative of the discrete force. Evaluate
# the algebraic equation again on displaced particles and grid vectors.
include(joinpath(@__DIR__,"prescribed.jl"))
const TW = TreeWaveOLDG

function force_check()
    forest,L = box(2,1,4.)
    wave = WaveProblem(forest,Element(Float64,3))
    c = SVector(L/2,L/2,L/2)
    q = sqrt(.005)
    models = (ParticleModel(;Q=q,ℓ=.001,M=1.),ParticleModel(;Q=-q,ℓ=.001,M=1.))
    # At t=0 both finite bodies straddle a face. Their x offsets also
    # place them near the face perpendicular to their acceleration.
    centre = c + SVector(.0003,0.,.079)
    pair,past = newtonian_binary(models,1.,.2;centre,past=30.,ramp=10.,inspiral=true)
    w = Window(c,1.25,2.5;continuity=4)
    wx = Window(c,20.,22.;continuity=4)
    dyn = Dynamic((NoForce(),NoForce()),past;interaction=pair,onset=.5)
    proxy = "--relative-proxy" in ARGS ? RelativeForceProxy() : TW.BinaryProxy(.4^2)
    split = TW.Instantaneous(dyn,proxy; truncate_first="--truncate-first" in ARGS)
    p = InspiralProblem(wave,models,w,split)
    u = dynamic_initial_state(p;retarded=wx)
    du = similar(u)
    jets = past.path(0.)
    J = TW.nominal_state(split.proxy,jets)
    for (name,options) in (("retarded",(;retarded=wx)), ("uniform",(;far=:uniform)))
        old = TW.RemainderData(p,jets,0.;options...)
        new = TW.split_initial_data(split,p,jets,0.;options...)
        points = (jets[1].z+SVector(.00031,.00015,.00018), centre+SVector(.54,.23,.13),
                  c+SVector(1.67,.1,.2), c+SVector(3.,0.,0.))
        for x in points, var in 1:2
            ao = sum(k -> var == 1 ? particle_field(models[k],x,jets[k]) :
                                     particle_rate(models[k],x,jets[k]),1:2)
            an = sum(k -> (var==1 ? TW.val : TW.part)(particle_field(models[k],x,J[k])),1:2)
            residual = (old(x,var)+w(x)*ao)-(new(x,var)+w(x)*an)
            println(join(("initial",name,var,norm(x-jets[1].z),residual),'\t'))
            @assert abs(residual) < 2e-11
        end
    end
    "--initial-only" in ARGS && return
    for t in (.25,.75)
        inspiral_rhs!(du,u,p,t)
        state = dyn.scratch.last.trajs
        function residual(dt)
            moved = TW.displace(state,dt)
            grid = field_state(u,p)+dt*field_state(du,p)
            return reduce(vcat,map(1:2) do k
                moments = TW.grid_moments(p,grid,moved,k)
                TW.instant_equation(p,moved,k,t+dt,past.path(t+dt),moments)
            end)
        end
        err = norm(residual(0.))
        @assert err < 3e-10
        for dt in (1e-4,5e-5,2.5e-5)
            r = norm((residual(dt)-residual(-dt))/(2dt))
            println(join(("force_derivative",t,dt,err,r),'\t'))
            dt == 2.5e-5 && @assert r < 1e-7
        end
    end
end

force_check()
