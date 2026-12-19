# Discrete change-of-split identity at fixed physical time on the crossing control.
include(joinpath(@__DIR__, "instantaneous_control.jl"))

function nodal_split_change(wave, w, exact, approx; rate=false)
    function change(x, var)
        X = SVector{3}(x)
        W = w(X)
        iszero(W) && return zero(W)
        d = TW.coefficient_field(exact,X) - TW.coefficient_field(approx,X)
        field = var == 1 ? TW.val(d) : TW.part(d)
        return W*(rate ? TW.part(field) : TW.val(field))
    end
    return TW.initial_state(wave,change)
end

function split_residual(hdiv, amplitude)
    forest,L = box(hdiv,1,4.)
    wave = WaveProblem(forest,Element(Float64,3))
    c = SVector(L/2,L/2,L/2)
    offset = only(control_path(zero(c),amplitude).path(.25)).z[2]
    path = control_path(c+SVector(.031,-offset,.069),amplitude)
    m = ParticleModel(;Q=sqrt(.005),ℓ=.001,M=1.)
    w = Window(c,1.25,2.5;continuity=4)
    proxy = HarmonicProxy(.16)
    ref = InspiralProblem(wave,(m,),w,path)
    for t in (.125,.25)
        state = path.path(t)
        tr = only(state)
        # Outer partial is the momentum definition, inner partial its actual derivative.
        dt = TW.dual_proxy(TW.dual_actual(0.,1.),TW.dual_actual(1.,0.))
        exact = TW.field_coefficients(m,trajectory_at(tr,dt))
        approx = TW.field_coefficients(m,only(TW.mixed_fields(proxy,state)))
        change = nodal_split_change(wave,w,exact,approx)
        change_rate = nodal_split_change(wave,w,exact,approx;rate=true)
        u = zeros(TW.fieldlength(ref)+6)
        TW.set_particle_states!(u,ref,(tr.z,),(tr.v,))
        rf = similar(u)
        inspiral_rhs!(rf,u,ref,t)
        inspiral_stage!(rf,nothing,ref,t)
        copyto!(field_state(u,ref),change)
        for projected in (false,true)
            p = InspiralProblem(wave,(m,),w,Instantaneous(path,proxy;truncate_first=projected))
            du = similar(u)
            inspiral_rhs!(du,u,p,t)
            inspiral_stage!(du,nothing,p,t)
            defect = field_state(du,p) .- field_state(rf,ref) .- change_rate
            phi,pi = TW.grid_moments(p,defect,state,1)
            fphi, fpi = SVector(phi[1],phi[2],phi[3]), -tr.v*pi
            rms(i) = ball_norm(wave,defect,tr.z,.75;vars=i:i)
            println(join(("residual",hdiv,amplitude,t,projected,rms(1),rms(2),
                          norm(fphi),norm(fpi),norm(fphi+fpi)),'\t'))
            flush(stdout)
        end
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && split_residual(parse(Int,option("hdiv","4")),
                                                      parse(Float64,option("amplitude",".08")))
