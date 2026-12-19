function translation_data(p, state, rate)
    d = TW.dual_actual(0.,1.)
    s = TW.dual_proxy(d,TW.dual_actual(1.,0.))
    exact = TW.field_coefficients(only(p.models),trajectory_at(only(state),s))
    approx = TW.field_coefficients(only(p.models),only(TW.mixed_fields(p.motion.proxy,state)))
    function data(x,var)
        X = SVector{3}(x)
        # The physical solution is the boosted finite profile and its lab rate.
        G = TW.coefficient_field(exact,X)
        W = p.window(X)
        if !iszero(W)
            G -= W*TW.coefficient_field(approx,X)
        end
        f = var == 1 ? TW.val(G) : TW.part(G)
        return rate ? TW.part(f) : TW.val(f)
    end
    return data
end

translation_reference(p,state,rate) = initial_state(p.wave,translation_data(p,state,rate))

gridvar(u,w,v) = selectdim(TW.statearray(u,w.fs),4,v)
function grid_force(p,u,state)
    phi,pi = TW.grid_moments(p,u,state,1)
    return SVector(phi[1],phi[2],phi[3])-only(state).v*pi
end
