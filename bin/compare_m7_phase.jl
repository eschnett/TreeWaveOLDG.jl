# For each completed pair of collect_m7.py products, compare the old and
# new phase on the original five radial-period intervals. Use the same
# unwrapping and four-point interpolation as the inter-mesh comparison.
include(joinpath(@__DIR__, "orbits.jl"))

function phase_shift(directory, hdiv, reference; label="full")
    old = read_rows(reference)
    new = read_rows(joinpath(directory, "instant-h$hdiv.rows"))
    t, phase = new["phase"]
    phase = unwrap(phase)
    told, phiold = old["phase"]
    phiold = unwrap(phiold)
    onset = constant(new, "onset")
    Tr = 2π / constant(new, "Omega_r")
    for k in 1:5
        lo, hi = onset + (k-1)*Tr, onset + k*Tr
        hi > min(t[end], told[end]) && break
        samples = findall(x -> lo <= x <= hi, t)
        diffs = [phase[i] - lagrange4(told, phiold, t[i]) for i in samples]
        endpoint = lagrange4(t, phase, hi) - lagrange4(told, phiold, hi)
        @printf("%s\t%d\t%d\t%.10e\t%.10e\n", label, hdiv, k, maximum(abs,diffs), endpoint)
    end
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    length(ARGS) in (1,2) || error("Usage: compare_m7_phase.jl ANALYSIS_DIR [TRILLIUM_H8_LOG]")
    directory = first(ARGS)
    println("reference\thdiv\torbit\tmax_abs_new_minus_old\tend_new_minus_old")
    for h in (4,6,8)
        phase_shift(directory,h,joinpath(directory,"original-h$h.rows"))
    end
    length(ARGS) == 2 && phase_shift(directory,8,ARGS[2];label="matched-past")
end
