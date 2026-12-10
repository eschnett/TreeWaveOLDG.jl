# The binary's orbits against the circular orbit's inspiral
# (INSPIRAL-PLAN.md's M7, `jobs/orbits.jl`), in the package environment,
# seconds:
#
#     julia --project=. bin/orbits.jl [--norbits=5] [--fradii=4,6,8,12] \
#         4=ROWS:FLUX 6=ROWS:FLUX 8=ROWS:FLUX
#
# Each argument is a run of `bin/binary.jl`: its `hdiv`, the rows it
# printed (a job's `output.log`) and its `--flux` file. Per run, over the
# orbits after the hand-over, `t ≥ onset`, each a radial period
# `2π/Ω_r` long (`circular_orbit`'s `omega_r` at `t = 0`, the row
# `Omega_r`), so that an eccentric orbit's oscillation averages out:
#
# - `ḋ`: the rows' mean `ddot` over the orbit against the mean of
#   `circular_orbit`'s rate at the rows' `d`, all orders in `v`
#   ("Diagnostics" in `CODE.md`), and the ratio less one;
# - the flux balance: the orbital energy's loss over the orbit, from the
#   rows' `energy`, against the flux through each sphere of `--fradii`
#   averaged over the same orbit shifted by the sphere's radius, the time
#   the radiation takes to reach it, for the orbits the file covers so
#   shifted; and the ratio less one;
# - the eccentricity from `eccentricity_fit` at `Ω_r` over all of them,
#   and its trend's `ḋ` at their start against `circular_orbit`'s.
#
# With three runs or more, the phase's convergence: per orbit the largest
# difference of the unwrapped phase between successive resolutions, each
# run's phase read at the coarsest run's times by four-point Lagrange
# interpolation, and the order `p` for which
# `(h₁ᵖ - h₂ᵖ)/(h₂ᵖ - h₃ᵖ)` is the ratio of successive differences at the
# orbit's end, `h = 1/hdiv`.

using TreeWaveOLDG
using Printf: @printf

function option(name, default)
    for a in ARGS
        startswith(a, "--$name=") && return split(a, "="; limit=2)[2]
    end
    return default
end

# The rows of `bin/binary.jl`'s output: per quantity, its times and
# values; the constants written at `t = 0` once.
function read_rows(file)
    series = Dict{String,Tuple{Vector{Float64},Vector{Float64}}}()
    for line in eachline(file)
        f = split(line, '\t')
        length(f) == 9 || continue
        t = tryparse(Float64, f[7])
        v = tryparse(Float64, f[9])
        (t === nothing || v === nothing) && continue
        ts, vs = get!(() -> (Float64[], Float64[]), series, String(f[8]))
        # A resumed job repeats nothing, but a rerun of a step would.
        if !isempty(ts) && t <= ts[end] && f[8] in ("d", "ddot", "phase", "omega", "energy")
            continue
        end
        push!(ts, t)
        push!(vs, v)
    end
    return series
end

constant(s, name) = s[name][2][1]

function read_flux(file)
    lines = readlines(file)
    cols = split(lines[1], '\t')
    data = [parse.(Float64, split(l, '\t')) for l in lines[2:end] if !isempty(l)]
    return Dict(String(c) => [r[i] for r in data] for (i, c) in enumerate(cols))
end

# The trapezoidal mean of `y(t)` over `[a, b]`, the samples within it.
function mean_over(t, y, a, b)
    i = findall(x -> a - 1e-12 <= x <= b + 1e-12, t)
    length(i) >= 2 || return NaN
    ti, yi = t[i], y[i]
    s = sum((ti[k + 1] - ti[k]) * (yi[k + 1] + yi[k]) / 2 for k in 1:(length(i) - 1))
    return s / (ti[end] - ti[1])
end

# `y` at `x` by Lagrange interpolation through the four samples about it.
function lagrange4(t, y, x)
    j = clamp(searchsortedlast(t, x) - 1, 1, length(t) - 3)
    ts, ys = view(t, j:(j + 3)), view(y, j:(j + 3))
    return sum(ys[k] * prod((x - ts[m]) / (ts[k] - ts[m]) for m in 1:4 if m != k)
               for k in 1:4)
end

function unwrap(φ)
    out = copy(φ)
    for k in 2:length(out)
        δ = out[k] - out[k - 1]
        out[k] -= 2π * round(δ / 2π)
    end
    return out
end

# The order `p` with `(h₁ᵖ - h₂ᵖ)/(h₂ᵖ - h₃ᵖ) = r`, by bisection on
# `0 < p < 20`; `NaN` if there is none there.
function order3(h, r)
    g(p) = (h[1]^p - h[2]^p) / (h[2]^p - h[3]^p) - r
    a, b = 1e-6, 20.0
    sign(g(a)) == sign(g(b)) && return NaN
    for _ in 1:200
        m = (a + b) / 2
        sign(g(m)) == sign(g(a)) ? (a = m) : (b = m)
    end
    return (a + b) / 2
end

function analyse(hdiv, rowsfile, fluxfile, norbits, radii)
    s = read_rows(rowsfile)
    q = sqrt(constant(s, "q2"))
    ms = (ParticleModel(; Q=q, ℓ=1e-3, M=1.0), ParticleModel(; Q=-q, ℓ=1e-3, M=1.0))
    f = NewtonianForce(constant(s, "G"))
    onset = constant(s, "onset")
    Ωr = constant(s, "Omega_r")
    Tr = 2π / Ωr
    t, d = s["d"]
    _, ddot = s["ddot"]
    _, E = s["energy"]
    formula = [circular_orbit(ms, f, x).ddot for x in d]
    fx = fluxfile === nothing ? nothing : read_flux(fluxfile)
    println("hdiv = $hdiv: $(length(t)) rows to t = $(t[end]), Ω_r = $Ωr, onset = $onset")
    @printf("  %5s %8s %8s %13s %13s %10s", "orbit", "from", "to", "ḋ", "formula", "ratio-1")
    for R in radii
        @printf(" %10s", "F$(Int(R))/E-1")
    end
    println()
    for k in 1:norbits
        a, b = onset + (k - 1) * Tr, onset + k * Tr
        b > t[end] && break
        m = mean_over(t, ddot, a, b)
        mf = mean_over(t, formula, a, b)
        @printf("  %5d %8.3f %8.3f %13.6e %13.6e %10.2e", k, a, b, m, mf, m / mf - 1)
        loss = -(lagrange4(t, E, b) - lagrange4(t, E, a)) / (b - a)
        for R in radii
            key = "F_r$(Int(R))"
            if fx === nothing || !haskey(fx, key) || b + R > fx["t"][end]
                @printf(" %10s", "-")
            else
                F = mean_over(fx["t"], fx[key], a + R, b + R)
                @printf(" %10.2e", F / loss - 1)
            end
        end
        println()
    end
    i = findall(x -> x >= onset, t)
    fit = eccentricity_fit(t[i], d[i], Ωr)
    od = circular_orbit(ms, f, fit.trend[1])
    @printf("  eccentricity %.3e; the trend's ḋ at t = %.3f %.6e against %.6e, ratio-1 %.2e\n",
            fit.e, t[i[1]], fit.trend[2], od.ddot, fit.trend[2] / od.ddot - 1)
    return (; hdiv, t, phase=unwrap(s["phase"][2]), onset, Tr)
end

function main()
    norbits = parse(Int, option("norbits", "5"))
    radii = [parse(Float64, strip(r)) for r in split(option("fradii", "4,6,8,12"), ",")]
    runs = []
    for a in ARGS
        startswith(a, "--") && continue
        h, files = split(a, "="; limit=2)
        parts = split(files, ":")
        push!(runs, analyse(parse(Int, h), parts[1], length(parts) > 1 ? parts[2] : nothing,
                            norbits, radii))
    end
    length(runs) >= 3 || return nothing
    sort!(runs; by=r -> r.hdiv)
    println("phase convergence, h = 1/hdiv: ", join((r.hdiv for r in runs), ", "))
    c = runs[1]
    @printf("  %5s %12s %12s %8s\n", "orbit", "|φ₁ - φ₂|", "|φ₂ - φ₃|", "order")
    h = [1 / r.hdiv for r in runs[1:3]]
    for k in 1:norbits
        a, b = c.onset + (k - 1) * c.Tr, c.onset + k * c.Tr
        tend = minimum(r.t[end] for r in runs)
        b > tend && break
        ts = filter(x -> a <= x <= b, c.t)
        φ = [[lagrange4(r.t, r.phase, x) for x in ts] for r in runs[1:3]]
        δ1, δ2 = φ[1] .- φ[2], φ[2] .- φ[3]
        @printf("  %5d %12.3e %12.3e %8.2f\n", k, maximum(abs, δ1), maximum(abs, δ2),
                order3(h, δ1[end] / δ2[end]))
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
