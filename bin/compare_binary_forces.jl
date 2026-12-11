# Compare prescribed M7 controls at common physical times and at a face crossing.
# Pass the rows.tsv files from instantaneous_binary_accuracy.jl together.
using TreeWaveOLDG
using LinearAlgebra: norm, normalize, dot
using Printf
using TreeWaveOLDG: SVector

function read_binary_controls(files, times)
    data = Dict{Tuple{Int,String},Dict{Tuple{Float64,Int},SVector{3,Float64}}}()
    for file in files, line in eachline(file)
        row = split(line, '\t')
        first(row) == "binary_force" || continue
        length(row) == 10 || error("Incomplete force record in $file")
        h, t, k = parse(Int,row[2]), parse(Float64,row[4]), parse(Int,row[5])
        force = SVector{3}(parse.(Float64,row[8:10]))
        all(isfinite, force) || error("Nonfinite force in $file")
        if (t,k) == (.25,1)
            abs(parse(Float64,row[6])) < 2e-13 || error("Body 1 missed the face in $file")
        end
        rows = get!(valtype(data), data, (h,row[3]))
        haskey(rows,(t,k)) && error("Duplicate sample for $(row[3]) at d/$h, t=$t, body $k")
        rows[t,k] = force
    end
    required = Set((t,k) for t in times for k in 1:2)
    all(rows -> Set(keys(rows)) == required, values(data)) || error("Incomplete time or body coverage")
    return data
end

function force_comparison(data, firstkey, secondkey, path, times)
    a,b = data[firstkey],data[secondkey]
    peak = 0.
    crossing = zero(SVector{3,Float64})
    work = 0.
    for (i,t) in enumerate(times)
        s = path(t)
        weight = (i == 1 || i == length(times)) ? 0.5 : 1.0
        for k in 1:2
            diff = b[t,k]-a[t,k]
            peak = max(peak,norm(diff))
            work += weight * dot(s[k].v,diff) * step(times)
            if (t,k) == (.25,1)
                radial = normalize(s[1].z-s[2].z)
                tangent = normalize(s[1].v - dot(s[1].v,radial)*radial)
                crossing = SVector(dot(radial,diff),dot(tangent,diff),diff[3])
            end
        end
    end
    @printf("%d/%s -> %d/%s peak=%.8e crossing_r=%.8e crossing_tan=%.8e crossing_z=%.8e int_v_dF=%.8e\n",
            firstkey..., secondkey..., peak, crossing..., work)
end

function main(files)
    times = 0.0:(1/32):0.5
    data = read_binary_controls(files,times)
    isempty(data) && error("Expected binary_force rows from the prescribed M7 crossing control")
    hs = sort!(unique(first.(keys(data))))
    modes = sort!(unique(last.(keys(data))))
    # Translating the past to the crossing changes neither relative position nor velocity.
    models = ntuple(k -> ParticleModel(; Q=(-1)^(k-1)*sqrt(.005),M=1.,ℓ=.001),2)
    _, motion = newtonian_binary(models,1.,.2;past=30.,ramp=10.,inspiral=true)
    for h in hs, mode in modes
        if mode != "exact" && haskey(data,(h,mode))
            force_comparison(data,(h,"exact"),(h,mode),motion.path,times)
        end
    end
    for (coarse,fine) in zip(hs,Iterators.drop(hs,1)), mode in modes
        if haskey(data,(coarse,mode)) && haskey(data,(fine,mode))
            force_comparison(data,(coarse,mode),(fine,mode),motion.path,times)
        end
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && main(ARGS)
