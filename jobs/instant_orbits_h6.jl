# Inherit the original M7 mesh, extraction cadence and restart contract.
m7 = Base.include(@__MODULE__, joinpath(@__DIR__, "orbits_h6.jl"))
run = only(m7.run)
name = "instant_orbits_h6"
cmd = replace(run.cmd, "--flux=flux-orbits-h6.tsv" =>
                       "--instantaneous --flux=flux-instant-orbits-h6.tsv")
merge(m7, (; name, description="M7 instantaneous binary, d/6, five periods",
           run=[merge(run, (; label="instant-orbits-h6", cmd))]))
