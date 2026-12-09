# Inherit the original M7 mesh, extraction cadence and restart contract.
m7 = Base.include(@__MODULE__, joinpath(@__DIR__, "orbits.jl"))
run = only(m7.run)
name = "instant_orbits_h4"
cmd = replace(run.cmd, "--flux=flux-orbits-h4.tsv" =>
                       "--instantaneous --flux=flux-instant-orbits-h4.tsv")
merge(m7, (; name, description="M7 instantaneous binary, d/4, five periods",
           run=[merge(run, (; label="instant-orbits-h4", cmd))]))
