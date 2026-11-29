# INSPIRAL-PLAN.md's M7, the binary's orbits (`bin/binary.jl`): M6b's
# binary, `q² = 0.005` at `v = 0.2` and separation 1, from the retarded
# field of the past that already inspirals (`--inspiral`, "Initial data"
# in `CODE.md`), out to `rx1 = 200` beyond the sphere, the force taking
# over over one orbit with `n₂ = 4`, then five radial periods `2π/Ω_r`,
# over which `bin/orbits.jl` averages, to `t = 96.5`. In
# M8d's ball: three levels at `w0 = 4`, `Lc = 16`, shells of radial width
# 1 to `R1 = 100`, whose under-resolved return reaches the particles at
# about 98 ("The ball" in `INSPIRAL-PLAN.md`). The flux every `1/16`
# through spheres of radius 4, 6, 8 and 12 about the centre. The series
# is `d/4`, `d/6` and `d/8` (`orbits_mpi.jl`); `past-h4` runs the past's
# inspiralling circle itself at `d/4`, from the same data, whose flux the
# retarded field's beside it checks. Each run writes a checkpoint every
# two hours and before the time limit, and a later job resumes it. One
# job per run, and `bin/orbits.jl` compares them with `circular_orbit`:
#
#     simlaunch submit <study> jobs/orbits.jl --site symmetry --run orbits-h4
#     simlaunch resubmit <study> jobs/orbits.jl --site symmetry --run orbits-h4  # if stopped
#
#     julia --project=. bin/orbits.jl 4=ROWS:FLUX 6=ROWS:FLUX 8=ROWS:FLUX
#
# `orbits-h4` takes about 17 hours, `orbits-h6` about two days, so two or
# three jobs, and `past-h4` about five hours (estimates from M6b's steps,
# "The ball" in `INSPIRAL-PLAN.md`).
bi = "bin/binary.jl --levels=3 --w0=4 --R1=100 --hshell=1 --rx1=200 --rx2=210 --tend=96.5 --every=1 --inspiral"

(name = "orbits",
 description = "TreeWaveOLDG M7: the binary from a past that already inspirals, five orbits",
 pin = true,
 checkpoints = true,
 restart = (to = "--checkpoint", from = "--restart-from", walltime = "--walltime",
            margin = "0:20:00", continue_code = 3),
 site = (symmetry = (time = "24:00:00", queue = "amdq"),),
 after = (cmd = raw"for d in $SIMLAUNCH_JOBDIRS; do echo \"== $d\"; tail -n 40 \"$d/output.log\"; done",),
 run = [(label = "orbits-h4", cmd = "$bi --hdiv=4 --flux=flux-orbits-h4.tsv"),
        (label = "orbits-h6", cmd = "$bi --hdiv=6 --flux=flux-orbits-h6.tsv"),
        (label = "past-h4", cmd = "$bi --hdiv=4 --prescribed --flux=flux-past-h4.tsv")])
