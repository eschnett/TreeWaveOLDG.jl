# INSPIRAL-PLAN.md's M7, `jobs/orbits.jl`'s layout and data at `d/4`, with
# the past's inspiralling circle prescribed (`--prescribed`): its flux
# through the spheres beside the retarded field's at the same points
# measures the flux's own error, apart from the dynamics. About five
# hours:
#
#     simlaunch submit <study> jobs/orbits_past.jl --site symmetry
bi = "bin/binary.jl --levels=3 --w0=4 --R1=100 --hshell=1 --rx1=200 --rx2=210 --tend=96.5 --every=1 --inspiral"

(name = "orbits_past",
 description = "TreeWaveOLDG M7: the inspiralling past's circle itself at d/4, its flux against the retarded field's",
 pin = true,
 checkpoints = true,
 restart = (to = "--checkpoint", from = "--restart-from", walltime = "--walltime",
            margin = "0:20:00", continue_code = 3),
 site = (symmetry = (time = "24:00:00", queue = "amdq"),
         trillium = (time = "24:00:00",)),
 after = (cmd = raw"for d in $SIMLAUNCH_JOBDIRS; do echo \"== $d\"; tail -n 40 \"$d/output.log\"; done",),
 run = [(label = "past-h4", cmd = "$bi --hdiv=4 --prescribed --flux=flux-past-h4.tsv")])
