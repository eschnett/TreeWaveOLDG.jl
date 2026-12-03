# INSPIRAL-PLAN.md's M7, `jobs/orbits.jl`'s binary at `d/6`, on one node.
# About two days, so two or three jobs, each resuming the last one's
# checkpoint:
#
#     simlaunch submit <study> jobs/orbits_h6.jl --site symmetry
#     simlaunch resubmit <study> jobs/orbits_h6.jl --site symmetry   # each next
bi = "bin/binary.jl --levels=3 --w0=4 --R1=100 --hshell=1 --rx1=200 --rx2=210 --tend=96.5 --every=1 --inspiral"

(name = "orbits_h6",
 description = "TreeWaveOLDG M7: the binary at d/6 from a past that already inspirals, five orbits",
 pin = true,
 checkpoints = true,
 restart = (to = "--checkpoint", from = "--restart-from", walltime = "--walltime",
            margin = "0:20:00", continue_code = 3),
 site = (symmetry = (time = "24:00:00", queue = "amdq"),
         trillium = (time = "24:00:00",)),
 after = (cmd = raw"for d in $SIMLAUNCH_JOBDIRS; do echo \"== $d\"; tail -n 40 \"$d/output.log\"; done",),
 run = [(label = "orbits-h6", cmd = "$bi --hdiv=6 --flux=flux-orbits-h6.tsv")])
