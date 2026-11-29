# INSPIRAL-PLAN.md's M7, `jobs/orbits.jl`'s binary at `d/8`, over MPI
# (`bin/binary.jl --mpi`): four ranks, one per node, each on its node's 64
# cores, pinned, as `jobs/binary_mpi.jl` ran M6b's `d/8`. A step takes
# about 7.5 seconds and the run about 50 hours, so three jobs, each
# writing a checkpoint every two hours and before the time limit, the next
# resuming it ("The ball" in `INSPIRAL-PLAN.md`):
#
#     simlaunch submit <study> jobs/orbits_mpi.jl --site symmetry
#     simlaunch resubmit <study> jobs/orbits_mpi.jl --site symmetry   # each next
bi = "bin/binary.jl --levels=3 --w0=4 --R1=100 --hshell=1 --rx1=200 --rx2=210 --tend=96.5 --every=1 --inspiral --mpi"

(name = "orbits_mpi",
 description = "TreeWaveOLDG M7: the binary at d/8 over MPI on four nodes, five orbits",
 checkpoints = true,
 restart = (to = "--checkpoint", from = "--restart-from", walltime = "--walltime",
            margin = "0:20:00", continue_code = 3),
 site = (symmetry = (time = "24:00:00", resources = (nodes = 4,), queue = "amdq"),),
 after = (cmd = raw"for d in $SIMLAUNCH_JOBDIRS; do echo \"== $d\"; tail -n 40 \"$d/output.log\"; done",),
 run = [(label = "orbits-h8", cmd = "$bi --hdiv=8 --flux=flux-orbits-h8.tsv",
         ranks = 4, nodes = 4, threads = 64, julia_args = ["--threads=64,0"],
         vars = (JULIA_EXCLUSIVE = "1",))])
