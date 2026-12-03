# INSPIRAL-PLAN.md's M7, `jobs/orbits.jl`'s binary at `d/8`, over MPI
# (`bin/binary.jl --mpi`): four ranks, one per node, each on its node's 64
# cores, pinned, as `jobs/binary_mpi.jl` ran M6b's `d/8`. A step takes
# about 7.5 seconds and the run about 50 hours, so three jobs, each
# writing a checkpoint every two hours and before the time limit, the next
# resuming it ("The ball" in `INSPIRAL-PLAN.md`):
#
#     simlaunch submit <study> jobs/orbits_mpi.jl --site symmetry
#     simlaunch resubmit <study> jobs/orbits_mpi.jl --site symmetry   # each next
#
# The first job, on `cn[091-093,102]`, took 24.8 s a step from its first
# step, the second, on `cn[084,091-093]`, 7.8 s (study `twoldg-32406b4`,
# jobs 620372 and 621987); `cn102` is excluded beside the site's `cn112`.
# The second job's `mpiexec` died of a bus error at its time limit, after
# the ranks had written their checkpoint, when `juliaup` replaced the
# `1.14` channel's 1.14.0-beta1, which it ran, by beta2 during the job; the
# run is pinned to beta1, which `d/4` and `d/6` ran on, so that a later
# update of the channel cannot change it within the run. On Trillium each
# rank takes its node's 192 cores, under the MPI recipe's own Julia.
bi = "bin/binary.jl --levels=3 --w0=4 --R1=100 --hshell=1 --rx1=200 --rx2=210 --tend=96.5 --every=1 --inspiral --mpi"

(name = "orbits_mpi",
 description = "TreeWaveOLDG M7: the binary at d/8 over MPI on four nodes, five orbits",
 checkpoints = true,
 restart = (to = "--checkpoint", from = "--restart-from", walltime = "--walltime",
            margin = "0:20:00", continue_code = 3),
 site = (symmetry = (time = "24:00:00", resources = (nodes = 4,), queue = "amdq",
                     sbatch_args = ["--exclude=cn102,cn112"], threads = 64,
                     julia_args = ["--threads=64,0"], julia = "1.14.0-beta1"),
         trillium = (time = "24:00:00", resources = (nodes = 4,), threads = 192,
                     julia_args = ["--threads=192,0"])),
 after = (cmd = raw"for d in $SIMLAUNCH_JOBDIRS; do echo \"== $d\"; tail -n 40 \"$d/output.log\"; done",),
 run = [(label = "orbits-h8", cmd = "$bi --hdiv=8 --flux=flux-orbits-h8.tsv",
         ranks = 4, nodes = 4,
         vars = (JULIA_EXCLUSIVE = "1",))])
