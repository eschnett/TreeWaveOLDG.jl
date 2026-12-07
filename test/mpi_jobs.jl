# The `mpiexec` job of the MPI test (added 2026-11-16), as a helper rather
# than a test: `mpi_tests.jl` includes it. TreeHydro's `test/mpi_jobs.jl`
# is the pattern.
#
# The job runs `mpi_workload.jl` on two ranks in the quick tier and three
# in the others, the first rank (the first two) on several threads and the
# last on one, and is compilation-bound. It starts in `mpi_tests.jl`, a file
# that spawns (`test/test_groups.jl`): the suite runs it in a process of its
# own, beside the groups where the core budget has room for its ranks and
# after them where it has not (`suite_plan`, TreeAMR's TESTING.md). Until
# 2026-12-07 the job started at the top of a one-process suite where the
# machine had twelve threads and 24 GB, and was collected at its end; the
# core budget decides now, not the machine.

using MPI: MPI

const MPI_WORKLOAD = joinpath(@__DIR__, "mpi_workload.jl")

# The ranks of a workload, and the threads of each: two ranks of two threads
# and one in the quick tier, three cores, the default budget; three ranks of
# three, three and one threads in the others.
mpi_ranks(mode) = mode === :quick ? 2 : 3
mpi_threads(mode) = mode === :quick ? (2, 1) : (3, 3, 1)

# Whether the job may run: its ranks must fit the core budget, the test
# process only waiting for them; three cores, the default budget, hold the
# quick tier's job, and the others' oversubscribe them as CI's cells always
# have. `TREEWAVEOLDG_TEST_MPI=1` or `0` decides it by hand — `0` for a
# runner whose memory cannot hold three ranks of about 2 GB (a 7 GB macOS
# runner, CI's scheduled run).
function mpi_runnable()
    choice = get(ENV, "TREEWAVEOLDG_TEST_MPI", "")
    choice == "1" && return true
    choice == "0" && return false
    return core_budget() >= 3
end

# The workload in `mode`, started and not waited for. The command is built
# from `MPI.mpiexec()` with its environment set on it: interpolating
# `mpiexec()` into a larger command drops the library paths it carries
# (TreeAMR's finding). The *active* project, not `test/`: under `Pkg.test`
# the tests run in a sandbox. Two programs (MPMD), so that the last rank,
# which also runs the serial cases, runs on one thread and the others on
# more: the comparison is then across thread counts too. MPICH's launcher
# starts the ranks as local processes (`HYDRA_LAUNCHER=fork`): inside a
# Slurm job it would otherwise try Slurm's, and hang.
#
# The deadline is an hour: the workload took 1650–1700 s on GitHub's Linux
# runners with the binary's case and more than the 1800 s it had on macOS,
# where it was killed (CI on `main`, 2026-11-29 to 2026-12-03).
function launch_mpi_workload(mode; timeout=3600)
    out = mktempdir()
    mpi = MPI.mpiexec()
    project = Base.active_project()
    julia = Base.julia_cmd()
    threads = mpi_threads(mode)
    many, one = length(threads) - 1, last(threads)
    cmd = `$mpi -n $many $julia --threads=$(first(threads)) --project=$project
           $MPI_WORKLOAD $out $mode :
           -n 1 $julia --threads=$one --project=$project $MPI_WORKLOAD $out $mode`
    err = IOBuffer()
    cmd = addenv(setenv(cmd, mpi.env),
                 "HYDRA_LAUNCHER" => get(ENV, "HYDRA_LAUNCHER", "fork"))
    proc = run(pipeline(cmd; stdout=devnull, stderr=err); wait=false)
    atexit(() -> process_running(proc) && kill(proc))
    return (; proc, out, n=length(threads), err, start=time(), timeout)
end

# The job's files of lines, `n0.txt` to `n$n.txt`, with the deadline from
# its start: a rank waiting for a message never sent would otherwise hang
# the suite.
function finish_mpi_workload(job)
    (; proc, out, n, err, start, timeout) = job
    left = max(1.0, timeout - (time() - start))
    if timedwait(() -> process_exited(proc), left) !== :ok
        kill(proc)
        error("the MPI workload did not finish in $timeout s; its stderr:\n" *
              String(take!(err)))
    end
    success(proc) || error("the MPI workload failed; its stderr:\n" *
                           String(take!(err)))
    @info "the MPI workload at $n ranks ran for $(round(Int, time() - start)) s"
    return Dict(k => readlines(joinpath(out, "n$k.txt")) for k in 0:n)
end
