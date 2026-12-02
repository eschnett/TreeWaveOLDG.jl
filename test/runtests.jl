using Test
using TreeAMR
using TreeWaveOLDG

@info "Running the tests on $(Threads.nthreads()) thread(s)"

include("reference.jl")

# The MPI test's `mpiexec` job, started now where the machine has room for
# it beside the suite, so that its compilation overlaps the files below
# rather than following them; `mpi_tests.jl` collects it, or runs it then
# where it was not started. See `mpi_jobs.jl`.
include("mpi_jobs.jl")
start_mpi_job!()

# Test prints a testset's results only when the outermost one ends, so
# without these lines a run is silent from its first file to its summary,
# which at one thread on CI takes most of an hour; with them a slow or
# stuck run shows which file it is in. Each file's name as it starts, with
# the time since the suite began.
const SUITE_START = time()
function testfile(name)
    @info "$name, at $(round(Int, time() - SUITE_START)) s"
    return include(name)
end

@testset "TreeWaveOLDG.jl" begin
    testfile("element_tests.jl")
    testfile("layout_tests.jl")
    testfile("evolution_tests.jl")
    testfile("sinewave_tests.jl")
    testfile("reflect_tests.jl")
    testfile("refined_tests.jl")
    testfile("annulus_tests.jl")
    testfile("sevenpatch_tests.jl")
    testfile("extraction_tests.jl")
    testfile("thirteenpatch_tests.jl")
    testfile("adaptive_tests.jl")
    testfile("unified_tests.jl")
    testfile("blast_tests.jl")
    testfile("particle_tests.jl")
    testfile("predictor_tests.jl")
    testfile("transfer_tests.jl")
    testfile("inspiral_tests.jl")
    testfile("nested_tests.jl")
    testfile("ball_inspiral_tests.jl")
    testfile("prescribed_tests.jl")
    testfile("dynamic_tests.jl")
    testfile("diagnostics_tests.jl")
    testfile("device_tests.jl")
    testfile("mpi_tests.jl")
end
