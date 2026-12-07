using Test
using TreeAMR
using TreeWaveOLDG

@info "Running the tests on $(Threads.nthreads()) thread(s)"

# The helper files every test file may use, included before any of them:
# each test file runs on its own after these, in any order. Nothing in
# them computes anything when it is included.
const TEST_HELPERS = ["helpers/reference.jl", "helpers/fields.jl"]
foreach(include, TEST_HELPERS)

const TEST_FILES = ["element_tests.jl", "layout_tests.jl", "evolution_tests.jl",
                    "sinewave_tests.jl", "reflect_tests.jl", "refined_tests.jl",
                    "annulus_tests.jl", "sevenpatch_tests.jl", "extraction_tests.jl",
                    "thirteenpatch_tests.jl", "adaptive_tests.jl", "unified_tests.jl",
                    "blast_tests.jl", "particle_tests.jl", "predictor_tests.jl",
                    "transfer_tests.jl", "inspiral_tests.jl", "nested_tests.jl",
                    "ball_inspiral_tests.jl", "prescribed_tests.jl", "dynamic_tests.jl",
                    "diagnostics_tests.jl", "device_tests.jl", "mpi_tests.jl"]

# With test file names as arguments, those files alone, in this order:
#
#     julia --project=test test/runtests.jl refined_tests.jl annulus_tests.jl
const SELECTED = isempty(ARGS) ? TEST_FILES : ARGS
for name in SELECTED
    name in TEST_FILES || error("$name is not a test file; the files are " *
                                join(TEST_FILES, ", "))
end

# The MPI test's `mpiexec` job, started now where the machine has room for
# it beside the suite, so that its compilation overlaps the files below
# rather than following them; `mpi_tests.jl` collects it, or runs it then
# where it was not started. See `mpi_jobs.jl`.
if "mpi_tests.jl" in SELECTED && length(SELECTED) > 1
    include("mpi_jobs.jl")
    start_mpi_job!()
end

# Test prints a testset's results only when the outermost one ends, so
# without these lines a run is silent from its first file to its summary,
# which at one thread on CI takes most of an hour; with them a slow or
# stuck run shows which file it is in. Each file's name as it starts, with
# the time since the suite began. `TREE_TEST_VERBOSE=1` prints every
# testset's time at the end.
const SUITE_START = time()
function testfile(name)
    @info "$name, at $(round(Int, time() - SUITE_START)) s"
    return include(name)
end

@testset verbose = get(ENV, "TREE_TEST_VERBOSE", "") == "1" "TreeWaveOLDG.jl" begin
    foreach(testfile, SELECTED)
end
