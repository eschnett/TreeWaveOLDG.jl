# The test files and the tier of each ("Tests" in CODE.md, TreeAMR's
# TESTING.md for the rules). Every test file runs on its own after the helper
# files, so any split of them over processes is a correct one: the weights
# below only balance it. The split itself is the shared module's
# (`suite_plan` in TreeAMR's `test/shared/TreeTests.jl`).

# The helper files every test process includes, in this order: the packages
# every file uses, the dense reference operators, and the field-set and
# state helpers several files share. None of them computes anything when it
# is included.
const TEST_HELPERS = ["helpers/common.jl", "helpers/reference.jl", "helpers/fields.jl"]

# Every test file in the order a single process runs them, each a `testfile`:
# its seconds alone in a process at one thread, the first tier that runs it,
# and whether it starts subprocesses of its own. A file in the quick tier may
# still leave testsets to a later tier (`@tier`, `@tier_each`). A file's
# seconds are those of the running tier, since the tiers weigh the files very
# differently: `seconds(quick, gate)`. The gate's are each file's process in
# the gate's bounds-checked run on a Fir node (job 9038718, 2026-12-07), and
# the MPI run's; the quick ones are the laptop's (an Apple
# M-series, no forced bounds checks, loaded 7–9 by other work), each file's
# time in the quick tier's own run.
seconds(quick, gate) = tier_runs(:gate) ? gate : quick

const TEST_FILES = [testfile("element_tests", seconds(5, 12)),
                    testfile("layout_tests", seconds(9, 18)),
                    testfile("evolution_tests", seconds(25, 47)),
                    testfile("sinewave_tests", seconds(5, 50)),
                    testfile("reflect_tests", seconds(23, 46)),
                    testfile("refined_tests", seconds(28, 75)),
                    testfile("annulus_tests", seconds(18, 38)),
                    testfile("sevenpatch_tests", seconds(40, 201)),
                    testfile("extraction_tests", seconds(51, 68)),
                    testfile("thirteenpatch_tests", seconds(15, 103)),
                    testfile("adaptive_tests", seconds(20, 57)),
                    testfile("unified_tests", seconds(8, 45)),
                    testfile("blast_tests", seconds(4, 17)),
                    testfile("particle_tests", seconds(105, 288)),
                    testfile("predictor_tests", seconds(11, 54)),
                    testfile("transfer_tests", seconds(60, 102)),
                    testfile("inspiral_tests", seconds(41, 295)),
                    testfile("nested_tests", seconds(12, 270)),
                    testfile("ball_inspiral_tests", seconds(24, 289)),
                    testfile("prescribed_tests", seconds(15, 515)),
                    testfile("dynamic_tests", seconds(72, 408)),
                    testfile("diagnostics_tests", seconds(5, 13)),
                    testfile("device_tests", seconds(238, 238), :gate),
                    testfile("mpi_tests", seconds(47, 176); spawns=true)]

# The cores the process running the MPI comparison keeps busy, where it runs
# beside the groups: its ranks' threads, two and one in the quick tier and
# three, three and one in the others (`mpi_jobs.jl`), while the test process
# itself only waits.
const SPAWNING_CORES = tier_runs(:gate) ? 7 : 3

# A group lighter than this is not worth a process of its own, which pays the
# shared compilation again (loading the package and the helpers, and the kernels
# most files evaluate).
const GROUP_SECONDS = 60
