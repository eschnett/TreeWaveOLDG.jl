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
# its seconds in a process at one thread, the first tier that runs it, and
# whether it starts subprocesses of its own. A file in the quick tier may
# still leave testsets to a later tier (`@tier`, `@tier_each`). The weights
# only balance the split, and the runs weigh the files very differently:
# `seconds(quick, checked, gate)` are the quick tier's on the laptop (an
# Apple M-series, no forced bounds checks, loaded 7–14 by other work), the
# quick tier's under `--check-bounds=yes` on GitHub's runners, where
# compiling with bounds checks costs some files six times what it does on
# the laptop (pull request #30's first run, 2026-12-07), and the gate tier's
# in the gate's bounds-checked run on a Fir node (job 9038718, 2026-12-07)
# and its MPI run. Each is a file's time in a process that may have compiled
# what it shares with the files before it.
seconds(quick, checked, gate) =
    tier_runs(:gate) ? gate : Base.JLOptions().check_bounds == 1 ? checked : quick

const TEST_FILES = [testfile("element_tests", seconds(5, 12, 12)),
                    testfile("layout_tests", seconds(9, 22, 18)),
                    testfile("evolution_tests", seconds(25, 55, 47)),
                    testfile("sinewave_tests", seconds(5, 48, 50)),
                    testfile("reflect_tests", seconds(23, 12, 46)),
                    testfile("refined_tests", seconds(28, 183, 75)),
                    testfile("annulus_tests", seconds(18, 27, 38)),
                    testfile("sevenpatch_tests", seconds(40, 80, 201)),
                    testfile("extraction_tests", seconds(51, 102, 68)),
                    testfile("thirteenpatch_tests", seconds(15, 107, 103)),
                    testfile("adaptive_tests", seconds(20, 58, 57)),
                    testfile("unified_tests", seconds(8, 50, 45)),
                    testfile("blast_tests", seconds(4, 8, 17)),
                    testfile("particle_tests", seconds(105, 166, 288)),
                    # The closure and exchange checks bring the standalone
                    # bounds-checked file to about 90 s on Trillium.
                    testfile("instantaneous_tests", seconds(45, 90, 90)),
                    testfile("predictor_tests", seconds(11, 15, 54)),
                    testfile("transfer_tests", seconds(60, 218, 102)),
                    testfile("inspiral_tests", seconds(41, 96, 295)),
                    testfile("nested_tests", seconds(12, 43, 270)),
                    testfile("ball_inspiral_tests", seconds(24, 99, 289)),
                    testfile("prescribed_tests", seconds(15, 25, 515)),
                    testfile("dynamic_tests", seconds(72, 152, 408)),
                    testfile("diagnostics_tests", seconds(5, 15, 13)),
                    testfile("device_tests", seconds(238, 238, 238), :gate),
                    testfile("mpi_tests", seconds(47, 87, 176); spawns=true)]

# The cores the process running the MPI comparison keeps busy, where it runs
# beside the groups: its ranks' threads, two and one in the quick tier and
# three, three and one in the others (`mpi_jobs.jl`), while the test process
# itself only waits.
const SPAWNING_CORES = tier_runs(:gate) ? 7 : 3

# A group lighter than this is not worth a process of its own, which pays the
# shared compilation again (loading the package and the helpers, and the kernels
# most files evaluate).
const GROUP_SECONDS = 60
