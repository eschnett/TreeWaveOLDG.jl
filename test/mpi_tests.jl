# Rank-count independence (added 2026-11-16, on TreeAMR's M7).
#
# The claim extends the thread one: a run distributed over MPI is the
# serial run, its state, its step, every maximum, the particles' forces
# and a reconstructed value bit for bit at any rank count and thread
# count, and its sums (energies, L2 norms) agree to roundoff, exactly at
# one rank. TreeAMR makes the exchange, the regrid and its own reductions
# so; what can break it here is this package's, and each failure mode is
# one a serial suite cannot see:
#
#   * a number combined on the host from per-block values, the time
#     step's speeds or the radiative sphere's boundary energy, that is a
#     rank's own: the ranks then take different steps and hang in the
#     next exchange;
#   * a global leaf index from `locate_point` read as a local block: the
#     particles' supports, their neighbours, the faces of the source's
#     averaging and a reconstructed point then read another block, or
#     past the array;
#   * a face the source's averaging shares between two ranks, left
#     unaveraged on both;
#   * a refusal found in one rank's blocks alone, which leaves the others
#     waiting;
#   * a rank with no blocks, on which a reduction or a launch reads a
#     block that is not there;
#   * a sphere's point read in another rank's block, or not gathered;
#   * a dynamic particle's solve whose course differs between ranks: a
#     rank that takes another Newton step calls the pairing's collectives
#     a different number of times, and the run hangs.
#
# The quick tier runs the claim at its cheapest (added 2026-12-07): the
# line, the refined reflecting box and the adaptive blast at one and two
# ranks, which reach an empty rank, the exchange and the regrid's
# repartition, and compile no particle. The gate tier runs every case but
# the binary at one, two and three ranks, and the full tier the binary too;
# each replaces the quick tier's testset rather than repeating it. In the
# gate the test runs once, in its own run under the site's MPI
# (`jobs/gate.toml`).

include("mpi_jobs.jl")

# The numbers in a line, and the line with each of them replaced by `#`,
# so that two lines of sums are the same line exactly when their skeletons
# are equal and their numbers agree.
const MPI_NUMBER = r"[-+]?(?:\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|\d+|NaN|Inf)"

mpi_skeleton(line) = replace(line, MPI_NUMBER => "#")
mpi_numbers(line) = [parse(Float64, m.match) for m in eachmatch(MPI_NUMBER, line)]

# Roundoff: the sums are energies and norms of order one to a hundred, and
# a partition reassociates each once per rank boundary.
mpi_agree(a, b) = isapprox(a, b; rtol=1e-12, atol=1e-14)

# The comparison itself, on the files' lines: `files[0]` the serial run's,
# `files[n]` the run's at `n` ranks.
function mpi_compare(files, mode)
    serial = files[0]
    # Every case reached its end, and the adaptive run regridded: two lines
    # a field case, four a particle's, one the binary's, and a line of
    # seconds each.
    @test length(serial) == (mode === :quick ? 9 : mode === :gate ? 25 : 27)
    @test !occursin("regrids=0", only(filter(startswith("adaptive "), serial)))
    if mode !== :quick
        # At three ranks the particles' source is averaged across faces
        # that two ranks share, which is what the case is for.
        for tag in ("nested", "ballparticle")
            line(n) = only(filter(startswith("# $tag remote="), files[n]))
            @test line(0) == "# $tag remote=0"
            @test parse(Int, split(line(3), '=')[end]) > 0
        end
    end

    for n in 1:mpi_ranks(mode)
        lines = files[n]
        @test length(lines) == length(serial)
        for (a, b) in zip(serial, lines)
            startswith(a, "#") && (@test startswith(b, "#"); continue)
            if startswith(a, "~")
                ok = mpi_skeleton(a) == mpi_skeleton(b) &&
                     all(map(mpi_agree, mpi_numbers(a), mpi_numbers(b)))
                # At one rank nothing is reassociated.
                n == 1 && (ok &= a == b)
            else
                ok = a == b
            end
            @test ok
            ok || @info "a line differs at $n rank(s)" serial = a distributed = b
        end
    end
    # What each case cost at the most ranks, its compilation included, for
    # moving a case between the tiers.
    n = mpi_ranks(mode)
    @info "the MPI workload's cases at $n ranks:\n" *
          join(filter(startswith("# seconds "), files[n]), "\n")
    return nothing
end

# The workload in `mode`, or a skipped test where its ranks do not fit the
# core budget.
function mpi_testset_body(mode)
    if mpi_runnable()
        mpi_compare(finish_mpi_workload(launch_mpi_workload(mode)), mode)
    else
        @info "the MPI workload is skipped: it asks for three cores, and the core " *
              "budget is $(core_budget()) (TREEWAVEOLDG_TEST_MPI=1 runs it anyway)"
        @test_skip "a distributed run is the serial run"
    end
    return nothing
end

tier_runs(:gate) ||
    @testset "A distributed run is the serial run, at one and two ranks" begin
        mpi_testset_body(:quick)
    end

@tier :gate @testset "A distributed run is the serial run, at every rank and thread count" begin
    mpi_testset_body(tier_runs(:full) ? :full : :gate)
end
