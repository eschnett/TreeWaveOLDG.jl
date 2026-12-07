# What every test file uses: the test framework, the mesh and the package.
# A helper, not a test: every test process includes it first
# (`TEST_HELPERS` in `test_groups.jl`). A test file states its other
# `using`s itself, so that it runs on its own after the helpers.

using Test
using TreeAMR
using TreeWaveOLDG

# The tier of an instance in `D` dimensions (TreeAMR's TESTING.md): the quick
# tier keeps a claim in one dimension, its cheapest, and the gate holds it in
# every one.
dim_tier(D) = D == 1 ? :quick : :gate

# The tier of an instance of order `P`: the quick tier keeps a claim at
# `P = 2`, its cheapest order that has a truncated mode, and the gate at
# every order.
p_tier(P) = P == 2 ? :quick : :gate
