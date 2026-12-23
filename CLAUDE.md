# Working notes for Claude in TreeWaveOLDG.jl

Read `CODE.md` first: it is the design document and says why things
are the way they are. This file is only about mechanics.

**Contents**

- [Where things go](#where-things-go)
- [What this package is](#what-this-package-is)
- [Commands](#commands)
- [Sharp edges](#sharp-edges)
- [Conventions](#conventions)
- [Repository facts](#repository-facts)

## Where things go

| file | for | holds |
|---|---|---|
| `README.md` | users | what the package does, installation, an example, the status, a pointer to `CODE.md` |
| `CLAUDE.md` | agents; loaded into every session, so kept short | what to read, commands, sharp edges as short rules pointing at `CODE.md`, repository facts |
| `CODE.md` | anyone changing the code | the current design and its reasons, the tests, current measurements, limitations, extensions, in the present tense, with **(open)** or **(proposed)** on what is not settled |
| `HISTORY.md` | anyone asking how it got here | who decided what and when, alternatives dropped, superseded measurements, by topic in `CODE.md`'s order |
| `INSPIRAL.md` | anyone building the inspiral | the design proposal for two inspiralling scalar particles; frozen, not edited |
| `INSPIRAL-PROMPT.md` | anyone asking what `INSPIRAL.md` answers | the task it was written for; frozen, not edited |
| `INSPIRAL-PLAN.md` | anyone building the inspiral | concrete planned work, milestone by milestone, with how one knows each is done; a status line per milestone, and for a finished one only a line saying where its results went |
| `PLAN.md` | anyone improving the package outside the inspiral | proposed work with what it would save, measured where it says so, and how one knows each is done |

To amend the documents, fix `CODE.md` to describe the current state and
record in `HISTORY.md` what changed, when and why. When a milestone of
`INSPIRAL-PLAN.md` is finished, keep its number and replace its text by
one line saying where its results went, and move the text to
`HISTORY.md` ("What the plan said of its finished milestones"). Where
the inspiral code departs from `INSPIRAL.md` or settles one of its open
items, that goes into `CODE.md` and `HISTORY.md` too, never into
`INSPIRAL.md`. Keep
each file's table of contents current (`##` and `###` in `CODE.md`,
`INSPIRAL-PLAN.md` and `HISTORY.md`, `##` in `README.md`, `PLAN.md` and
here), and
update every reference to a heading you rename, in code comments and
docstrings too.

## What this package is

TreeWave with the finite-difference stencil replaced by the OLDG one
(arXiv:1604.00075), on uniform or static refined forests through
TreeAMR's element centering. TreeAMR is the mesh; anything about trees,
ghosts, coarse-fine operators or interpolation belongs upstream ("Scope
and non-goals").

## Commands

The suite has the three tiers of TreeAMR's
[`TESTING.md`](https://github.com/eschnett/TreeAMR.jl/blob/main/TESTING.md),
chosen by **`TREEWAVEOLDG_TEST_TIER`** (`quick`, the default, `gate`,
`full`); its files, their tiers and their seconds are
`test/test_groups.jl`, and the runner is TreeAMR's shared `TreeTests`
(`CODE.md`, "Tests"). The local run, before a pull request is opened — the
quick tier on a budget of three cores (`TREE_TEST_CORES`), in three
processes and then the MPI test, under the machine-wide test lock, about
four and a half minutes (4m35 at a load of 10–14); then the device half on
Metal, below, about two minutes:

```bash
JULIA_NUM_PRECOMPILE_TASKS=3 julia --project=. -e 'using Pkg; Pkg.test()'
```

The same from `test/`'s own environment, which is how one file runs alone
after the helpers (`test/helpers/`), whatever its tier, and how a tier or a
split is chosen: `--plain` is the files without the MPI test,
`--subprocesses` the MPI test alone, `--shard=k/n` the `k`-th of `n` shares
of the plain files, and `TREE_TEST_VERBOSE=1` prints every testset's time.
The kernels are `@inbounds`, so after touching a kernel or the layout run
the files that cover it with `--check-bounds=yes` too:

```bash
julia --project=test --check-bounds=yes test/runtests.jl refined_tests annulus_tests
```

```bash
TREEWAVEOLDG_TEST_TIER=gate julia --project=test test/runtests.jl
```

Runs on a cluster go through SimLaunch's job specs in `jobs/` (its
`CONVERTING.md` and `SPEC.md` in `~/src/jl/SimLaunch`): a snapshot of
the checkout, prepared once per site, then one job per spec.

**The gate** is the gate tier on one 192-core Alliance node, three runs
side by side (`jobs/gate.toml`: bounds-checked at one thread, four threads,
and the MPI test under the site's MPI), and the device tests on one GPU in
`Float64` and `Float32` (`jobs/gate-gpu.toml`), on a pull request's head
commit before it is merged. `ci/gate.sh` is TreeAMR's script: `submit`
snapshots the commit and submits both, `collect --post <sha>` sets the
commit's status `gate`. Submitting is a cluster test job; posting is
public — ask Erik each time, as for a push. Not on Trillium for now: from
TreeAMR 0.4 PoCL offers no CPU device on its compute nodes, likely since
`/home`, which holds PoCL's `~/.cache/pocl`, is read-only there:

```bash
ci/gate.sh submit --site nibi --gpu-site symmetry
```

```bash
ci/gate.sh collect --site nibi --gpu-site symmetry --post <sha>
```

**The full run** is `jobs/full.toml`, the full tier bounds-checked, at four
threads and the MPI test with the binary, side by side on one node
(Symmetry, or Trillium once PoCL runs there, as for the gate), before a
milestone's pull request is merged or a
release that breaks the API (its header has the commands). It replaces
`jobs/suite.toml`, the whole suite three ways before every pull request.

**The MPI test** is the one file that starts subprocesses (`spawns = true`
in `test/test_groups.jl`): the suite runs it in a process of its own,
beside the groups where the budget is at least twice `SPAWNING_CORES` and
after them where it is not (on three cores, after). `mpi_tests.jl` starts
`mpi_workload.jl` under `MPI.mpiexec()`: in the quick tier on two ranks of
two threads and one, the line, the refined box and the adaptive blast; in
the gate tier on three ranks of three, three and one threads, every case
but the binary; in the full tier the binary too ("Running distributed").
It is skipped where the budget is under three cores;
`TREEWAVEOLDG_TEST_MPI=1` or `0` decides it by hand, and CI's macOS cells
pass `0`. Alone:

```bash
julia --project=test test/runtests.jl mpi_tests
```

The viewer, in its own environment (CairoMakie is not a package
dependency), about 20 seconds; it writes `bin/output/blast_2d.png`, and
with `--adaptive` the adaptive run's `blast_2d_adaptive.png`, block
faces coloured by level:

```bash
julia --project=bin bin/visualize2d.jl
julia --project=bin bin/visualize2d.jl --adaptive
```

The annulus's viewer, in the same environment, about half a minute on
four threads; it writes `bin/output/annulus_2d.png`, a pulse crossing the
glued faces and the rotating mode's error ("The viewer"):

```bash
julia --project=bin -t 4,0 bin/visualize_annulus.jl
```

The benchmark, in the package environment; on Symmetry
`jobs/benchmark.toml` runs it at 1–64 threads ("Threads on Symmetry" in
`CODE.md`):

```bash
julia --project=. -t 4,0 bin/benchmark.jl --scan=4:8
```

The same on the thirteen-patch ball, by default the benchmark ball of
`1.9·10⁷` nodes, about a minute on four threads (5 GB);
`jobs/ball_benchmark.toml` runs it at 1–64 threads beside the flat box:

```bash
julia --project=. -t 4,0 bin/ball_benchmark.jl
```

On a GPU ("On a device"): the device tests and both benchmarks take
`TREEWAVEOLDG_TEST_BACKEND=metal` or `--backend=metal --type=f32` (the
laptop's GPU has no `Float64`), in an environment of your own that
`Pkg.develop`s the checkout and adds Metal, TreeAMR, StaticArrays,
ForwardDiff and IMEXRungeKutta, since no device package is a dependency;
about two minutes. The device tests on Metal are the local run's second half,
after `Pkg.test()`. `device_tests.jl` runs on its own, without the
runner and its helpers, so that the GPU jobs can run it as it is;
`TREEWAVEOLDG_TEST_T=Float64` or `Float32` keeps one type. The gate runs
it on CUDA (`jobs/gate-gpu.toml`); on Symmetry `jobs/gpu.toml` runs it on
one H200 beside the benchmarks, and `bin/far_rule.jl`, the far rule of the
source projection on the device. `bin/nested_ball.jl`,
`bin/prescribed.jl` and `bin/uniform_motion.jl` take `--backend=cuda`
too, the particle drivers in `Float64` only, so not on Metal;
`jobs/gpu_pulses.jl` and `jobs/gpu_scans.jl` run M8's scans with them
on an H200:

```bash
TREEWAVEOLDG_TEST_BACKEND=metal julia --project=<env> -t 3,0 test/device_tests.jl
julia --project=<env> -t 4,0 bin/ball_benchmark.jl --backend=metal --type=f32 --scan=2:1:4
```

On Symmetry `jobs/distributed_gpu.toml` runs the CUDA device tests and
one problem on two H200s over MPI against one (`bin/distributed_gpu.jl`,
which also takes `--backend=metal` under `mpiexec` on the laptop).

The transfer's cost on the first run's source ("The transfer's cost"),
a few minutes on four threads:

```bash
julia --project=. -t 4,0 bin/projection.jl --hdiv=8
```

A particle in uniform motion against its exact remainder ("Uniform
motion"), in the package environment; its series, clean-time runs and
costs run on Symmetry, `jobs/uniform_motion.jl`:

```bash
julia --project=. -t 4,0 bin/uniform_motion.jl --hdiv=4 --tend=0.125 --cost
```

The same on nested boxes, and outgoing waves through them, the field
alone ("Nested boxes"), in the package environment; on Symmetry
`jobs/nested_motion.jl` and `nested_waves.jl`. The smallest runs take
under half a minute on four threads:

```bash
julia --project=. -t 4,0 bin/uniform_motion.jl --hdiv=4 --levels=2 --tend=0.0625
julia --project=. -t 4,0 bin/nested_waves.jl --levels=2 --w0=2 --hdiv=4 --lambda=4 --tend=1
```

The same pulse, and its dipole, through the uniform seven-patch ball's
radiative sphere ("The radiative sphere"), in the package environment;
on Symmetry `jobs/sphere_waves.jl`. The run below takes about two and a
half minutes on four threads, half of it `WaveProblem`'s serial setup;
the plan's ball at `R₁ = 50` takes 12 hours on 64:

```bash
julia --project=. -t 4,0 bin/sphere_waves.jl --R1=12 --Lc=4 --n=4 --m=2 --E=4 --lambda=8 --tend=4
```

A particle on a prescribed path, the slow circle or hyperbolic motion
("Prescribed paths"), in the package environment; on Symmetry
`jobs/prescribed.jl`. The smallest runs, on three levels at `hₑ = 1/2`,
take about half a minute on four threads; `--reading` reads the exact
remainder's force without evolving it:

```bash
julia --project=. -t 4,0 bin/prescribed.jl --path=hyperbolic --hdiv=2 --levels=3 --tend=0.25
julia --project=. -t 4,0 bin/prescribed.jl --path=circle --data=retarded --rx1=10 --rx2=14 --hdiv=2 --levels=3 --tend=0.25
julia --project=. -t 4,0 bin/prescribed.jl --path=circle --data=retarded --levels=1 --hdiv=4 --rx1=3 --rx2=3.75 --reading
```

`--waves=FILE` writes the field's modes on spheres beside the retarded
field's; `bin/waveforms.jl` compares a series of them, given as
`HDIV=FILE`, in seconds ("Waveforms"), and `--past` and `--depart` give
the circle an assumed past and a departure ("Assumed pasts"):

```bash
julia --project=. -t 4,0 bin/waveforms.jl 4=waves-h4.tsv 6=waves-h6.tsv 8=waves-h8.tsv
```

Both particle drivers take `--ball`: the outermost nested cube becomes
the seven-patch ball's cube, with shells to a Sommerfeld sphere at
`--R1` ("Particles in the ball"). With `R1 = 3Lc` the ball keeps the
boxes' step and gives their numbers to rounding. On Symmetry
`jobs/ball_motion.jl` runs the particle in uniform motion and at rest in
the ball. The run below takes about a minute on four threads:

```bash
julia --project=. -t 4,0 bin/prescribed.jl --path=hyperbolic --hdiv=2 --levels=3 --tend=0.25 --ball --R1=48
```

A particle that moves under its forces ("The equations of motion"),
held on M4's circle by a spring, from the circle's retarded field, in
the package environment; `--prescribed` runs the circle on the same grid.
On Symmetry `jobs/dynamic.jl` runs M6a's `d/4`, and
`jobs/dynamic_series.jl` the rest of its series, a job per run. The run
below takes about three minutes on four threads:

```bash
julia --project=. -t 4,0 bin/dynamic.jl --hdiv=2 --levels=3 --tend=0.125 --rx1=10 --rx2=14 --onset=0.5 --v=0.2
```

The binary of the first run in the ball under its forces ("Initial
data", "Diagnostics"), from the retarded field of its assumed past, every
step its orbit, forces, jets and solve; `--prescribed` runs the past's
circle. On Symmetry `jobs/binary.jl` runs M6b's `d/4`, `d/4` at half the
step, `d/6` and the circle, a run each, 10 to 12 hours per binary run on
64 threads and an hour and a half for the circle, and
`jobs/binary_smoke.toml` the run below, about six minutes on 64 threads:

```bash
julia --project=. -t 4,0 bin/binary.jl --hdiv=2 --levels=1 --w0=4 --R1=8 --rx1=10 --rx2=12 --tend=0.25
```

With `--mpi` it runs over MPI under `mpiexec`, bit for bit the serial
run, and with `--checkpoint=DIR` and `--restart-from=DIR` from
checkpoints ("Initial data"); `jobs/binary_mpi.jl` runs `d/8` on four
Symmetry nodes, one rank per node, about 13 hours. Give each rank a
node's cores: every rank repeats the jets' solve on its own threads.
`jobs/binary_mpi_check.toml` and `jobs/binary_restart.toml` check both
against the serial, uninterrupted run, under an hour each.

The binary's breathing instability at large charge ("The breathing
instability"): `bin/binary.jl --q2` and `bin/dynamic.jl --q2 --ell` set
the charge, `jobs/instability.jl` scans it on Symmetry, and
`bin/breathing_loop.jl`, the loop without a grid, gives the growing
modes in seconds:

```bash
julia --project=. -t 4,0 bin/breathing_loop.jl --q2=0.2 --split
```

Which `ä` a closure's forces should read ("Which `ä` the forces should
read"): `bin/addot_mismatch.jl` runs the binary's prescribed circle
twice side by side, one source with a misstated `ä`; on Symmetry
`jobs/addot_mismatch.jl`, 16 minutes a run at `d/2`. The run below
takes about two minutes on four threads:

```bash
julia --project=. -t 4,0 bin/addot_mismatch.jl --hdiv=2 --levels=2 --tend=0.25 --fevery=4
```

The flux through spheres ("Diagnostics"): `bin/prescribed.jl --flux=FILE`
writes it beside the retarded field's, and `bin/flux.jl` gives the
retarded flux against the dipole power at several speeds (seconds), or
with `HDIV=FILE` pairs the grid's mean over whole orbits, its error and
order. On Symmetry `jobs/flux.jl` runs M6b's `d/4`, `d/6` and `d/8` on an
H200, about two hours for the three:

```bash
julia --project=. -t 4,0 bin/flux.jl
julia --project=. bin/flux.jl --v=0.2 4=flux-h4.tsv 6=flux-h6.tsv 8=flux-h8.tsv
```

A few of the suite's files in the full tier, on four threads and with
`--check-bounds=yes` side by side, go to Symmetry through
`jobs/tests_by_part.jl`, whose `parts` name them (`test/runtests.jl`
with the files named); a new part is a new snapshot.

M7's orbits: `bin/binary.jl --inspiral` from the past that already
inspirals ("Initial data"), on Symmetry `jobs/orbits.jl` (`d/4`),
`orbits_h6.jl` (`d/6`), `orbits_past.jl` (the past's circle) and
`orbits_mpi.jl` (`d/8` on four nodes), a spec per run, since SimLaunch
keeps one job at a time per spec with checkpoints; `bin/orbits.jl` compares them with
`circular_orbit`'s rate, the flux and each other, in seconds:

```bash
julia --project=. bin/orbits.jl 4=ROWS:FLUX 6=ROWS:FLUX 8=ROWS:FLUX
```

The movie of two charges on a circle ("The movie"): `bin/orbit_movie.jl`
writes frames of the field in the orbit's plane, `bin/orbit_exact.jl`
the exact field's frames for the same options (about a second per frame
of the default grids), and `bin/visualize_orbit.jl`, in the viewers'
environment, the images and the `.mp4` into `bin/output/`. The full run
goes to an H200 (the run `movie-h4` of `jobs/gpu_scans.jl`). The small
run below takes
about half an hour on four threads:

```bash
julia --project=. -t 4,0 bin/orbit_movie.jl --plane=DIR --levels=2 --hdiv=2 --R1=16 --tend=2 --grids=16:128,8:128 --waves=FILE --wradii=6,10,14
julia --project=. -t 4,0 bin/orbit_exact.jl --plane=EXACT --frames=0:40 --pevery=2
julia --project=bin -t 4,0 bin/visualize_orbit.jl DIR --ref=EXACT --waves=FILE --wradius=10
```

The movie of a binary that inspirals under its forces ("The movie"):
`bin/inspiral_movie.jl` writes the frames, the retarded field of its
recorded path (`--ref`) and its path (`jets.tsv`), and the same viewer
shows its separation; `jobs/inspiral_movie.jl` runs it on an AMD node,
about 14 hours, and its 5.7 GB of frames are best rendered there. The
small run below takes about 17 minutes on four threads, most of it the
binary's solve:

```bash
julia --project=. -t 4,0 bin/inspiral_movie.jl --hdiv=2 --levels=1 --w0=4 --R1=8 --rx1=10 --rx2=12 --tend=0.125 --pevery=0.03125 --every=0.03125 --grids=7:128,3:128 --plane=DIR --ref=REF --waves=FILE --wradii=5,7
julia --project=bin -t 4,0 bin/visualize_orbit.jl DIR --ref=REF --waves=FILE --wradius=5 --modes=1:1,3:3
```

The dispersion relation of the semi-discrete scheme on a brick, and
with `--front` how far ahead of light compact data reach ("Why the
error outruns light"), in the package environment, seconds in 1D and
half a minute in 3D:

```bash
julia --project=. bin/dispersion.jl
julia --project=. -t 4,0 bin/dispersion.jl --front --truncate=yes
```

The four-patch annulus ("The annulus"), its convergence series and
energy loss, in the package environment, a few seconds per run on four
threads; on Symmetry `jobs/annulus.toml`:

```bash
julia --project=. -t 4,0 bin/annulus.jl --P=3 --scales=1,2 --truncate=yes
```

The seven-patch ball ("The seven-patch ball"), the plane wave's
convergence series, in the package environment; on four threads a few
seconds at `--scales=1,2` for `P = 2`, half a minute for `P = 3`, and
`s = 3` takes minutes:

```bash
julia --project=. -t 4,0 bin/sevenpatch.jl --P=2,3 --scales=1,2
```

With `--boundary=radiative` it evolves an outgoing pulse instead, through
a radiative outer sphere ("The outer boundary"); by `--tend=5` the pulse
has left the ball, and what remains is the reflection:

```bash
julia --project=. -t 4,0 bin/sevenpatch.jl --P=3 --scales=1,2 --boundary=radiative --tend=5
```

With `--Rm=2` both run on the thirteen-patch ball instead ("The
thirteen-patch ball"), the seven-patch ball out to `|x| = 2` and six
exactly radial shells from there to `R1`, of `(2s, s·m1, s·m2)` roots;
about as long as the seven-patch runs:

```bash
julia --project=. -t 4,0 bin/sevenpatch.jl --P=2,3 --scales=1,2 --Rm=2
```

`nested_waves.jl`'s pulse through nested cubes inside the ball's cube,
with shells out to a radiative sphere ("A refined cube"), in the package
environment, a few minutes at these options on four threads, most of it
the shells' truncation tables; `--cost=yes` times it beside the nested
boxes. On Symmetry `jobs/nested_ball.jl`:

```bash
julia --project=. -t 4,0 bin/nested_ball.jl --levels=2 --w0=2 --hdiv=4 --lambda=4 --tend=1
```

From M1 of `INSPIRAL-PLAN.md` on, `src/particle_forms.jl` is generated
from the Wolfram Language derivations in `derivations/`; do not edit it
by hand. Regenerate it, and let the suite check that the checked-in
file matches a fresh one (skipped when the variable is unset, as on
CI):

```bash
export TREEWAVEOLDG_WOLFRAMSCRIPT=/Applications/Wolfram.app/Contents/MacOS/wolframscript
$TREEWAVEOLDG_WOLFRAMSCRIPT -file derivations/generate.wl
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Sharp edges

Each is the rule; the `CODE.md` section named after it has the reason.

- **The particles need the finest level under their source's ball.**
  `WaveProblem` accepts any forest TreeAMR's element centering does, and
  `InspiralProblem`, `project_source!` and the pairing refuse a source's
  ball or a particle's support that reaches a block coarser than the
  finest, because the transfer measures its distances in the finest
  element width. Do not lift that refusal without making the transfer
  level-aware ("Nested boxes").
- **In the ball the particles stay in the cube, and the transfer works
  in physical coordinates.** Everything the transfer reads of the mesh
  goes through the `ParticleFrame` of the cube's affine map: block
  origins and spacings mapped before use, points located in the cube
  alone. Do not read `block_origin`, `spacing` or `locate_point` in the
  transfer directly, and do not let a ball or a support leave the cube;
  on a brick the frame is the identity and must stay bit for bit
  ("Particles in the ball").
- **The refinement indicator reads `u`'s mode `P - 1` under truncation,
  `P` without it,** since truncation freezes `u`'s top mode in time; and
  it reads every mode below that too, weighted, because one mode alone
  can pass an under-resolved feature as resolved. Do not drop the lower
  modes or the weights ("Adaptive refinement").
- **After `regrid!`, rebuild the problem with `WaveProblem(fs, el)`,
  `gather!`, then `truncate_state!`.** The other sets and schedules
  belong to the old layout, and a coarsening brings `v`'s top mode back
  ("The driver").
- **Keep `coarsen_tol` about `refine_tol/1000`, and `refine_tol` low
  enough that the cap binds on the initial data.** Refining data already
  evolved on a coarser level costs accuracy that nothing recovers
  ("The verdict").
- **Every field set is element-centered at the element's order, with
  `Operators(family = ElementLocal)`.** The coarse ghost is the energy-
  compatible restriction, exact to degree `P - 1` tangentially; do not
  swap in another operator here: the coupling is TreeAMR's, and any
  other one breaks the energy invariant ("The coupling", "The energy").
  An element set's edge and corner ghosts are never written.
- **Every stored state is unified, by construction.** TreeAMR's rule,
  `unify!(du, …)` at the end of every right-hand side and after every
  other write of a state, does nothing on an element set, which has no
  shared points, so the package makes no such call. Two face nodes at
  one position are two elements' nodes, not copies; never unify them. A
  set with a vertex-like dimension would need the calls ("A unified
  state").
- **Positions, initial data and norms are TreeAMR's, at the nodes.**
  Use `node_coordinates`, `fill_at_nodes!` and `quadrature_norm`, which
  are TreeAMR's `coordinates`, `fill_by_coordinates!` and
  `volume_weighted_norm` for element sets and refuse any other set
  ("Positions and quadrature").
- **`N = E(P+1)`, and `E` even**, so that a fine block covers whole
  elements of its parent ("The layout").
- **Truncation sets `v`'s top mode to zero in the state, through the
  integrator's limiter hooks, never in the right-hand side.** An
  integrator must be given `truncate_stage!` as its stage and step
  limiter, which `wave_integrator` does; `initial_state` truncates the
  initial `v` ("Truncation").
- **Step with `wave_integrator`, IMEXRungeKutta by block owner, not
  OrdinaryDiffEq**, whose serial stage arithmetic and fifth right-hand
  side per step cost more than the right-hand side on many threads
  ("The integrator").
- **Each `∂_d u` set has ghosts along `d` only, and `v` none.** A kernel
  that reads `∂_d u` across another dimension's face, or `v` across any,
  reads past its array; `--check-bounds=yes` catches it ("The
  right-hand side"). On a full geometry the gradient is one set of `D`
  Cartesian components with ghosts on every face ("The seven-patch
  ball").
- **Pass `d` to the gradient and Laplacian kernels as a `Val`, through
  an `@inline` closure**; a runtime `d` costs 2.5× ("The right-hand
  side").
- **The tables are built in `BigFloat` and rounded once,** except a full
  geometry's truncation tables, per-element and factored, built in
  `Float64x2` when `T`
  is at most `Float64` (`table_type`), which a test holds to `BigFloat`'s
  bit for bit. Do not build them in `T` or convert from the `Float64`
  ones ("Precision").
- **The time step is `cfl · hₑ/(P+1)²`**, not TreeWave's `cfl · h`
  ("Time step").
- **A diagonal geometry glues by the identity only.** The `d`-th
  gradient set takes its ghosts across a glue from the same set of the
  patch across. A glue that swaps or reverses axes, or an off-diagonal
  metric, needs a `FullGeometry` ("Multi-patch forests").
- **On a diagonal geometry the gradient sets hold the flux `A_d D_d u`,
  not `∂_d u`, and the truncation is `√g`-orthogonal,** one rank-one pair
  per line from the factors of `√g`, which must be separable. The
  element's projector there would break the energy invariant ("Truncation
  with a metric").
- **On a full geometry the gradient is Cartesian and the flux is formed
  where it is read.** `cartgrad` holds `∇u` in Cartesian components,
  which a glue carries unchanged; the Laplacian forms `F^d = S[d] ⋅ ∇u`
  with the frame of the owned face node beside a ghost, never a metric
  at the ghost. The truncation is a `√g`-orthogonal projection per
  element, and the outer faces take Dirichlet data through `boundary`,
  for which `wave_rhs!` passes `t`, or a `RadiativeBoundary` ("The
  seven-patch ball"). A block whose frame is one constant diagonal (the
  cube's) takes the kernels' flat path, which must stay bit for bit the
  general path's result; a test sends the blocks through both.
- **A factored truncation needs a volume element that factorizes.** A
  full geometry that declares `factored_volume(geo, p) = k` gets the
  radial pair times the angular projection on patch `p`, which is
  `√g`-orthogonal only if `radial_volume · angular_volume` is
  `geometry_frame`'s `√g`; patches of one `angular_class` share angular
  tables, so their angular factors must be one function. Declaring
  either where it does not hold breaks the energy invariant ("The
  thirteen-patch ball").
- **A radiative outer face is written after the exchange, not by a
  TreeAMR hook.** Its ghosts read the interior: `u`'s is the face node's
  own, and the gradient's makes the face's central flux the target,
  `S[k] ⋅ V_g = 2F* − F`. Both the energy's boundary term and its sign
  rest on the two together; do not set `u`'s ghost from data ("The
  outer boundary").
- **On a geometry the time step is the smallest over the blocks of the
  block's spacing over its largest logical wave speed**, `√g^{dd}`, or
  `√λ_max(g^{de})` on a full geometry, which `oldg_timestep` does ("The
  metric", "The seven-patch ball").
- **A geometry takes refinement only inside a patch whose map is
  affine** (`affine_patch`), the seven-patch ball's cube: elsewhere the
  coarse-fine coupling's flat weights are not the `√g`-weighted ones and
  the energy invariant breaks. Keep the refined regions a root inside the
  cube, since the glue keeps the shells at the level across it; there
  the truncation is the element's own ("The seven-patch ball").
- **Everything a kernel reads is on the problem's backend, and isbits
  there.** Build tables and coefficients on the host and copy them
  (`to_backend`, `coefficient_set`); a struct of arrays a kernel takes
  whole needs an `Adapt` rule; a callback captures no `Type` and no
  global table, and no kernel writes a `Float64` literal, or Metal's
  `Float32` breaks ("On a device"). Run `test/device_tests.jl` on Metal
  after touching a kernel.
- **The CPU is a device too.** From TreeAMR 0.4 (KernelAbstractions
  0.10, PoCL) every callback TreeAMR runs in a kernel, fills, hooks,
  folds, is device code on the CPU as well: no reduction over a range
  (`ntuple(f, Val(length(x)))`), no captured problem, array or `Type`, no
  C call, no ForwardDiff frame. A callback that cannot be device code
  goes through `fill_on_host!`, which `fill_at_nodes!` takes for what
  `host_only` marks (`HostCallback`, the annulus's mode) ("The CPU is a
  device too").
- **Over MPI a leaf is not a block.** `locate_point`, and everything the
  transfer calls a leaf, answers with the forest's global index; a block
  index is the rank's own. A number combined on the host from per-block
  values goes through `rank_reduce`, a refusal found in a rank's own
  blocks through `agree_refusal`, and a read of another rank's block
  through `gather_blocks`. A branch every rank takes on a number from
  a library that may differ between CPUs, as LAPACK's solve in a
  dynamic particle's Newton step, takes rank 0's number (`rank_agree`).
  The package never loads MPI ("Running distributed").
- **The `u` and `v` of a state vector interleave block by block**; use
  `statearray` and `selectdim`, not halves of the vector.
- **A reflecting box is a TreeAMR reflection symmetry, not a boundary
  hook.** Ask for it with `wave_forest(…; reflecting=true)`; the forest
  then has reflecting faces, and `WaveProblem` derives the parities from
  them into the field sets' ghosts (`u`, `v` even, `∂_d u` odd in
  `d`). Do not build the faces by hand and forget the parity, and do not
  try to add a boundary hook (see "Reflecting walls").
- **The source bracket is never formed by subtracting the large terms.**
  `ρ` cancels against `□_vΦ_C` analytically, the acceleration's parts
  of the invariants' rates are written out term by term, never as `İ`
  minus its uniform part, and near-field Laplacians are generated closed
  forms ("The split").
- **The particle field carries the lab slice of each order it carries**
  (`lab_slice(m, Val(N), …)`, generated from `derivations/labslice.wl`),
  and the near field takes the rest frame's `C` for `ä`
  (`rest_frame_derivatives`). It is the field of the lab-sliced
  density, not `INSPIRAL.md`'s re-expansion of the rest-frame near
  field. Do not drop it from `Ψ`, `𝒟Ψ` or the bracket: without it the
  bracket keeps `O(a)` inside the particle, and the remainder an `r⁰`
  structure whose force the grid reads the more strongly the finer it
  is ("The near field").
- **The generated lab slice sums with `+=`, is not inlined, writes
  Horner's rule out and nests its products, and the bracket reads its
  coefficients in place** (`_coefficient`). One long `a + b + …`
  allocates, inlining makes a `BigFloat` Hessian take minutes to compile,
  `evalpoly` and `a * b * c * d` on the nested duals are calls that take
  their arguments through memory, and wrapping the tables per point
  copies kilobytes ("The near field").
- **The source is written and the forces read through the averaging
  over shared nodes** (`InspiralProblem`'s `continuous`, the default):
  the transfer alone reads the jump of the field across a face the
  support straddles, times `1/ℓ`, as impulses far above radiation
  reaction. Keep the write and the read together, and the support's
  elements' neighbours on the finest level ("The averaging").
- **A particle's support is a breakpoint.** Integrate `ρ`, `∇ρ` or the
  source near a particle with the nested rule, never a Gauss or sinh rule
  across the support's edge, where the profile is only `C³`
  ("Quadrature").
- **Far from an accelerated particle `Ψ̂` is not its field.** Its
  near-field terms grow with the distance, at order 3 like `r²`, a
  hundred times the field at `r = 48` on M5's circle, and what
  `(1 − W)Ψ̂` out there sends in crosses the shells at about twice the
  speed of light. A run that must stay clean takes data that are the
  field far out: on a prescribed path the retarded field to the sphere
  (`--data=retarded` with `--rx1` beyond `R1`), otherwise
  `far = :uniform` ("Particles in the ball").
- **The transfer looks for no periodic images.** The source's ball and
  every particle's support lie inside the box ("The transfer").
- **The inspiral's state is the field's state vector followed by six
  numbers per particle.** Use `field_state` and `particle_state`, and
  `inspiral_integrator`, whose partition gives the particles to thread 1;
  not an `ArrayPartition` ("The right-hand side with particles").
- **Error norms of an inspiral run are taken in the clean ball,** with
  `ball_norm`: the field of a charge is not periodic, and the box's
  faces' error, which travels at about twice the speed of light, spoils
  a point at `r` from the centre from `t ≈ (L/2 - r)/2` on ("Uniform
  motion"); on nested boxes it crosses the coarse levels at about 1.5
  times, from `t ≈ (L/2 - r)/1.5` on ("Nested boxes").
- **Fit a binary's separation at its radial frequency,**
  `circular_orbit(…).omega_r`, 2 % below the orbital one at `v = 0.2`:
  at `Ω` the eccentricity's oscillation leaks into the trend, and M6b's
  `ḋ` read 1.5 % low ("Diagnostics").
- **Sample a particle's force every step when looking for anything
  smaller than an impulse.** A face crossing lasts `2ℓ` over the speed
  across the face, a few steps, and its impulse is tens to hundreds of
  times radiation reaction; a sample every `1/8` misses it, as M3's did
  ("Prescribed paths").
- **Use `bin/binary.jl --m7-baseline` for new binary studies** on one
  CPU rank, with `--hdiv=4`, `6` or `8` and distinct output paths.
  It selects the instantaneous split, relative-force predictor, projected
  first source and quintic cube. The old `--source-addot=predicted`
  changes a different closure. Keep the acceleration's tolerance at
  `1e-12`: at the jerk's `1e-10` its residual adds up along the orbit to
  more phase than `d/6` and `d/8` differ by. Both sources and their
  limiters must enter the differentiated force. Pair the logged stage
  jerk with its stage
  acceleration for energy. For accepted force use `accepted_total`
  (“The instantaneous M7 split”, “Local quintic elements on the M7 ball”).
- **A path's jets may jump during a run only from `a⃜` up.** The source
  is the residual of `WΨ̂` along the jets at each stage, and `Ψ̂` and
  `∂_tΨ̂` hold them through `a⃛`. A jump there after `t = 0` is an
  impulse in time that no stage sees, and the window then sends out a
  pulse that no resolution removes; at `t = 0` the data take the jump.
  A ramp that ends during the run needs `n₂ ≥ 4` ("Assumed pasts").
- **The legacy dynamic solve reads `wave_rhs!`'s rate of `v` before the
  source is subtracted.** `inspiral_rhs!` calls `rhs_trajectories`
  between `wave_rhs!` and the projection; do not move it after the
  projection, and keep `source_pairing` choosing the projection's rule
  per element, or the solve reads another source than the evolution
  writes ("The equations of motion").
- **A legacy dynamic particle's solved `ä` jumps at a face crossing,** by up to
  three times itself at `d/4` while the support straddles an element
  face, halving with `hₑ`; it is noise there, not an instability, and
  `jerkgap` measures it. Read `ä`'s trend away from the faces ("The
  binary" under "Measured results").
- **The legacy dynamic binary's charge is bounded at order 3:** above
  `q² ≈ 0.02` (`M = 1`, `d = 1`, the window `1.25–2.5`) its separation
  oscillates at `ω ≈ 8` and grows, from the solved `ä` in the source,
  which the predictor's `a⃛` and `a⃜` do not follow.
  `--source-addot=predicted` holds `q² = 0.2` with the standard window,
  as order 2 and `--source-addot=corrected` do, and the three agree to
  0.3 %; the window `2.5–5` holds it too, but its loss rate leans on
  the predictor ten times as much and is 2.6 % below theirs at 0.2
  unless the predictor takes a drag (`--predictor-drag=0.93`), which
  the standard window does not notice. The released orbit is eccentric, `e ≈ 0.04q²`, so compare
  loss rates fitted over the same span from `t = 8`, with the energy's
  velocity terms to order `v⁴`: logs before 607e557 lack them, and logs
  without an `energy4` row lack the order `v⁴`, about `0.04q²` of the
  rate; over less than an orbit, fit `E` plus the Schott term
  `−(q²/12π)(v₁ − v₂)⋅(a₁ − a₂)`. Check a new charge, window or order with
  `bin/breathing_loop.jl` before a long run ("The breathing
  instability", "The energy's velocity terms", "The order `v⁴`").
- **The asserted rates are measurements.** If one moves, re-measure and
  update "Measured results" rather than widen a tolerance.

## Conventions

As in TreeWave and TreeAMR: 4-space indent, wrap at about 80 columns,
`return` on the last line of a non-trivial function, Unicode in
mathematical contexts, prose-first docstrings, testset names that are
claims, each testset opening with a comment naming the failure it
guards.

## Repository facts

- `origin` is `https://github.com/eschnett/TreeWaveOLDG.jl.git`, and
  `main` tracks it. Work on a branch; do not push, open a pull request,
  or merge to `main` without being asked.
- Not registered. TreeAMR 0.4 (0.3.3's API, with M17's forests of
  patches, `locate_point` in a patch, M22's closed blocks and
  `isunified`, on KernelAbstractions 0.10) comes from the General
  registry, not from a local checkout, and ships the shared test code;
  IMEXRungeKutta, which is not registered, from its GitHub repository
  through `[sources]` in `Project.toml` and `test/Project.toml`.
- CI (`.github/workflows/CI.yml`) runs the quick tier with
  `--check-bounds=yes` on Linux on pull requests and pushes to `main`, in
  three jobs; daily when `main` changed and every Monday it runs the gate
  tier on Linux at one and four threads, on macOS and with the coverage,
  and the viewer. Markdown-only changes and tags run nothing. So run the
  local run before opening a pull request (above), and the gate before it
  is merged. Do not drop its `check_bounds: 'yes'` lines ("The right-hand
  side").
- `Manifest.toml` (root and `bin/`), `bin/output/`, `simlaunch-data/`
  (where `simlaunch fetch` puts results) and `TODO.md` are gitignored. `bin/` has its own Manifest, so after a dependency change
  update both, or the viewer fails on an API the tests already use. `TODO.md` is the owner's
  own list: do not edit it, and move nothing into or out of it.
