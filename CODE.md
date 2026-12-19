# TreeWaveOLDG design

The scalar wave equation in 2nd-order form, discretized with the
operator-based local discontinuous Galerkin method of Miller and
Schnetter (OLDG, [arXiv:1604.00075](https://arxiv.org/abs/1604.00075);
"the paper" below), on a [TreeAMR](https://github.com/eschnett/TreeAMR.jl)
mesh. It is [TreeWave](https://github.com/eschnett/TreeWave.jl) with the
finite-difference stencil replaced by the OLDG one. How it began, as
the unrefined prototype that TreeAMR's `CODE.md` proposed, is in
[HISTORY.md](HISTORY.md).

**Status.** Periodic or reflecting boxes, uniform or with a static
refinement of any number of levels, in any number of dimensions, any order `P ≥ 1`,
two initial conditions (a standing sine mode and a 2D radial blast wave)
and a viewer for the second, on the CPU, stepped by IMEXRungeKutta's RK4
with its stage arithmetic run by block owner. On a refined forest the
discrete energy stays an exact invariant and the L2 error converges at
order `P`; in `D ≥ 2` the L∞ error loses part of an order at the
coarse-fine faces **(open)**. The forest can also follow the solution:
a modal indicator, a regrid driver in chunks and an adaptive blast wave,
which matches the uniform run at its finest spacing to `0.3%` at 61–90%
of its work; see [Adaptive refinement](#adaptive-refinement). The
first parts of `INSPIRAL.md`'s inspiral exist: the analytic particle
(`INSPIRAL-PLAN.md`'s M1), its field, the field's time derivative, the
effective source and the window, the transfer between particles and
grid (M2), the projection of a source onto the nodes and its adjoint, and
the coupled right-hand side for particles on a prescribed path (M3), in
which a particle at rest or in uniform motion keeps its remainder; see
[Particles](#particles). The particles run on uniform forests and on
static nested boxes whose finest level holds the source's ball (M3b,
measured on Symmetry, with the layout M4 to M7 run on); see [Nested
boxes](#nested-boxes). A particle on a prescribed path with known
acceleration, the slow circle and hyperbolic motion, runs against the
retarded field of a point charge (M4): the circle's tangential force is
radiation reaction and its radial force zero, both converging, since
the particle field carries the `t′²` term of `Φ_C`'s lab slice; and
since the source is written and the force read through the averaging
over shared nodes, face crossings stay within radiation reaction from
`d/12` on, where the transfer alone gave impulses of tens to hundreds
of times it; see [Prescribed paths](#prescribed-paths) and [The
averaging](#the-averaging). On
TreeAMR's forests of patches (its M17) the wave equation runs in a
diagonal metric: on the four-patch annulus it converges at order `P`,
with its discrete energy an exact invariant across the glued faces. On
the seven-patch ball, glued by quarter turns, it runs in a general metric
with the gradient exchanged in Cartesian components and Dirichlet data or
a radiative condition on the outer sphere: a plane wave converges at
order `P`, and an outgoing pulse leaves the ball. The ball's cube, whose
map is affine, takes static refinement, M3b's nested cubes included,
with the energy an exact invariant across its coarse-fine faces, and
M3b's pulse leaves through the shells where the nested boxes' periodic
faces send it back (`INSPIRAL-PLAN.md`'s M8b). The particles run in
that cube, the transfer in its physical coordinates through its affine
map, and on the nested boxes' step give their numbers there (M8c; see
[Particles in the ball](#particles-in-the-ball)). With data that are
the field far out, the retarded field to the sphere or uniform motion's
field outside the window, M5's circle runs clean in the ball to
`t = 90`, and the dispersion relation explains why error outruns light
(M8d; [Why the error outruns light](#why-the-error-outruns-light)). A
particle can move under its forces, its `a`, `ȧ` and `ä` solved together
(M6a; [The equations of motion](#the-equations-of-motion)), and two of
them form `INSPIRAL.md`'s first binary in that ball, held by a Newtonian
force and started from the retarded field of an assumed past; its
diagnostics and the flux through spheres, which matches the retarded
field's at second order, are M6b's ([Initial data](#initial-data),
[Diagnostics](#diagnostics)). From a past that already inspirals, the
binary runs five orbits in a ball of `R1 = 100` with an eccentricity of
`10⁻⁵`, its `ḋ` that of the circular orbits to all orders in `v` to
`2·10⁻⁴`, the flux through spheres at 4 to 8 balancing its energy's
loss to `3·10⁻⁴` at `d/8`, and its phase converging faster than second order
(M7; [The orbits](#the-orbits)). The
thirteen-patch ball
adds six exactly radial shells outside a middle sphere, where `√g`
factorizes and the truncation is a radial projection times an angular
one; see [Multi-patch
forests](#multi-patch-forests). The suite passes, also with
`--check-bounds=yes` and with four threads.

**Inconsistent:** this status names two initial conditions, a standing
sine mode and a 2D radial blast wave; [Scope and
non-goals](#scope-and-non-goals) names three, with the annulus's
rotating Bessel mode, and the seven-patch ball has a plane wave and an
outgoing pulse ([The seven-patch ball](#the-seven-patch-ball)).

**Contents**

- [Goals](#goals)
- [Scope and non-goals](#scope-and-non-goals)
- [The equation](#the-equation)
- [The method](#the-method)
  - [The reference element](#the-reference-element)
  - [The wide derivative](#the-wide-derivative)
  - [Second derivatives](#second-derivatives)
  - [Summation by parts and the energy](#summation-by-parts-and-the-energy)
- [The layout](#the-layout)
  - [Positions and quadrature](#positions-and-quadrature)
  - [A unified state](#a-unified-state)
- [The right-hand side](#the-right-hand-side)
- [Reflecting walls](#reflecting-walls)
- [Multi-patch forests](#multi-patch-forests)
  - [The metric](#the-metric)
  - [Truncation with a metric](#truncation-with-a-metric)
  - [The annulus](#the-annulus)
  - [The seven-patch ball](#the-seven-patch-ball)
  - [The thirteen-patch ball](#the-thirteen-patch-ball)
- [Refined forests](#refined-forests)
  - [The coupling](#the-coupling)
  - [The energy](#the-energy)
  - [Accuracy](#accuracy)
  - [What a refined forest does not run](#what-a-refined-forest-does-not-run)
- [Adaptive refinement](#adaptive-refinement)
  - [The indicator](#the-indicator)
  - [The verdict](#the-verdict)
  - [The driver](#the-driver)
- [Truncation](#truncation)
- [Time step](#time-step)
- [The blast wave](#the-blast-wave)
- [The viewer](#the-viewer)
- [Precision](#precision)
- [Threads and devices](#threads-and-devices)
  - [On a device](#on-a-device)
  - [The CPU is a device too](#the-cpu-is-a-device-too)
  - [The integrator](#the-integrator)
  - [Running distributed](#running-distributed)
- [Particles](#particles)
  - [The particle](#the-particle)
  - [The near field](#the-near-field)
  - [The equations of motion](#the-equations-of-motion)
  - [The split](#the-split)
  - [The window](#the-window)
  - [The transfer](#the-transfer)
  - [The averaging](#the-averaging)
  - [Quadrature](#quadrature)
  - [The right-hand side with particles](#the-right-hand-side-with-particles)
  - [Nested boxes](#nested-boxes)
  - [Particles in the ball](#particles-in-the-ball)
  - [Prescribed paths](#prescribed-paths)
  - [Waveforms](#waveforms)
  - [Assumed pasts](#assumed-pasts)
  - [The movie](#the-movie)
  - [Initial data](#initial-data)
  - [Diagnostics](#diagnostics)
- [File layout](#file-layout)
- [Tests](#tests)
  - [The tiers, and where each runs](#the-tiers-and-where-each-runs)
  - [Measured](#measured)
  - [What each file claims](#what-each-file-claims)
- [Measured results](#measured-results)
  - [Convergence](#convergence)
  - [Reflecting walls](#reflecting-walls-1)
  - [The annulus](#the-annulus-1)
  - [The seven-patch ball](#the-seven-patch-ball-1)
  - [The thirteen-patch ball](#the-thirteen-patch-ball-1)
  - [Refined forests](#refined-forests-1)
  - [The RK4 limit](#the-rk4-limit)
  - [Why the error outruns light](#why-the-error-outruns-light)
  - [The blast wave's error](#the-blast-waves-error)
  - [Adaptive refinement](#adaptive-refinement-1)
  - [Threads on Symmetry](#threads-on-symmetry)
  - [The source bracket](#the-source-bracket)
  - [The transfer's cost](#the-transfers-cost)
  - [Uniform motion](#uniform-motion)
  - [Nested boxes](#nested-boxes-1)
  - [The radiative sphere](#the-radiative-sphere)
  - [Particles in the ball](#particles-in-the-ball-1)
  - [Waveforms](#waveforms-1)
  - [Assumed pasts](#assumed-pasts-1)
  - [The movie](#the-movie-1)
  - [Prescribed paths](#prescribed-paths-1)
  - [The equations of motion](#the-equations-of-motion-1)
  - [The flux](#the-flux)
  - [The binary](#the-binary)
  - [The breathing instability](#the-breathing-instability)
  - [The orbits](#the-orbits)
  - [Raising the degree near the particle](#raising-the-degree-near-the-particle)
  - [Short coupled binary with full-window enrichment](#short-coupled-binary-with-full-window-enrichment)
  - [Moving the degree interface and the initial taper](#moving-the-degree-interface-and-the-initial-taper)
  - [Local quintic elements on the M7 ball](#local-quintic-elements-on-the-m7-ball)
  - [One radial period with local quintic elements](#one-radial-period-with-local-quintic-elements)
  - [Five radial periods with local quintic elements](#five-radial-periods-with-local-quintic-elements)
- [What carried over from TreeWave, and what did not](#what-carried-over-from-treewave-and-what-did-not)
- [Possible extensions](#possible-extensions)
- [Open questions](#open-questions)

## Goals

- Implement the paper's derivative operator on TreeAMR's mesh, through
  TreeAMR's public API, with no mesh machinery here.
- Measure what the method does on the wave equation: its order, its
  energy behaviour, its time step, and what truncation does, so that
  the TreeAMR work a refined forest needs is judged on numbers.
- Keep TreeWave's properties where they cost nothing: generic in the
  floating-point type, KernelAbstractions kernels launched through
  `map_blocks!`, a right-hand side that is a pure function of the state.

## Scope and non-goals

- **Refined forests, static or adaptive, for the field.** A forest may
  be uniform or refined: `wave_forest(…; refined)` makes a static
  one, of two levels or of nested regions level by level, and the kernels, the exchange and the norms take any
  forest TreeAMR's element centering accepts. `adaptive_blast` regrids
  between chunks of a run, by a modal indicator; the cycle is the blast
  wave's, and another problem would write its own from the same parts
  (`refine_flags`, `regrid!`, `WaveProblem(fs, el)`). See [Refined
  forests](#refined-forests) and [Adaptive
  refinement](#adaptive-refinement).
- **Particles on the finest level only.** The forest may be refined, as
  the nested boxes of [Nested boxes](#nested-boxes) are, but
  `InspiralProblem`, `project_source!` and the pairing refuse a source's
  ball or a particle's support that reaches a coarser block, because the
  transfer measures its distances in the finest element width; see
  [What a refined forest does not run](#what-a-refined-forest-does-not-run).
- **Periodic or reflecting boxes.** Every driver builds a fully periodic
  forest by default, and passes no boundary hook to `fill_ghosts!`. A
  box with `reflecting=true` puts a solid (Neumann) wall on every face
  as a TreeAMR reflection symmetry, which the exchange implements by parity-
  signed mirrored transfers rather than a boundary hook; see [Reflecting
  walls](#reflecting-walls). Refinement may touch a wall. An *outflow* or
  partly reflecting box would need the paper's boundary treatment (its
  `Ω₀` and `Ω_{K+1}` singleton elements), which is not implemented.
- **Multi-patch forests in a metric**, uniform, on the CPU: TreeAMR's
  forests of patches (its M17), with the map to physical space a
  [`Geometry`](@ref) of this package's. Two are built: the four-patch
  annulus in polar coordinates, a diagonal metric glued by the identity,
  and the seven-patch ball, a cube and six shells, a general metric
  glued by quarter turns, with Dirichlet data or a radiative condition
  on its outer sphere.
  Refinement on a geometry is not. See
  [Multi-patch forests](#multi-patch-forests).
- **Three initial conditions**, the standing sine mode, on a uniform or
  refined forest, the 2D radial blast wave, on a uniform or an
  adaptive one, and the rotating Bessel mode of the annulus. TreeWave's travelling pulse, which exercised a moving
  refined region, is not carried over: the blast wave's ring does that.
- **One `P` per run**, the same in every element. `P` adaptivity is out
  of scope in TreeAMR too (`P` is the field set's, `N` the forest's).
- **Threads, devices and MPI**, the particles included: every pass runs
  by block owner on threads, the field and the inspiral's right-hand
  side run on a GPU, and a forest built with a communicator runs over
  MPI, bit for bit the serial run. See [Threads and
  devices](#threads-and-devices) and [Running
  distributed](#running-distributed).
- **No mesh machinery here.** The element centering, its positions and
  quadrature weights, and the coarse-fine operators are TreeAMR's; a
  change to them belongs upstream.
- **No filter.** The paper's tunable modal filter (its eq. 76) is not
  implemented; its tests ran without it, with truncation only.

## The equation

    ∂ₜu = v
    ∂ₜv = ∇²u                    (wave speed c = 1)

Variable 1 is `u`, variable 2 is `v`. This is the paper's eq. (62)
exactly, and TreeWave's system. `u` is the paper's *primary* variable
(no spatial derivative in its right-hand side) and `v` its *conjugate*
one.

## The method

### The reference element

An element of order `P` holds `P + 1` Gauss–Lobatto–Legendre nodes
`ξ₀ = -1 < … < ξ_P = 1` with weights `ŵᵢ`, the paper's choice of
Legendre test functions and collocation points. `Element(T, P)` in
[`src/element.jl`](src/element.jl) builds everything the kernels read
about it as tuples: the nodes, the weights, each node's offset within
its element in units of the mesh spacing, the wide derivative, and the
truncation projector.

The mesh spacing `h` is TreeAMR's, block extent over `N`. An element is
`P + 1` cells wide, `hₑ = (P+1)h`, and every table is written per `h`,
so the kernels divide by the same per-block spacing TreeWave's does.

### The wide derivative

The paper's operator (eq. 57) is `D = d - ½(b - F)`: the element's own
pseudospectral derivative `d`, minus half the boundary operator `b`,
plus half the fetch operator `F`. The central fetch `ξ = 1` is the only
one that is summation by parts. In nodal form it is a `(P+1) × (P+3)`
matrix: row `i` is node `i`, and its columns are nodes `-1 … P+1`, the
element's own nodes with the neighbours' adjacent face nodes either side.
So it is a stencil whose window is the node's element plus one point
either side, with coefficients chosen by the node's place in the
element.

Per `h`, the element's derivative is `2 d̂/(P+1)`, with `d̂` the
derivative on `[-1, 1]` in its closed form for Gauss–Lobatto nodes. The
face terms add `P/2` times the jump `u₀ - u₋₁` to the first row and
`u_{P+1} - u_P` to the last, because `1/(hₑ ŵ₀) = P/(2h)`. With them the
diagonal vanishes, the neighbours reach only the face rows, and `D` is
odd under `x → -x`, as the paper says (§II F). For `P = 2, 3, 4` the
tables reproduce the paper's Figs. 5–7.

### Second derivatives

`∂²u = D(Du)` through an auxiliary first derivative, the paper's §II H:
the only second derivative it found that is summation by parts with the
first. The Laplacian is `Σ_d D_d(D_d u)`; the wave equation needs no
mixed derivatives. The price is a second exchange per right-hand side,
since `D_d u` at a neighbour's face node is needed before the second
application; see [The right-hand side](#the-right-hand-side).

### Summation by parts and the energy

With the quadrature weights `w` (the element weights scaled by
`hₑ/2`), `wD + (wD)ᵀ = 0` on a periodic line. So the discrete energy

    E = ½ Σ w (v² + Σ_d (D_d u)²)

is an exact invariant of the semi-discrete system, with or without
truncation, because the projector is self-adjoint in the same inner
product. What a run loses is the time integrator's. `wave_energy`
computes it. On a refined forest the same holds, with each block's
weights scaled by its own spacing, because the coarse-fine coupling is
built to keep `wD` skew; see [The energy](#the-energy).

## The layout

The node-duplicated layout is TreeAMR's **element-centered** field set,
`centering = elementcentered(D)` with `P` the element's order, and
`G = 1`. A block of `N = E(P+1)` points per dimension holds `E` elements
and owns all `N`, both face nodes of every element, so the state layout
is the usual `N^D` per variable. At `G = 1` the same-level exchange puts
the neighbouring block's first owned node, its low face node, into the
high ghost plane, and its last owned node into the low one: exactly the
outside value the wide derivative reads. Faces between elements inside a
block need no exchange. Across a coarse-fine face the ghost is still the
neighbour's face-adjacent plane along the face's normal, and TreeAMR's
element-local operators (`Operators(family = ElementLocal)`) map it
across the face; see [The coupling](#the-coupling). TreeAMR fills an
element set's faces only, never an edge or corner ghost, which OLDG
does not read.

`E` must be even, so `N` is a multiple of `2(P+1)`: a block of a refined
forest covers half its parent, and has to cover whole elements of it,
which every coarse-fine operator reads. TreeAMR's element centering
requires it of every forest, uniform or not. `check_layout` and
`wave_forest` refuse anything else with the reason, and `WaveProblem`
also refuses a field set whose `P` is not the element's.

### Positions and quadrature

The positions and the quadrature are TreeAMR's: for an element set,
`coordinates` and `fill_by_coordinates!` place each point at its
Gauss–Lobatto node, and `volume_weighted_norm` and the folds weight it
by the element's tensor quadrature. Element `q = (I-1) ÷ (P+1)` and node
`i = (I-1) % (P+1)` of owned point `I` sit at
`lo + h·(B + q(P+1) + offsets[i])`, formed by TreeAMR's `nodeposition`
from the block's patch low corner `lo` and integer corner `B` (TreeAMR
0.3) in one rounding, and the offsets of the two face nodes are the
integers `0` and `P+1`, so the two face nodes at one position get
bit-identical coordinates. TreeAMR builds the offsets in `BigFloat` as
`Element` does, so its positions are this package's bit for bit (a
test). Two forests whose patches start at different corners place the
same physical node to rounding, not bit for bit (the nested boxes
against the uniform finest box: 3e-15 of the field's scale).

The functions in [`src/layout.jl`](src/layout.jl) keep this package's
names, take the `Element`, and refuse a set that is not element-centered
at its order:

- `node_coordinates(fs, el, b, I)`: TreeAMR's `coordinates` at owned
  point `I` (over `1:N`, not a stored index).
- `fill_at_nodes!(f, fs, el)`: TreeAMR's `fill_by_coordinates!`, or
  for a callback that `host_only` marks, `fill_on_host!`: the same own
  points at TreeAMR's `coordinates`, bit for bit the kernel's positions,
  in a host loop by block owner ([The CPU is a device
  too](#the-cpu-is-a-device-too)).
- `quadrature_norm(fs, el, u; p, vars)`: the `p`-norm under the
  tensor-product quadrature, each block's weights scaled by its own
  spacing, normalized by the volume. Over all variables it is
  `volume_weighted_norm` to rounding; it keeps a fold of its own, through
  TreeAMR's `mesh_fold`, because it selects variables. Equal weights
  would over-count the nodes clustered near faces.

`wave_energy` sums through the same fold, and `ball_norm` reads each
node's position from it.

### A unified state

TreeAMR's rule (Erik Schnetter, 2026-12-01; TreeAMR's
`docs/src/unified.md`) is that every state an application stores is
unified at all times: every copy of a shared point holds the value the
fill would give it. On a set with a vertex-like dimension a point on a
block face has a copy on every block holding it, each moved by its own
block's right-hand side, so the copies drift apart unless every
right-hand side ends with `unify!(du, fs, schedule)` and every other
writer of the state unifies after it writes.

Every set of this package is element-centered, cell-like in every
dimension, and has no shared points. The two face nodes at one position,
the last node of one element and the first of the next, in one block or
across a block face, a glue or a coarse-fine face, are two elements' own
nodes, not copies of one point: the scheme is discontinuous, and their
jump is part of the solution, which the coupling reads and the particles'
transfer averages ([The averaging](#the-averaging)). On such a set
TreeAMR's `unify!` does nothing, so every state the package stores is
unified by construction, and:

- `wave_rhs!` and `inspiral_rhs!` do not end with `unify!(du, …)`, and
  no writer of the state (`initial_state`, `truncate_state!`, a
  perturbation in a test) unifies after it writes;
- after a `regrid!` the state is gathered without the fill or `unify!`
  TreeAMR's recipe puts before the `gather!`: the transfer writes owned
  nodes, a fill writes only ghosts ([The driver](#the-driver)).
  `adapt_to_initial_data!` now ends with a fill of the final mesh, which
  changes no owned node here;
- TreeAMR's fix that came with the rule, the projection of every patch's
  copy on a mirror plane at an interpolated glue, concerns a vertex-like
  dimension's wall planes and changes nothing here.

`unified_tests.jl` holds this with TreeAMR's `isunified` (0.3.3): on
every kind of face the package uses, the state and its rate are unified
after each step, and so is a state gathered after a regrid. A set with a vertex-like dimension,
which `WaveProblem` refuses today ([The layout](#the-layout)), would
need the rule's calls, and that test would fail until it had them.

## The right-hand side

`wave_rhs!` in [`src/evolution.jl`](src/evolution.jl) does

    u → ufs; fill_ghosts!(ufs)                  # u's face neighbours
    gradient pass; fill_ghosts!(grads[d]) ∀d    # ∂_d u's neighbours along d
    Laplacian pass                              # du, with v from u

The wide derivative along `d` reads one point past its element along
`d` and nowhere else, so the exchange carries exactly that, in three
kinds of field set, all element-centered at the element's order:

- `fs`, the state (`u`, `v`), with no ghosts (`G = 0`). It says what the
  state vector is: its layout, the nodes the initial data are set at
  (`initial_state` fills it and gathers), and the quadrature. Nothing
  exchanges it.
- `ufs`, `u` alone with `G = 1`, filled from the state by a copy kernel
  and then exchanged. `v` is never read across a face, so it is never
  scattered: the Laplacian pass reads it from the state.
- `grads`, one set per dimension: the `d`-th holds `∂_d u` with a ghost
  plane along `d` only (`G = e_d`), since the Laplacian reads it along
  `d` only. Its exchange fills the two faces normal to `d`, and no edges
  or corners.

Each set has its own schedule, since a schedule belongs to a layout. The
schedules' operators are `Operators(family = ElementLocal)`, which take
everything from the set's `P` ([The coupling](#the-coupling)). So a
right-hand side makes `1 + D` exchanges, each of one stage. In 3D at
`N = 16` they fill `1536 + 3 · 512` ghost points per block, faces only.
`HISTORY.md` ("The right-hand side") has what the two wider exchanges
they replaced filled and cost.

`WaveProblem` holds the three kinds of set, their schedules, the
per-block spacings on the kernels' backend and the element. As in
TreeWave, `u` is never written and nothing is carried between calls; the
tests check both. The right-hand side does not truncate; see
[Truncation](#truncation).

The window of a node in the first or last element of a block reaches
exactly one ghost plane along the dimension it differentiates, which is
the ghost plane its set has and what the kernels' `@inbounds` asserts; a
run with `--check-bounds=yes` re-checks it (TreeWave's `CODE.md`, "What
bounds checking costs", has why the annotation is worth having).

The gradient and Laplacian kernels take `d` as a `Val`, through an
`@inline` closure over `ntuple(…, Val(D))`, so that each dimension's
index arithmetic is compiled with `d` a constant. A runtime loop over
`d` made them about 2.5 times slower than that on the laptop, and the same
closure without `@inline`, which the compiler did not inline, six times.

**Inconsistent:** `HISTORY.md` ("The right-hand side") has the runtime
loop over `d` 3.5 times slower, and the closure over `ntuple` six times,
than the one-set kernels, which the kernels with `d` constant beat by
6.9 ms against 13.6; this section has 2.5 and six times slower than the
kernels with `d` constant, and `CLAUDE.md`'s sharp edge 2.5×.

## Reflecting walls

A solid (Neumann, `∂_n u = 0`) wall is not a boundary *hook*: the
OLDG wide derivative and the face term at the wall come from the solution's
own symmetry, so the wall is declared as a reflection symmetry on the mesh,
and the exchange fills the wall's ghosts by a parity-signed mirrored
transfer. `wave_forest(…; reflecting=true)` marks every face `reflecting`
on a non-periodic forest, and `WaveProblem` reads it off the forest and
gives each field set the parities the wall imposes:

- the state `u`, `v` are scalars, **even** under every mirror;
- the `d`-th component of the gradient `∂_d u` is **odd** under a
  mirror in `d` and even in the others.

The parity of a variable says whether it changes sign when mirrored across a
wall, which is physics (a scalar stays, a normal vector flips) and so
cannot be guessed by the mesh; that is why TreeAMR requires a `parity`
per variable exactly where the forest reflects (storage.jl, `parities_of`).

The scheme is then the same kernels run on the periodic box: the gradient
pass writes `∂_d u` in the interior, the exchange mirrors it odd-wise
into the wall ghosts, and the face term `(P/2)(w₁ - w₀)` at the
wall — the wide derivative's boundary row `d - ½(b - F)` — reads the
mirrored ghost, which carries the symmetries through. The even mirror of
`u` at the wall is what makes `∂_n u` vanish: the boundary gradient
error falls at the discretization's order. The reflected standing mode of
[`reflect_exact`](@ref), `u = cos(ωt) ∏ cos(mπx_d/L)`, has
`∂_n u = 0` on every wall and converges at order `P`; `v`'s ghosts
need no special boundary term because `v` is even and is filled the same
way `u`'s are.

Summation by parts is preserved — the wall is an exact discrete symmetry, so
the discrete energy stays an exact invariant of the semi-discrete system,
conserved to the integrator's own loss exactly as on the periodic box. The
reflected mode is the `sin` mode of a periodic box of side `2L` folded
in half, so `reflect_omega` is the same `mπ√D/L` with `m` the mode
count across the full box.

## Multi-patch forests

TreeAMR's M17 builds a forest from several root bricks, *patches*, glued
at their faces by signed axis permutations, for a domain no one brick
covers. Its coordinates stay logical, patch by patch: the map to
physical space, its Jacobian, its metric, its physical time step and its
`√g`-weighted norms are the application's. The four-patch annulus is
TreeAMR's acceptance for M17. This section covers it and the metric it
needs. Its measurements are under [The annulus](#the-annulus-1).

Without a geometry `WaveProblem` takes a forest of patches as it takes a
brick. The flat wave equation then runs in logical coordinates, and the
glue fills `u`'s ghosts and the gradient sets' ghosts as the brick's
periodic faces would. On the ring of [The annulus](#the-annulus) this is
the brick of four times the roots along the angle, bit for bit (a test).
With `geometry`, a [`Geometry`](@ref), it is the wave equation in that
metric.

### The metric

For a metric that is diagonal in the logical coordinates the wave
equation is

    ∂ₜu = v
    √g ∂ₜv = Σ_d ∂_d (A_d ∂_d u),     A_d = √g g^{dd}

and OLDG writes it with the same wide derivative:

- **The gradient pass** writes the flux `F_d = A_d D_d u` into the `d`-th
  gradient set, in place of `D_d u`. The set, its ghosts along `d` only
  and its exchange are unchanged. `F_d` is odd under a mirror in `d`, as
  `∂_d u` is, so the walls' parities hold.
- **The Laplacian pass** writes `v̇ = (1/√g) Σ_d D_d F_d`.
- **`√g` and `A_d`** are read from a coefficient set of `1 + D`
  variables with no ghosts. `WaveProblem` fills it once, at the nodes,
  through `fill_by_coordinates!(WithPatch(AllVariables(…)))`, since a
  logical position names a point only together with its patch.
- **The flat path is unchanged.** The two kernels take the coefficient
  array as an argument, which is `nothing` on a flat problem. There
  their `@inline` helpers are the identity, so the flat path compiles to
  what it was.

The energy

    E = ½ Σ w (√g v² + Σ_d F_d²/A_d) = ½ ∫ (v² + |∇u|²) dV

is an exact invariant of the semi-discrete system. Its rate is
`Σ w √g v v̇ + Σ_d Σ w F_d D_d v = Σ_d Σ w (v D_d F_d + F_d D_d v)`,
which vanishes because `wD` is skew wherever the wide derivative reads
the neighbour's face node of the same field. That holds:

- across a glued face, where the glue hands over the face node of the
  patch across;
- across a wall, through the mirror;
- inside a block.

`√g` is continuous across the glue, since the patches meet along the
same radius, and the ghost of `F_d` is the neighbour's own flux, so
nothing there needs the metric at a ghost. `wave_energy` evaluates the
geometry inside its fold: the fold point carries the logical position,
and a block tag carries the patch. `wave_norm` is the `√g`-weighted
norm, the physical volume's.

**The time step.** `oldg_timestep` divides each block's flat step
`cfl·h/(P+1)` by the largest logical wave speed `√g^{dd}` at its nodes,
and takes the smallest over the blocks. On a uniform forest that is the
one `h` over the largest speed anywhere; on the annulus that speed is
`1/(r₀θ′)` at the inner wall. The RK4 limit in `cfl` is then the flat
one's.

**What the geometry refuses** (see `build_metric`):

- **Refinement in a patch whose map is not affine.** The coarse ghost is
  the adjoint of the fine one in the flat weights, which are the
  `√g`-weighted ones up to a constant only where `√g` is constant, so
  elsewhere the energy would not be invariant across a coarse-fine face.
  A geometry names its affine patches (`affine_patch`); TreeAMR keeps
  every glued face conforming, so a coarse-fine face lies inside one
  patch, and the check is that every patch with leaves on two levels is
  affine. The annulus has none; the seven-patch ball's cube is one ([A
  refined cube](#the-seven-patch-ball)).
- **A forest the geometry does not map** (`check_geometry`).

`InspiralProblem` refuses both a geometry and a forest of patches. Its
transfer measures distances in logical coordinates and locates points in
one brick.

### Truncation with a metric

The truncation keeps the energy only if its projector is self-adjoint in
the inner product the energy is written in ([Truncation](#truncation)).
With `√g ≠ 1` that is `Σ w √g a b`, in which the element's projector is
not self-adjoint. So on a geometry the projector onto `Q_{P-1}` is the
`√g`-orthogonal one.

It stays a tensor product of rank-one updates, one per dimension and
line, as long as `√g` factorizes into one-dimensional factors,
`√g = ∏_d a_d(x_d)`. Polar and spherical coordinates both do, and the
interface asks for the factors (`jacobian_factor`).

Along a line in `d` the projector is `I − φ ⊗ (ŵ a_d φ)/γ`:

- `φ` is the degree-`P` polynomial `a_d`-orthogonal to every lower
  degree, which is `L_P` less its `a_d`-weighted projection on
  `L₀ … L_{P−1}`;
- `γ = Σ ŵ a_d φ²`.

The pair depends on the line's element along `d`, so `WaveProblem`
builds one per block, dimension and element index. It builds them in
`BigFloat` from the Gauss–Lobatto nodes and rounds them once
([Precision](#precision)). The kernel reads them where it read
`el.topmode` and `el.topdual`.

Where `a_d` is constant, as along the annulus's angle, the pair is the
element's own. The truncation still removes every mode of degree `P` in
any dimension, so `v` lives in `Q_{P−1}` as before; only the direction of
the projection changes.

### The annulus

`annulus_forest(T, P, E; roots = (n₁, n₂), r0, r1)` builds TreeAMR's
ring and returns it with its map, `PolarAnnulus`:

- four patches of `(n₁, n₂)` roots, the angle along dimension 1 and the
  radius along dimension 2;
- each patch's high face of dimension 1 glued to the next patch's low
  face, by the identity, both directions listed;
- the radial faces reflecting, so solid walls at `r0` and `r1`.

Patch `p`'s logical box `[0, n₁] × [0, n₂]` maps to
`θ = (p−1)π/2 + θ′x₁` and `r = r0 + r′x₂`, with `θ′ = (π/2)/n₁` and
`r′ = (r1 − r0)/n₂`. So `√g = r θ′ r′`, `A₁ = r′/(rθ′)` and
`A₂ = rθ′/r′`.

The ring has no patch corner, and an element set never reaches one, so
nothing of TreeAMR's patch-corner refusal applies.

**The exact solution** is the rotating Neumann mode
`u = R(kr) cos(mθ − kt)`, with `R(z) = J_m(z) Y_m′(kr0) − Y_m(z) J_m′(kr0)`
scaled to `R(kr0) = 1`:

- `k` is the `n`-th root of `J_m′(kr0) Y_m′(kr1) − J_m′(kr1) Y_m′(kr0)`
  (`annulus_wavenumber`), found by a scan and bisection in `Float64`
  with SpecialFunctions' Bessel functions;
- so `∂_r u = 0` on both walls;
- the pattern turns at `k/m`, so by a quarter turn every point of it has
  crossed a glued face, carrying flux through it.

`annulus_exact` is the mode as a `WithPatch` callback, and
`annulus_errors` the driver, the analogue of `wave_errors`. The driver
reports the `√g`-weighted L2 error and the physical radial spacing
`r′h`, since the logical spacing does not change with the root count.

**What a diagonal geometry does not do** (a
[full geometry](#the-seven-patch-ball) does the first three):

- **Only the identity glue.** The `d`-th gradient set's ghosts across a
  glued face come from the same set of the patch across. A glue that
  swaps axes, as a cubed sphere's does, would need them from another
  set, with a sign where an axis reverses.
- **Only diagonal metrics.** The `d`-th set holds `A_d D_d u`, which has
  no term for an off-diagonal `g^{de}`.
- **Only a separable `√g`,** for the truncation.
- **Only uniform forests on the CPU,** since no patch of the annulus is
  affine, and no particles.

### The seven-patch ball

A cubed sphere's glues swap axes, and no labelling of its patches' axes
avoids that: around a corner of the cube, three shells meet pairwise,
and asking each glue to keep every axis in place leads to a
contradiction. So the `d`-th gradient set, with ghosts along `d` only,
cannot cross them, and TreeAMR refuses its layout. A
[`FullGeometry`](@ref) carries the gradient another way, which also
lifts the diagonal metric and the separable `√g`.

**The geometry.** `geometry_frame(geo, x, p)` gives `√g` and the area
vectors `S[d] = √g ∇ξ^d` in Cartesian components, `S[d][i] = √g ∂ξ^d/∂x^i`.
The coefficient set holds `√g` and the `D²` components of `S`, filled
once at the nodes. A full geometry is the map to Cartesian space, and
the wave equation is

    √g ∂ₜv = Σ_d ∂_d F^d,     F^d = S[d] ⋅ ∇u

**The right-hand side.** Two exchanges, not `1 + D`:

    u → ufs; fill_ghosts!(ufs)                  # u's face neighbours
    gradient pass; fill_ghosts!(cartgrad)       # ∇u's face neighbours
    Laplacian pass                              # du, with v from u

- **The gradient pass** forms every `D_e u` at the node, each from `u`'s
  face ghosts along `e`, and writes the Cartesian gradient
  `V_i = Σ_e S[e][i] D_e u / √g` into `cartgrad`, one set of `D`
  variables with a ghost plane on every face (`G = 1`).
- **The exchange** carries `V` across every glue unchanged. TreeAMR's
  glue carries each variable onto itself, and a Cartesian component is
  the same number in both patches. The set's layout is the same along
  every axis, so TreeAMR takes it across the quarter turns.
- **The Laplacian pass** forms `F^d = S[d] ⋅ V` at every point of the
  wide derivative's window along `d` and differentiates it:
  `v̇ = (1/√g) Σ_d D_d F^d`. At a ghost it uses the `S[d]` of the
  block's own face node beside it. An element set's ghost sits at the
  same physical point as that node, so this is the normal flux of the
  neighbour's `∇u` through the face, in this patch's logical
  coordinates. The two patches' area vectors at a shared face point are
  the same vector up to sign, because the logical coordinates along the
  face map one to one. So the ghost's flux is the neighbour's own to
  rounding. No metric is evaluated at a ghost.

It costs twice the ghost values per right-hand side, in half the
exchanges. In 3D, per block of `N³`, `u`'s `6N²` and the gradient's
`3 · 6N²`, against `6N²` and `3 · 2N²` with a set per dimension. The
Laplacian reads one of the three components across each face.

**The energy.** `E = ½ Σ w √g (v² + |V|²)`. Its rate is
`Σ w √g v v̇ + Σ w √g V(u) ⋅ V(v) = Σ_d Σ w (v D_d F^d + F^d D_d v)`.
This vanishes because `wD` is skew wherever the ghost's flux is the
neighbour's. The off-diagonal metric enters through `S` alone and needs
no mixed derivative at a ghost: every `D_e u` is formed at an owned
node. Across the glues the invariant holds to rounding rather than
bitwise, because the two patches' area vectors at a face are computed
separately. Through the outer sphere the energy changes by the flux
that the Dirichlet data let through, or by the radiative condition's
boundary term (below). `wave_energy` takes the time for the Dirichlet
data.

**The truncation.** `√g` of a shell does not factorize, so no tensor
product of one-dimensional projections is `√g`-orthogonal. An
`ElementTruncation` holds, per element, the projection
`Ψ G_e⁻¹ Ψᵀ W_e` onto `Q_{P−1}`:

- `Ψ` is the tensor Legendre basis of `Q_{P−1}` at the element's nodes,
  `(P+1)^D × P^D`, shared by every element.
- `W_e` is the element's quadrature weights times `√g` at its nodes.
- `G_e = Ψᵀ W_e Ψ` is held as its upper Cholesky factor `U_e`.

Both are built in `Float64x2` when `T` is at most `Float64`, in
`BigFloat` otherwise (`table_type`), and rounded once; the rounded
tables are `BigFloat`'s bit for bit ([Precision](#precision)). The Gram
matrix is built by sum factorization, one dimension at a time. The build
takes 0.21 s on one thread for the 56 blocks of `P = 3` with `(2, 2)`
roots, against 1.35 s in `BigFloat`. The kernel forms
`Ψᵀ W_e a`, solves with `U_eᵀ` and `U_e` in place in the element's own
column of a scratch array, and multiplies by `Ψ`, one work item per
element. That is about `2 (P+1)^D P^D + P^{2D}` multiply-adds per
element, against `2D(P+1)^D` for the tensor form. The tables take
`P^{2D} + (P+1)^D` numbers per element: 793 at `P = 3` in 3D, about
0.4 MB per block of `16³`. The blocks are built on all threads, one per
task; each writes its own tables, so they do not depend on the thread
count.

The tables are held only for the blocks of a patch whose map is not
affine. On the cube `√g` is constant, so the element's own tensor
projector is the `√g`-orthogonal one; `ElementTruncation`'s `slot` is 0
for a cube block, whose work items take the tensor form, and otherwise
the block's index into the tables. The cube's blocks cost neither the
tables nor their build, which matters once the cube holds nested cubes.

**The time step** divides each block's flat step by the largest logical
wave speed at its nodes, `√λ_max(g^{de})` with `g^{de} = S[d] ⋅ S[e] / g`,
and takes the smallest over the blocks. On a uniform ball that is the
fastest node's, in a shell beside a corner of the cube; on a refined one
the cube's finest blocks set it where they are fine enough, and the old
bound, the finest spacing over the fastest speed anywhere, was 1.8 times
smaller on the test's ball. The shells' elements beside the cube's
edges and corners are thinner radially, since a radial line there runs
from `√3 Lc` and not from `Lc`, and sheared; with radial elements as
wide as the cube's at its faces' centres, the shells' own step is 0.15,
0.27, 0.32, 0.36 and 0.39 of the cube's root level's at `R1/Lc = 2`,
2.5, 3, 4 and 6 (measured, `P = 2`, `n = 4`). So the shells set the step
unless the cube's refinement ratio, `2^{levels−1}`, is about 3 or more
(`levels ≥ 3` at `R1 = 3Lc`).

**The outer boundary.** The ball's only unglued faces are the outer
sphere's, and TreeAMR cannot make them reflecting: its face kinds are
per `(dim, side)` for all patches, and the cube is glued on all six. A
mirror would not suit the Cartesian gradient anyway, since reflecting
a vector in a curved wall mixes its components. So a full geometry with
outer faces takes one of two conditions, through `WaveProblem`'s
`boundary`; a full geometry refuses a reflecting forest, and either
condition without a full geometry.

- **Dirichlet data**, a callback `boundary(x, t) -> (u, ∂₁u, …, ∂_D u)` of
  the physical position and the time. Both exchanges set their outer
  ghosts from it through TreeAMR's
  `boundary_by_coordinates(WithPatch(AllVariables(…)))`, and
  [`wave_rhs!`](@ref) passes its `t`.
- **A radiative condition**, [`RadiativeBoundary`](@ref)`(; κ, inverse_r)`:
  `n̂ ⋅ ∇u = -(κ ∂ₜu + u/R)` with `R` the sphere's radius
  (`outer_radius`), maximally dissipative for `κ ≥ 0`. `κ = 1` with the
  `u/R` term is Sommerfeld's condition, exact for an outgoing monopole.

**The radiative ghosts.** The wide derivative `D = d − ½(b − F)` makes
every face flux the central one, `½` of the two sides'. On an outer face
`(k, σ)`, `σ = ±1` its side, summation by parts leaves the energy the
rate `σ · ½ Σ w (v F_g + F u̇_g)` over the face's nodes, with `F` the face
node's normal flux `S[k] ⋅ ∇u`, `F_g` the ghost's and `u_g` `u`'s ghost.
The condition sets both ghosts from the interior:

- `u_g = u`, the face node's own, so that `u̇_g = v` there;
- `S[k] ⋅ V_g = 2F* − F`, so that the face's flux is
  `F* = −σ |S[k]| (κ v + u/R)`. Only that component of the ghost is read
  across the face, and `V_g` is the face node's `V` changed along `S[k]`.

The rate is then `−Σ w |S[k]| (κ v² + u v/R)`, and
`E + ½ Σ w |S[k]| u²/R` never grows; [`wave_energy`](@ref) includes the
boundary's term. On the ball `S[k]` is radial on the outer sphere: a
shell's tangential coordinate surfaces are planes through the origin and
its outer face is the sphere. So the condition needs nothing of the map
beyond the frame the Laplacian already reads.

The ghosts depend on the state, which TreeAMR's coordinate hooks cannot
read, so they are written after each exchange by two kernels of this
package, `radiative_u_kernel!` and `radiative_grad_kernel!`, one work
item per face node, on any backend. The exchanges run without a hook.
The outer faces come from the `u` schedule's own list of the ghost
regions facing outside the domain, the face regions among them, at
`WaveProblem` time.

**The ball.** `sevenpatch_forest(T, P, E; roots = (n, m), Lc, R1)` builds
the forest and its [`SevenPatchBall`](@ref):

- **Patch 1** is the cube `[−Lc, Lc]³`, of `n³` roots.
- **Patches 2–7** are the shells over its faces `(k, s)`, each of `m`
  roots along its radial dimension `k` and `n` along the other two.
- **The map** blends from the flat cube face, `f = Lc c` with `c_k = s`
  and `c_j = 2ξ_j/n − 1`, to the sphere: `x = (1 − ρ) f + ρ R1 f/|f|`,
  with `ρ = s(η)` and `η` the logical radial coordinate scaled to
  `[0, 1]`; `s(η) = η` unless the shells are graded (below).
- **The glue.** Each shell's logical dimension `j` runs along `x_j`,
  and `ξ_k` increases outward for `s = 1` and inward for `s = −1`. So
  every cube–shell glue is the identity, and every shell–shell glue a
  quarter turn exchanging the two radial dimensions. The ball has patch
  corners at the cube's edges and corners, which an element set never
  reaches.

`R1 > √3 Lc`, so that the map is one to one. The frame comes from
`ForwardDiff`'s Jacobian of the map, inverted at each node, in `T` for
the coefficients and in `Float64x2` or `BigFloat` for the truncation's
weights.

**Graded shells.** `sevenpatch_forest(…; grading = α)` takes
`s(η) = (e^{αη} − 1)/(e^α − 1)`, so that along a shell's radial line each
element is `e^{α/M}` times as wide as the one inside it, `M = mE` elements
across the shell, and the outermost about `e^α` times the innermost. The
cube–shell face reflects the jump in radial resolution across it, not
the bend of the shells' radial lines or the glue (under "The seven-patch
ball" in [Measured results](#measured-results)), so the shells can start
at the cube's own element width and still reach the sphere in few
elements, where the outgoing waves need only what resolves them. Only
the map changes: the frame, the coefficients, the truncation's tables
and the time step follow from it as on uniform shells, and the energy
invariant does not depend on it (tests). `bin/nested_ball.jl --hface`
grades from `hface` at the cube to `hshell` at the sphere, with
`α = log(hshell/hface)` and `M = (R1 − Lc) α/(hshell − hface)` rounded
up to whole blocks. One stretch serves all six shells and every radial
line; beside the cube's edges and corners, where a radial line runs from
`√3 Lc`, the elements are thinner by the same factor as on uniform
shells.

**The exact solution** is a plane wave, `u = sin(k ⋅ x − |k|t + φ)`
([`PlaneWave`](@ref)). It crosses every glue, and it is the Dirichlet
data. `sevenpatch_exact` gives `u` and `v` at the nodes, and
`sevenpatch_errors` is the driver, the analogue of `annulus_errors`. It
reports the `√g`-weighted L2 error and the cube's physical spacing
`2Lc h/n`.

**A refined cube** (`INSPIRAL-PLAN.md`'s M8b). The cube's map
`x = Lc(2ξ/n − 1)` is affine, so `√g = (2Lc/n)³` and `S[d][i] = a² δ_di`
with `a = 2Lc/n` are constants there, and the Cartesian gradient is
`V = (1/a) D u`, the flat path's gradient over a constant. The flux the
Laplacian forms, `F^d = a² V_d`, is then a constant times the `d`-th
component, and the energy's weights `√g w` a constant times the flat
ones, so the flat coupling's argument ([The energy](#the-energy)) holds
for the cube's coarse-fine faces unchanged: the coarse ghost of each
Cartesian component is the adjoint of the fine one, as it is for the
flat path's `d`-th gradient set. `cartgrad`'s ghosts on every face are
`ufs`'s layout, which a refined forest already exchanges; what TreeAMR
does across a coarse-fine face it does per variable, so the `d`-th
component crosses it as the `d`-th set would. With the identity map on
a refined brick the right-hand side is the flat one's, bit for bit (a
test).

**The cube's flat path.** On a block whose frame is one constant
diagonal at every node, `√g` and each `S[d][i]` the same at all its nodes
and `S[d][i] = 0` for `d ≠ i` exactly (`FullMetric`'s `flat`, found from
the coefficients when the problem is built), the two Cartesian kernels
take a flat path: `V_i = S[i][i] D_i u / √g` and `F^d = S[d][d] V_d`, from
the block's first node's coefficients, reading one component of `V` per
window point where the general path reads all three and the frame at
every point. It drops only products with the frame's exact zeros, so it
gives the general path's right-hand side bit for bit (a test, which also
sends a constant sheared frame through the general path). On the same
blocks the full geometry's right-hand side then costs 1.9 times the
flat one's, where it cost 7.7 ([Measured results](#measured-results)).
The cube's blocks still write and exchange all three components, since
the shells read them across the glue.

- `sevenpatch_forest(…; refined)` refines the cube as `wave_forest`'s
  `refined` refines a box, in the cube's logical coordinates `[0, n]³`;
  `nested_cubes(Val(3), n/2^levels, levels)` gives the inspiral's nested
  cubes, with `n % 4 == 0`. A region that refines a block on the cube's
  face would, through the glue's conformity, refine the shell across it,
  and is refused.
- The shells stay at the cube's root level. So the cube's root level
  has the shells' tangential spacing at their inner face, and the
  nested levels go inside it, as on nested boxes. The cube is then a
  nested box whose periodic faces are replaced by the shells and the
  radiative sphere ([Nested boxes](#nested-boxes)).
- `sevenpatch_errors` and `radiative_errors` take `refined`, and
  `bin/nested_ball.jl` sends `nested_waves.jl`'s pulse through nested
  cubes inside the ball (under "The seven-patch ball" in [Measured
  results](#measured-results)).

**What it does not do:**

- **No reflecting outer sphere,** which would need per-patch face kinds
  in TreeAMR; `κ = 0` without the `u/R` term is the Neumann wall.
- **The radiative condition is first order.** Sommerfeld's condition is
  exact for the monopole only; a wave of angular order `ℓ` reflects at
  `O(ℓ(ℓ+1)/(kR)²)`. A higher-order absorbing condition
  (Bayliss–Turkel) would read the angular derivatives on the sphere.
  **(open)** On the uniform ball the dipole's reflection is `10⁻³` of the
  pulse at `R₁ = 50`, `λ = 16`, eight times the nested boxes' outer
  face's ([The radiative sphere](#the-radiative-sphere)).
- **The shells are coarse where short waves reach them.** At `λ = 4` the
  cube–shell faces and the shells send back more than the condition
  does, and keep a fifth of the energy; a second-order condition would
  not change that. Their tangential spacing grows with the radius, and
  the scheme's central fluxes do not damp an under-resolved wave on its
  way out. What the cube's faces and the shells send back is set by
  the shells' radial elements per wavelength: at equal resolution a 1:1,
  2:1 or 4:1 jump at the face changes it by less than twice, and it
  falls about 300 times from 4 to 8 per wavelength. Graded shells hold
  until what their coarse part sends back arrives, and what stays behind
  is set by the outermost radial elements, which need about 16 per
  wavelength, so at equal cost uniform shells do as well. Radial elements of four per wavelength, as on the nested boxes'
  coarsest level, leave `1.3e-3` of the energy instead
  ([The seven-patch ball](#the-seven-patch-ball-1) under Measured results,
  "The pulse at M3b's scale" and "What the cube–shell face sends
  back"; [Particles in the ball](#particles-in-the-ball-1), "What the
  transitions send back").
- **Refinement only in the cube,** where the map is affine, and on the
  CPU. The particles run in the cube ([Particles in the
  ball](#particles-in-the-ball), `INSPIRAL-PLAN.md`'s M8c).

### The thirteen-patch ball

The seven-patch ball's shells blend the flat cube face into the sphere,
so their radial lines are not the shells' coordinate lines' only virtue:
their `r = const` surfaces are not spheres, their radial spacing depends
on the angle, and their `√g` does not factorize, which costs a dense
table per element ([The seven-patch ball](#the-seven-patch-ball)). The
thirteen-patch ball keeps the seven-patch ball out to a middle sphere
`|x| = Rm` and adds six shells from there to `R1` whose radial
coordinate is exactly radial.

**The ball.** `thirteenpatch_forest(T, P, E; roots = (n, m, m′), Lc, Rm,
R1)` builds the forest and its [`ThirteenPatchBall`](@ref):

- **Patches 1–7** are the seven-patch ball's cube and shells, with `Rm`
  for `R1` and `m` radial roots, the same map bit for bit (both call
  `blended_shell`), ungraded: `sevenpatch_errors` and `radiative_errors`
  refuse a `grading` with `Rm`.
- **Patches 8–13** are the outer shells over the same faces `(k, s)` in
  the same order, of `m′` roots along `k` and `n` along the other two:
  `x = r(ξ_k) c/|c|`, `c_k = s`, `c_j = 2ξ_j/n − 1`, and
  `r = Rm + (R1 − Rm)ρ` with `ρ` the logical radial coordinate scaled to
  `[0, 1]`. So `ξ_k` is a function of `|x|` alone, and the other two of
  `x/|x|` alone.
- **The glue.** The cube to each inner shell and each inner shell to the
  outer shell over the same face by the identity, since both layers'
  angular coordinates are the same function of `x/|x|` on the middle
  sphere; within each layer the seven-patch ball's quarter turns. The
  ball has patch edges where four patches meet along the middle sphere,
  which an element set never reaches either.

`Rm > √3 Lc` and `R1 > Rm`. The angles are equidistant in the face's
tangent, as on the seven-patch ball's sphere, not equiangular: an
equiangular outer layer would need its inner layer to blend from the
flat face to the equiangular sphere, and the inner shells would no
longer be the seven-patch ball's. Everything else, the Cartesian
gradient, the energy, the radiative sphere, the refined cube and the
time step, is the seven-patch ball's; the frame of the outer shells
comes from `ForwardDiff` as there. On the outer sphere `S[k]` is radial
on both balls; here it is radial on every `r = const` sphere of the
outer layer, and the other two area vectors are tangential.

**A volume element that factorizes.** On an outer shell the Jacobian's
columns are `r′ c/|c|` along `k` and `r ∂_j(c/|c|)` across it, so

    √g = r² r′ ⋅ (2/n)² (1 + c_a² + c_b²)^{−3/2},

`r′ = (R1 − Rm)/m′`: a radial factor times the gnomonic projection's
area element, the same function of `(ξ_a, ξ_b)` on all six. A full
geometry says so through an optional interface:
`factored_volume(geo, p)` names the dimension `k` (0 where `√g` does not
factorize, the default), `radial_volume(geo, x_k, p)` and
`angular_volume(geo, x_⊥, p)` are the two factors, and
`angular_class(geo, p)` names the patches whose angular factor is one
function, which share their angular tables. The factors must multiply to
`geometry_frame`'s `√g` to rounding (a test).

**The factored truncation.** With `√g = R(x_k) Ω(x_⊥)` the weights
`ŵ √g` at an element's nodes are `ŵ_k R` along `k` times `ŵ_⊥ Ω` across
it, and `Q_{P−1}` is `Q_{P−1}` along `k` times `Q_{P−1}` across. The
orthogonal projection onto a product of subspaces in a product inner
product is the product of the two projections. So on the outer shells
the truncation is

- along `k`, the rank-one pair `I − φ ⊗ (ŵ R φ)/γ` of [Truncation with a
  metric](#truncation-with-a-metric), per block and element along `k`;
- across `k`, on each of the element's `P + 1` planes, the
  `(D−1)`-dimensional `Ψ_⊥ G⁻¹ Ψ_⊥ᵀ W_⊥` of the seven-patch ball's
  truncation, with the Cholesky factor of `G = Ψ_⊥ᵀ W_⊥ Ψ_⊥`.

`FactoredTruncation`, `ElementTruncation`'s `factored`, holds both. The
angular tables are held once per angular class, position across `k` and
spacing: every block of a column along `k` and all six outer shells share
them, `n²E²` elements' worth on a uniform ball whatever `m′`. The radial
pairs are `2(P+1)` numbers per element along `k`. Both are built in
`table_type(T)` and rounded once, `BigFloat`'s bit for bit (a test). The
kernel, `factored_project!`, takes `k` as a `Val`, applies the pair along
`k`, then on each plane forms `Ψ_⊥ᵀ W_⊥ a`, solves with `Uᵀ` and `U` in
the element's own column of a scratch array, and multiplies by `Ψ_⊥`.
That is about `2(P+1)^D + (P+1)(2(P+1)^{D−1}P^{D−1} + P^{2(D−1)})`
multiply-adds per element, 1600 at `P = 3` against the per-element
projection's 4200, and the tables per element of the outer shells shrink
from 793 numbers to the radial pair's 8 and a share of the angular ones.
It equals the per-element projection of the same map to rounding (a
test, which builds the latter through a wrapper geometry that declares no
factorization).

The inner shells keep their per-element tables, and the cube its
element projector: `slot[b]` is nonzero for a per-element block,
`factored.slot[b]` for a factored one, and both are 0 on the cube.

**The step.** The inner shells set it, as the seven-patch ball's shells
do: they are thin beside the cube's corners, between `√3 Lc` and `Rm`,
and their own step is 0.15 of the cube's at `Rm = 2Lc` and 0.32 at
`3Lc`. The outer shells' is the cube's from `Rm = 3Lc` on (under "The
thirteen-patch ball" in [Measured results](#measured-results)). So a
middle sphere of `Rm ≈ 3Lc` keeps the inner layer's shear and step where
the seven-patch ball has them, and the outer layer costs no step.
Radially wider elements in the inner shells lift the step further, to
about 0.55 of the cube's at three to four times the cube's width.

**The drivers.** `sevenpatch_errors` and `radiative_errors` take `Rm`,
which makes the ball the thirteen-patch one with 3-tuple roots;
`bin/sevenpatch.jl --Rm=2` runs them with `(2s, s m1, s m2)` roots, and
`bin/sphere_waves.jl --Rm --m2` sends M8a's pulse through it.

**What it does not do:** refinement in the shells, as on the seven-patch
ball (the outer shells' map is not affine, though their metric is
block-diagonal); a radial map other than linear in `r`; equiangular
angles; a higher-order absorbing condition on its spherical outer layer,
for which it is the natural place (**(open)**).

## Refined forests

`wave_forest(T, Val(D), P, E; refined)` makes the static two-level
forest TreeWave's `sinewave.jl` makes: the blocks whose centres lie in a
region are refined once, and the forest is balanced. `refined = true`
takes the middle half of the box, `(L/4, 3L/4)^D`, which holds a block
centre from `roots = 3` on; a tuple of `D` intervals gives any region,
so that refinement can reach a wall of a reflecting box. A vector of
such regions, one per level above the root level, refines level by
level: region `k` refines the leaves of level `k - 1` whose centres lie
in it, and the forest is balanced after each; `nested_cubes` builds the
nested boxes of the inspiral that way ([Nested boxes](#nested-boxes)).
`wave_errors` and `reflect_errors` pass it through. Nothing else is particular to a
refined forest: the kernels read each block's own spacing, TreeAMR's
element-local operators fill the coarse-fine ghosts, the quadrature
weights each block by its own spacing, and the time step is the finest
level's ([Time step](#time-step)).

The design was settled with TreeAMR's element centering, its milestone
M16; TreeAMR's `CODE.md` ("Centerings", "Operators") has the operators
and the argument for them from the mesh's side.

### The coupling

`D_d = d - ½(b - F)` per element, and `F` reads the neighbour's face node
across each element face, at a block face the ghost. Across a
coarse-fine face normal to `d`, with `M_c` and `M_f` the face
quadratures (the tensor Gauss–Lobatto weights of the tangential
dimensions, each side's own), TreeAMR's `ElementLocal` operators make
the ghost:

- **normal to the face**, for every kind, the neighbour's face-adjacent
  owned plane: injection. The ghost sits at the face, on the other
  side, and so does that plane;
- **tangentially, a fine ghost from coarse**: `I`, the coarse element's
  degree-`P` polynomial at the fine nodes, exact to degree `P`;
- **tangentially, a coarse ghost from fine**: `R = M_c⁻¹ Iᵀ M_f`, over the
  `2(P+1)` fine nodes that cover a coarse element. It conserves `Σ w u`,
  and it is exact to degree `P - 1`, not `P`.

In 1D the face is a point and all three are injection, so a 1D
two-level forest is the uniform scheme on a non-uniform element mesh.
The same `I` and `R` serve `u`'s exchange and each gradient's, under a
mirror too. TreeAMR fills an element set's faces only, in one stage;
the right-hand side reads no edge or corner ghost, which a test checks
by poisoning them with `NaN`. So `D_d` is exact on data of degree `P`
along `d` and `P - 1` across it everywhere, and of degree `P` across it
at the fine nodes but not at the coarse ones (a test).

### The energy

The discrete energy `E = ½ Σ w (v² + Σ_d (D_d u)²)` is an exact
invariant of the semi-discrete system on a refined forest, as on a
uniform one, with or without truncation. The uniform prototype left
this open; the coarse ghost was chosen to make it so:

- The own-element part `W(d - ½b)` is skew by the Gauss–Lobatto
  summation-by-parts property, element by element, whatever the
  element's width.
- What is left are the coupling blocks across faces, and `WD` is skew
  exactly when, across every face, the block by which the coarse side
  reads the fine values is minus the transpose of the block by which
  the fine side reads the coarse ones: `W_c D_cf = -(W_f D_fc)ᵀ`.
- Normal to the face, a face node's weight `hₑŵ₀/2 = h/P` times the face
  term's coefficient `P/(2h)` is `½` on either side, whatever `h`, so the
  condition reduces to the tangential one, `M_c R = Iᵀ M_f`. That is how
  `R` is defined: the coarse ghost is the adjoint of the fine one in the
  quadrature.

Then `⟨g, D_d u⟩_w = -⟨D_d g, u⟩_w` for any `u` and `g` on the whole
forest, the Laplacian `Σ_d D_d D_d` is self-adjoint and negative
semi-definite in the same inner product, and `dE/dt = 0`; the truncation
projector is self-adjoint per element and changes nothing. Measured, the
skew-adjointness residual is about `1e-18` relative to its terms in 1D
to 3D, periodic and reflecting, and over a run the energy is lost to RK4
only, at its rate ([Refined forests](#refined-forests-1) under
"Measured results").

Any other coarse ghost breaks this. The exact `L²` projection in `R`'s
place, which keeps degree `P`, gives a relative rate `(dE/dt)/E` of
`3e-7` to `1e-6` on a rough state in 2D at `P = 3`, and the standing mode
then *gains* energy, `3e-5` of it over a quarter period at `P = 2`
(`roots = 8`); this was measured by an experimental TreeAMR, not in the
package.

### Accuracy

Over the box, the standing mode's L2 error converges at order `P` on a
two-level forest, as on a uniform one, in 1D and 2D for `P = 2, 3, 4`,
and lies between the uniform coarse and fine runs'. That bracket says
little, since the coarse part of the box sets the norm: with the middle
half refined, a 2D error is `0.86–0.92` of the coarse run's, where the
coarse three quarters alone would give `√(3/4) = 0.87`. The claim that
refinement helps is the error *inside* the refined region, which lies
between the uniform runs' there in L2, in 1D and 2D, and in L∞ in 1D.
Tables under [Refined forests](#refined-forests-1).

A uniform forest is not always the upper bound. At a full period the
uniform runs at `P = 3` converge faster than order `P`, by a
cancellation a two-level forest does not keep. In 1D, where the coupling
is plain injection, the two-level error then still converges at order
`P` or better, `3.66` and `3.83`, but is `1.2` to `4` times the uniform
coarse run's, at one and four periods and `roots = 4` to `16`.

**A larger error in the coarse part (1D).** At `P = 2` the L∞ error of
the two-level forest can exceed the uniform coarse run's, `0.310`
against `0.275` at `roots = 4`. It is in the coarse part, in `v`, and it
is not a degree loss, which 1D cannot have. The coarse part's L2 error
is `1.11`, `1.15` and `1.13` times the uniform coarse run's there at
`roots = 4, 8, 16`: a fixed fraction, converging at order `P` with the
rest, and the L∞ ratio over the box is `1.13`, `1.04`, `0.96` and `1.21`
at `roots = 4` to `32`. The standing mode is not an eigenmode of the
two-level operator; the coarse-fine faces scatter the mismatch between
the two levels' discrete solutions back into the coarse part, and that
mismatch is the size of the coarse error. At `P = 3` and `4` the
fraction is between `0.91` and `1.01`. The L∞ norm, being local, follows
the coarse part. Refining the middle half does what it should, where it
should: inside it the L2 error is close to the uniform fine run's.

**The coarse ghost's degree loss in `D ≥ 2` (open).** `R` is exact to
degree `P - 1` tangentially, and in 2D that costs the L∞ error part of
an order, while the L2 error over the box keeps order `P` at a quarter
period:

- With the middle half refined, the L∞ error converges at `2.3–2.7`
  instead of 3 at `P = 3` and at `3.5–3.8` at `P = 4` from `roots = 8`
  on, and at `1.3–1.8` at `P = 2` from `roots = 16` on. Its maximum
  moves into the refined region, at fine nodes, and there it leaves the
  bracket: `9.6e-4` against the uniform coarse run's `5.8e-4` at
  `P = 3`, `roots = 16`.
- A refined stripe, with coarse-fine faces but no corners of the
  refined region, shows the same, so it is the faces.
- With the exact `L²` projection in `R`'s place (the experimental TreeAMR
  above) the same runs converge at order `P` in L∞ too, `2.03`, `3.06`
  and `3.90` in the stripe's fine part at the finest pair; the energy is
  then not conserved.
- Where the regular error is small, it shows in L2 too. At a full
  period, where the uniform run at `P = 3` converges faster than order
  `P` (4.1 and 5.1 at the finer pairs), the two-level forest's L2 error
  converges at `2.92, 2.65, 2.55` and is 45 times the uniform coarse
  run's at `roots = 32`; with the exact projection it converges at
  `3.7` and is 5 times. After four periods, at `P = 3` and `roots = 8`
  with a refined stripe, the L2 error is `2.0e-4` against the uniform
  coarse run's `9.5e-5` (the exact projection's: `9.3e-5`).

So the energy-compatible ghost buys an exact invariant and costs, in
`D ≥ 2`, about half an order of the local error at the coarse-fine
faces, which then travels. `R` is kept for the invariant. The two
alternatives, the exact projection (order back,
energy growing) and an order-preserving pair through a finer mortar,
are recorded in TreeAMR's `CODE.md` ("What the element centering leaves
open"), where either would be built. In 1D nothing of it shows, nor for
the reflecting box's `m = 1` mode below.

**Walls.** On a reflecting box with the corner `(0, L/2)^D` refined, so
that coarse-fine faces meet the walls, the Neumann mode converges at
order `P` in L2, and in 2D in L∞ too, the L2 error in the refined
corner lies between the uniform runs', and the energy is lost to RK4
only. That mode, `cos(πx_d)`, vanishes on the coarse-fine faces at
`x_d = 1/2`, which hides the degree loss; with `m = 2` the L∞ error at
`P = 3` converges at `2.38` and `2.34`, as in the periodic box.

**Time step.** RK4's limit on a two-level forest, at the finest spacing,
is the uniform forest's to within 2% in 1D and 2D and 7% above it in 3D
at `P = 1` ([The RK4 limit](#the-rk4-limit)): the coarse-fine faces add
no stiffer mode, and `oldg_timestep`'s finest-level step is safe.

### What a refined forest does not run

- **The particles off the finest level.** The transfer's distances
  (`rnear`, `rfar`, the graded bands) are in units of the finest element
  width, its near and graded elements are classified in it, and
  `project_near!` divides by its weights, so on a coarser element every
  one of them would be off by the ratio of the spacings, and the
  quadrature silently too coarse. `InspiralProblem`, `project_source!`
  and the pairing therefore refuse a source's ball or a particle's
  support that reaches a block coarser than the finest; elsewhere the
  forest may be refined ([Nested boxes](#nested-boxes)).
- **Point interpolation.** TreeAMR's `interpolate` refuses an element
  set, which needs a basis that maps a position to its element's
  polynomial (**(open)** in TreeAMR); nothing here uses it.
- **`test/helpers/reference.jl`'s global arrays**, which are
  uniform-only; the refined tests use quadrature inner products instead.

## Adaptive refinement

The forest follows the solution: [`src/refinement.jl`](src/refinement.jl)
holds the criterion, and `adaptive_blast` in
[`src/blast.jl`](src/blast.jl) is TreeWave's `track_blast` cycle for
OLDG. The split is TreeAMR's, as in TreeWave: the application reduces
its own indicator to one flag per block, and `regrid!` balances the
forest, dilates the flagged boxes by the buffer and moves the state set.
TreeAMR refines an element set by the coarse element's polynomial and
coarsens it by the exact `L²` projection, so a regrid keeps the
Gauss–Lobatto integral `Σ w u` of every variable (a test, to `1e-13`).
Measurements are under [Adaptive refinement](#adaptive-refinement-1) in
"Measured results".

### The indicator

`modal_indicator(fs, el; mode)` scores each element by its Legendre
coefficients along every line, in every dimension, relative to the
global peak `A = max|u|`:

    τ = max over lines and m = 1 … mode of ((2m - 1)!! |c_m| / A)^(mode/m) / (2mode - 1)!!

For smooth data `c_m ≈ (hₑ/2)^m f⁽ᵐ⁾/(2m - 1)!!`, so each term is the
estimate mode `m` gives of mode `mode`'s amplitude, all of them `hₑ^mode`;
on a single Fourier mode they agree, and `τ` is `|c_mode|` itself (to
`1e-12`, a test). The single mode's amplitude is `mode_amplitude`.

**Which mode.** Without truncation the last mode is `u`'s top one, `P`.
With truncation `∂ₜu = v` and `v` has no mode of degree `P` in any
dimension, so every coefficient of `u` of degree `P` along a line is
constant in time: it is the initial data's, or what the last regrid put
there, and does not follow the wave. On the blast wave the top mode of a
level-1 block the ring had crossed was `7.03e-6` at `t = 0.1` and at
`t = 0.4`, with the ring's amplitude there `0.14`; refining on it left
the ring on coarse blocks and kept the start's refinement for good. The
truncated scheme therefore reads `mode = P - 1`, the last mode that
moves, and the plain one `mode = P`. Mode 0, the mean, is refused, so
the truncated scheme cannot adapt at `P = 1`. The mode is the caller's
to give, with no default.

**Why every mode up to it.** A single coefficient is not monotone in the
spacing before the mesh resolves the data: on an element wider than the
feature the coefficients stop falling with the degree, and one of them
can cross zero. The blast wave's Gaussian, centred on an element corner,
scores `2.8e-2` in mode 2 at `hₑ = 1.56σ` and `5.7e-2` at `0.78σ`; at
`refine_tol = 3e-2` the single mode passed the root mesh as resolved,
and the run's error reached 7.4. With the lower modes in, it would take
every mode crossing zero at once: over `hₑ/σ` from 1 to 6 the indicator
never falls below its value at `hₑ = σ`, and at `refine_tol = 3e-2` the
initial adaptation never stops on a mesh coarser than `0.42σ` at the
centre at `P = 3`, where the single mode stopped at `1.56σ` to `3.12σ`
in 10 of 180 cases (`σ = 0.04` to `0.12`, `roots = 2` to 8, modes 2
and 3). On resolved data the two agree, and so do the meshes they build.
The weights are what makes that so: without them `c_1^mode` overstates
smooth data by `(2mode - 1)!!` (measured 3.0, 15 and 105 for modes 2, 3,
4) and refines a sine wave three to a hundred times too early. The
alternatives measured against this are in "Measured results" and in
`HISTORY.md`.

The reference amplitude is the global peak at the time of the call, a
`mesh_mapreduce`, as TreeWave's `field_scales` is refreshed at every
regrid: a scale-free indicator scores a negligible tail like a feature
(TreeWave's measurement), and a peak frozen at `t = 0` measured worse
here: the ring's score falls as it spreads, and blocks around it coarsen. `u` alone is read; `v` starts at zero.

### The verdict

`refine_mark` is TreeWave's, with the element as the unit: `(Refine,
box)` where an element is above `refine_tol` below the cap, `(Keep,
box)` where one is above `coarsen_tol`, `Coarsen` otherwise above level
0. The box covers the nodes of the elements above `coarsen_tol`, so that
a block at the cap still recruits its neighbours to its level around the
feature. `refine_flags` computes the indicator once, by block owner, and
hands `flag_blocks`, which calls back concurrently, a callback that only
reads its block's slice. `refinement_buffer` is TreeWave's,
`⌈chunk/h_cap⌉ + 1` points, refused above `N`.

**The thresholds.** Matching the uniform run at the cap's spacing takes
two conditions, both measured:

- `refine_tol` low enough that the initial adaptation reaches the cap:
  `1e-2` for the blast wave at `P = 3` and at `P = 4` with cap 2, `1e-3`
  at `P = 4` with cap 3. The indicator falls as `hₑ^(P-1)`, so the value
  depends on `P` and on how far the cap is below the root level.
- `coarsen_tol` three orders below it, far wider than TreeWave's factor
  of 4. A block whose data are above the run's error but below
  `coarsen_tol` sits coarser than the cap and recruits no neighbours, and
  the ring then reaches data already evolved there, which a later regrid
  refines. **Refining evolved data costs accuracy.** At `P = 4`, cap 3,
  `refine_tol = 3e-3`, the start stopped at level 2, and as the global
  peak decayed the centre went to level 3 at `t = 0.075`: the transfer
  left `v`'s error at the nodes as it was, `8.3e-3`, and one chunk later
  it was `0.124`, with the energy up `7.6e-6`; the same mesh started from
  exact data reached `1.9e-3`. That is consistent with the evolved data's
  jumps across element faces, which a finer element weights by `1/hₑ` in
  its face terms and which the energy-conserving scheme never damps. The
  run ended 290 times the uniform run's error.

The recommended values, `refine_tol` as above and `coarsen_tol =
refine_tol/1000`, keep L∞ within `1.003` and L2 within `1.002` of the
uniform run at the cap for `P = 3, 4` and caps 2 and 3, at 61–79% of its
node-steps to `t = 0.2` and 79–90% to `t = 0.4`, by when the ring fills
the unit box. A factor 10 less between the thresholds already costs up
to 1.5 in L∞ and 1.6 in L2 at cap 3. That is a far better error than TreeWave's 1.41 at 80%
of the points, and a smaller saving: the narrow band is what keeps the
error.

**The wake.** Behind the ring the 2D solution has a real wake (no
Huygens principle): the exact solution at `t = 0.4` scores `2.1e-3` at
level 2 there at `P = 3`, and `1.2e-4` at `P = 4`, both above the
recommended `coarsen_tol`. So the wake stays at the cap, at cap 2 and 3
alike, and the indicator is right to keep it; it coarsens only at
`coarsen_tol ≥ 1e-3`, in runs that are 3–8 times off the uniform one.
The indicator's lower modes change nothing there, since on resolved data
it is the single mode.

### The driver

`adaptive_blast(T; P, E, roots, maxlevel_cap, refine_tol, coarsen_tol,
chunk, …)` has no defaults for the thresholds, the cap or the chunk:

1. TreeAMR's `adapt_to_initial_data!` builds the initial hierarchy,
   flagging and re-sampling the initial data on each new mesh, and the
   initial `v` is truncated.
2. The run goes in chunks of `chunk`, each a fresh `wave_integrator` with
   the step from the current finest spacing: IMEXRungeKutta has no
   `reinit!`, and the state vector's length changes with the mesh.
3. After every chunk but the last: `scatter!` the state into the state
   set, flag, `regrid!` with the buffer, and if the mesh changed, rebuild
   the problem with `WaveProblem(fs, el)` (the other sets and schedules
   belong to the old layout), `gather!`, and `truncate_state!`.

The truncation after the regrid is needed: refining keeps `v` in
`Q_{P-1}`, but coarsening projects two fine polynomials onto one of
degree `P` and brings `v`'s top mode back (a test, above `1e-3`).

**The chunk and the buffer.** The chunk barely matters at the derived
buffer: from `0.0125` to `0.05` at cap 2 and `0.00625` to `0.025` at cap
3 the error stays within `0.993–1.012` of the uniform run's, and shorter
chunks only regrid more often to the same effect, most of their regrids
leaving the mesh alone. The longest chunk the buffer allows is the
cheapest: `0.05` at cap 2 (`buffer = 8 = N` at `P = 3`, 9 of `N = 10` at
`P = 4`) and `0.025` at cap 3. No buffer is fatal (1.2 to 78 times the
error); 2 to 4 points cost up to 1.10.

**Energy at regrids.** Within a chunk the energy is the semi-discrete
system's invariant, and only RK4 loses any (`7.1e-10` per chunk of
`0.05` at `P = 3`, cap 2). A regrid changes the operator and so the
energy; at the recommended thresholds by at most `3e-11` of it, and a
regrid that leaves the mesh alone leaves the state bit for bit. Runs
that refine evolved data jump by `1e-10` to `2e-3`, and the size of the
jump does not order them by their error, so it is no diagnostic.

## Truncation

The paper holds each conjugate variable one degree below the primary
ones (§II I): at every integrator substep the coefficient of the `P`-th
Legendre mode of `v` is set to zero. That is done here literally, in
the state, through the integrator's limiter hooks: the API an integrator
offers for putting a state back into its valid region, which TreeHydro
uses to reset its atmosphere. `truncate_stage!` is the limiter, and
`truncate_state!` the projection it applies. `wave_integrator` installs
it as both of IMEXRungeKutta's hooks:

    init(prob, RK4(); dt, stage_limiter = truncate_stage!,
         step_limiter = truncate_stage!, partition = state_partition(fs, u0))

IMEXRungeKutta calls the stage limiter on every stage value the
right-hand side reads except the first, which is the step's starting
state `uⁿ`, and the step limiter on the step's result, which is the next
step's `uⁿ`. The limiters do not reach the state the integrator starts
from, so `initial_state` truncates the initial `v` itself. So every state
the right-hand side sees and every step's result has `v` truncated, at
one truncation per right-hand side: four of each per RK4 step. The
drivers (`wave_errors`, `uniform_blast`) go through `wave_integrator`, so
a run cannot leave the limiters out.

The right-hand side computes `∂ₜv = ∇²u` without projecting it, and the
scheme does not rely on the stages' linearity to keep `v` truncated: the
mode is set to zero wherever it is evaluated.
`evolution_tests.jl` checks every stage and every step, and checks that
RK4 without the limiters leaves the mode in, so it is the limiter that
removes it.

The one-dimensional projector is `Π = I - |L_P⟩⟨L_P|/γ` in the
quadrature inner product, where Legendre modes of different degree are
discretely orthogonal. In several dimensions the projector is the tensor
product `Π ⊗ … ⊗ Π`, which removes every mode whose degree is `P` in
*any* dimension, so `v` lives in `Q_{P-1}`. The paper's text describes
one dimension only.

The kernel applies it in place, one work item per element, one
dimension at a time, and as a rank-one update:
`Π = I - topmode ⊗ topdual`, with `topmode = L_P(ξᵢ)` and
`topdual = ŵⱼ L_P(ξⱼ)/γ` (both in `Element`, from `BigFloat`). Along
each line of the element that is a dot product and an update, about
`2D` multiply-adds per node, where the tensor product as a matrix costs
`(P+1)^D` (64 at `P = 3` in 3D) and needed a copy of `v` to read from.
The dimensions commute and run in a fixed order, so the result does not
depend on the thread count, and it equals the matrix form to roundoff
(a test). On the laptop (3D, `P = 3`, 512 blocks of `16³`, one thread)
a truncation takes 3 ms; `HISTORY.md` ("Truncation") has what the
matrix form cost.

On a geometry the projector is the `√g`-orthogonal one, with a
rank-one pair per line ([Truncation with a
metric](#truncation-with-a-metric)).

`truncate=false` gives the plain scheme with both variables at degree
`P`. What each costs is under [Convergence](#convergence). In short,
truncation gives a clean order `P` for `u` and `v` alike. Without it,
`u` is more accurate and often converges faster, but `v` converges
irregularly and more slowly. The default is the paper's scheme.
Truncation also removes a spurious branch that carries long waves at
three times the speed of light; with it the fastest group velocity is
1.58 ([Why the error outruns light](#why-the-error-outruns-light)).

## Time step

`oldg_timestep(p; cfl)` is `cfl · hₑ/(P+1)²`, the paper's DG step
(eq. 64), which is `cfl · h/(P+1)` in the mesh's spacing. The integrator
takes `⌈(t1 - t0)/dt⌉` equal steps, so the step it takes is at most
this. Measured, RK4
is stable up to `cfl ≈ 5` in one dimension for every `P` from 1 to 6,
and the limit falls as `1/√D` (the Laplacian's spectral radius adds over
dimensions); see [The RK4 limit](#the-rk4-limit). The drivers default to
`cfl = 1/2`. On a refined forest `hₑ` is the finest level's, and the
limit there is the uniform forest's at that spacing, to a few per cent.
On a geometry `hₑ` is logical and each block's step is divided by the
largest logical wave speed at its nodes; the step is the smallest over
the blocks ([The metric](#the-metric), [The seven-patch
ball](#the-seven-patch-ball)).

RK4's error is fourth order in `dt ∝ h`, so beyond `P = 4` it eventually
dominates the spatial error. A convergence study at higher order needs a
smaller `cfl` or a higher-order `alg`. At `P = 5` and `cfl = 1/2` the
rates over the measured resolutions are still 5.

## The blast wave

[`src/blast.jl`](src/blast.jl) is TreeWave's radial blast wave in 2D: a
Gaussian peak `exp(-(r/σ)²)` at rest in the middle of the periodic unit
box, `σ = 0.08`, evolved to `t = 0.4`. It splits, the ingoing half passes
through the origin, and a single ring expands, losing amplitude to
geometric spreading with a wake behind it. On a uniform forest it is the
case whose feature is aligned with nothing, so it crosses element and
block faces at every angle; that is what it adds to the sine mode.

The exact solution is TreeWave's: the inverse Hankel transform of the
Gaussian, `J₀(kr)` tabulated once on an `(r, k)` grid in `Float64`
(`blast_reference`), contracted against `cos(kt)` and `sin(kt)` for each
time (`blast_radial_table`), and summed over the periodic images of the
source (`blast_exact`), since a ring that reaches the corners of the box
is as close to an image as to the source. Its quadrature error, about
`1e-6`, is below every error measured against it; `blast_tests.jl` checks
it against the initial data at `t = 0`.

`uniform_blast` runs it with the same truncating RK4 as `wave_errors`,
and takes an `observer(p, t, u, ue)` called at `nsnapshots` times with
the state and the exact state at the same nodes. `adaptive_blast` runs
the same case on a forest that follows the ring ([Adaptive
refinement](#adaptive-refinement)), with the same observer. What
TreeWave's version has and this one does not: the indicator's own
scales and its panel, the coverage measure, and the backend, centering
and type options of its viewer.

## The viewer

`bin/visualize2d.jl` draws the blast wave, in an environment of its own
(`bin/Project.toml`, with CairoMakie and SixelTerm) so that CairoMakie is
not a dependency of the package, as in TreeWave:

    julia --project=bin bin/visualize2d.jl [--P=4] [--E=2] [--roots=16] [--plain]
    julia --project=bin bin/visualize2d.jl --adaptive [--roots=4] [--cap=2]

It writes `bin/output/blast_2d.png` (`blast_2d_plain.png` with
`--plain`, `blast_2d_adaptive.png` with `--adaptive`) and shows it
inline on a terminal. `--adaptive` runs `adaptive_blast` from 4 × 4 root
blocks up to level 2 at the recommended thresholds (`1e-2`, `1e-5`,
chunk `0.05`), the same finest spacing as the uniform default, and
colours the block faces by level, TreeWave's colours; at `P = 4` its
error of `u` at `t = 0.4` is the uniform run's, `1.79e-4` in L∞, at 88%
of its node-steps. One figure, three parts:

- a filmstrip of `u` at four times. Each block is one heatmap on cells
  around its nodes: within an element a node's cell runs to the
  midpoints with its neighbours, and a face node's cell ends at the face,
  so the two nodes of a face each get the half-cell on their own side and
  the cells tile the block. Element faces are drawn faintly and block
  faces on top;
- `u` against the minimum-image radius at every node of the final
  frame, face nodes and interior nodes apart, against the exact
  free-space profile out to `L/2`. A jump across a face shows as a face
  node off the curve; past `L/2` the ring meets its own periodic images
  and the exact solution stops being radial too;
- the L∞ and L2 errors of `u` against the exact ring, and the energy
  lost, over time; with `--adaptive` its modulus, since a regrid may
  raise it.

The run comes from `uniform_blast`'s or `adaptive_blast`'s observer, so
the script has no time-stepping loop of its own.

`bin/visualize_annulus.jl` draws the four-patch annulus ([The
annulus](#the-annulus)) in the same environment, in physical `(x, y)`:

    julia --project=bin bin/visualize_annulus.jl [--P=4] [--E=2] [--roots=4,2] [--m=3] [--sigma=0.12] [--plain]

It writes `bin/output/annulus_2d.png` (`annulus_2d_plain.png` with
`--plain`) in about half a minute on four threads. Each element's
polynomial is drawn, sampled on 12 × 12 points by its Lagrange basis at
its nodes and mapped by `physical_coordinates`, with the element faces
faintly, the block faces, the walls, and the four glued faces bold. The
defaults are chosen to show the glue rather than to converge: `r ∈ [1,
2]` as in the suite; `(4, 2)` roots per patch of `2 × 2` elements at
`P = 4`, 32 elements around and 4 across, coarse enough that the curved
element grid stays visible and the time step (`3.9e-3`, set at the inner
wall) keeps both runs to a few thousand steps. Three rows:

- a Gaussian pulse at rest, `σ = 0.12` (about half an element), at
  `r = 1.5`, `θ = π/8`, nearer the glue at `θ = 0` than the one at
  `π/2`, at `t = 0, 0.75, 2, 4`: it reflects off both walls and crosses
  the glued faces into patches 4, 2 and 3 obliquely. It has no exact
  solution; nothing reflecting off or bending at a glued face is what
  to look for;
- the rotating Neumann mode `m = 3`, three lobe pairs on four patches, so
  that each glue sits at a different phase of the pattern, at `t = 0`
  and a quarter turn later, and its pointwise error then on a log scale.
  The error is the same element-scale pattern in every patch, at most
  `2.5e-4` of an amplitude of 1.6, with nothing at the glued faces;
- the energy change of both runs and the mode's L2 and L∞ errors over a
  full turn. The energy changes by RK4's `dt⁵` alone: the pulse's loss,
  `5.9e-7` by `t = 4`, falls 32 times when the step is halved, with or
  without truncation. With truncation the mode's error swells to `1e-4`
  in L2 and shrinks back with the period `2π/k` rather than growing:
  truncation freezes `u`'s top mode at its initial value
  ([Truncation](#truncation)), and the exact mode's top mode turns away
  from it and back once a period. With `--plain` the error stays near
  `1e-5`.

CI renders both blast-wave schemes and the annulus, and keeps the
figures.

## Precision

The nodes are irrational from `P = 3` on, so TreeWave's rule of exact
rational literals cannot hold for the tables. `Element(T, P)` builds
nodes, weights, derivative and projector in 512-bit `BigFloat` and
rounds each to `T` once. Each type's table is the correctly rounded
`BigFloat` one, not the `Float64` one converted. The nodes are
symmetrized before rounding, so `ξᵢ == -ξ_{P-i}` holds bit for bit.

The full geometry's per-element truncation tables (`element_truncation`,
[The seven-patch ball](#the-seven-patch-ball)) are the exception, for
their cost: built per element from the map's Jacobian at every node, in
`BigFloat` they made the ball's start-up. For a `T` no wider than
`Float64` they are built in MultiFloats' `Float64x2`, about 106 bits,
from the `BigFloat` nodes and weights rounded to it, and rounded to `T`
once (`table_type`). The build needs only `+ − × /` and `sqrt` (the
Jacobian through `ForwardDiff`, `det`, `inv`, Cholesky), which
`Float64x2` has to about `10⁻³²`; a test checks that the rounded tables
equal `BigFloat`'s bit for bit. It is 6.4 to 7.5 times faster: on the
laptop, the local ball's 24 576 shell elements (`bin/nested_ball.jl
--levels=2 --w0=2 --hdiv=4`) take 11.9 s on one thread against 88.6 s,
and 3.7 s on four against 29.0 s. At M3b's scale on 64 threads (393 216
shell elements, one Symmetry node, EPYC 7543) the build is bound by the
garbage collector, not by arithmetic: 1051 s in `BigFloat`, 884 s of it
collecting the 2.3 TB it allocates, against 93 s in `Float64x2`, 74 s of
it collecting 204 GB, and the whole problem builds in 150 s. A wider `T`
builds in `BigFloat`, as before. The thirteen-patch ball's factored
tables, its outer shells' radial pairs and shared angular tables ([The
thirteen-patch ball](#the-thirteen-patch-ball)), are built the same way
and held to `BigFloat`'s bit for bit by their own test. A diagonal
geometry's per-line tables are cheap and stay `BigFloat`'s. A `Float32`
or `Float16` table goes from `Float64x2` through `BigFloat`, which holds
it exactly, since `Float64x2` converts to `Float64` only (`rounded`): it
is still rounded once.

`Float32` runs, with the same step count as `Float64` and an error that
agrees to `1e-3` at a coarse mesh. A MultiFloats type is not tested: the
sine mode needs `sin` and `cos`, as in TreeWave.

## Threads and devices

Every kernel writes one output point per work item, or one element per
work item in place for truncation, and reads only what no other work
item writes, so the answer does not depend on the thread count. The
folds are TreeAMR's, which are bit-identical across thread counts on the
CPU, and so is the integrator's stage arithmetic (below). The suite
passes with `--threads=4`, and the MPI test compares a run on one
thread with the same run on ranks of three threads, bit for bit
([Running distributed](#running-distributed)).

Every pass over the mesh runs each block on the thread that owns it,
TreeAMR's `threadchunks` partition: the kernels through `map_blocks!`,
the truncation through `TreeAMR.launch_by_owner!` (internal, the launch
`map_blocks!` uses, with an element-shaped `ndrange` whose last axis is
still the block), the exchanges by TreeAMR's own ownership rule, and the
stage arithmetic through `state_partition`. Each array's pages are first
written by the same partition, so with the threads pinned
(`JULIA_EXCLUSIVE=1`) they lie on the NUMA domain of the core that uses
them. No pass is serial.

The element is a tuple of tuples and so travels as a kernel argument,
and the gradient sets' arrays as a tuple. The spacings and origins
follow the field sets' backend (`to_backend`).

### On a device

The field runs on a GPU: the flat box, a refined forest, and the
seven- and thirteen-patch balls with Dirichlet data or the radiative
sphere. As in TreeAMR, the storage decides: `WaveProblem(…; backend)`
builds every field set on `backend`, everything else the kernels read
follows it there once, and the integrator follows the state, a device
state taking IMEXRungeKutta's broadcast path (`state_partition` hands it
no partition).

- **The tables and coefficients are built on the host and copied.** The
  truncation tables (`MetricTruncation`, `ElementTruncation`,
  `FactoredTruncation`) are built in `BigFloat` or `Float64x2` as before
  and copied with `to_backend`; they are arrays inside structs that a
  kernel takes whole, so each has an `Adapt` rule. The coefficient set
  is filled on a host set, in a host loop (`fill_on_host!`), and copied
  (`coefficient_set`): the step's speeds and the flat blocks are read
  from it node by node, and the geometry's frame, ForwardDiff's Jacobian
  of the map, is never compiled as device code, which on PoCL it would
  not be ([The CPU is a device too](#the-cpu-is-a-device-too)).
- **A full geometry's folds read `√g` from the coefficient set**
  (`CoefFold`), where they evaluated the frame at each fold point; on
  Metal that fold crashed the compiler. The value is the one the
  right-hand side uses.
- **Nothing a kernel or a device callback reads is a run-time index into
  a global**: the shells' faces come from `shell_of(i)`, arithmetic, not
  `SEVENPATCH_SHELLS[i]`; no callback captures a `Type`; no kernel
  writes a Float64 literal, so Metal runs `Float32`.
- **A `Float32` problem's tables are rounded once from `Float64x2`
  through `BigFloat`** (`rounded`), since `Float64x2` converts to
  `Float64` only.
- **Host-only:** the blast wave's exact solution (host tables) and the
  annulus's (Bessel functions), which `fill_at_nodes!` evaluates in a
  host loop on any backend (`host_only`, `fill_on_host!`), and whose
  drivers keep the CPU. The particles' pairing runs on the host too: from a device it reads copies
  of variable `var` of the blocks that hold the support's elements and
  their neighbours (`BlockCopies`), a few tens of kilobytes each, so
  `particle_forces` takes a state on the device.
- **The inspiral's right-hand side runs on a device** (`PLAN.md`,
  "Particles on a device", B1, B3 and B4): the wave equation, the three
  rules of the projection, the passes over the ball's blocks and the
  averaging over shared nodes are kernels there. The host lists the
  nested rule's points while the device works on the far and graded
  rules, and copies the particles' six numbers each to and from the
  device in one piece. `inspiral_initial_state` fills the field there
  too, in the problem's own field set, the retarded field's
  root-finding included (`RemainderData`, an `isbits` callback that
  builds no error message: its order is checked when it is made, and a
  node without a retarded time gets `NaN`, which the fill refuses after
  the fact). The result is the host's to `sqrt(eps)` (a test), and on
  the CPU the same as before to the bit.
- **The source's coefficient tables are an array on a device.** A
  `ParticleSource` held each particle's lab-slice coefficients as
  `SVector`s, 12.9 KB per particle at order 3, and as a kernel argument
  every work item copied them into its local memory: 35 to 52 KB of it
  per thread on an H200, and 255 registers, at every order
  (`bin/source_probe.jl`). `device_source(S, backend)` moves the tables
  into one device array and gives each particle `TableRef`s into it,
  which the generated forms read through `_coefficient` as they read an
  `SVector`; the source shrinks from 25.8 KB to 1.9 KB, and is the same
  to the bit on the CPU, where `device_source` returns `S` itself.
  `project_far!` calls it.
- **On a device the far rule runs over a list of its elements**
  (`projection_plan`'s `far`, `project_far_list!`), one work item per
  Gauss point of a far element. The CPU's launch over the ball's blocks
  gave a work item to every point of them, a fifth idle, each
  classifying its element again; the list saves 46 of the far rule's
  168 ms on an H200. On the CPU the two gave the same `du` bit for bit
  until both became PoCL kernels (TreeAMR 0.4), which fuse multiply-adds
  each as it compiles them; they now agree to `3·10⁻¹²` in the norm, and
  the test holds them to a device's `sqrt(eps)`.
- **What the projection reads of the forest is built once** (`SourceBall`,
  which `InspiralProblem` keeps for its window's ball): the frame's block
  origins and spacings, which blocks the ball reaches, and their copies
  on the device. `projection_plan` built them at every call, a pass over
  every block: 1.4 ms at `d/8`, but on M8d's ball, 43 520 blocks, 50 ms
  of a 92 ms projection on an H200 node's host threads. Built once, the
  plan takes 1.2 ms per call, and only the classification of the
  supports' elements and the uploads remain. `project_source!` takes it
  as `sourceball` and refuses one built for another ball; a test holds
  its projection to a fresh one's bit for bit.
- **On a device the graded rule runs as the far rule does,** each band
  over its list of elements in two kernels (`project_graded_list!`): the
  source at every point into a scratch array of its own, then the
  contraction one dimension at a time. The host visits the same points
  recursively (`tensor_rule`) and takes the same products in the same
  order, so the kernels on the CPU gave its result to the bit; a device
  fuses some multiply-adds and has its own math library, and from TreeAMR
  0.4 the CPU's kernels are PoCL's, which do both: they give the host's
  to `4·10⁻¹²` in the norm, and the test holds them to `sqrt(eps)`.
- **The passes that evaluate the source launch over one linear index**
  (`launch_points!`, `points_kernel!`), each work item recovering its
  point from it, `far_point!`, `graded_point!` and `near_point!`: the
  multi-dimensional index KernelAbstractions forms takes run-time
  divisions, which cost the far rule's source pass a tenth of its time
  on an H200, as TreeAMR found for its copy kernels.
- **On CUDA those passes run with a register cap** of 128, through the
  package extension `ext/TreeWaveOLDGCUDAExt.jl`, which loads with CUDA
  and launches them with `@cuda maxregs=128` and 128 threads a block:
  KernelAbstractions' CUDA back end passes no cap. The source at order 3
  takes all 255 registers a thread may have and spills; capped it
  spills more, but twice as many threads fit, and a right-hand side at
  `d/8` takes a tenth less. Every other kernel launches as before.
- **On a device the nested rule runs over a list of its points**
  (`project_near_points!`). The host lists them with their weights, the
  products of their lines' weights (`nested_points`), in two passes
  threaded over the outermost lines' points, one counting and one
  writing: collected into a vector per point they allocated 200 MB at
  `d/8` and took 117 ms on eight host threads, most of it in the garbage
  collector, against 18 ms so. The device evaluates the source at each
  point, sums each chunk of up to 256 of an element's points per node,
  and each element's chunks in order. The points are the host rule's
  and the sums in another order: the result is the host's to `5·10⁻¹⁶`
  on the CPU (a test).
- **The generated lab slice makes no calls on the nested dual numbers**
  ([The near field](#the-near-field), "No calls inside them"). Its
  order-3 term called `evalpoly` 46 times and a four-factor product 32
  times, each with its tuple through memory: most of the 24 KB of local
  memory each work item of the source took. Written out, the same
  operations to the bit, the source takes 8 KB for two particles, a
  point in the window's transition costs 6.9 ns instead of 15.1, and the
  far rule 55 ms instead of 122.

`test/device_tests.jl` holds the device to the host
([Tests](#tests)). On the laptop's GPU (Apple M-series, Metal,
`Float32`) a step costs about what four CPU threads do: with unified
memory a memory-bound kernel gains nothing there, as TreeWave found.
On one H200 the benchmark ball steps 5.7 times faster than on a 64-core
node, the flat box 2.6 times (under [Threads on
Symmetry](#threads-on-symmetry)). Not done: flat launches and the other device lessons of TreeAMR's
"The copy kernels on a device"; the truncation kernels still read their
element through run-time tuple indices, and the per-element Cholesky
solves go through a scratch array in global memory.

### The CPU is a device too

From TreeAMR 0.4 (KernelAbstractions 0.10) the CPU backend is PoCL: a
kernel on the CPU is compiled as device code, as on a GPU, where 0.9 ran
it as plain Julia (TreeAMR's `docs/src/migration04.md`). Every function
the package hands TreeAMR to call inside a kernel, the fill callbacks of
`fill_at_nodes!` and `initial_state`, the boundary hooks, the folds and
`map_blocks!`'s kernels, is device code on every backend now. What had
run on Metal and CUDA already needed nothing; what had only ever run on
the CPU did:

- **The coefficient set and the two exact solutions that cannot be
  device code are filled in a host loop** (`fill_on_host!`): the
  geometry's frame (ForwardDiff's Jacobian, whose error paths print
  types, which PoCL refuses: "uses a boxed constant"), the annulus's
  Bessel mode (libm's `jn` and `yn`, a C call), and the blast wave's
  exact solution (it reads its radial table from host arrays).
  `fill_at_nodes!` takes the loop for a callback that `host_only` marks:
  `AnnulusMode`, and `HostCallback`, which `blast_exact` returns. The
  positions are TreeAMR's `coordinates`, which form the kernel's bit for
  bit, each block on its owner thread, and on a device the working array
  comes down once and goes back up. What the loop fills is what the
  CPU's kernel filled under TreeAMR 0.3, to the bit.
- **No callback reduces over a range.** `sum(f, 1:D)` reduces pairwise,
  by recursion, which PoCL refuses ("Recursion detected", in
  `mapreduce_impl`); the test callbacks and `bin/nested_waves.jl`'s pulse
  reduce over `ntuple(f, Val(length(x)))` instead, the same left fold,
  so the same numbers.
- **No callback captures what is not bits**: `bin/projection.jl`'s fold
  captures the element, not the problem, and `bin/sphere_waves.jl`'s
  ball norms are `ball_norm`'s, which reads `√g` from the coefficient
  set, instead of a fold that evaluated the frame at each node.

A kernel on the CPU takes `sin` and `exp` from PoCL's math library and
fuses multiply-adds, so it agrees with the same arithmetic on the host
to rounding, not to the bit. Two device tests held a CPU kernel to the
bit, the far rule's list against its launch over the blocks and the
graded rule's kernels against the host's tensor rule; they now differ by
`3·10⁻¹²` and `4·10⁻¹²` in the norm (`10⁻¹⁰` of the largest value at
the worst node, where the source's terms cancel), and the tests hold
them to a device's `Float64` bound, `sqrt(eps)` in the norm. Every other
assertion is as it was.

### The integrator

The time integrator is IMEXRungeKutta's explicit `RK4()`, through
`wave_integrator` in [`src/stepping.jl`](src/stepping.jl), with the
limiters of [Truncation](#truncation) and the partition
`state_partition(fs, u0)`. That is TreeHydro's helper: thread `c` owns
the state entries of the blocks in chunk `c` of `threadchunks(nblocks)`,
which is one range, since a block's `u` and `v` are contiguous. On a
device array it is `nothing`, IMEXRungeKutta's broadcast path. By owner
and broadcast give the same bits (a test), whatever the thread count.

It replaced OrdinaryDiffEq's `RK4`, for three reasons:

- OrdinaryDiffEq forms its stage vectors with serial broadcasts, which
  were 79% of a 64-thread step in TreeWave ("What it buys, and what caps
  it" there). IMEXRungeKutta forms each combination in one pass, each
  block's entries on its owner's thread.
- OrdinaryDiffEq allocates and first-writes its cache serially, so its
  pages lie on one NUMA domain; IMEXRungeKutta first-touches its scratch
  through the partition.
- With a step limiter, OrdinaryDiffEq's RK4 evaluates the right-hand
  side once more after the limiter has changed the result, to refill
  its first-same-as-last slot: five right-hand sides and five
  truncations per step. IMEXRungeKutta's makes four of each.

On the laptop (3D, `P = 3`, 512 blocks of `16³`) the switch alone took
a step from 497 to 385 ms at one thread and from 155 to 120 ms at six,
nearly all of it the fifth evaluation; the stage arithmetic is 5–6 ms
there, since one M3 core already streams most of its memory bandwidth.
On Symmetry's 64 cores the stage arithmetic was 234 ms of a 714 ms step
and is 17 of 72; see [Threads on Symmetry](#threads-on-symmetry).

The drivers step one integrator: `wave_errors` with `solve!`, and
`uniform_blast` with `step!`, calling its observer after the steps
nearest the snapshot times, so that watching a run does not change its
steps.

### Running distributed

A run goes over MPI by passing a communicator to the forest:
`wave_forest(…; comm = MPI.COMM_WORLD)`, or `sevenpatch_forest`,
`thirteenpatch_forest` and `annulus_forest` likewise, after `using MPI`
and `MPI.Init()`, launched under `mpiexec` with every rank making the
same calls. The drivers that build a forest (`wave_errors`,
`uniform_blast`, `adaptive_blast`, `annulus_errors`, `sevenpatch_errors`
and `radiative_errors`) pass their own `comm` on. `nothing`, the default,
is a serial run, and a run on one rank takes the serial code path. **The
package never loads MPI** and names no MPI type; MPI is in
`test/Project.toml` only. Everything else, `WaveProblem`,
`InspiralProblem`, the integrators, the norms and energies, the
particles' forces, takes the forest's distribution from the forest.

**What TreeAMR does, and what is left here.** TreeAMR keeps the forest,
every leaf, on every rank and gives each rank a contiguous run of the
leaves as its blocks; the ghost exchange, the regrid, `mesh_fold` and
`mesh_mapreduce` are collective and independent of the rank count but
for the order of floating-point sums. So the field's kernels, the
truncation, the exchanges, the norms and the energy's quadrature needed
nothing. What it cannot do is this package's, in `src/distributed.jl`,
as TreeHydro's `distributed.jl` is that package's:

- *A number combined on the host from per-block values is a rank's
  own.* Two were: the time step's largest speed and smallest spacing
  over speed (`block_speeds`), from which each rank would have taken its
  own step and hung in the next exchange, and the radiative sphere's
  boundary energy. Both go through `rank_reduce`, TreeHydro's: one
  `allgather`, folded in rank order. The step is a `min` and a `max`, so
  it is the serial one to the bit; the energy is a sum, to roundoff.
- *A global leaf index is not a local block.* `locate_point` answers
  with the forest's leaf index, which serially is the block and over MPI
  is a block only on the rank that owns it. The transfer's lookups,
  `frame_locate` and `locate_element`, now say "leaf" and are read as
  one: `check_finest` reads `forest.leaves`, and the pairing, the
  continuous reconstruction and `reconstruct` index by leaf.
- *A check of a rank's own blocks is agreed.* The source's ball's
  check now reads every leaf rather than the rank's blocks, so every
  rank refuses or none does; the projection's refusal of two supports in
  one element, which only the rank holding that element finds, goes
  through `agree_refusal`, and the retarded data's `NaN` check through
  `rank_reduce`.

**The particles.** The particles' six numbers are on every rank, and
every rank steps them identically, since they need only the path. The
source is projected into each rank's own blocks of the ball, as before,
since every element's rule depends on the element alone. Two things
reach across ranks:

- *The forces read the blocks around a support.* The pairing reads, on
  every rank, copies of the blocks that hold the support's elements and
  their neighbours, as it already did from a device (`BlockCopies`):
  each rank copies the ones it owns and one `allgatherv` gives every
  rank all of them (`gather_blocks`), in leaf order, since the ranks own
  the leaves in order. Every rank then runs the serial pairing on the
  same numbers, so the forces are the serial ones to the bit on every
  rank. `reconstruct` and `reconstruct_gradient` gather their one block
  the same way. All four are collective.
- *The averaging pairs nodes across faces that two ranks share.*
  `SharedNodes` lists such a face as a remote pair, with the other
  block's rank and the leaf of the pair's lower block, sorted so that
  both ranks list their common pairs in one order. Before each
  dimension's pass `average_shared!` sends the other rank its face nodes
  and receives the other's, point to point; after the pass's kernel,
  which writes none of those nodes, each rank writes the mean, the
  lower block's value first as the kernel takes it, into its own. That
  is the serial pass's arithmetic, so the averaged source is the serial
  one to the bit. A rank with no blocks in the ball sends nothing.

**Dynamic particles.** Every rank solves the jets of a `Dynamic` motion,
on the same numbers, as every rank steps a prescribed path:

- `LΠ`'s `wave_rhs!` is the field's, collective, and split over the
  ranks like it; the source's projections near the particles
  (`projected_source`) read no state and are the same on every rank;
  the residual's pairings gather their blocks as the forces' do.
- *The Newton step is rank 0's.* `J \ r` goes to LAPACK, which may
  choose its kernels by the CPU it runs on, and the nodes of one job may
  differ (`amdq` mixes EPYC 7532 and 7543). A rank whose step differed
  in its last bit could converge after another iteration, or project the
  source once more, and so call the pairings' collectives a different
  number of times than the others, which hangs the run. `rank_agree`
  broadcasts rank 0's step; everything else in the solve is the
  package's own arithmetic, the same on every rank. Serially it returns
  its argument, so the serial numbers are unchanged.

So the jets, the solve's course (its iterations, projections and
Jacobians) and the state are the serial run's to the bit at any rank
count. The solve's own work, the support's quadrature, the projections
and the residuals, is the same on every rank, on that rank's threads:
it does not split, and spreading a node's cores over several ranks
slows it down ([The binary](#the-binary) under "Measured results").

**The spheres.** `SphereExtraction` keeps, on each rank, the stencils
of the points that lie in the rank's own blocks; a read is a gather and
a weighted sum there, as serially, and one `allgatherv` puts every
point's value in place on every rank. Each point is read by one rank
with the serial arithmetic, so the modes and the flux are the serial
ones to the bit. `PlaneExtraction` still refuses a distributed forest.

The messages travel on TreeAMR's own duplicate of the application's
communicator, between its exchanges, each of which completes before it
returns; `allgather`, `allgatherv`, `isend`, `irecv`, `waitall`,
`commsize` and `leafowner` are TreeAMR's internal verbs.

**The claim**, the thread claim one level up: **a distributed run is
the serial run, its state, its step, its leaves after a regrid, every
maximum, the particles' forces and a reconstructed value bit for bit at
any rank count and thread count, and its sums (energies, L2 norms)
agree to roundoff, exactly at one rank.** No sum feeds a decision: the
step comes from a `min`, and the regrid's flags from TreeAMR's
`max`-scaled indicator.

**How it is tested.** `test/mpi_workload.jl` runs every case of its
mode once under `mpiexec` on three ranks and three times in that launch,
so that one compilation serves four groups: over all three ranks; over
ranks 0 and 1 while rank 2 runs the cases over a communicator of itself
alone; and on rank 2 with no communicator. Ranks 0 and 1 run on three
threads, rank 2 on one (two programs under one `mpiexec`), so the
comparison is across thread counts too. The quick tier's mode runs on two
ranks, of two threads and one, and its three groups: both ranks, rank 0
alone and rank 1 with no communicator. `test/mpi_tests.jl` compares the three distributed
groups with the serial one, every line that is not a sum with `==`.
The cases: a line of two leaves, which at three ranks leaves one rank
without blocks; a refined reflecting box; the seven-patch ball's
radiative sphere; the thirteen-patch ball's Dirichlet data and factored
truncation; the adaptive blast, through a regrid that repartitions; and
a particle in uniform motion on nested boxes and in the ball's cube,
two RK4 steps each, its forces before and after, a reconstructed
value and gradient, and the modes and flux on two spheres, where at
three ranks both have faces of the averaging that two ranks share
(asserted); and the binary's two dynamic particles in the ball's cube,
two steps, their solved jets, the last solve's iterations, projections
and residual, and their forces. Each tier runs a mode of it ("Tests"):
the quick tier the line (of one leaf at two ranks, so that again one
rank has none), the refined box and the adaptive blast, the gate tier
every case but the binary, and the full tier the binary too. The suite
runs `mpi_tests.jl` in a process of its own, beside the other files'
processes where the core budget holds its ranks and after them where it
does not; until 2026-12-07 `runtests.jl` started the job before the
first file where the machine had room (at least 12 CPU threads and
24 GB), and `mpi_tests.jl`, last, collected it. Every case but the
binary takes about two minutes on the laptop, nearly all compilation;
with the binary it took 12 minutes alone on a Symmetry AMD node at four
threads (job 607833), most of it three ranks compiling the solve on
nested dual numbers, and more than half an hour on GitHub's macOS
runner, which killed it at its deadline ("Tests"). Each case is called
through `invokelatest`, and the ball's setup with it, so that a mode
compiles only the cases it runs: called directly, the first pass
compiled every case of every mode, and under KernelAbstractions 0.10
the quick mode's first pass took 506 s in one process on the laptop,
99.7 % of it compilation, against 29 s so ([The CPU is a device
too](#the-cpu-is-a-device-too)).

**What is a rank's and what is the mesh's.** Over a distributed forest
every block index, `nblocks(fs)`, `block_origins`, the state vector and
`SharedNodes.blocks` are this rank's, while `nleaves`, `forest.leaves`,
a leaf from `locate_point`, `mesh_fold` and everything here named
"leaf" are the mesh's. A count of the mesh's blocks is `nleaves`, never
`nblocks`. A check that throws must throw on every rank: decide it from
the leaves or agree it, since a throw on one rank leaves the others
waiting in their next collective.

**Not done.**

- *Several GPUs run, but no test runs them.* TreeAMR stages a device's
  messages through the host, and the averaging's faces and the gathered
  blocks are copied to the host here too. On two H200s, one per rank
  (`bin/distributed_gpu.jl`, job 599625 on cn111, 2026-11-16), a
  periodic box of 64 blocks, the seven-patch ball's radiative sphere of
  256 and a particle on M3b's nested boxes of 176, four RK4 steps each in
  `Float64`, gave one H200's state, step and forces bit for bit, with 32
  faces of the averaging shared between the two devices; the CUDA device
  tests passed in the same job. On the laptop two ranks sharing its
  Metal GPU gave one process's field in `Float32` bit for bit. The suite
  has no device and so no test of this, and what a step costs on
  several devices is not measured **(open)**.
- *The `bin/` drivers* but `bin/binary.jl` (`--mpi`) take no
  communicator and run serially; a viewer would draw one rank's blocks.
- *Only the binary is measured distributed* ([The
  binary](#the-binary) under "Measured results"): on four nodes its
  field splits, while the solve, repeated on every rank, does not, and
  its residuals cost twice what they do on one rank, since each of
  their pairings gathers its blocks in a collective of its own, about
  twenty per residual. Gathering a solve's blocks once, and spreading
  the support's quadrature over the ranks, would cut both
  **(proposed)**. The first four-node run failed after 11.7 hours in
  UCX's memory registration, its cause not traced and not pursued (the
  owner, 2026-11-27). Whether
  one rank computing the forces and
  broadcasting them costs less at many ranks is not measured
  **(open)**.

## Particles

`INSPIRAL.md` designs two inspiralling scalar particles of fixed size
`ℓ ≪ h` on this scheme, and `INSPIRAL-PLAN.md` builds it in milestones.
What exists is M1, the analytic particle, everything about a particle
that needs no mesh; M2, the transfer between particles and grid; M3,
the coupled right-hand side for particles on a prescribed path, which
subtracts the projected source after `wave_rhs!` and leaves `wave_rhs!`
unchanged; M3b's nested boxes, a static refined forest whose finest
level holds the source; and M4's prescribed paths with known
acceleration, the slow circle and hyperbolic motion, with the retarded
field of a point charge to start from and compare with; and M6a's
dynamic particle, which moves under its forces ([The equations of
motion](#the-equations-of-motion)).
Sections of `INSPIRAL.md` are named below without links. The inspiral
is generic in `T` and tested in `Float64`: the `10⁻¹²` quadrature
tolerance and `ℓ = 10⁻³` rule out `Float32` for it.

The closed forms are derived in the Wolfram Language and generated into
Julia:

- `derivations/profile.wl`, `nearfield.wl`, `selfforce.wl`,
  `labslice.wl` and `inspiral.wl` derive the profile's potentials, the
  near field and its self-force, the `t′²` term and the lab slice of
  orders 1–3, and the circular binary's orbits, flux and radial frequency
  ([Diagnostics](#diagnostics)), and assert
  every identity they rely on, so that a wrong derivation stops the
  script (`check` in `derivations/common.wl` exits with status 1).
- `derivations/generate.wl` writes `src/particle_forms.jl`, which is not
  edited by hand. Each radial function is a scale times a Horner
  polynomial, `ℓ^p` times a polynomial in `σ² = q/ℓ²` inside the
  particle and `r^p` times one in `ℓ²/q` outside, with `q = |y|²` and a
  branch on `σ < 1`. Inside, the generator takes `1 - σ²` as the
  variable instead where that is better conditioned on `[0, 1]`, which
  is the case for `ρ₀ = c(1 - σ²)⁴` alone (condition 1 against `10¹²`
  near the edge). Coefficients are exact rationals, `_q(T, n, d)`,
  rounded once to the model's type, and `π` is `T(π)`, the rule of
  [Precision](#precision). Everything else is generic in its argument
  types, so dual numbers pass through.
- `src/particle.jl` is written by hand on top: the particle's state, the
  boost, and the time derivatives, which are ForwardDiff dual numbers.

The suite regenerates the file and compares it byte for byte when
`TREEWAVEOLDG_WOLFRAMSCRIPT` names a `wolframscript` (CLAUDE.md,
"Commands"), and skips that test otherwise, as on CI.

### The particle

`ParticleModel(; Q, ℓ, M)` is `INSPIRAL.md`'s particle: the profile

    ρ₀(r) = (3465 Q / 512π ℓ³) (1 - σ²)⁴,   σ = r/ℓ < 1

(`C³` at `σ = 1`), its static field `Φ₀` (`∇²Φ₀ = ρ₀`, `-Q/4πr`
outside), and the physical mass `M`. The bare mass `M₀ = M - δm` must
be positive, `δm = 693Q²/4199πℓ ≈ 0.0525 Q²/ℓ`, and the constructor
refuses a particle below that classical radius with the reason.

The radial potentials `B_k = ∫ ρ₀(x′) |x - x′|^k d³x′` for
`k = -1, 1, 3, 5` (`B₋₁ = -4πΦ₀`) are derived from the shell average of
`|x - x′|^k` and asserted to satisfy `∇²B_k = k(k+1)B_{k-2}`, to match
`INSPIRAL.md`'s exterior forms and `B₁′`, and to be even polynomials
inside. Inside the particle, with `σ = r/ℓ`,

    B₃/Q = ℓ³ (33/256 + 231σ²/256 + 693σ⁴/1280 - 33σ⁶/256 + 11σ⁸/256
               - 3σ¹⁰/256 + 7σ¹²/3328 - 3σ¹⁴/16640)
    B₅/Q = ℓ⁵ (99/2048 + 165σ²/256 + 693σ⁴/512 + 99σ⁶/256 - 55σ⁸/1024
               + 3σ¹⁰/256 - 15σ¹²/6656 + σ¹⁴/3328 - 9σ¹⁶/452608)

At `σ = 1` the interior and exterior forms of `B_k` agree to `k + 6`
derivatives (`B₋₁` is `C⁵`, `B₅` is `C¹¹`), two more for each step in
`k`, since `∇²B_k ∝ B_{k-2}`. The moments are `INSPIRAL.md`'s,
`⟨s²⟩ = 3ℓ²/13`, `⟨s⁴⟩ = ℓ⁴/13`, `⟨s⁶⟩ = 7ℓ⁶/221`, and so are
`δm = (1/12π)∬ρρ′/|x - x′|` and `∬ρρ′|x - x′| = 60984Q²ℓ/96577`.

A moving particle carries its rest-frame profile, a Lorentz scalar:
`particle_density(m, x, z, v)` is `ρ₀(|y|)` with `y = Λ(v)(x - z)`, and
`boosted_static` is `Φ_C = Φ₀(|y|)`, which solves
`∇²Φ_C - (v·∇)²Φ_C = ρ` exactly. The boost is written
`Λ(v)r = r + γ²/(γ+1) (v·r) v`, which needs no `v̂` at rest.

`Trajectory(; z, v, a, ȧ, ä, a⃛, a⃜)` is a particle's state with the
first four derivatives of its acceleration, as `SVector{3}`s and
`isbits`. It is the Taylor polynomial in `t` that time derivatives act
on: `trajectory_at(traj, t)` evaluates it, and its derivatives, at a
time that may be a dual number. Holding `a⃛` lets `𝒟Ψ` see the time
derivative of the order-3 term's `ä`, and `a⃜`, the sixth derivative of
`z`, lets the bracket see its second, `a⃜·∂_äΦ⁽³⁾`, through the rest-frame
`C`. That term counts as order 5, but the source is not truncated at
any order: it is the residual of `WΨ̂` along the path's Taylor
polynomial, so without `a⃜` it was the residual of the wrong path. On the
circle at `v = 0.2` that left 3% of the order-3 correction in the source,
and the circle's radial force converged to `-0.024 F_RR` rather than
zero ([Prescribed paths](#prescribed-paths-1)). A dynamic particle has
no sixth derivative; in M6 the order-3 term's `ä`, and `C`'s `ȧ`, are to
come from the predictor, a function of the state whose time derivatives
the chain rule gives from `v`, `a` and `ȧ` (`INSPIRAL.md`, "The
predictor") **(proposed)**.

### The near field

`nearfield.wl` derives orders 1–3 from the retardation series of the
extended particle, by the three steps of `INSPIRAL.md`'s "How the terms
are computed", without using its results: `ρ(t, x′) = ρ₀(s + δ(t))`
expanded in `δ` and in `t` with the orders counted by a bookkeeping
parameter, every integral reduced by the identities
`∫R^k ∂^αρ₀ = ∂^αB_k` and `∫R^k sᵢF = rᵢ∫R^kF - ∂ᵢ∫R^{k+2}F/(k+2)`, and
the `B_k` kept as abstract functions of `q = |r|²` until the end. The
result equals `INSPIRAL.md`'s orders 1–3 inside and outside the
particle, which is the independent check its **(open)** item asked for.
Also asserted: each order's Laplacian is `∂ₜ²` of the lower terms (the
hierarchy `∇²Φₙ = ∂ₜ²Φₙ₋₂`); orders 1–3 hold no `ȧ`; their point limits
are `INSPIRAL.md`'s; and they are the terms `k = 1, 2, 3` of the
hyperbolic-motion field.

Each order is generated as a sum over rotation invariants times radial
functions, `(a·y)` at order 1, `a²` and `(a·y)²` at order 2, `(ä·y)`,
`a²(a·y)` and `(a·y)³` at order 3, together with its Laplacian in the
same form, taken from the hierarchy (`near_field_term`,
`near_field_laplacian`).

**The self-force** of the particle's own terms (`selfforce.wl`), the
force `-∫ρ₀∇Φ⁽ᴺ⁾` and the potential average `(1/Q)∫ρ₀Φ⁽ᴺ⁾` on a
particle at rest:

| order | force | potential average |
|---|---|---|
| 1 | `-δm a`, `δm = 693Q²/4199πℓ` | 0 |
| 2 | 0 | `(2541/193154π) Qℓ a² ≈ 0.00419 Qℓ a²` |
| 3 | `-(2541/96577π) Q²ℓ ä - (15246/482885π) Q²ℓ a² a` | 0 |

The `ä` coefficient, `≈ -0.00837 Q²ℓ`, is `INSPIRAL.md`'s
`-(1/24π)∬ρρ′|x - x′|`. The `a² a` coefficient, `≈ -0.01005 Q²ℓ`, was
**(open)** there; it is exactly 6/5 of the `ä` one. On a circular orbit,
where `ä = -Ω²a` and `a² = v²Ω²`, the two together are
`(2541/96577π) Q²ℓ Ω² (1 - 6v²/5) a`. Order 2's potential average,
which `INSPIRAL.md` does not mention, enters the mass
`m = M₀ + QΦ̄ₑ` of "Equations of motion"; it is `ℓa²` small. The
generated `self_inertia`, `self_force_addot`, `self_force_a2a` and
`self_potential_a2` hold these coefficients for M6.

**Moving particles.** `near_field(m, Val(N), x, traj)` is the rest-frame
term at the rest-frame position `y = Λ(v)(x - z)`, with the rest frame's
derivatives of the worldline of `rest_frame_derivatives`: the proper
acceleration `α′ = γ²Λ(v)a` for `a` and `C` for `ä` (**The lab slice**
below). At rest it is the time-symmetric field order by order. Moving,
the particle field adds the lab slice of each order it carries,
`lab_slice(m, Val(N), x, traj)`.

**The `t′²` term of `Φ_C`** ([Prescribed paths](#prescribed-paths) has
why it is carried). A lab point at `r = x - z` sits
at rest-frame time `t′ = -γ v·r = -v·y`, where the particle, at rest at
`t′ = 0`, has moved by `α′t′²/2`, so its static field there is
`Φ₀(|y - α′t′²/2|)`, and the lab slice picks up

    T₂ = -½ t′² (α′·∇Φ₀(y)) = -(v·y)² (α′·y) Φ₀′(q),    Φ₀′ = dΦ₀/dq,

which outside the particle is `-(Q/8π) v²(v̂·n̂)²(α′·n̂)`, of order `r⁰`
and proportional to `v²a`: the part `INSPIRAL.md` found the boosted form
missing, and whose force does not converge. `derivations/labslice.wl`
derives it with the extended `Φ₀`, so it is smooth inside the particle,
asserts that it is that `t′²` coefficient and that its Laplacian in `y`
is

    ∇²T₂ = -[2v²(α′·y)Φ₀′ + 4(v·y)(v·α′)Φ₀′ + (v·y)²(α′·y)(8Φ₀″ + ρ₀′)],

with `∇²Φ₀ = ρ₀` differentiated in `q` so that no term of size `Q/ℓ³`
appears. `T₂` is part of the lab slice of order 1, `Λ₁`, which the
particle field carries with order 1: it holds one acceleration, so it
counts as order 1, and `INSPIRAL.md`'s table asks each order carried to
come with its lab-slice corrections; order 0 stays the particle paper's
`Φ_C` alone. `T₂` is not generated on its own; `labslice.wl` still
derives it, as a check of `Λ₁`. Its own force on the particle at rest is
`(11/60)δm v²α′ + (11/30)δm (v·α′)v`; `Λ₁`'s is zero.

It also removes something at rest, which `INSPIRAL.md` does not say.
The bracket of [The split](#the-split) takes `∂ₜ²`, which sees the field
at neighbouring times, where `v ≠ 0`. `T₂` vanishes at rest, but its
second time derivative does not: without it, along a trajectory through
rest the bracket with orders 1–3 carried keeps `(a·r)²(a·∇Φ₀)` at order
3, which outside the particle is `(Q/4π)(a·n̂)³` plus terms in `(ℓ/r)²`
and behaves like `r⁰`, so that carrying order 3 removed only the `ä`
part of the order-3 residual. With `T₂` carried, a point particle's
bracket has no order-3 part along a trajectory through rest, and an
extended one's keeps only terms in `(ℓ/r)²` (`particle_tests.jl`). Those
are the second time derivative of the field of the slicing density of
**The lab slice** below, which `T₂` alone lacks.

**The lab slice** (M5). `labslice.wl` derives the whole re-expansion of
orders 1–3, `Λ_N`, what the field of order `N` on the lab's slice adds
to the rest-frame term `near_field`. It is not `T₂` and the `t′` terms
of the rest-frame near field alone. The model's density
`ρ₀(|Λ(v)(x - z)|)` is rigid on the lab's slices ("Fields and
particles"), not on the rest frame's, and the two differ inside the
particle already at order 1, by `½(v·y)²(α′·∇ρ₀)`. With `T₂` alone the
bracket keeps that difference, `Q(v·y)²(α′·y)ρ₀′`, linear in the
acceleration and of size `Q v²|a|/ℓ²` inside the particle (`HISTORY.md`,
"Particles", 2026-11-05, has it measured). So `labslice.wl` takes the
lab-sliced density's history in the instantaneous rest frame: the
density at a rest-frame event `P = (t′, s)` is `ρ₀` of `P`'s distance
from the worldline in the rest frame of the worldline's event `E` that
the lab sees simultaneous with `P`, `τ_E = t′ + v·s - v·Z′(τ_E)`. Its
time-symmetric field is the retardation series of `nearfield.wl` at any
`t′`, evaluated at `t′ = -v·y`, and `Λ_N` is that minus `phiN[N]`.
Everything is polynomial in `v`, which enters only through the slicing.
`INSPIRAL.md`'s formula, which re-expands the rest-frame near field at
`t′` with the particle at its position and velocity then, is the same
with a rest-frame-sliced density.

The worldline in the rest frame is `Z′(τ) = ½α′τ² + ⅙Bτ³ + (1/24)Cτ⁴`
in its coordinate time; these are `nearfield.wl`'s `a`, `ȧ` and `ä`.
`rest_frame_derivatives(traj)` gives them from the lab's `v`, `a`, `ȧ`,
`ä` by inverting `t′(t)` along the boosted worldline as a series,
generically, so that it works on dual numbers. `B` vanishes at rest but
not in general: constant lab acceleration is not constant proper
acceleration.

`Λ_N` and `∇²Λ_N` are generated as sums over monomials in ten
invariants, `v·y`, `α′·y`, `B·y`, `C·y`, `v²`, `v·α′`, `|α′|²`, `v·B`,
`α′·B` and `v·C`, times radial functions (`lab_slice_term`,
`lab_slice_laplacian`): 3, 21 and 74 terms at orders 1, 2, 3, with up to
six powers of `v`, and as many in the Laplacians but one of order 2's,
which vanishes once the `B_k` are their closed forms. They use the
`B_k` up to `k = 11`. Some radial factors vanish as `ℓ → 0`, finite-size
terms. The Laplacians come from the invariant form,
`∇²(fM) = (4qf″ + 6f′ + 4kf′)M + f Σᵢⱼ ∂ᵢ∂ⱼM (uᵢ·uⱼ)` with `k` the
degree of `M` in `y`, and are asserted against `∇²` of the terms.
`lab_slice(m, Val(N), x, traj)` evaluates `Λ_N`. In `Float64` the
generated terms and Laplacians agree with `BigFloat` to `10⁻¹⁴`,
inside, outside and at `σ = 0.999` and `1.001`.

The source evaluates them some `10⁷` times per right-hand side for the
same particle, so the generator emits each order and kind (the term, its
Laplacian) in two steps. The terms are gathered by their monomial in the
four invariants linear in `y` and their power of `ℓ` or `r`; the six
others do not depend on the point, so each group's radial polynomial with
them folded in is one polynomial, whose coefficients
`_lab_coefficients` computes once per particle and step, and
`_lab_evaluate` sums one polynomial per group: 3, 10 and 23 groups at
orders 1–3 on each side of the particle's edge, where there are 3, 21
and 74 terms. `_lab_slice_term` and `_lab_slice_laplacian` chain the
two. The branch on `σ < 1` is taken once per evaluation, and `r`, `ℓ²/q`
or `σ²`, `1 - σ²` are formed once; inside, a group's polynomial is in
`σ²` or `1 - σ²`, whichever is better conditioned for the worst of its
terms. The powers the groups multiply, of `v·y`, `α′·y` and `r` or `ℓ`,
are formed once per evaluation before the groups and named by their
exponent (`vy³`, `r⁻⁵`), and each group multiplies two or three of them:
on the bracket's nested dual numbers, forming them in every group cost
as much as the polynomials. Four things the generated code must keep,
each found the hard way:

- **Running sums.** Julia parses `a + b + …` as one call of `+` with as
  many arguments, which allocates beyond about 30 of them: the order-3
  sum written as one expression allocated even in `Float64`.
- **No inlining.** A `BigFloat` Hessian of the order-3 lab slice with
  every radial function inlined took 178 s to compile, against 4 s in
  `Float64`, and 17 s with them out of line. `_lab_coefficients` and
  `_lab_evaluate` are not inlined.
- **No calls inside them.** On the nested dual numbers Julia inlines
  neither `evalpoly(x, (c₁, …, cₙ))` nor a product of four or more
  factors, `a * b * c * d`, which it parses as one call of `*` and folds
  from the left: the order-3 term made 46 calls of the one and 32 of
  the other, each taking its tuple of lifted coefficients or factors
  through memory, and on a device that memory was most of a work item's
  24 KB of local memory ([On a device](#on-a-device)). So each group's
  polynomial is Horner's rule written out, `poly = muladd(x, poly, cᵢ)`
  from the last coefficient down, each read where it is used, and its
  monomial a product nested from the left, `((vy² * ay) * ℓ⁻¹) * poly`:
  the same operations in the same order, and the same results to the
  bit in `Float64` and `BigFloat`. The radial functions of the near
  field and the profile keep `evalpoly`: there the inlined chain lets
  LLVM fuse other multiply-adds, which moves `Float64` results by an
  ulp, and they are a small part of the cost.
- **No copies of the tables.** The bracket reads a coefficient in place
  through `_coefficient(c, i, d)`, which lifts it from its rates there;
  wrapping the tables for every point copied them, about 10 KB per
  evaluation, and order 0 cost ten times what it did.

One evaluation of the source's bracket per point, one particle, `Float64`
on the laptop (`source_terms`, inside and outside the particle):

| order | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| before M5 (`T₂` alone), ns | 8.5 | 48 | 69 | 102 |
| each term on its own, inlined, ns | 17 | 129 | 1044 | 4413 |
| one function per order, ns | 17 | 72 | 380 | 1867 |
| grouped, ns | 15 | 71 | 315 | 1017 |
| grouped, outside the particle, ns | 16 | 69 | 287 | 941 |
| powers shared, outside, ns | 16 | 53 | 197 | 540 |
| Horner written out, as now, outside, ns | 32 | 65 | 173 | 428 |

The last row was measured on a busier laptop, beside the previous form
in one process, which there gave 31, 68, 209 and 557 ns: writing Horner
out takes 17 and 23 % off orders 2 and 3, inside the particle as
outside, and the first `BigFloat` bracket compiles in about 40 s either
way. At order 3, outside the particle, the shared powers cut the lab slice's
term on the bracket's dual numbers from 472 to 274 ns, and its
Laplacian, in plain numbers, from 98 to 21 ns; the near-field terms
(73 ns at orders 1–3) and forming the invariants (14 ns) are the rest.
So carrying the lab slice costs five times what the source cost at
order 3, and the projection is mostly source evaluations ([The
transfer's cost](#the-transfers-cost)) **(open)**: on Symmetry the
grouped form's projection cost 8.2 times what it did at order 3 and a
step 4.9 times ([Prescribed paths](#prescribed-paths-1) under "Measured
results"). The grouped form costs more to compile in `BigFloat`: the
particle tests take 5m03 on the laptop (5m46 before the powers were
shared), against 1m53 one function per order and 43 s before M5.

`labslice.wl` asserts: the density's displacement against the lab's own
formula at `γ = 5/4`; that the construction at `t′ = 0` and `v = 0` is
`nearfield.wl`'s; `Λ_N = 0` at `v = 0`; `Λ₁ = T₂` plus the field of the
slicing density; the decompositions and Laplacians, inside and outside,
at random exact points; and orders 0–3 of the point limit against the
series of the exact field of uniform acceleration, the Born field
`-Q/4πD` with `D² = g²S²/4 - (X² - t²)`, on the tilted slice
`t′ = -v·y`, at three points and velocities, exactly. That is the
independent check at `t ≠ 0` that `INSPIRAL-PLAN.md`'s M5 asked for.
`Λ₁` exerts no force on the particle at rest: the slicing field's
cancels `T₂`'s `(11/60)δm v²α′ + (11/30)δm (v·α′)v`. So M6a's self-force
needs no order-1 lab-slice term.

The particle field carries `Λ_N` with order `N`, and the near field
takes `C` for `ä`; the bracket follows ([The split](#the-split)). With
them, along any motion, the bracket with orders up to `N` carried is
`O(ε^{N+1})` when the derivatives of the velocity scale as `εᴺ`, inside
the particle and out (`particle_tests.jl`); before, `T₂` alone left
`Q(v·y)²(α′·y)ρ₀′` at `O(ε)` inside it.

### The equations of motion

[`src/dynamic.jl`](src/dynamic.jl) and
[`src/predictor.jl`](src/predictor.jl), `INSPIRAL-PLAN.md`'s M6a:
`INSPIRAL.md`'s "Equations of motion" and "The acceleration and its
derivatives", with two departures that the owner chose on 2026-11-19
(`HISTORY.md`, "Particles").

`Dynamic(external, past; onset, n2)` is a motion in which each particle
moves under its forces. With `F = ∫(∇ρ)g − v∫ρġ` and `QΦ̄ = γ∫ρg`, the
averages of "Equations of motion" for a field `g` with rate `ġ`, the
equation of motion of particle `k` is

    E = (M₀ + QΦ̄ₑ) γ a − F_grid − F_own − Σ_b F_b − (I − vvᵀ)(F_ext + F_N) = 0,

with three parts:

- **`F_grid`** is the remainder's force, `particle_forces`' pairing, and
  its potential `γ∫ρΦ_r`.
- **`F_own`** is the force and potential of the particle's own near field
  `Ψ − Φ_C`: the near-field terms and lab slices of orders 1 to `order`
  (`own_force`).
- **`F_b`** is the other particles' particle fields `Ψ_b` (`other_force`),
  with the window taken to be 1 on the support.

`F_ext = external[k](z, v)` is an `isbits` callable, such as
`SpringForce(centre, k)`. `F_N` is the `interaction` between the
particles, also `isbits`, `NoInteraction()` unless one is given: the
binary's `NewtonianForce(G)` ([Initial data](#initial-data)), read at the
other particles' positions along their jets, so that its `τ`-derivatives
enter `Ė` and `Ë`. It enters as `F_ext` does, through `(I − vvᵀ)`.

**The own field by quadrature (departure).** `own_force` and
`other_force` integrate over the support with `SupportRule`:
`ball_rule(16, 8)` on the rest frame's unit ball, mapped to the lab by
`x = z + Λ⁻¹ℓy` with `d³x = ℓ³d³y/γ`. The density and the own near field
are polynomials inside the support at any velocity, so the rule is exact
for them; a finer rule changes nothing at `10⁻¹³`. At rest it gives
M1's coefficients ([The near field](#the-near-field)): `−δm a`,
`self_force_addot·ä + self_force_a2a·a²a`, and the order-2 potential
`self_potential_a2·a²`, to roundoff. Moving at `v = 0.2` in any
direction, the order-1 force with its lab slice is `−δm γ a` to `10⁻¹⁴`.
That is the covariant renormalization: with it, `M₀γa − F_own = Mγa`, so
the particle's inertia is the physical mass along and across the motion.
`INSPIRAL-PLAN.md` named M1's at-rest coefficients instead, which miss
the lab slice's `O(v²)` terms.

**The jets, solved together (departure).** The unknowns are `a`, `ȧ`
and `ä` of every particle. The residuals are `E`, `Ė` and `Ë`, the
first three Taylor coefficients of `E(τ)` along the jets' polynomial
`trajectory_at(J, τ)`, by nested ForwardDiff derivatives in `τ`. `a⃛`
and `a⃜`, which the source reads and no residual fixes, come from the
predictor. `INSPIRAL.md` solved `a`, `ȧ` and `ä` in turn, each with the
higher ones from the predictor. But `E` reads `ȧ` through the own
field's rate with a coefficient of about `vδm`, and so the predictor's
error would enter the tangential force at a few percent of radiation
reaction at `v = 0.2`.

**The grid's part along `τ`.** The kernels `∇ρ` and `ρ` at
`trajectory_at(J, τ)` (`density_kernel`) are dual numbers in `τ`. They
stay compact on the support at `τ = 0`, and polynomial inside it, so
the nested rule stays exact. They are paired with the field's Taylor
series:

    Φ_r(τ) = Φ + τΠ + ½τ²∂ₜΠ,      Π_r(τ) = Π + τ∂ₜΠ + ½τ²∂ₜ²Π,
    ∂ₜΠ = LΦ − A P S(J),           ∂ₜ²Π = LΠ − A P Ṡ(J)

- `LΦ` is `wave_rhs!`'s rate of `v` before the source is subtracted,
  which `inspiral_rhs!` hands to the solve (`rhs_trajectories`).
- `LΠ` is a second `wave_rhs!`, of the state `(Π_r, 0)`
  (`rate_laplacian`).
- `⟨K, A P S⟩` is `source_pairing` (below), and `Ṡ` its derivative along
  the jets.

The source is exactly affine in `ä`. With order 3 carried, its
dependence on `ä` cancels near the particle, since `∇²Φ⁽³⁾ = 𝒟²Φ⁽¹⁾`.
So the `ä` block of the Jacobian is `Mγ` but for `δm_h`,
`INSPIRAL.md`'s worry, which a particle at rest in its own field sees at
`3·10⁻⁶ M` (the suite's coarse box), and on M4's layout at `7·10⁻¹⁰ M`
at every resolution from `d/4` to `d/12`, so the `ä` system stays
well conditioned as `hₑ` falls ([The equations of
motion](#the-equations-of-motion-1) under "Measured results").

**`source_pairing`** ([`src/transfer.jl`](src/transfer.jl)) is
`⟨K, A P S⟩` without a field. It projects the source on the support's
elements and on every element sharing a node with them
(`projected_source`), by the rule the projection takes there:
- the nested rule within `rnear·hₑ`;
- a graded rule beyond, which differs from the nested one by `2·10⁻⁷`
  there, so the projection's own choice is copied.

It then averages at the shared nodes and pairs as the continuous
pairing does (`pair_projected`). It equals `project_source!` followed by
`pairing` to `10⁻¹²`. The elements of the nested rule are projected
point by point of their outermost line's rule, threaded, as
`project_near_host!` does: the support's own element costs more than the
26 others together, and one thread per element left 64 threads waiting
on it.

**The solve** (`solve_jets`) is Newton's method with a Jacobian of
finite differences, kept from the last solve while the chord iteration
converges at least tenfold per step. It is found again when the
hand-over's blend has moved by a quarter since, and when the force has
taken over: the blend's Jacobian is wrong by `γ - 1` and `δm_h`, small
enough that the chord iteration converges with it all the same, so it
would otherwise be kept for good. It starts from the last solve's
jets advanced along their polynomial, or the blend of the past's and the
predictor's.

The source's projections near the particle are the costly part. One
projection of the source along the jets, in a dual number, gives both
`A P S` (its values) and `⟨ρ, A P Ṡ⟩` (its partials). The source reads
the jets weakly, so it is found once at the first guess and held while
Newton converges, and found again only if the jets moved more than
`source_tol = 0.1` from there, relative to their size. On a coarse box
of `bin/dynamic.jl`'s layout (`hₑ = 1/2`, three levels), with the force
taking over within `onset = 1/4`, the jets move 0.02% to 9% from the
first guess, and never finding the source again moves the force by at
most `3·10⁻⁸ F_RR` and `ä` by `10⁻⁵` of itself, against the
`source_tol = 10⁻⁶` the solve first had, which found it twice per
solve. `m.scratch.last` records the iterations, the projections, how far
the jets moved from each (`moves`) and the Jacobian.

**The predictor** (`predicted_jets`) is the instantaneous acceleration
under `F_ext`, the interaction and the other particles' `Φ_C` in point
form, with the inertia `(M + QΦ_C)γ`: the physical mass and the other
particles' potential, the point form of the equation of motion's
`m = M₀ + QΦ̄ₑ`, which `other_force`'s potential equals in uniform motion.
`INSPIRAL.md`'s point form has `M` alone; for a binary that leaves the
predicted acceleration short by about `q²/4πdM` of itself, an orbit
held on the predictor's circle eccentric, and its `ä` biased ([The
breathing instability](#the-breathing-instability), "The release"). It is differentiated along its own
motion by iterating on the Taylor polynomials: each pass makes one more
derivative exact, and five give `a⃜`. The spring's jets are its
circle's to roundoff, `Ω² = k/(γM)` (`spring_circle`). A two-body orbit's Taylor polynomial
follows its RK4 integration to seventh order in `t`.

**The predictor's `a⃛` and `a⃜` bound the charge.** The source is
written with the solved `ä` and the predictor's `a⃛`, which do not
agree when `ä` oscillates at a frequency the predictor's point
particles do not have. The order-3 near field's `ä` term, `∝ r²` out to
the window's edge, then leaves an error source over the window's ball.
Its field acts back on both particles with a delay of the window's
size. Above `q² ≈ 0.02` (`M = 1`, `d = 1`, the window `1.25–2.5`) that
loop's gain exceeds one, and the binary's separation oscillates at
`ω ≈ 8`, growing; M6b's `q² = 0.005` is a quarter of the way there
([The breathing instability](#the-breathing-instability) under
"Measured results").

**The data and the hand-over** follow [Assumed pasts](#assumed-pasts).
`past` is a `Prescribed` motion, whose retarded field the data take
(`retarded_path`). The force takes over by blending the residuals,

    E_blend = (1 − S) M (a − a_past) + S E,   S = smoothstep(n2, t/onset),

so that at `t ≤ 0` the jets are the past's, bit for bit, and the data
are exactly the past's. Through the ramp, `S`'s derivatives enter `Ė`
and `Ë`, and with `n2 = 4` the solved `a`, `ȧ` and `ä` are continuous
at both ends. Under a constant force from rest it gives `a = S F/M`,
`ȧ = Ṡ F/M` and `ä = S̈ F/M` (tested).

With `onset = 0` the force takes over at once, and
`dynamic_initial_state` solves the jets and rebuilds `Ψ̂` with them three
times, so that the data take the jump. On the suite's coarse spring the
remainder's force then differs from the prescribed circle's by `0.4 %`
of radiation reaction, against `3·10⁻⁵` for `onset = 0.1`.

**Cost.** On one EPYC 7543 node, 64 threads, `bin/dynamic.jl`'s layout
at `d/4` (9.4 million nodes, job 606323), a step takes 2.34 s against
0.45 s for the prescribed circle's. A right-hand side takes 0.41 s, of
which the solve 0.31 s: one source projection (0.064 s), `LΠ` (0.048 s)
and three chord iterations of 0.088 s, each residual's largest part the
own near field's quadrature with its two `τ`-derivatives (0.055 s,
serial then). That quadrature, and the other particles' fields', are now
threaded over chunks of 32 of the rule's 2 048 points, summed in the
chunks' order so the result does not depend on the thread count
(`support_integrals`); it halved the binary's step at `d/4`, from 9.2 s
to 4.6 s ([The binary](#the-binary) under "Measured results"). A new
Jacobian costs nine residuals more per particle. `renew_jacobian!` has
the next solve find it afresh, for a diagnostic that needs it at the
current state. The solve's cost does
not grow with the resolution, since the support meets one element and
its 26 neighbours at every `hₑ`; `LΠ`, a whole `wave_rhs!` per stage,
does, and at `d/12` it doubles the circle's step ([The equations of
motion](#the-equations-of-motion-1) under "Measured results").

### The split

The particle field and its time derivative, `INSPIRAL.md`'s "The
particle field":

- `particle_field(m, x, traj; order)` is
  `Ψ = Φ_C + Σ_{N ≤ order} (Φ⁽ᴺ⁾ + Λ_N)`, the near field and the lab
  slice of each order, `order` from 0 (the particle paper's `Φ_C`
  alone) to 3, so that M4 can measure what each order buys.
- `particle_rate(m, x, traj; order)` is `𝒟Ψ`, a dual-number derivative
  in `t` of `Ψ` along the trajectory's Taylor polynomial.

`source_bracket(m, x, traj; order)` is one particle's `𝒟²Ψ - ∇²Ψ + ρ`.
Near the particle `∇²Ψ`, `(v·∇)²Ψ` and `ρ` are each of size `Q/ℓ³`, and
the bracket is assembled without subtracting them:

- `ρ` cancels against `□_vΦ_C = ∇²Φ_C - (v·∇)²Φ_C` analytically, and
  each near-field term has `∇²_x = ∇²_y + γ²(v·∇_y)²`, where
  `γ²(v·∇_y)² = (v·∇_x)² = (v·∂_z)²`. So the bracket is
  `𝒟²Ψ - (v·∂_z)²Ψ`, the part of `Ψ`'s second time derivative the
  acceleration causes, minus `∇²_y` of the near-field terms and of the
  lab slice, which is their generated closed form. The lab slice obeys
  the same `∇²_x = ∇²_y + (v·∂_z)²`, as every function of `y` at fixed
  `v` and rest-frame derivatives does.
- `Ψ` depends on `x` and `t` only through eleven invariants: `q = |y|²`,
  the four `u·y` for the rest-frame vectors `u = v, α′, B, C`, and their
  six dot products that the lab slice reads, `v²`, `v·α′`, `|α′|²`,
  `v·B`, `α′·B` and `v·C`. With `r = x - z` and `M = Λ(v)² = I + γ²vvᵀ`
  they are `rᵀMr`, `(Λ(v)u)·r` with `Λ(v)v = γv`, and numbers that do not
  depend on `x`, so their dependence on time is through `r`, with
  `ṙ = -v` and `r̈ = -a`, and through `M`, the `Λ(v)u` and the dot
  products. The lab slice reads the dot products only through its
  groups' coefficients, which `ParticleJets` holds with their rates. Of each invariant `I` the bracket needs the rate `İᵤ`
  of uniform motion (`r` moving with `-v`, everything else held) and the
  acceleration's parts `δİ = İ - İᵤ` and `δÏ = Ï - Ïᵤ`, written out term
  by term: for `q`, `δq̇ = rᵀṀr` and `δq̈ = -2aᵀMr - 4vᵀṀr + rᵀM̈r`.
  Then

      𝒟²Ψ - (v·∂_z)²Ψ = Σᵢ Ψ_i δÏᵢ + Σᵢⱼ Ψ_ij δİᵢ (2İᵤ + δİ)ⱼ,

  the coefficient of `ε₁ε₂` in `Ψ(I + ε₁δİ + ε₂(2İᵤ + δİ) + ε₁ε₂δÏ)`, one
  evaluation of `Ψ` on nested dual numbers.

The cancellations left are between terms of size `Qa/ℓ²`, and cost
little (see [The source bracket](#the-source-bracket)). The generator
emits each near-field term and its Laplacian as a function of the
invariants (`_near_field_term`, `_near_field_laplacian`) as well as of
`y`.

`ParticleSource(models, w, trajs; order)` is the effective source for
several particles, a callable `S(x)`,

    S = W Σₐ [𝒟²Ψₐ - ∇²Ψₐ + ρₐ] - 2∇W·∇Ψ̂ - Ψ̂ ∇²W,

zero beyond the window, and `particle_source(models, w, x, trajs; order)`
is the same at one point. It holds each particle's `ParticleJets`, the
`x`-independent `M`, the `Λ(v)u`, the dot products and the lab slice's
coefficients (the term's with their first two time derivatives, the
Laplacian's alone), by dual numbers along the trajectory, once per
source and not per point, and is `isbits`, so that it can be a kernel
argument; with the coefficients it is about 18 KB per particle. In the
window's transition the same evaluation of `Ψ` carries a second outer
partial seeded with `∇W·∇I`, which gives `∇W·∇Ψ`, and its value gives
`Ψ`. Before M5, on the laptop, a point inside the window cost 0.14 µs
for both particles and one in the transition 0.22 µs, of which 11 ns is
`window_terms`, and building the jets 0.8 µs per particle ([The
transfer's cost](#the-transfers-cost)); the lab slice multiplies the
first two by about ten (**The lab slice** in [The near
field](#the-near-field)).

### The window

`Window(centre, R₁, R₂; continuity = m)` is one inside `R₁`, zero
beyond `R₂`, and `1 - S_m((r - R₁)/(R₂ - R₁))` between, with `S_m` the
polynomial step of degree `2m + 1` whose first `m` derivatives vanish at
both ends,

    S_m(ξ) = ξ^{m+1} Σₖ₌₀^m C(m+k, k)(1 - ξ)^k,   S_m′ = (2m+1)C(2m, m) ξ^m (1 - ξ)^m.

So `W` is `C^m` and no smoother. `INSPIRAL.md` asks for `C^{P+1}` or
better, and `m = P + 1` is the choice: degree `2P + 3`, `9` at `P = 3`.
A larger `m` steepens the step's middle, whose slope grows like `√m`,
and costs resolution for smoothness the scheme of order `P` cannot use.
`window_terms(w, x)` gives `W`, `∇W` and `∇²W` in closed form; `W = 1`
holds exactly where the particles are, so the split is exact there.

### The transfer

[`src/transfer.jl`](src/transfer.jl), generic in `D` and tested in 1D,
2D and 3D; the particle physics on top of it is three-dimensional.
`INSPIRAL.md`'s "The transfer operator": within an element `φₙ` is the
tensor-product Lagrange polynomial of node `n` and `wₙ` its quadrature
weight, and

    (P S)ₙ = (1/wₙ) ∫_{element(n)} S φₙ,    ⟨P S, g⟩_w = ∫ S g_h

for every grid function `g`, with `g_h = Σₙ gₙ φₙ` its reconstruction,
discontinuous across faces. It is element-local and needs no exchange.

- `TransferTables(T, P; q = P + 3, graded = ((1, 14), (2, 10), (3, 8),
  (4, 7)), rfar = 9, nsinh = 48, nmid = 16, ninner = 24)` is `isbits`
  and sits beside the `Element`, which it leaves alone. It
  holds the Gauss–Lobatto nodes and weights with their barycentric
  weights, so that `φᵢ(ξ) = λᵢ ∏_{j≠i}(ξ - ξⱼ)` anywhere; the far
  rule's `q` Gauss–Legendre points; the `q × (P+1)` Lagrange table at
  them and the same divided by the node weight, `wᴳₖ φᵢ(ξᴳₖ)/ŵᵢ`, which
  is the far rule's one-dimensional factor of `P` (the element's
  Jacobian cancels between the integral and `wₙ`); and the reference
  Gauss points of the nested rule; and the graded rule, a `GaussRule`
  (points, weights and contraction table) for each `(distance, points)`
  pair of `graded`, with `rfar`, the distance from which the far rule
  applies ([Quadrature](#quadrature)). All built in `BigFloat` and
  rounded once. There is no derivative table at the
  far rule's points, since nothing reads one; derivatives come from the
  product form where they are needed.
- `ParticleSupport(z, v, ℓ)`, or `ParticleSupport(m, traj)`: where a
  particle is for the transfer. Its support is the ellipsoid
  `|Λ(v)(x - z)| ≤ ℓ`.
- `project_source!(du, p, t, S, particles; ball, rnear = 1, factor = -1,
  var = 2)` adds `factor · P S` to variable `var` of `du`, by default
  subtracting it from `v`'s rate as the remainder equations want. `S`
  takes an `SVector{D}` and is a kernel argument, so it is `isbits`;
  `ball = (centre, R)` holds its support, and elements that miss it are
  skipped, and blocks that miss it are left out of the launch. Elements
  at least `rfar·hₑ` from every particle take the far rule in two
  kernels launched through `TreeAMR.launch_by_owner!` over the list of
  the ball's blocks, split evenly over the threads (M4, [Prescribed
  paths](#prescribed-paths)): one over `E·q` points per dimension and
  block evaluates `S` into a scratch array (`projection_scratch`), and
  one per element contracts its `q^D` values one dimension at a time, in
  place, into `P S` at its nodes. On a device the far rule runs over a
  list of its elements instead, the graded rule in kernels of the same
  kind, and the nested rule over a list of its points
  ([On a device](#on-a-device)). On the CPU the
  others run on the host: those at
  least `rnear·hₑ` from every particle take the graded rule, `q` points
  per dimension by their distance from the nearest particle, evaluated
  and contracted one dimension at a time as the points are visited
  (`tensor_rule`), threaded over elements one band at a time, and the few
  dozen closer ones take the nested rule, threaded over the points of
  each element's outermost line, handed out one at a time, and summed
  afterwards in the rule's order, since the element that holds a
  particle can be a third of the nested work. Both keep each element's
  values on the host, and one kernel adds them to its nodes on the
  state's backend (`add_elements!`). Each element writes only
  its own nodes, and every sum is
  in a fixed order, so the result does not depend on the thread count. An
  element near two particles takes its rule from the nearer one, since
  the other is then at least about half their separation away. An
  element that two supports meet is refused.
- `pairing(p, t, u, K, s; var = 1)` is `∫ K g_h = ⟨P K, g⟩_w` for a
  particle kernel `K` that vanishes outside the support, `ρ` or `∇ρ`
  (`K` may return a vector). It visits the elements `support_elements`
  finds, those meeting the box `[z - ℓ, z + ℓ]`, at most `2^D` since
  `2ℓ < hₑ`, from the box's corners through `TreeAMR.locate_point` and
  the element arithmetic of `node_coordinates`, and reads the state on
  the host, from a device through copies of the blocks it touches. A
  `mesh_fold` of `wₙ (P K)ₙ gₙ` gives the same at the cost of
  a projection and a pass over the mesh; the tests keep it as the
  reference ([The transfer's cost](#the-transfers-cost) has both).
  With `continuous = true` it first replaces each node on an element's
  boundary by the average over the elements that share it, which is how
  the inspiral reads its forces ([The averaging](#the-averaging)).
- `reconstruct(p, t, u, x)` and `reconstruct_gradient` give `g_h(x)` and
  `∇g_h(x)` at any point, for the flux spheres (M6b) and the tests. A
  point on a face between elements takes the upper element, as
  `locate_point` gives a point on a face between blocks to the upper
  block.
- `ball_rule(T, n_r, n_θ)`: Gauss in the radius with the `r²` in the
  weights, times Gauss in `cos θ` and `2n_θ` equal steps in `φ`, for the
  averages over a particle's ball in its rest frame (M3 on).

The transfer does not look for periodic images: the source's ball and
every particle's support must lie inside the box, and `support_elements`
refuses a support that reaches a face. On a refined forest every block
the source's ball meets, and every block that holds part of a particle's
support, must be on the finest level ([Nested boxes](#nested-boxes)).
The pairing runs on the host, and on the CPU the graded and nested
rules too.

### The averaging

[`src/transfer.jl`](src/transfer.jl) and
[`src/inspiral.jl`](src/inspiral.jl). The particle's support is far
narrower than an element, so while it straddles a face the pairing
`∫(∇ρ)Φ_r,h` reads the jump `[Φ_r,h]` there, a term of size
`Q[Φ_r,h]/ℓ` that the continuum does not have, and M4 measured it as
impulses of tens to hundreds of times radiation reaction at every face
crossing ([Prescribed paths](#prescribed-paths-1) in "Measured
results"). The paper's averaging post-processing (its eq. 98–100) makes
the reconstruction continuous: every node that elements share takes the
mean over them, two on a face, four on an edge and eight at a corner.
On one level coincident nodes have equal weights, so this averaging `A`
is the `⟨,⟩_w`-orthogonal projection onto continuous fields, and
self-adjoint. The inspiral uses it on both sides of the transfer:

    dv -= A P S                                 # the source, written
    F = ∫(∇ρ)(AΦ_r)_h - v∫ρ(AΠ_r)_h             # the force, read

so that `⟨Π_r, A P S⟩_w = ∫ S (AΠ_r)_h` and the force is
`-∂_z ⟨A P ρ(z), Φ_r⟩_w`, the gradient of the discrete interaction energy
as before, with `A P` in place of `P`. A straddling support reads the
jump of `∇(AΦ_r)_h`, of size `Q[∇Φ_r,h]`, not `Q[Φ_r,h]/ℓ`.

- `SharedNodes(fs, ball)` holds the blocks the source's ball meets, the
  ones `project_source!` writes, and for each the same-level block
  across each upper face among them; it is built once, in
  `InspiralProblem`, since the ball does not move.
- `average_shared!(ua, sn, var, Val(P+1))` averages one dimension at a
  time: each pair of coincident nodes across a face along `d` takes
  their mean, inside a block and across its upper face, one kernel
  launch per dimension with a work item per pair, on `ua`'s backend
  (`SharedNodes` holds its lists there too). The passes together give the group's mean, the same values
  the pairing reads. A face to a block outside the ball's is left alone,
  so at the ball's outermost blocks a node some of whose sharers are
  outside gets no exact mean; the source has fallen to zero there with
  the window.
- `inspiral_rhs!` averages the source alone, without the wave equation's
  part or a second array: in the ball's blocks it projects the source
  into `du`'s first variable, which `wave_rhs!` has just set to `v`,
  averages it there, adds it to `dv`, and writes `du = v` again, in
  kernels over the ball's blocks.
- `pairing(…; continuous = true)` averages the nodes of each element the
  support meets over all the elements that share them, which it finds
  through `locate_element`; it refuses a neighbour on another level, or
  across the domain's faces, where it would need a periodic image.
- `InspiralProblem(…; continuous = true)` is the default;
  `continuous = false` is the transfer and its adjoint alone, and
  `particle_forces(…; continuous)` reads either way on either problem.
  M3's and M3b's measurements, and M4's first series, ran without the
  averaging.
- **(open)** Near the finest level's edge the reading refuses a support
  element with a coarser neighbour, one element further out than the
  transfer's own refusal; the nested boxes keep the particles well
  inside.

### Quadrature

`INSPIRAL.md`'s "Quadrature" proposed tensor Gauss–Legendre far from the
particles and, within `r_near ≈ 2hₑ`, a tensor-product sinh rule
(Johnston and Elliott, 2005) that clusters points about the particle on
the scale `ℓ`. The far rule is as proposed, but only from `r_far = 9hₑ`
on. Between `r_near = hₑ` and there a graded tensor Gauss rule takes its
place, and within `r_near` a nested rule split at the support replaces
the sinh rule.

**The profile's edge.** `ρ₀ ∝ (1 - σ²)⁴` is only `C³` at `σ = 1`, and
across such an edge every Gauss rule converges algebraically, the sinh
transformation included, because it is the edge and not the scale `ℓ`
that limits it. In 1D, a bump of half-width `ε = 10⁻³` against a
Lorentzian of the same width, relative errors of the sinh rule:

| points | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| bump `(1 - x²/ε²)⁴` | 0.12 | 0.05 | 2.3e-3 | 4.8e-5 |
| Lorentzian `1/(x² + ε²)` | 1.1e-3 | 5.1e-6 | 4.8e-12 | 2.2e-23 |

`∇ρ` has the same edge (`C²`), and so, weaker, does the source `S`. So
the near rule puts a breakpoint wherever a line crosses the support.

**The nested rule.** One dimension at a time: the outer coordinates are
fixed and the line along the next dimension is integrated, so each line
can have its own breakpoints and its own scale.

- *Breakpoints.* The support is `rᵀMr ≤ ℓ²` with `r = x - z` and
  `M = I + γ²vvᵀ`. With some coordinates fixed and the rest minimized
  over, the form left on the fixed ones is `|r_K|² + c(v_K·r_K)²` with
  `c = γ²/(1 + γ²|v_free|²)` (Sherman–Morrison), so the extent of the
  support's section along the line is the pair of roots of a quadratic.
  The integral over the remaining dimensions also changes character
  where the section starts to cross an element face in one of them, so
  each of those is free or fixed at either face, and every combination
  adds two roots: at most `2·3^(D-d)` breakpoints at level `d`.
- *Inside the support's extent,* `ninner = 24` Gauss points per segment,
  plain on the innermost line, where the integrand is smooth between
  breakpoints, and under `x = a + (b - a)(1 - cos θ)/2` on outer lines,
  where the integral over the remaining dimensions behaves like a
  half-integer power of the distance to the segment's ends (`(c² - t²)^{9/2}`
  for `ρ₀` in 2D). With 16 points the bump in 3D was off by `2·10⁻¹⁰`.
- *Outside,* the sinh rule toward the particle's centre projected onto
  the segment, `ξ = ξc + ε sinh(μu - η)`, with the scale `β` the
  distance from the particle's centre to the line: through the fixed
  coordinates and to the element in the remaining ones. Outside the
  support `β` is at least about `ℓ`. A segment with `β` at least half
  its length takes `nmid = 16` points, a closer one `nsinh = 48`; both
  are converged at the switch, so it moves the result by roundoff.

A tensor sinh rule has one scale per dimension, and that does not fit
every line of an element: with the particle just outside a face, `1/r²`
needed 64 points per dimension at `ℓ/hₑ = 10⁻³`, and `1/r³` had not
converged at 64. That is why the nested rule is used on every near
element and not only on the at most `2^D` the support meets.

**Point counts.** The points per line that bring the nested rule to
`10⁻¹²` of `max|∫ f φₙ|` on a unit element, for a particle of size `ℓ`
centred just outside a face (`f = 1/r` regularized inside, as the
Coulomb field of a uniform ball, and `1/r²`) and inside the element
(`1/r`):

| `ℓ/hₑ` | `5·10⁻²` | `5·10⁻³` | `5·10⁻⁴` | `5·10⁻⁵` |
|---|---|---|---|---|
| face, `1/r` | 24 | 32 | 32 | 40 |
| face, `1/r²` | 32 | 40 | 64 | 64 |
| inside, `1/r` | 24 | 32 | 32 | 32 |

The count grows like `log(hₑ/ℓ)`, as `INSPIRAL.md` wants, and the
suite checks `16 + 8 log₁₀(hₑ/ℓ)` for the first row. On the first run's
source (`ℓ/hₑ = 8·10⁻³`, orders 1–3), against a reference at 64 points:
an element `ℓ` from the particle needs 48 points to reach `6·10⁻¹³`, one
`0.08hₑ` away 24, and one `0.5hₑ` or more away 16, which is where
`nsinh` and `nmid` come from. Integrated against a polynomial of degree
`P` per dimension, the particle's own `ρ` is exact to `10⁻¹²` from
`ℓ/hₑ = 10⁻¹` to `10⁻⁴`, moving or not, with the support straddling an
element corner, and `Σₙ wₙ (P ρ)ₙ = Q/γ`.

**The graded rule, `r_near` and `r_far`.** Wherever two rules meet,
they must agree to `10⁻¹²`, so that a particle crossing the switch does
nothing visible, and away from the support, which only the nested rule
splits at, a tensor Gauss rule converges geometrically in the element's
distance from the particle: the source is analytic there. So the points
per dimension grow toward the particle instead of the nested rule
spreading out. On the first run's source (`hₑ = d/8`, orders 1–3), the
worst error at a node, relative to `∫|S|` over the element, of `q`
Gauss points per dimension against 32, over 200 elements at each
distance `δ` of their nearest point from the nearer particle, in random
directions and offsets, leaving out elements within `hₑ` of the
window's spheres:

| `δ` | `q = 6` | 7 | 8 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|
| `1hₑ` | 3.5e-6 | 2.4e-7 | 1.7e-8 | 7.4e-11 | 2.5e-13 | **8.9e-16** |
| `2hₑ` | 2.5e-8 | 4.1e-10 | 6.5e-12 | **2.7e-15** | 1.0e-15 | 1.1e-15 |
| `3hₑ` | 2.6e-9 | 2.0e-11 | **1.4e-13** | 2.3e-15 | 3.0e-15 | 2.9e-15 |
| `4hₑ` | 7.2e-11 | **3.5e-13** | 3.2e-15 | 4.4e-15 | 2.9e-15 | 1.3e-15 |
| `5hₑ` | 1.7e-11 | 7.1e-14 | 4.8e-15 | 3.5e-15 | 2.4e-15 | 2.7e-15 |
| `8hₑ` | 2.0e-12 | 1.4e-14 | 1.7e-14 | 1.1e-14 | 7.4e-15 | 6.3e-15 |
| `9hₑ` | **3.7e-13** | 3.9e-16 | 1.1e-16 | 7.9e-17 | 8.5e-17 | 9.5e-17 |

The bold entries are the defaults: `graded = ((1, 14), (2, 10), (3, 8),
(4, 7))`, each pair the distance from which a `q` applies, and
`rfar = 9` for the far rule's `q = P + 3 = 6`, which nothing closer
reaches `10⁻¹²` with. Within `rnear = 1` the nested rule applies;
14 points at `0.5hₑ` give `6·10⁻¹²`, and a smaller `rnear` saves
nothing ([The transfer's cost](#the-transfers-cost)). Placed at random,
elements come out worse than on the axes, where the far rule seemed to
reach `10⁻¹²` near `5hₑ`; `HISTORY.md` has that table. A model `1/r³`
source does with fewer points, so it is the real source's structure on
scales larger than `ℓ` that needs them. The suite checks every band and
`r_far` in directions spread over the sphere, and that a source that does not move projects
the same to `10⁻¹²` with and without a particle on either side of
`r_near` and of an element face.

**The window's edge.** The far rule's elements are nearly all the
window's: of the first run's 31 102 at `hₑ = d/8`, off the grid, 24 lie
inside `R₁`, and the others in the transition or cut by a sphere. There
the source is `W·bracket - 2∇W·∇Ψ - Ψ∇²W`, with `W` a polynomial of
degree `2P + 3` in `r` over `R₂ - R₁ = 10hₑ`, and the source only
`C^{P-1}` at the spheres, as `∇²W` is. The far rule's error, the largest
`|ΔPS|` on an element over its largest `|PS|`, against `q = 10` (against
`q = 32` where cut; 2026-11-06, the M5 source at order 3; `main` gives
the same):

| elements | count | `q = 4` | 5 | 6 |
|---|---|---|---|---|
| inside `R₁`, beyond `9hₑ` of the particles | 24 | 9.0e-8 | 3.7e-11 | 1.1e-13 |
| transition, `2hₑ` or more from the spheres | 12 716 | 9.6e-6 | 2.8e-8 | 3.8e-11 |
| transition, within `2hₑ` of a sphere | 10 414 | 3.6e-4 | 9.6e-7 | 9.3e-10 |
| cut by `R₁`, `R₂` | 476, 7 472 | 5e-4, 8e-4 | | 5e-5, 1e-4 |

The cut elements' row is over the largest `|PS|` among 150 of them
sampled, since `PS` nearly vanishes on some cut by `R₂`. There the
error falls only algebraically, to about
`1.5·10⁻⁶` at `q = 16`; in the suite's measure, `max |w ΔPS|` over
`∫|S|`, it is `6·10⁻⁴` at `q = 6` on those cut by `R₁`.

**Inconsistent:** `HISTORY.md` ("Particles", 2026-10-30) has M2 recording
`10⁻⁸`–`3·10⁻⁷` there, in a measure it does not give, which neither of
these reproduces.

So the `10⁻¹²` of `INSPIRAL.md` holds on
none of the window's elements; what this error does to the field at the
particles, and how it falls with `hₑ`, is not measured **(open)**.

### The right-hand side with particles

[`src/inspiral.jl`](src/inspiral.jl), `INSPIRAL.md`'s "The remainder on
OLDG", "The right-hand side" and "Time integration", as far as they need
no solve (`INSPIRAL-PLAN.md`'s M3). The remainder `(Φ_r, Π_r)` is the
package's `(u, v)`, and

    du = v
    dv = Σ_d D_d(D_d u) - P S

with `wave_rhs!` unchanged and the source subtracted after it.

- **The state** is one plain vector: the field's state vector, `u` and
  `v` interleaved block by block as `statearray` has them, followed by
  `z` and `v` of each particle, six numbers per particle.
  `field_state(u, p)` is the field's part as a view, which every function
  that takes a field state accepts with `p.wave`, as TreeAMR's multi-set
  state vectors are used through `stateview`; `particle_state(u, p)` reads
  the particles, in one copy of the vector's tail, which on a device is
  all that crosses to the host. IMEXRungeKutta's stage arithmetic by block owner takes a
  plain `Array` only, and the particles' entries are added to thread 1's
  ranges of the partition (`inspiral_partition`), so that path needs no
  change there.
- `InspiralProblem(wave, models, window, motion; order = 3, tables,
  rnear = 1)` holds the three-dimensional `WaveProblem`, the particle
  models, the window, the motion, the near-field order, the transfer
  tables and the projection's scratch, which is reused across calls and
  carries nothing between them. It refuses a window's ball or a
  particle's support at `t = 0` that reaches a block coarser than the
  finest ([Nested boxes](#nested-boxes)). The motion is `Prescribed(path)`, with
  `path(t)` the particles' `Trajectory`s at `t`, `isbits`;
  `uniform_motion(z, v)` is one, and `circular_motion` and
  `hyperbolic_motion` are M4's ([Prescribed paths](#prescribed-paths)).
  `Dynamic` is M6a's: its trajectories are solved from the state, inside
  the right-hand side from `wave_rhs!`'s rate of `v` before the source is
  subtracted ([The equations of motion](#the-equations-of-motion)), so
  `inspiral_rhs!` calls `rhs_trajectories` between the two.
- `inspiral_rhs!(du, u, p, t)`: `wave_rhs!` on the field part,
  `project_source!` of `ParticleSource(models, window, path(t))` over the
  window's ball, subtracted from `dv`, and `ż = v`, `v̇ = a` for each
  particle with `a` from the path. A prescribed motion gives the source
  its trajectories whatever the state; the particles' part of the state
  follows the path to the integrator's error, which the tests check. The
  right-hand side does not truncate, writes nothing of `u`, and is a pure
  function of `(u, t)`, with `t` entering only through the path.
- `inspiral_stage!` truncates the field part and is the stage and step
  limiter; `inspiral_integrator` installs it, with the partition, as
  `wave_integrator` installs `truncate_stage!`.
- `inspiral_initial_state(p; t = 0)`: `Φ_r = (1 - W)Ψ̂` and
  `Π_r = (1 - W)𝒟Ψ̂` through `fill_at_nodes!` at the trajectories of time
  `t`, `Π_r` truncated, and the particles from the path. `Ψ̂` is not
  evaluated where `W = 1`. On a device the field is filled on a host
  field set of the same layout and copied, since `Ψ̂` is host code. For
  a particle in uniform motion
  `(1 - W)Φ_C(z + vt)` is the exact remainder at every `t`, since `Φ_C`
  solves the wave equation with the particle's source, so the same
  function at time `t` is the reference the runs are compared with.
- `particle_forces(p, u, t)`: the remainder's force on each particle,
  `F = -(Q/γ)(∇̄Φ_r + vΠ̄_r) = ∫(∇ρ)Φ_r,h - v∫ρΠ_r,h`, through the pairing
  over the support's elements. It is a diagnostic and does not act on the
  particles; the analytic parts of the force are `own_force` and
  `other_force` ([The equations of motion](#the-equations-of-motion)).
  For a dynamic motion it reads `z` and `v` from the state and solves
  nothing. On a device the
  pairing reads copies of the few blocks around each particle.
- `ball_norm(p, u, centre, radius; p = 2, vars = 1:2)`:
  `quadrature_norm` over the nodes within a ball, through `mesh_fold`,
  with each node's position and weight from its own block's origin and
  spacing, which reach the fold with each point, so it holds on a
  refined forest too.

**The box.** The field of a charge is not periodic, and in a periodic
box the initial data `(1 - W)Ψ̂` has kinks at the faces, where `Φ_C` and
its images do not match. The source also has a net charge,
`∫S = ∫ρ = Q/γ`, since `∫∇²(WΨ̂) = 0`, which in a periodic box drives the
mean of `Π_r` down at the rate `Q/(γV)`. Neither reaches a point before
a signal from the faces does, so the solution at distance `r` from the
centre is that of an unbounded domain until the clean time. In the
continuum that is `L/2 - r`; on the grid the faces' error travels at
about twice the speed of light, and it is about `(L/2 - r)/2`. Every
error norm of an inspiral run is taken within the ball that is still
clean. [Uniform motion](#uniform-motion) has when the faces' error
arrives and how large it is, and [Nested boxes](#nested-boxes) moves the
faces out.

### Nested boxes

`INSPIRAL-PLAN.md`'s M3b: the inspiral runs on a static forest of
nested cubes about the centre, fixed before the run and not adaptive,
since M3's clean time ([Uniform motion](#uniform-motion)) is too short
for a uniform box. The field side is the refined forests' ([Refined
forests](#refined-forests)); what M3b adds is the forest with more than
two levels and the particles on its finest level.

**Why nested boxes.**

- **The resolution needed falls outward.** In the window it is about
  `d/8`, from M3's series. Out to an extraction sphere a wavelength away
  (`λ = 2π/Ω ≈ 16` for the first run) it is `hₑ ≈ 1`, from the 1D sine
  mode's error at `P = 3`. Beyond that sphere the field only has to
  leave. A uniform box pays `d/8` everywhere, and M3's clean time makes
  that box about 24 across for M4's circle and several hundred across
  for five orbits.
- **What needs resolution is known in advance.** It is the window's
  ball about the orbit, which shrinks by 0.7% over five orbits of the
  first run, and the extraction spheres about it.

**Why static.**

- **An adaptive forest would gain nothing here.** What needs resolution
  is already known before the run.
- **Regrids would cost.** Each one changes the operator and so the
  energy. Refining evolved data costs accuracy that nothing recovers
  ([The verdict](#the-verdict)). Each regrid would also restart the
  integrator and rebuild the projection's plan.

**The parts.**

- **The forest.** `nested_cubes(Val(D), w₀, levels)` gives the regions
  of `wave_forest(…; roots, L = 2^levels·w₀, refined)`: the cube of level
  `k` has the half-width `2^(levels-1-k)·w₀` about the box's centre, so
  the finest level, `levels - 1`, covers the cube of half-width `w₀`, the
  root level the periodic box of side `2^levels·w₀`, and every level has
  `roots·E` elements across, its element width twice the next finer
  one's. Each region refines only the leaves of the level below whose
  centres lie in it, so region `k` makes level `k` and no other. With `roots` a multiple of 4 every cube's faces lie on faces of
  the blocks of the level below, and each cube sits `roots/4` blocks of
  its level inside the next coarser one, so balancing refines nothing
  more (a test).
- **One time step for every level,** the finest level's
  ([Time step](#time-step)), as on every refined forest. There is no
  local time stepping: the source on the finest level is most of the
  work.
- **The transfer on the finest level.** `hₑ`, and with it `rnear`,
  `rfar` and the graded bands, stays the finest level's, so every block
  the transfer touches must be on that level: every block the source's
  ball meets, and every block that holds part of a particle's support.
  `InspiralProblem` checks the window's ball and the supports at
  `t = 0`; every `project_source!` checks its ball and the supports
  again, and every pairing its support, since the particles move.
  Anything else is refused, naming the block's level and how far it
  reaches into the ball (its nearest point's distance from the ball's
  centre), or the support's centre. The checks are a pass over the
  blocks and `2^D` `locate_point`s per particle. On the finest level the
  projection, the pairing and the initial remainder are, element for
  element, those of a uniform forest at the finest spacing: the same
  element boxes give the same rules and the same sums, to an ulp (a
  test, against a uniform box over the finest cube with the same
  coordinates).
- **Norms and initial data.** `ball_norm` weights each node by its own
  block's spacing and places it by its own block's origin, and
  `inspiral_initial_state` fills `(1 - W)Ψ̂` at each block's own nodes
  through `fill_at_nodes!`, so both hold on any level; a ball inside the
  finest level gives the uniform forest's norm (a test).
- **Scripts.** `bin/uniform_motion.jl --levels=n --w0=w` runs M3's
  particle on `n` nested cubes, the finest of half-width `w` (by default
  M3's box, `w = L/2`), `2w·hdiv` elements across every level, which has
  to be a multiple of `4E`; `bin/nested_waves.jl` sends the exact
  outgoing pulse `[g(r - t) - g(r + t)]/r`, `g(s) = exp(-(s/σ)²)
  cos(2πs/λ)`, `σ = λ/2`, through the levels, the field alone, and
  records the error and the exact solution in the ball of each level's
  cube, `w_k = 2^k·w₀`, and the energy. The job specs
  `jobs/nested_motion.jl` and `jobs/nested_waves.jl` run them on a
  Symmetry node.

**What the coarse-fine faces send back.** Measured on Symmetry (under
[Nested boxes](#nested-boxes-1) in "Measured results"):

- **Inside M3's clean time the nested boxes give M3's numbers,** the
  errors in every ball and the force, to the digits printed, at `d/4`,
  `d/8` and `d/12`.
- **The coarse-fine face sends back no start-up error.** M3's periodic
  faces spoil the `R₂` ball from `t ≈ 0.19` on, through the kinks the
  non-periodic data have there; at the coarse-fine face at the same
  place the data are smooth, and the `R₂` ball stays clean to at least
  `t = 6`, thirty times longer. In uniform motion the force stays clean
  until the particle leaves the fixed window's `R₁` ball, at `t ≈ 5.7`
  at `v = 0.2`, which is what then spoils it, not the faces.
- **A particle at rest stays clean until the outer faces' error
  arrives;** the coarse-fine faces send back nothing above the
  discretization error. On four and five levels around M3's box the
  errors and the force agree to every digit until `t ≈ 14`, and on five
  levels they stay at their clean level to `t = 20`, the end of the run:
  the force at or below `2.7·10⁻⁷`, the error in the `R₂` ball at
  `2.8–5.0·10⁻⁷`. On four levels the outer faces, at 24, reach the `R₂`
  sphere at `t ≈ 14` and the particle at `t ≈ 16`: through the coarse
  levels their error travels at about 1.5 times the speed of light,
  where it is twice in M3's uniform box, so the clean time at distance
  `r` is about `(L/2 - r)/1.5`. What arrives is mostly a drift of `Φ_r`,
  which exerts little force: the force stays below `6.5·10⁻⁷` to
  `t = 20`.
- **A physical wave crosses a face resolved at 8 elements per wavelength
  or more with about `10⁻³` of its amplitude reflected,** and one at 4
  elements per wavelength with about a tenth, measured at the centre,
  where the reflections of the cube's six faces meet. The radiation of
  the first run (`λ = 16`) is resolved that well out to a face whose
  coarse side has `hₑ = 2`; start-up junk of `λ = 4` only to `hₑ = 1/2`.
  The coarse ghost's degree loss ([Accuracy](#accuracy)) shows in no
  other way.
- **The energy holds** to `2·10⁻¹⁰` relative over `32768` steps on five
  levels.
- **The source cost as the whole forest** in M3b, though it reads only
  the window's ball: its far kernels ranged over every block, and the
  ball's blocks, a few contiguous runs of the forest's order, belonged to
  a few threads. On four levels at `d/12` it was 0.79 s of a 3.66 s step,
  against 0.29 s in M3's uniform box of the same finest cube. Since M4
  the far kernels range over the ball's blocks only, split evenly over
  the threads, which cut the source by 3.1 to 4.7 on the layout for M4
  to M7 ([Prescribed paths](#prescribed-paths-1) in "Measured results");
  the plan's pass over every block on every call remains, and is small.

**The layout for M4 to M7.** `w₀ = 4`
about the centre of mass, 64 elements across each level at `hₑ = d/8`
(`E = 4`, `roots = 16`), and five levels: an outer box of side 128 at
`7.5·10⁷` nodes, as estimated below, about 14 GB. A
convergence series scales every level's spacing together, keeping the
cubes. The faces at 8 and 16 send the first run's radiation back below
the discretization error, about `2·10⁻⁶` in the finest cube, the one at
32 at `1.5·10⁻⁵` from `t ≈ 60`, and the outer faces nothing before
`t ≈ 96`; four levels let the outer faces in from `t ≈ 38`. Start-up junk of
`λ = 4` comes back from the face at 16 at `10⁻²` from `t ≈ 28`. The
outer faces' error from the non-periodic data, at 1.5 times the speed of
light, reaches the window's edge at about `t ≈ 40`, which covers M4's
circle (`t ≈ 5` and a time to measure over) several times. M7's five
orbits, `t ≈ 90`, would need seven levels; M7 runs them in the
seven-patch ball instead, with the sphere at `R1 = 100`
(`INSPIRAL-PLAN.md`'s M7).

**The estimate.** The finest cube holds the source's ball and every
particle's support, with a margin: for a window of `R₂ = 2.5` about a
circle of radius 0.5, `w₀ = 4`. The coarse levels are a small part of
the work, and the source is most of it. Estimated at `P = 3` and 64
elements across each level at `d/8`, with M3's 180 bytes per node. The
memory at `d/12` and `d/16` is for the same cubes. The clean time is
M3's `(L/2 - r)/2` for the outermost faces, taken at the window's edge
`r = 3`; it assumes the coarse levels leave the speed of the faces'
error at M3's twice the speed of light. M3b measured about 1.5 times
through the coarse levels, which makes these clean times about a third
longer: 19, 40, 83 and 169.

| levels | outer side | outermost `hₑ` at `d/8` | nodes at `d/8` | memory at `d/8` | `d/12` | `d/16` | clean time at `r = 3` |
|---|---|---|---|---|---|---|---|
| 4 | 64 | 1 | `6.1·10⁷` | 11 GB | 37 GB | 88 GB | 14 |
| 5 | 128 | 2 | `7.5·10⁷` | 14 GB | 46 GB | 109 GB | 30 |
| 6 | 256 | 4 | `9.0·10⁷` | 16 GB | 55 GB | 130 GB | 62 |
| 7 | 512 | 8 | `1.0·10⁸` | 19 GB | 64 GB | 151 GB | 126 |

A uniform box of side 64 at `d/8` would have `8.6·10⁹` nodes. Each
further level adds `1.5·10⁷` nodes at `d/8`, so the outer faces can be
moved out almost for free; what limits the layout is what the
coarse-fine faces do. A face at half-width `w` sends a reflection of the
physical wave back to the window no sooner than about `2(w - 3)`, at the
speed of light, and the scheme's fast modes come back sooner. The faces
near the window are where the waves are best resolved. The outermost
levels are coarser than `λ/4` and are only meant to keep the outer
faces' error far away.

### Particles in the ball

`INSPIRAL-PLAN.md`'s M8c: the particles in the cube of the seven-patch
ball ([The seven-patch ball](#the-seven-patch-ball)), or of the
thirteen-patch one, with M3b's nested cubes inside the cube and the
shells out to a radiative sphere in place of the nested boxes' coarse
outer levels and periodic faces. The sphere removes what the periodic
box brings: the kinks of the non-periodic initial data at the faces and
the error they send in, the drift of `Π_r`'s mean at `Q/(γV)` that a
net charge drives, and the clean time as a limit on a run's length. What
it sends back instead is [The radiative sphere](#the-radiative-sphere)'s
and the cube–shell faces' (under "Measured results").

**The frame.** The cube's map `x = Lc(2ξ/n − 1)` is affine and the same
along every dimension, so in the cube a physical position is
`x = origin + scale ⋅ ξ` with `origin = −Lc` and `scale = 2Lc/n`, which
a geometry gives as `affine_map(geo, p)`. Both balls compute the cube's
positions in that form too (`cube_position`), exact where the scale and
`ξ` are dyadic, so that a cube node lies where the nested boxes' does
and a ball norm takes the same nodes on its sphere; `Lc(2ξ/n − 1)`
rounds for `n` not a power of two, and moved the nodes on the window's
spheres in or out (under "Measured results"). A `ParticleFrame` is that
patch and its map, taken from the `WaveProblem` (`ParticleFrame(wave)`):
the one patch of a full geometry for which `affine_patch` holds, or, on
a brick in flat space, the whole forest under the identity. Everything
the transfer reads of the mesh goes through it:

- **Block origins and spacings** are mapped into space before anything
  uses them (`frame_origins`, `frame_spacings`, `frame_origin`,
  `frame_spacing`), so the element boxes are physical, and with them
  `hₑ`, `rnear`, `rfar`, the graded bands, every quadrature point and
  every distance. The kernels see the same arrays as before, mapped.
- **No factor is needed anywhere.** `P S = (1/wₙ)∫Sφₙ` has the Jacobian
  in both the integral and `wₙ`, and with physical element boxes both
  are physical. The pairing integrates over the physical element box,
  and its gradient is the physical basis's; the plan's `a³` and `1/a`
  are what a logical integration would have needed.
- **Points are located in the patch alone** (`frame_locate`): a
  physical position goes to the patch's logical one, `(x − origin)/scale`,
  and to TreeAMR's `locate_point(forest, PatchPoint(ξ, p))`; a
  position outside the patch is outside the domain. The transfer looks
  across no glue, as it looks for no periodic images.
- **Only the patch's blocks** take part: the projection's blocks, the
  averaging's `SharedNodes` and the finest-level checks skip the others
  (`frame_blocks`), whose mapped origins mean nothing.
- **On a brick the frame changes no bit:** `frame_point` returns the
  logical position itself there, and the scale 1 multiplies exactly. The
  suite's transfer tests, uniform and nested, are unchanged.

**What is refused.** `InspiralProblem`, `project_source!`, the pairing
and the reconstruction refuse a window's ball or a particle's support
that leaves the cube, naming the patch and its physical box, before they
look for the finest level, which they need there as on nested boxes
(the cube is the only patch that takes refinement, so the forest's
finest level is the cube's). A diagonal geometry, whose patches are not
affine, and a full geometry without exactly one affine patch are
refused by the frame. So is a patched forest without its geometry,
from a wave problem without one (the annulus's ring) or from
`ParticleFrame(fs)` on a forest of patches.

**Initial data and norms.** `inspiral_initial_state` fills `(1 − W)Ψ̂`
at every node of every patch at its physical position: on a geometry
the remainder's function goes through `WithPatch` and
`physical_coordinates` (`at_physical`), so the shells hold the particle
field's far part out to the sphere. Far from an accelerated particle
that part is not its field: from order 1 on, `Ψ̂`'s near-field terms
grow with the distance, at order 3 like `r²`, and on M5's circle at
`r = 48` they are a hundred times the retarded field. What these data
send in reached the centre at about twice the speed of light through
the shells, well before a signal from them would, and swamped the
remainder ("What the transitions send back" under "Measured results";
[Why the error outruns light](#why-the-error-outruns-light)). On a
prescribed path the data can be the retarded field out to the sphere
(`retarded` with `W_x = 1` beyond it). For any motion,
`inspiral_initial_state(p; far = :uniform)` fills uniform motion's
field outside the window instead: `(1 − W)Ψ̂₀`, the boosted static field
of each particle's `z` and `v`, with its rate along the tangent line, `a`
and its derivatives zero, not `𝒟Ψ̂₀`, which carries `a` through `v̇`.
Beyond `R₂` that is an exact solution, the field of charges that have
always moved on their tangents, so what starts at `t = 0` is only what
the acceleration changes; at `a = 0` it is the default's data bit for
bit. On M5's circle both run clean to `t = 90` with the same force on
average over an orbit, to `6·10⁻⁴ F_RR`; the uniform start costs a
start-up of three time units and a residual about ten times the
retarded start's, which makes the force scatter by `1.5·10⁻² F_RR`
(*far data that are the field* in [Particles in the
ball](#particles-in-the-ball-1) under "Measured results"). Prescribed
paths take the retarded field to the sphere. The inspiral, whose past
path is not known, takes the retarded field of an assumed past (M6b,
[Initial data](#initial-data)), and so does M7. `ball_norm` and
`ball_mean` place
each node at its physical position, the patch from the fold's block
tag, and weight it by `√g` from the problem's coefficient set, as
`wave_norm` does; on a brick they are unchanged. `ball_mean` is the
signed mean, for the drift of `Π_r`'s mean that a net charge drives in a
periodic box. The averaging over shared nodes stays on the cube's finest
level, where it is the nested boxes'.

**The step and the layout.** The step is `oldg_timestep`'s, the smallest
over the blocks of the block's spacing over its largest speed. With the
sphere at `R1 = 3Lc` and three levels in the cube the finest cube sets
it, the nested boxes' own; at `R1 = 2Lc` the shells' elements beside the
cube's corners set it, 0.6 of the boxes' on the suite's ball
([The seven-patch ball](#the-seven-patch-ball)). The shells' radial
elements should resolve the shortest wave the run must carry out at
about 8 elements per wavelength, 16 to send back no more than the cube's
own error, at every radius out to the sphere: what the shells and the
cube–shell faces send back is set by that resolution, and the jump in
width at the cube's faces changes it by less than twice. Graded shells
hold only until what their coarse part sends back arrives (under
"Measured results"). `R1` should be large enough that what the sphere
sends back comes after the run: a
resolved wave from about `2R1 − R₂` on ([The radiative
sphere](#the-radiative-sphere)), but the remainder's under-resolved error
from about `(2R1 − R₂)/2`, since it crosses the shells at about twice the
speed of light (under "Measured results").
`bin/ball.jl` builds that layout for the drivers.

**Scripts.** `bin/uniform_motion.jl` and `bin/prescribed.jl` take
`--ball`, with `--R1` (50 by default) and `--hshell` (twice the cube's
root element width by default): the outermost of `--levels` nested cubes
becomes the ball's cube, of half-width `2^(levels−1) w0`, and the centre
the origin. So `--ball --levels=3 --w0=4 --hdiv=8 --R1=50` is the
plan's ball, M4's layout with its two coarsest levels replaced by the
shells. `uniform_motion.jl` also prints the mean of `Π_r` and of its
error in the `R₂` ball, and `prescribed.jl --radii` the error against
the retarded field in further balls about the centre. With
`--backend=cuda` both drivers, and `bin/nested_ball.jl`'s pulse, run on a
device ([On a device](#on-a-device)): the frame is host code and the
plan's arrays are mapped before they are copied, so nothing in the
kernels changes; the initial and exact remainders are filled on the
device, and `ball_norm`'s fold evaluates `physical_coordinates` and
reads `√g` on the device. `nested_ball.jl` takes `--type=f32` as well,
its pulse written without a `Float64` literal, and on Metal in `Float32`
it gives the CPU's numbers to `Float32` rounding; on the CPU the three
drivers give their earlier rows bit for bit. A device test runs the
particles in the ball against the host, in `Float64`, so on CUDA only.
`jobs/gpu_pulses.jl` and `jobs/gpu_scans.jl` run the reflection scans
on an H200.

**Not done.** The thirteen-patch ball's frame is the seven-patch ball's
(a test), and no particle has run in it.

### Prescribed paths

`INSPIRAL-PLAN.md`'s M4, `INSPIRAL.md`'s validation step 4: one particle
on a path whose acceleration and its derivatives are known exactly, so
that nothing is solved, on M3b's nested boxes in the layout chosen for
M4 to M7 ([Nested boxes](#nested-boxes)). [`src/prescribed.jl`](src/prescribed.jl):

- `circular_motion(centre, radius, speed; phase, normal)` and
  `hyperbolic_motion(z₀, g; direction)` are `Prescribed` motions, `isbits`,
  whose `Trajectory` holds `a`, `ȧ`, `ä`, `a⃛` and `a⃜` in closed form: on the
  circle `ȧ = -Ω²v`, so that `(Q²/12π)ȧ` opposes the motion; in
  hyperbolic motion, at rest at `z₀` at `t = 0`, `X(t) = (√(1 + g²t²) -
  1)/g`, with `a = g`, `ȧ = 0` and `ä = -3g³` at `t = 0` (a test checks
  every derivative against dual numbers).
- `retarded_field(path, k, Q, x, t)` is the retarded field of a point
  charge on particle `k`'s worldline and its time derivative. The
  retarded time `s` is the root of `t - s = |x - z(s)|`, by Newton's method
  from `t - |x - z(t)|`, converged to roundoff of the positions; then
  `Φ = -Q/(4πγ(R - R·v))` with `R = x - z(s)` and `v = v(s)`, the
  normalization of "Fields and particles" (`Q/γ` in the lab), and
  `∂ₜΦ = (dΦ/ds)/(1 - R̂·v)` by a dual number in `s`. A point no past light
  cone reaches is refused: behind a particle in eternal hyperbolic motion
  by more than `1/g`; `inspiral_initial_state` refuses a retarded window
  that reaches such a point (a test). For uniform motion it is `-Q/4π|y|`, at `t = 0` of
  hyperbolic motion `INSPIRAL.md`'s closed form, and it solves the wave
  equation (tests).
- **The exact remainder as initial data.** `inspiral_initial_state(p;
  t, retarded = W_x)` adds `W_x(Φ_ret - Ψ̂_pt)` (and `W_x(∂ₜΦ_ret -
  𝒟Ψ̂_pt)`) to M3's `(1 - W)Ψ̂`, with `W_x` a `Window` and `Ψ̂_pt` the
  particle field of `point_model(m)`, the same particle at `ℓ = 10⁻¹²`. The
  total field is then `W_xΦ_ref + (1 - W_x)Ψ̂`, with
  `Φ_ref = Φ_ret + Ψ̂ - Ψ̂_pt`: the retarded field of the extended particle
  up to its finite-size terms beyond `order`, of relative size `ℓ²` times
  orders not carried. The difference is taken against the point limit
  because `Φ_ret - Ψ̂_pt` is regular at the particle, the two `-Q/4πr`
  cancelling to roundoff, and `Ψ̂ - Ψ̂_pt` is the finite-size part through
  `order` that `Ψ̂` already carries; within `10⁻⁶` of the particle the
  difference is taken as zero. At `t = 0` of hyperbolic motion it is
  `-(Q/4πr) Σ_{k>order} (-gr/2)^k P_k(cos θ)` (a test). The same function
  at a later `t` is the reference: in the ball where `W_x = 1` the
  continuum remainder is it until a signal from where `W_x < 1` arrives.
- `ball_norm(…; hole = (centre, radius))` leaves out a ball, the one
  about the particle, where the exact remainder holds the structures the
  grid cannot follow.
- **Far kernels over the ball's blocks.** `project_source!`'s two far
  kernels now range over the blocks the source's ball meets, listed per
  call, and the launch splits them evenly over the threads instead of
  giving each block to its owner. On nested boxes the ball's blocks are
  a few percent of the forest, contiguous runs in its order that a few
  threads own, which then did all the far work. Every element is
  computed by the same arithmetic whichever thread runs it, so the
  result does not change (the suite's ulp and thread-count tests pass).

**The two runs.** `bin/prescribed.jl`, one particle of the first run
(`Q² = 0.005`, `ℓ = 10⁻³`), its window `R₁ = 1.25`, `R₂ = 2.5` about the
centre `c`, `P = 3`, RK4 at `cfl = 1/2`, on the five nested cubes of
half-width 4 to 64, the particle off the faces' planes by
`o = (1.23, 0.71, 0.93)·10⁻²` as in M3:

- **The slow circle:** about `c + o` in the `xy` plane, of radius
  `r_c = 0.5`, the first run's, at `v = 0.05`, so `Ω = 0.1`,
  `|a| = 0.005`, `|ȧ| = 5·10⁻⁴`, and the radiation-reaction force
  `(Q²/12π)|ȧ| = 6.63·10⁻⁸`;
  the force the code reads is `γ²` times it, a relativistic correction of
  `γ² - 1 = 0.25%`. M5 runs it at `v = 0.2` too (`--v=0.2`, `Ω = 0.4`).
  The particle starts at `c + o + (r_c, 0, 0)` and stays well inside `R₁`.
  Its force is recorded every step to `t = 8`, a fifth of the clean time
  at the window's edge, 0.8 rad of the orbit, with two to eight face
  crossings depending on `hₑ`. The measuring time is `t = 2` to 8, leaving
  out 0.25 about each crossing: the force is averaged over every step
  there, since a single step scatters about the mean by more than `F_RR`
  up to `d/8`. Started from the retarded field, no junk has to leave;
  starting at `t = 2` leaves out the time in which the evolved remainder
  near the particle takes over from the projected exact one, which the
  reading below measures on its own.
- **Hyperbolic motion:** `g = 0.1` along `y` from
  `c + o + (0.5, 0, 0)`, until the speed reaches 0.05, `t = 0.50`. `g` is
  the size of the first run's accelerations (`vΩ = 0.08`), and `1/g = 10`
  keeps the retarded field defined over the whole ball `W_x` reaches,
  `W_x` one to 3 and zero from 3.75 about `c`. The error against the
  reference is taken in the ball `R₁` without the ball of radius 1/4
  about the particle, every `1/32`, and the force every step.

**From the retarded field, not only from instantaneous data.** M4's plan
(`HISTORY.md`) sets the circle up from instantaneous data, `(1 - W)Ψ̂`,
and measures the force once the junk has left the near zone, at `t ≈ 5`.
At `v = 0.05` and `r_c = 0.5` the near zone reaches `1/Ω = 10`, and the
junk is not gone by `t ≈ 5` ([Prescribed paths](#prescribed-paths-1) in
"Measured results"). So the convergence series starts from the circle's
retarded field (`--data=retarded`, `W_x` one to 24 and zero from 30),
whose remainder is the steady one from the start; the instantaneous data
run beside it at two resolutions, to record the junk.

**What the remainder held that the particle field lacked.** The
particle field is the rest-frame field at the boosted position ([The
near field](#the-near-field)), and the remainder carries the lab-slice
terms it lacks. In M4's first series the largest was the `t′²` term of
`Φ_C`, `-½γ²(v·r)²(α′·∇Φ₀)`, which outside the particle behaves like
`r⁰`: `-(Q/8π) v²(v̂·n̂)²(α′·n̂)`. Its force on the particle is along
`α′`, so radial on the circle and along the acceleration in hyperbolic
motion, and the grid read it the more strongly the finer the elements,
as it read the self-inertia before the near field was carried
(INSPIRAL.md, "Why the near field must be analytic"). The particle
field carries it from order 1 on ([The near field](#the-near-field)).
`bin/prescribed.jl --reading` reads the exact remainder's force
without evolving it, as it is and with the term put back into it (in
its point form), as it was before; see the measurements.

**Face crossings.** The script records the time of every crossing of a
plane of the finest level's element faces by the particle's centre,
interpolated between steps, beside the force every step. While the
support straddles a face, the pairing `∫(∇ρ)Φ_r,h` holds the jump of the
discontinuous `Φ_r,h` across the face weighted by `ρ` on it, a term of
size `Q[Φ_r,h]/ℓ` that the smooth field does not have
([Prescribed paths](#prescribed-paths-1) in "Measured results"). The
averaging over shared nodes takes that term away, and the inspiral now
writes its source and reads its forces through it ([The
averaging](#the-averaging)): a straddling support then reads the jump of
the gradient, of size `Q[∇Φ_r,h]`, in place of `Q[Φ_r,h]/ℓ`. `--plain`
runs without it, as M4's first two series did, and `--both` records the
force read the other way as well; M4's read-only runs, the source
written without the averaging and the force read both ways, are
`--plain --both` (then `--continuous`).

### Waveforms

[`src/extraction.jl`](src/extraction.jl) reads the field's
spherical-harmonic modes `Φ_ℓm`, `0 ≤ m ≤ ℓ ≤ lmax`, on spheres about a
centre (`INSPIRAL-PLAN.md`, M8e). The modes of negative `m` follow from
the field being real, `Φ_{ℓ,−m} = (−1)^m conj(Φ_ℓm)`.

**The rule.** On each sphere Gauss–Legendre in `cos θ` at `nθ` points
times `nφ = 2nθ` equally spaced `φ` (`sphere_rule`), which integrates
`Y_ℓm Ȳ_ℓ′m′` exactly for `ℓ + ℓ′ < 2nθ`. A field's modes up to `lmax`
then alias only its modes from `2nθ − lmax` on; a reference read at the
same points aliases the same way, so the difference of the two does not.
`spherical_harmonics` is the orthonormal set with the Condon–Shortley
phase, by the three-term recurrence in `ℓ` from the sectoral functions.
The default `nθ = 2lmax + 12` puts the first aliased mode at
`ℓ = lmax + 24`, whose amplitude on M8d's circle, about `v^ℓ`, is far
below anything measured.

**The points.** `SphereExtraction` maps each point to the forest once
and locates it there with TreeAMR's `locate`, on the host.
On a brick a point is its own position. On the seven-patch ball
`ball_patch_point` inverts the map in closed form: a point with every
coordinate within `Lc` is the cube's, whose map is affine; any other lies
in the shell of its largest coordinate and that coordinate's sign, and,
since a shell's blend `(1 − ρ)f + ρR₁f/|f|` keeps the direction of its
point `f` on the cube's face, on the ray through `f = x Lc/|x_k|`. The
tangential position is `f`'s, and the radial one inverts
`ρ = (|x| − |f|)/(R₁ − |f|)` and the grading. A point on a face between
patches goes to the cube, or to the first shell in the order of its
largest coordinate. Other geometries are refused: the thirteen-patch
ball would need its own inverse, and nothing has asked for it.

**The reading.** Each point is read from the containing element's own
degree-`P` polynomial through its Gauss–Lobatto nodes, TreeAMR's
`ElementPolynomial`: the solution itself, which needs no ghosts and
picks up none of the exchange's error at a coarse-fine face. It is
discontinuous across element faces by the solution's own `O(h^{P+1})`;
a point on a face takes the upper element. `SphereExtraction` asks
TreeAMR on the host for each point's element and weights
(`query_stencil`, `basisweights`) and keeps on the problem's backend the
`(P+1)^D` positions of the element's nodes in a state vector and their
weights; `sphere_values` is then a gather and a weighted sum, plain
array operations on any backend, and the values come to the host, where
`sphere_modes` multiplies them by the rule's table. On the CPU the
values are TreeAMR's `interpolate` to `10⁻¹³`, the same nodes and weights
summed in another order. TreeAMR's own kernel is not used: in 0.2.9 its
evaluation of located `PatchPoint`s from a state vector did not compile
for CUDA (a `typejoin` that allocates, job 599405): a reassigned
variable captured by a closure, which TreeAMR's pull request 42 fixed.
0.3 has the fix; whether its kernel can now replace this one is not
tried **(open)**. Beyond the window's `R₂` the remainder is the field, so
on spheres there the modes are `Φ`'s.

**Its error.** A point's value converges as `O(h^{P+1})`. A mode is a
weighted sum of the values over the sphere's points, bounded by `√(4π)`
times their largest error; the error field changes sign element by
element, so the sum falls at order `P + 1` on average but not
monotonically from one resolution to the next.

**Cost.** A gather of `(P+1)^D` nodes per point, all spheres together,
and a matrix product on the host; on M8d's ball, 6 912 points and 28
modes on each of six spheres, negligible beside a step. The table of
positions and weights is 1 KB per point at `P = 3`, `(P+1)³` of
each.

**The analysis.** [`bin/waveforms.jl`](bin/waveforms.jl) reads the
`--waves` files of a series of resolutions and prints the errors by
radius and time, their orders, the clean windows, the arrivals per band
of `ℓ`, the sphere's return and the orbits' amplitude and phase, against
each file's own reference or, with `--reference=kinked`, against the
uniform start's exact solution outside the window (M8e's numbers below
come from it).

### Assumed pasts

The retarded field of any path is an exact solution of the wave equation
with that path's source, so data need not come from the particle's true
past, which the binary does not have: an assumed past serves, if it
joins the motion smoothly and far enough back that what its joints send
out never meets the particle (`INSPIRAL-PLAN.md`'s M8f). M8e's uniform
start assumed the circle's tangent line, whose joint at `t = 0` is at the
particle; [`src/prescribed.jl`](src/prescribed.jl) gives the circle a
smooth one, and a smooth departure from it:

- `smoothstep(n, x, d)` is the polynomial `S_n` of degree `2n + 1` that
  rises from 0 to 1 on `[0, 1]` with its first `n` derivatives zero at
  both ends, `n ≤ 7`, its `d`-th derivative, or with `d = -1` its
  integral; 0 below and 1 above, continuous from the right at both ends.
  Its integer coefficients are rounded once and held in a tuple, so a
  kernel evaluates it; above `x = 1/2` it is evaluated from its mirror
  image `1 − S(1 − x)`, where what vanishes at 1 is a power of `1 − x`
  rather than a cancellation among coefficients up to 10⁴. A
  `C^∞` step, from `e^{−1/x}`, has no closed-form integral, and the
  position would need a quadrature in every root-finding step of the
  retarded field.
- `ramped_circular_motion(centre, radius, speed; past, ramp, n, depart,
  onset, n2)` is `circular_motion`'s circle on `[−past, 0)`; before that
  spun up from rest along the circle, `φ̇ = Ω S_n((t + past + ramp)/ramp)`,
  so at rest before `−past − ramp`; and from `t = 0` with the radius
  `r_c − ε·onset·I(t/onset)`, `I` the integral of `S_{n2}`, at the
  circle's angle. At each of the four joints `a` and its first `n − 1`
  (or `n2 − 1`) derivatives are continuous and the `n`-th jumps by the
  step's `(n + 1)`-th derivative at 0, `(n + 1)! C(2n + 1, n)`, times
  `r_cΩ/ramp^{n+1}` or `ε/onset^{n2+1}`. The jets through `a⃜` are
  closed forms, by Leibniz's rule on `r(t)e^{iφ(t)}` and the recursion
  `E′ = iφ′E` for `E = e^{iφ}`, so the source and the force have the
  path's own `ä`; with `past = Inf` and `depart = 0` it is the circle bit
  for bit. A charge at rest on the circle, not M8e's tangent line, is
  the starting point, because the tangent line's charge is displaced by
  `v(R₁ − t)` on the sphere and the sphere sends back that dipole, and
  because a curve of constant speed and ramped curvature has no closed
  form.

`bin/prescribed.jl` takes them as `--past=spinup --T --ramp --n` and
`--depart --onset --n2` on the circle, and `jobs/gpu_scans.jl` as its
runs `past-n4-h6` and `depart-n20-n4-h6`. The data, the reference and
`--reading` all take `p.motion.path`, so they follow the path with no
change. A departure that jumps in `a` (`n2 = 0`) gives the remainder at
`t = 0` an `r⁰` structure about the particle, `Ψ̂` reading the new `a`
while the retarded field holds the old: the force then reads it at once,
`F_r ≈ −2·10⁻⁷` at `t = 0` on the laptop's coarsest circle
(`hₑ = 1/2`, `v = 0.2`) at `ε = 10⁻³`, 5 % of radiation reaction's
`4.2·10⁻⁶`, against `−2·10⁻¹⁰` without the departure. That is the
exact remainder's, and the evolution takes it as it is. A joint during
the run is different. The source is the residual of `WΨ̂` along the
jets at each stage, and `Ψ̂` and `∂_tΨ̂` hold the jets through `a⃛`. So a
jump in any of them puts an impulse in time into `□(WΨ̂)` that no stage
sees, and the window sends out a pulse that no resolution removes. A
ramp that ends during the run needs `n₂ ≥ 4`, and `n₂ = 4` over one orbit
is clean ([Assumed pasts](#assumed-pasts-1) under "Measured results",
with the past's runs).

### The movie

A movie of two charges on a circle, in the style of a binary black
hole's: the field in the orbit's plane as a heatmap, the charges on
top, and a few of its modes on a sphere against time. It is a picture,
not a measurement, and it changes nothing the particles or the field
do. It has three parts:

- **The run.** [`bin/orbit_movie.jl`](bin/orbit_movie.jl) writes the
  field on grids in the orbit's plane at a movie's cadence, and the
  modes on spheres.
- **The exact frames.** [`bin/orbit_exact.jl`](bin/orbit_exact.jl)
  writes the same frames from the exact field, so the viewer can be
  tried out on the laptop and the run checked against them.
- **The viewer.** [`bin/visualize_orbit.jl`](bin/visualize_orbit.jl)
  turns either into images and an `.mp4`, in the viewers' environment.

**Two charges, half an orbit apart.**
`binary_circular_motion(centre, radius, speed; past, ramp, n)` is two
of `ramped_circular_motion`'s paths, at `phase` and `phase + π`, as one
path of two particles (`PathTuple`, `isbits` for the device kernels).
Their dipoles cancel, so their radiation starts at `ℓ = m = 2`, a
two-armed spiral of half the wavelength of one charge's, `π/Ω = 7.85` at
M8's `v = 0.2`, `r_c = 0.5`. Everything else already takes `K`
particles:

- the retarded data, as a sum over `k`;
- the source and the pairing;
- the waves' reference (`bin/waves_io.jl`, shared with
  `bin/prescribed.jl`).

The two charges stay in the window's inner ball, as one does.

**The start.** The charges are at rest before `t = −10` and are spun up
to the orbit by `t = 0` (`--past=spinup` with `T = 0`, `n = 4`). The
data are that past's retarded field, so the start-up is no numerical
junk. It is a front of radiation at `|x| ≈ t + 10`, behind which the
spiral fills in, and which reaches the sphere at `R1 = 100` at `t = 90`.

**The sphere stays out of the picture.**
- **The spiral's front:** a run to `t = 90`, about 5.7 orbits, ends
  before the sphere can send any of it back.
- **The charges at rest:** what the sphere does send back is the static
  `ℓ = 1` field of the charges at rest, `r_c` off its centre ("Assumed
  pasts" under "Measured results"). That is a few `10⁻³` of the waves,
  below the colour scale's resolution.
- **The shells:** they must carry the `ℓ = 2` waves with about 8 radial
  elements per wavelength ([Particles in the
  ball](#particles-in-the-ball-1) under "Measured results"), so the
  radial width is 1 at `hₑ = 1/4`. The waves vary as `e^{2iφ}` across a
  sphere, which the shells' angular elements resolve with room to spare.

**The plane.** `PlaneExtraction(wave, centre, halfwidth, n)` is
`SphereExtraction`'s reading on the cell centres of an `n × n` grid
(`plane_grid`) in the plane `z = centre[3]`. It locates the points with
`ball_patch_point` and `element_stencils`, and gathers them on the
problem's backend (`stencil_values`, shared with `sphere_values`).
- **Points left out:** on the ball, those beyond the sphere; on a brick,
  those outside it, including a periodic brick's images. They read as
  `NaN`.
- **On an inspiral:** `plane_values(ex, p, u, t)` gives the total field
  and its rate. It adds `W Σ_k Ψ̂_k` and `W Σ_k 𝒟Ψ̂_k`, along the
  state's trajectories, to the remainder's two variables. The particle
  part is evaluated on the host, threaded, at the points where `W ≠ 0`
  alone, about a tenth of the zoomed grid.
- **Its cost:** at the default grids, `1024²` points over `±96` and
  `512²` over `±8`, the table of nodes and weights is 1.3 GB on the
  device, beside the run. The gather also needs as much again while it
  runs.

**The frames** ([`bin/plane_io.jl`](bin/plane_io.jl)). A directory
holds:
- `meta.tsv`: the orbit, the charges, the layout and the grids;
- `frames.tsv`: the time and each charge's `z` and `v`, per frame;
- one raw little-endian `Float32` file per frame: `Φ` and `Π` per grid,
  `NaN` outside the ball.

At `pevery = 1/4`, 361 frames of 10.5 MB to `t = 90`. The exact frames
are the point charges' retarded field and its rate at the same points,
`NaN` beyond `R1` as in the run. The two differ only by the charges'
finite size, `ℓ = 10⁻³`, which no grid point comes near, and by the
run's error.

**What the viewer shows.** It shows `r` times a quantity, `r` the
distance from the orbit's centre, so that waves falling off as `1/r`
keep their brightness. The default quantity is
`Φ − Σ_k Ψ̂₀(x; z_k, v_k)`, the total field less each charge's field of
uniform motion at its present position and velocity (the particle field
of order 0):
- **What it removes:** the charges' `1/r`, which `r` would turn into a
  constant, and their peaks.
- **What it leaves:** the field that the acceleration makes, the
  spiral, with the near zone's quadrupole at its centre.

The others are `r Π`, which has no static part, and `r Φ`. Against the
exact frames, `--error` shows the run's error. The colour scale is
fixed over the movie, from the last frame, in `plasma` by default
(`--colormap`). `--grid` draws the elements' faces where the plane cuts
them, in grey: the viewer builds the run's forest again from the layout
in `meta.tsv` (`m` and `E` included, so that the shells' radial roots
are the run's), takes the blocks of the cube and of the four shells
about `x` and `y` that the plane crosses, at logical `ξ₃ = n/2` in the
shells to within `o_z/Lc`, and maps their elements' edges by the ball's
map, curved in the shells. The zoomed grid shows the
charges and their tracks. The modes `r Re Φ_ℓm` at `r = 50`, the run's
and the retarded field's, run below with the frame's time marked. The run on an H200 and how close it is to the exact field are under
[The movie](#the-movie-1) in "Measured results".

**The inspiral.** [`bin/inspiral_movie.jl`](bin/inspiral_movie.jl) makes
the same movie of [Initial data](#initial-data)'s binary, opposite
charges that move under their forces, from the retarded field of the
spun-up past, the force taking over over one orbit. At M6b's
`q² = 0.005` the orbit shrinks by `1.7·10⁻³` in `t = 32` and would take
`t ≈ 2500` to reach `d = 0.7`, so the movie's binary has a larger
charge (owner, 2026-11-21):
- **The charge:** `q² = 0.2`, forty times M6b's, and `ℓ = 0.04`, so that
  `δm/M = 0.0525 q²/ℓ = 0.26` as in M6b and `2ℓ` is still below `hₑ`.
  The leading order `ḋ = −Δq²K/(6πd²)` is `−3.5·10⁻³` at `d = 1`, and
  takes the orbit from `d = 1` to about 0.7 by `t = 72`, about six orbits,
  the period falling from 15.7 to 9.1 and the speed rising from 0.20
  to 0.24. `G = 0.0985` and `K = 0.0826` hold the circle at `v = 0.2`
  (`newtonian_binary`, the other charge's potential in the predictor's
  inertia), against M6b's `0.08204` and `0.08164`.
- **What the larger charge costs in trust:** `δm_h/M ≈ q²/4π` (measured
  at M6b's charge, [The binary](#the-binary) under "Measured results")
  is 1.6 %, which the chord iteration's contraction per step follows; the
  radiation reaction is `4·10⁻³` of the binding, still adiabatic;
  `ℓΩ ≤ 0.03`; and the hand-over from a circle to an orbit whose `ḋ` is
  not zero leaves an eccentricity of about `|ḋ|/(Ωd)`, `0.039q²`, 0.8 %
  ([The breathing instability](#the-breathing-instability), "The
  predictor with the potential").
- **The source takes the predictor's `ä`**
  (`--source-addot=predicted`, the driver's default). With the solved
  `ä` the binary breathes above `q² ≈ 0.02`, and the movie's first run
  broke down at `t ≈ 17` ([The breathing
  instability](#the-breathing-instability)).
- **The orbit's plane lies halfway between element faces** of the finest
  level, `z = o_z = 1/(2·hdiv)`. A support of `ℓ = 0.04` within `ℓ` of a
  face meets the elements on both sides, and each doubles the solve's
  projections near the particle: at [The binary](#the-binary)'s
  `o_z = 0.0093`, chosen for `ℓ = 10⁻³`, the support straddled `z = 0`
  all the time and a step cost 11 to 25 s on 64 threads.
- **The layout** is [`bin/binary.jl`](bin/binary.jl)'s, `d/4`, three
  levels at `w0 = 4`, shells of radial width 1 to `R1 = 50`. The dipole's
  one-armed spiral has the wavelength `2π/Ω`, 9.1 at the end, so nine
  radial elements of the shells per wavelength. The past's front leaves
  the sphere at `t ≈ 10`, so the movie starts with the spiral formed.
  The grids are `48:1024` and `3:512`.
- **The reference** is the retarded field of the path the run records.
  It writes `z`, `v` and the solved `a` of each particle every step to
  `jets.tsv` in the frame directory, and `RecordedPath` interpolates them
  by quintic Hermite polynomials, the past before `t = 0` (to `10⁻¹³` in
  `v` of the circle at the run's step). The retarded field at `t` reaches
  back along the path only to `t − R1`, so the run writes the
  reference's frames itself (`--ref=DIR`) and its modes beside its own in
  `--waves` (the `ref_` columns), a few tenths of a second per frame on
  64 threads. It differs from the run by the grid's error and the
  particles' size, and checks the field, not the orbit, which the
  leading order and [The binary](#the-binary)'s resolution study check.
- **The viewer** knows the inspiral's frames by `dynamic` in `meta.tsv`:
  the tracks run from the start, the title counts the orbits by the
  phase of `z₁ − z₂` and gives `d`, and a panel shows `d` against `t`
  with the leading order from the end of the hand-over dashed. Two light
  fronts about the orbit's centre tell the data from what the run made:
  beyond `r = t + r₀`, `r₀` the charges' distance from the centre at
  `t = 0`, the field is still the data's, the past's retarded field
  carried out; inside `r = t − t₀ − r₀` (dashed) every wave left the
  charges after the hand-over ended at `t₀`; between them are the
  hand-over's. The panels of the modes and of `d` shade the same spans
  in time. The
  charges are `±q`, so the modes to show are `--modes=1:1,3:3`, at
  `--wradius=40`, and the grids `--wide=w48 --zoom=w3`. The frames are
  5.7 GB, so the run on Symmetry is rendered there.

The inspiral's run and how close it is to its reference are under [The
movie](#the-movie-1) in "Measured results".

### Initial data

`INSPIRAL.md`'s binary of "Parameters for a first run", as far as
`INSPIRAL-PLAN.md`'s M6b takes it: the orbit, the force that holds it,
the data, and the hand-over from the orbit to the forces; and M7's past
that already inspirals, which replaces the warm-up and the release of
"Initial data", steps 3 and 4 (`HISTORY.md`, "Settled later").

**The binding force.** `NewtonianForce(G)`
([`src/predictor.jl`](src/predictor.jl)) is the instantaneous attraction
`G MₖM_b (z_b − zₖ)/|z_b − zₖ|³` with the physical masses, an `isbits`
interaction that `Dynamic(external, past; interaction)` and the predictor
both read ([The equations of motion](#the-equations-of-motion)). It
dominates the binding: in the scalar theory like charges attract and
opposite ones repel, so the binary's `±q` take `q²/4π = 4.0·10⁻⁴` off
`G ≈ 0.08`, and `K = G M₁M₂ + Q₁Q₂/4π` is the binding constant
(`binding_constant`).

**The orbit.** `newtonian_binary(models, separation, speed; centre,
past, ramp, n)` returns `(NewtonianForce(G), motion)`, `motion` being
`binary_circular_motion` ([The movie](#the-movie)) at radius
`separation/2` about `centre`, and `G` the one for which the predictor's
acceleration, Newton's attraction with the other particle's boosted
static field, is the circle's `v²/r`. That acceleration is affine in `G`,
so two evaluations give `G` exactly, and the orbit's half-turn symmetry
gives both particles the same. `INSPIRAL.md` fixes `G = 0.0804` and finds
`Ω`; here `v = 0.2` is fixed, `Ω = 0.4` at `d₀ = 1`, and `G = 0.08207`,
so that M8's grids and its measured pasts carry over (`HISTORY.md`,
2026-11-20). M6b's runs had `G = 0.08204`, from the predictor's inertia
`M` alone; at the breathing instability's larger charges `G` is
0.082494, 0.085873 and 0.098543 at `q² = 0.01`, 0.05 and 0.2, where the
runs before had 0.082429, 0.085548 and 0.097244. The masses must be equal, since `binary_circular_motion`
has one radius, so `Σ γMv = 0` and the centre of mass is `centre`; a
pair of charges that alone attract more than the circle needs is
refused.

**The data and the hand-over.** The data are the retarded field of
M8f's assumed past, the circle spun up from rest with `n = 4` over
`ramp = 10` and joined at `−T = −30` ([Assumed pasts](#assumed-pasts)),
out to `rx1` beyond the sphere, and the force takes over from the past
over one orbit, `onset = 2π/Ω`, with `n₂ = 4`, by `Dynamic`'s blend of
residuals. So the data are exactly the past's, nothing jumps, and the
start-up is no numerical junk: the plan's "released at once with no
warm-up" on M3b's boxes is replaced by the ball and this past (owner,
2026-11-20). What the hand-over leaves is a small eccentricity, `2·10⁻⁴`
([The binary](#the-binary) under "Measured results").

**A past that already inspirals** (M7). That eccentricity is the
circle's: the force takes over from a motion without the inspiral's
radial velocity. `newtonian_binary(…; inspiral = true)` keeps the circle's
`G`, positions and `Ω` at `t = 0` and gives the past the inspiral's
rates, the separation falling at `circular_orbit`'s `ḋ` and `Ω` rising at
`Ω̇ = (dΩ/dd) ḋ` along the circular orbits ([Diagnostics](#diagnostics)):
`INSPIRAL.md`'s step 4, the radial velocity from energy balance, put into
the past instead of into a release, and its warm-up in segments not
needed. The path is `inspiral_circular_motion`
([`src/prescribed.jl`](src/prescribed.jl)): the inspiral
`r = r₀ + ṙ₀σ`, `φ = φ₀ + Ω₀σ + Ω̇₀σ²/2` read at the warped time
`σ = −T − Δ/2 + Δ I((t + T + Δ)/Δ)`, which is `t` from `−T` on, constant
before `−T − Δ` and has `σ̇ = S_n` between. So M8f's spin-up is kept,
the radial speed ramped in with the angular one, and the joints are as
smooth as M8f's: `a` through `a⁽ⁿ⁻¹⁾` continuous, `a⁽ⁿ⁾` jumping, with
`n = 4` at `a⃜`. With no inspiral it is `ramped_circular_motion`'s path
to rounding. The inspiral is linear in `σ`: its second derivatives,
`d̈ ≈ 10⁻⁸`, would change the release's eccentricity by about `10⁻⁷`.
In the Lagrangian's orbit with the measured energy loss (Wolfram,
2026-11-29), released at `d = 1` with `circular_orbit`'s `ḋ` the
eccentricity is `9·10⁻⁸`, against `2.1·10⁻⁴` released from the circle.
What remains is the gap between the circle's `Ω`, which the predictor's
boosted static field sets, and the Lagrangian's, `1.9·10⁻⁵` at
`v = 0.2`, most of it the order `v⁴` that the predictor lacks
([Diagnostics](#diagnostics)); M7's runs leave an eccentricity of
`1.0·10⁻⁵` ([The orbits](#the-orbits) under "Measured results").
`bin/binary.jl` takes it with `--inspiral`.

**The run.** [`bin/binary.jl`](bin/binary.jl) runs it in the seven-patch
ball with `bin/prescribed.jl`'s `--ball` layout: three nested cubes, the
finest of half-width 4 at `hₑ = 1/hdiv`, in the cube of `Lc = 16`,
shells of radial width about 1 to a Sommerfeld sphere at `R1 = 50`, the
window `R₁ = 1.25`, `R₂ = 2.5`, and the orbit's centre
`o = (1.23, 0.71, 0.93)·10⁻²` off the element faces of its plane.
`--prescribed` runs the past's circle on the same grid and steps.

**Over MPI and from checkpoints.** With `--mpi`, under `mpiexec` in an
environment that has MPI.jl, the ball's forest takes `MPI.COMM_WORLD`
and rank 0 alone prints and writes the flux; the run is the serial one
to the bit ([Running distributed](#running-distributed)). With
`--checkpoint=DIR` it writes a checkpoint every `--ckevery` seconds of
wall clock (two hours) and before `--walltime`, then exits with 3, and
`--restart-from=DIR` resumes from the newest one every rank has whole,
SimLaunch's restart contract. A checkpoint is a file per rank: the
rank's state vector, the step, the solve's record (`solve_state`: the
last solve's jets, which give the next guess, its Jacobian, which the
next solve keeps, and whether to find the next afresh) and the driver's
own (the last row's jets for `jerkgap`, the next fresh Jacobian's
time). `resume_integrator!` puts a fresh integrator at the checkpoint's
step, with the time `step!` computes, and `solve_state!` the solve's
record into a fresh `Dynamic`, so the resumed run takes the
uninterrupted run's steps to the bit (tested, serially, in
`test/dynamic_tests.jl`). A resumed run needs the same options and rank
count, which it checks, skips the initial data, and writes its rows and
flux from the step after the checkpoint on. `d/8` on four nodes resumed
so, and its records over the steps both jobs ran are the first job's to
the bit ([The binary](#the-binary) under "Measured results").

### Diagnostics

`INSPIRAL.md`'s "Diagnostics", in [`src/diagnostics.jl`](src/diagnostics.jl)
and, for the flux, [`src/extraction.jl`](src/extraction.jl). The plan
left open whether the diagnostics get a file of their own; they do,
since they read the particles' state and nothing of the grid.

**The orbit.** `orbit_diagnostics(models, interaction, zs, vs[, as,
ȧs]; normal)` gives the separation `d` and its rate, the phase of `z₁ − z₂` about
`normal` and its rate `ω = ((z₁ − z₂) × (v₁ − v₂))⋅n̂/d²`, the orbital
energy `Σ M(γ − 1) − K/d − (Q₁Q₂/4πd) V` with the physical masses, the
analytic binding and the scalar interaction's dependence on the
velocities to `O(v²)`,
`V = ½(v₁² + v₂²) − ½(v₁⋅v₂ − (n⋅v₁)(n⋅v₂))`, `n = (z₁ − z₂)/d`: the
energy of the interaction's Lagrangian `(Q₁Q₂/4πd)(1 − V)`, from each
charge's `dτ` and the field's retardation, `3v²/2` on a circle. Without
`V`, which the energy lacked until 2026-11-26, an eccentric binary's
energy swings around the orbit ("The energy's velocity terms" under "The
breathing instability"). Given the accelerations `as` and their rates
`ȧs`, the energy also holds the interaction's order `v⁴`,
`Q₁Q₂/4π` times `interaction_energy4`, `+(33/8)v⁴/d` on a circle, which it
lacked until 2026-12-01 and without which a shrinking orbit seems to
lose energy too slowly ("The order `v⁴`" there); `energy4` is that part.
Then the centre of mass `Σ γMz/Σ γM` and the momentum `Σ γMv`. The
energy is the orbit's alone: the field's energy near the particles is
not counted, and the remainder's force is not in `K`.

**The leading order.** `dipole_ddot(models, interaction, d)` is
`ḋ = −Δq² K/(6πd²)`, `Δq = Q₁/M₁ − Q₂/M₂`, from the dipole power
`|d̈|²/12π` and the Newtonian energy `−K/2d`, correct to `O(v²)`:
`−8.66·10⁻⁵` for the binary of [Initial data](#initial-data).

**All orders in `v`.** At `v = 0.2` the `O(v²)` is several percent, and
the series in `v²` converges slowly: the rate over the leading order is
`1 − 17v²/10 + (302/35 + 39κ/8K)v⁴ − …`, so that the next order alone
misses by 1.3 %. `circular_orbit(models, interaction, d)` sums it,
from [`derivations/inspiral.wl`](derivations/inspiral.wl):

- **The flux,** `circular_flux(Q₁, Q₂, Ω, v)`, is exact for a pair
  turning rigidly. The far field of a scalar charge on a circle has the
  harmonic `m` of amplitude `Q J_m(mv sin θ)/4πγR`, the retarded time's
  Jacobian cancelling the Liénard–Wiechert denominator, and the second
  charge, half an orbit behind, adds `(−1)^m`. So
  `F = Ω²/(4πγ²) Σ m² (Q₁ + (−1)^m Q₂)² I_m(v)`, with
  `I_m = ∫₀^π J_m(mv sin θ)² sin θ dθ = (1/mv)∫₀^{2mv} J_{2m}` a power
  series in `v²` whose coefficients are closed forms. One charge gives
  `γ⁴Q²a²/12π`, as the retarded field does ([The flux](#the-flux)); two
  opposite ones give `1 − 6v²/5 + 281v⁴/35 − …` of the point dipole's,
  `0.96396` at `v = 0.2`. The harmonic `m` falls like `(e²v²/4)^m`, and
  the series is summed to the type's precision for `v ≤ 1/3`.
- **The circular orbits** are those of the Lagrangian whose energy
  `orbit_diagnostics` gives, `−Σ M/γ + K/d − (κ/d) V + κL₄`,
  `κ = Q₁Q₂/4π`, exact in the kinetic terms and Newton's force and to
  `O(κv⁴)` in the scalar interaction; `L₄` is `interaction_energy4`'s
  Lagrangian, `11d³Ω⁴/128` on a circle. For equal masses, with `x = v²`:
  `d = (K + 3κx/2 − 33κx²/8)/(2Mγx)`, `E = 2M(1/γ − 1)`, and
  `dE/dd = 32M²x²/(16K − 8Kx + 78κx² − 99κx³)`; then
  `ḋ = −F/(dE/dd)`. The forms are generated into `particle_forms.jl`.
  The order `v⁴` moves the rate by `(33/8)(κ/K)v⁴`, `3·10⁻⁵` of it for
  the first run's binary; until 2026-12-03 the Lagrangian stopped at
  `O(κv²)`, as the logged energy did.
- **What it leaves out:** the scalar interaction's `κv⁶` terms, not
  derived, and the adiabatic `(ḋ/d)/Ω`, about `2·10⁻⁴`; the
  conservative self-force and the particle's finite size enter below
  that. The radial frequency below is the `O(κv²)` Lagrangian's, which
  the order `v⁴` moves by about `10⁻⁵`. `newtonian_binary`'s circle,
  held by the predictor's boosted static field rather than the
  Lagrangian, has no order `v⁴`, and its speed differs from the
  Lagrangian's by `1.9·10⁻⁵` at `v = 0.2`, `(33/32)(|κ|/Md)v²` of it from
  that order.

At M6b's binary, `d = 0.9988` and `G = 0.08204`, it gives
`v = 0.20008`, a flux of `3.2862·10⁻⁶` against the grid's `3.285·10⁻⁶`
through the sphere and the orbit's loss of `3.288·10⁻⁶` per unit time
([The binary](#the-binary) under "Measured results"), and
`ḋ = −8.2023·10⁻⁵`, 0.9446 of the leading order.

**The radial frequency.** An eccentric orbit's separation oscillates at
`Ω_r`, not `Ω`: about a circular orbit at fixed angular momentum the
Lagrangian to `O(κv²)` gives
`(Ω_r/Ω)² = (1 − x)(2K + 3κx)²/((2K − κx)(2K − 3κx + 6κx²))`, `Ω/γ`
without the scalar interaction, the relativistic periastron advance.
At `v = 0.2` it is 2.1 % below `Ω`. `circular_orbit` gives it as
`omega_r`, and `bin/binary.jl` records it at `t = 0` beside the rate
(`Omega_r`, `ddotc`).

**The eccentricity.** `eccentricity_fit(t, d, ω)` fits
`d = c₀ + c₁t + c₂t² + A cos ωt + B sin ωt` by least squares and gives
`e = √(A² + B²)/c₀`; over less than two orbits the trend's curvature and
the oscillation cannot be told apart, and a fit over one orbit drops
`c₂`, as the binary's below does. `ω` is the radial frequency. At the
orbital one the misfit oscillation leaks into the trend: M6b's fits at
`ω = 0.4006` over the orbit after the hand-over read `ḋ` 1.5 % low, the
0.931 of the leading order in [The binary](#the-binary) against the
formula's 0.9446. The Lagrangian's orbit with an energy loss at the
measured flux, ramped in over one orbit with `n₂ = 4` as the hand-over
is, fitted the same way, gives `−8.078·10⁻⁵`, beside M6b's
`−8.0845·10⁻⁵`; fitted at `Ω_r` it gives the formula's rate to
`2.5·10⁻⁴`, and at `Ω` over five orbits it is still 0.6 % low (Wolfram,
2026-11-29).

**The flux** `F(R) = −∮ Π ∂_rΦ dA` through spheres about a centre.
`SphereExtraction(…; gradient = true)` keeps, beside the reading's
weights ([Waveforms](#waveforms)), those of the same element polynomial's
derivatives, TreeAMR's `basisweights(…, Val(1))` divided by the block's
spacing, and on the ball by the cube's scale, so `sphere_gradients` is
physical. It reads the gradient on a brick and in the ball's cube alone,
whose map is affine with one scale, and refuses a sphere that reaches the
shells. `sphere_flux` sums `−R² Σ_j w_j Π_j r̂_j⋅∇Φ_j` with the sphere
rule's weights (`sphere_weights`, summing to `4π`), of the state or of
values a reference gives. The reference is the retarded field:
`retarded_gradient` is its gradient in closed form, `∂ₓΦ|ₛ + (∂Φ/∂s)∇s`
with `∇s = −R̂/(1 − R̂⋅v)` from the retarded time's equation, both
partials by dual numbers. Beyond the window's `R₂` the remainder is the
field, so the flux there is the field's.

- **Its exact value.** A charge on a circle centred on the sphere has a
  field that turns rigidly, so its flux is the same through every sphere
  and at every time: `γ⁴Q²a²/12π`, the dipole power times `γ⁴`
  (measured to the digits printed, [The flux](#the-flux)). Two opposite
  charges half an orbit apart radiate `0.964` of the point dipole's
  power `|d̈|²/12π` at `v = 0.2`, an `O(v²)` difference.
- **Off the centre.** A sphere whose centre is not the circle's sees the
  energy inside it change as the charge goes round, so only the flux's
  mean over whole orbits is the power. `bin/flux.jl` compares that mean.
- **The files.** `bin/prescribed.jl` and `bin/binary.jl` take
  `--flux=FILE`, the flux through `--fradii` (4, 6, 8, 12) every
  `--fluxevery` (`1/16`), with the retarded field's at the same points
  beside it when the data are the retarded field of the run's path
  (`bin/waves_io.jl`).

**What `bin/binary.jl` records**, every step: the orbit; per particle the
remainder's force along the inward radius, the velocity and their normal
(`Fr`, `Ft`, `Fn`); the jets `a`, `ȧ`, `ä` as solved and the
predictor's `a⃛` and `a⃜`, and `jerkgap`, the solved `ä`'s rate across
the step against the predictor's `a⃛`; Newton's iterations, projections
and residual; and `δm_h/M = ‖∂Ë/∂ä − MγI‖/M` of each particle, from a
Jacobian found afresh every `--jevery` (`1/8`, `renew_jacobian!`) and
from the kept one between, and with the fresh one the grid's part alone,
less the other charge's potential (`dmhgrid<k>`; [The
binary](#the-binary) under "Measured results"). These watch for the instabilities in the
higher derivatives that other self-force schemes have reported (owner,
2026-11-20), by their growth in time and its dependence on `hₑ` and `Δt`
([The binary](#the-binary) under "Measured results"). And what each step
cost: `step_seconds`, and of it the jets' solves (`solve_seconds`,
`solve_seconds(m::Dynamic)`), split into `LΠ`'s `wave_rhs!`, the
source's projections, the residuals and the Jacobians; the rest of the
step is the field's right-hand side and the source.

## File layout

- `src/TreeWaveOLDG.jl`: the module and its exports.
- `src/element.jl`: Gauss–Lobatto nodes and weights, `Element`.
- `src/layout.jl`: `check_layout`, node positions, `fill_at_nodes!`,
  `quadrature_norm`.
- `src/geometry.jl`: `Geometry`, `affine_patch`, `PolarAnnulus` and
  `annulus_forest`; `FullGeometry` and its optional factorization
  (`factored_volume`, `radial_volume`, `angular_volume`,
  `angular_class`); `SevenPatchBall`, its glue and `sevenpatch_forest`,
  uniform or with its cube refined; `ThirteenPatchBall`, its glue and
  `thirteenpatch_forest`, and the helpers both balls share.
- `src/evolution.jl`: the kernels, the Cartesian ones of a full geometry
  beside them, `WaveProblem` (from a forest, or from a state set after
  `regrid!`, flat or on a geometry, with its `Metric` and
  `MetricTruncation`, or on a full geometry its `FullMetric`,
  `ElementTruncation` with its `FactoredTruncation`, and Dirichlet data
  or `RadiativeBoundary` with its
  ghost kernels and `outer_radius`), `wave_rhs!`,
  `truncate_state!`, `truncate_stage!`, `initial_state`, `wave_energy`,
  `wave_norm`, `oldg_timestep`, `convergence_rate`.
- `src/stepping.jl`: `state_partition` and `wave_integrator`.
- `src/sinewave.jl`: `wave_forest`, uniform, two-level or refined level
  by level (`refine_regions!`, which `sevenpatch_forest` shares),
  `nested_cubes`, the standing sine mode and its driver `wave_errors`.
- `src/refinement.jl`: `modal_indicator`, `mode_amplitude`,
  `refine_mark`, `refine_flags` and `refinement_buffer`.
- `src/blast.jl`: the radial blast wave, its exact solution, and its
  drivers `uniform_blast` and `adaptive_blast`.
- `src/annulus.jl`: the rotating Neumann Bessel mode of the annulus,
  `annulus_wavenumber`, `annulus_exact`, and its driver `annulus_errors`.
- `src/sevenpatch.jl`: the plane wave, `PlaneWave` and `sevenpatch_exact`,
  and its driver on the seven-patch ball, `sevenpatch_errors`; the
  outgoing pulse `OutgoingPulse` and its driver under a radiative
  boundary, `radiative_errors`; both drivers take `Rm` for the
  thirteen-patch ball.
- `src/precision.jl`, `src/device.jl`: `ceilint`, `floorint`, `wrap`,
  `tofloat64`, `chunk_count`, `chunk_bounds` and `to_backend`, taken from
  TreeWave.
- `src/distributed.jl`: what a run over MPI needs of this package,
  `rank_reduce` and `agree_refusal` (TreeHydro's), `rank_agree`,
  `local_block` and `global_leaf`, and `gather_blocks`.
- `src/particle_forms.jl`: generated by `derivations/generate.wl`, not
  edited by hand; the profile's radial functions, the near-field terms
  and their Laplacians, the lab slice of orders 1–3 and its Laplacians
  (coefficients per group, then the groups' sum), and the self-force
  coefficients.
- `src/particle.jl`: `ParticleModel`, `Trajectory`, the boost,
  `rest_frame_derivatives`, the lab slice (`lab_slice(m, Val(N), x, traj)`),
  `Ψ`, `𝒟Ψ`, `ParticleJets`
  and the source bracket, `Window`, and `ParticleSource`.
- `src/transfer.jl`: `gauss_nodes_weights`, `GaussRule`,
  `TransferTables`, `sinh_rule`, `ParticleSupport`, the far, graded and
  nested rules, the
  projection's kernels and `project_source!`, `support_elements`,
  `pairing`, `reconstruct`, `reconstruct_gradient`, `ball_rule`,
  `check_finest`, which refuses a ball or a support off the finest level,
  and `ParticleFrame` with its `frame_*` maps, the patch the transfer
  runs in and its affine map to physical space.
- `src/inspiral.jl`: `Prescribed`, `uniform_motion`, `InspiralProblem`,
  the state's parts (`field_state`, `particle_state`),
  `inspiral_initial_state` (with the retarded field inside a window, for
  M4), `inspiral_rhs!`, `inspiral_stage!`, `inspiral_partition`,
  `inspiral_integrator`, `resume_integrator!`, `particle_forces`,
  `ball_norm` (with a
  hole) and `ball_mean`, both physical and `√g`-weighted on a geometry.
- `src/prescribed.jl`: `circular_motion` and `hyperbolic_motion`, the
  retarded field of a point charge on any path by root-finding,
  `retarded_field`, and `point_model`; `smoothstep` and
  `ramped_circular_motion`, the circle with an assumed past and a
  departure ([Assumed pasts](#assumed-pasts));
  `binary_circular_motion`, two charges half an orbit apart on one
  circle, as a `PathTuple` ([The movie](#the-movie)); `retarded_gradient`,
  the retarded field's gradient ([Diagnostics](#diagnostics)).
- `src/predictor.jl`: the acceleration predictor, `predicted_acceleration`
  and `predicted_jets`, the external forces `SpringForce`, `NoForce`
  and `spring_circle` ([The equations of
  motion](#the-equations-of-motion)), and the interactions
  `NewtonianForce` and `NoInteraction` with the binary's
  `newtonian_binary` ([Initial data](#initial-data)).
- `src/dynamic.jl`: `Dynamic`, the particles moving under their forces;
  `SupportRule`, `support_integrals`, `own_force` and `other_force`, the
  analytic fields' averages; the residuals `dynamic_residual`, their
  solve `solve_jets`, `renew_jacobian!`, `solve_seconds`, the solve's
  record for a checkpoint `solve_state` and `solve_state!`, and
  `dynamic_initial_state` ([The equations of
  motion](#the-equations-of-motion), [Initial data](#initial-data)).
- `src/diagnostics.jl`: the binary's `binding_constant`,
  `orbit_diagnostics`, `dipole_ddot` and `eccentricity_fit`
  ([Diagnostics](#diagnostics)).
- `src/extraction.jl`: the waveforms, `SphereExtraction`,
  `sphere_values` and `sphere_modes`, with the seven-patch ball's inverse
  map `ball_patch_point`, `spherical_harmonics` and the sphere's rule
  and weights; with `gradient = true` `sphere_gradients` and the flux
  `sphere_flux` ([Diagnostics](#diagnostics));
  `PlaneExtraction` and `plane_values`, the field on a grid in a plane
  ([The movie](#the-movie)).
- `derivations/`: the Wolfram Language derivations (`profile.wl`,
  `nearfield.wl`, `selfforce.wl`, `labslice.wl`, the `t′²` term of
  `Φ_C` and M5's lab slice, and `inspiral.wl`, the circular binary's
  rate to all orders in `v`), each runnable alone with
  `wolframscript -file` and asserting its identities, the generator
  `generate.wl`, and `common.wl`, which they load.
- `bin/visualize2d.jl`, `bin/visualize_annulus.jl`, `bin/Project.toml`:
  the viewers of the blast wave and the annulus, and their environment;
  `bin/output/` is gitignored.
- `bin/benchmark.jl`: the cost of a step and its parts, one
  tab-separated row per phase, run in the package environment;
  `jobs/benchmark.toml` runs it at several thread counts on a Symmetry
  AMD node.
- `bin/ball_benchmark.jl`: the same on the thirteen-patch ball, by
  default the benchmark ball (under "Threads on Symmetry" in [Measured
  results](#measured-results)), with the sizes, step, memory and build
  time; `--scan` over the roots separates the three layers' costs.
  `jobs/ball_benchmark.toml` runs it at several thread counts and the
  flat box beside it.
- `bin/backend.jl`: `--backend=cpu|cuda|metal` and `--type=f64|f32` for
  both benchmarks, loading the device package only when asked for, and
  their timer, which waits for the device.
- `bin/far_rule.jl`: the far rule of the source projection on a device
  against the host, the gate for moving the particles there.
  `bin/source_probe.jl`: the source alone on a CUDA device, its
  registers, local memory and time per point for variants of the call.
  `jobs/gpu.toml` runs the device tests, both benchmarks and it on one
  H200 of Symmetry, in the test environment with CUDA added.
- `bin/distributed_gpu.jl`: a periodic box, the seven-patch ball's
  radiative sphere and, in `Float64`, a particle on nested boxes, over
  MPI with a device per rank, against the same problems on one device:
  whether the states are equal bit for bit, their largest difference and
  the forces' ([Running distributed](#running-distributed)).
  `jobs/distributed_gpu.toml` runs the CUDA device tests and then it on
  two H200s, in the test environment with CUDA and MPI added.
- `bin/projection.jl`: the cost of the transfer on the first run's
  source, one tab-separated row per quantity, run in the package
  environment.
- `bin/uniform_motion.jl`: one particle of the first run in uniform
  motion, in M3's uniform box or, with `--levels`, on nested boxes, or
  with `--ball` in the seven-patch ball's cube, its
  error against the exact remainder, its force and, with `--cost`, the
  cost of a right-hand side and its parts and the bytes per node, one
  tab-separated row per quantity, run in the package environment;
  `jobs/uniform_motion.jl` runs M3's convergence series,
  `bin/projection.jl` and its clean-time runs on a Symmetry AMD node, and
  `jobs/nested_motion.jl` M3b's on nested boxes.
- `bin/prescribed.jl`: one particle of the first run on the slow circle
  or in hyperbolic motion on nested boxes, or with `--ball` in the
  seven-patch ball's cube, its force every step in
  components, its face crossings, and its error against the retarded
  field; `--reading` reads the exact remainder's force without evolving
  it; `--data=uniform` starts the circle from uniform motion's field
  outside the window; `--waves` writes the field's modes on spheres
  and the retarded field's ([Waveforms](#waveforms)); `--past` and
  `--depart` give the circle an assumed past and a departure ([Assumed
  pasts](#assumed-pasts)); `--flux` writes the flux through spheres and
  the retarded field's ([Diagnostics](#diagnostics));
  `jobs/prescribed.jl` runs it on a Symmetry AMD node, and
  `jobs/flux.jl` M6b's flux check on an H200.
- `bin/dynamic.jl`: the spring-held particle on M4's circle, from the
  circle's retarded field, the force taking over over `--onset`; the
  remainder's force in components, the drift from the circle, the
  solve's iterations and projections, and the `ä` block's conditioning
  and `δm_h`; `--prescribed` runs the circle on the same grid and steps
  ([The equations of motion](#the-equations-of-motion)).
  `jobs/dynamic.jl` and `jobs/dynamic_series.jl` run M6a's series on a
  Symmetry AMD node.
- `bin/binary.jl`: the binary of [Initial data](#initial-data) in the
  ball under its forces, from the retarded field of its assumed past,
  every step its orbit, forces, jets, solve and `δm_h`
  ([Diagnostics](#diagnostics)); `--prescribed` runs the past's circle
  on the same grid and steps. `jobs/binary.jl` runs M6b's runs on a
  Symmetry AMD node, `jobs/binary_smoke.toml` a few steps first;
  `--mpi` runs it over MPI and `--checkpoint` and `--restart-from` from
  checkpoints ([Initial data](#initial-data)), as `jobs/binary_mpi.jl`
  runs `d/8` on four nodes. `jobs/binary_profile.toml` times a few steps
  at `d/4` and `d/8`, `jobs/binary_mpi_check.toml` runs the MPI test and
  the binary at two and four ranks, whose rows must be the serial
  run's, and `jobs/binary_restart.toml` stops and resumes a small run
  serially and at two ranks against the uninterrupted one.
  `--ell` and `--source-addot=predicted` are experiments on the solved
  `ä` ([The binary](#the-binary) under "Measured results"), which
  `jobs/addot.jl` runs; `--source-addot=corrected --tau=τ` is the
  bias-corrected `ä` (the breathing instability's "The corrected
  `ä`"); `--window` sets the window's radii;
  `jobs/ringing.jl` runs the circle at lower speeds, with a wider finest
  cube and with a wider window. `--inspiral` starts it from the past
  that already inspirals ([Initial data](#initial-data)), as
  `jobs/orbits.jl`, `orbits_h6.jl` and `orbits_past.jl` run M7's `d/4`
  and `d/6` and the past's circle, and `jobs/orbits_mpi.jl` its `d/8` on
  four nodes, to `t = 96.5` in the ball of `R1 = 100`, on Symmetry or
  Trillium.
- `bin/orbits.jl`: `HDIV=ROWS:FLUX` triples of `bin/binary.jl` runs, per
  radial period after the hand-over the rows' `ḋ` against
  `circular_orbit`'s, the orbital energy's loss against the flux through
  each sphere shifted back by its radius, the eccentricity fitted at
  `Ω_r`, and with three runs the phase's differences and order
  ([Diagnostics](#diagnostics)).
- `bin/flux.jl`: without files, the retarded flux of a charge on a
  circle against the dipole power at several speeds; with
  `HDIV=FILE` pairs of `--flux` files, the flux's mean over whole orbits
  against the retarded field's, its error and order
  ([Diagnostics](#diagnostics)).
- `bin/waves_io.jl`: `--waves` and `--flux` of `bin/prescribed.jl`,
  `bin/binary.jl`, `bin/orbit_movie.jl` and `bin/inspiral_movie.jl`, the
  modes and the flux on
  spheres and the retarded field's.
- `bin/orbit_movie.jl`, `bin/orbit_exact.jl`, `bin/plane_io.jl`,
  `bin/visualize_orbit.jl`: the movie of two charges on a circle, its
  run in the ball, its exact frames, their format, and its viewer in the
  viewers' environment ([The movie](#the-movie)); the run `movie-h4`
  of `jobs/gpu_scans.jl` runs it on an H200.
- `bin/inspiral_movie.jl`: the movie of the binary that inspirals under
  its forces, its frames, its recorded path and the retarded field of
  that path ([The movie](#the-movie)); `jobs/inspiral_movie.jl` runs it
  on a Symmetry AMD node, and `jobs/inspiral_movie_gpu.toml` tries it on
  an H200.
- `bin/waveforms.jl`: the waveforms of a series of `--waves` files
  against their reference or M8e's uniform start's exact solution, in
  the package environment ([Waveforms](#waveforms)).
- `bin/dispersion.jl`: the dispersion relation of the semi-discrete
  scheme on a periodic brick, from `wave_rhs!` and `truncate_state!`
  through the Bloch matrix, its branches' group velocities, and with
  `--front` how far ahead of light compact data reach, on the laptop in
  the package environment ([Why the error outruns
  light](#why-the-error-outruns-light)).
- `bin/ball.jl`: the seven-patch ball with nested cubes in its cube,
  included by `bin/uniform_motion.jl` and `bin/prescribed.jl` for their
  `--ball` ([Particles in the ball](#particles-in-the-ball)).
  `jobs/ball_motion.jl` runs `uniform_motion.jl --ball`, M3b's series
  and the particle at rest past the boxes' clean time, each beside the
  boxes of the cube's levels, on a Symmetry AMD node.
- `bin/annulus.jl`: the annulus's convergence series and energy loss,
  one tab-separated row per run, in the package environment;
  `jobs/annulus.toml` runs it on a Symmetry AMD node.
- `bin/sevenpatch.jl`: the plane wave's convergence series on the
  seven-patch ball, or with `--Rm` the thirteen-patch ball, or with
  `--boundary=radiative` the outgoing pulse's under a radiative boundary,
  one tab-separated row per run, in the package environment.
- `bin/nested_waves.jl`: the exact outgoing pulse through nested boxes,
  the field alone, its error and the exact solution in each level's
  ball, run in the package environment; `jobs/nested_waves.jl` runs it
  on a Symmetry AMD node.
- `bin/sphere_waves.jl`: the same pulse, and its dipole, through the
  uniform seven-patch ball's radiative sphere, or with `--Rm --m2` the
  thirteen-patch ball's, the field alone, its
  error and the exact solution in physical balls about the centre and
  the energy, run in the package environment;
  `jobs/sphere_waves.jl` runs it on a Symmetry AMD node ([The
  radiative sphere](#the-radiative-sphere)).
- `bin/nested_ball.jl`: the same pulse through nested cubes inside the
  seven-patch ball's cube, with shells out to a radiative sphere, its
  error and the exact solution in each level's ball and the whole ball,
  and with `--cost` the right-hand side's and the truncation's time per
  node and the problem's bytes beside `nested_waves.jl`'s nested boxes,
  run in the package environment; `jobs/nested_ball.jl` runs it on a
  Symmetry AMD node.
- `test/helpers/`: what the test files share, included by every test
  process before any test file: the packages (`common.jl`), dense
  global operators built from the element's tables and the state
  rearranged into global arrays, which the kernels are checked against
  (`reference.jl`), and the field-set and state helpers of the refined,
  annulus and ball tests (`fields.jl`).
- `test/runtests.jl`, `test/test_groups.jl`: the runner on TreeAMR's
  shared `TreeTests`, and the files with their tiers ("Tests").
- `ci/gate.sh`: the gate, TreeAMR's script run on this repository.
- `jobs/`: the job specs of SimLaunch (`~/src/jl/SimLaunch`, its
  `SPEC.md`), one per study on a cluster, each naming its runs: the
  gate (`gate.toml`, `gate-gpu.toml`) and the full run (`full.toml`) of
  the suite, the benchmarks, the device
  runs and the studies of the milestones, with a `[site.symmetry]` table
  each. SimLaunch takes a snapshot of the checkout, prepares its
  environments and compiled caches on the site, writes the batch script
  and reports each run to SimWatch; a run's output is its job
  directory's `output.log`, and the files it writes land beside it. A
  study whose runs were given by a variable of its old script has the
  runs of that script's default, and a spec of its own for the longer
  series where one ran (`dynamic_series.jl`); a scan of single runs is
  submitted run by run (`gpu_scans.jl`, `--run`).
- `bin/symmetry/`: the batch scripts that ran the studies before the
  specs, and `simwatch.sh`, which they share, kept for those whose spec
  has not yet given their numbers on the cluster; each goes when it has.

`Project.toml` requires TreeAMR 0.4 and KernelAbstractions 0.10, whose
CPU backend is PoCL ([The CPU is a device too](#the-cpu-is-a-device-too)),
and CUDA 6.5.1 or later for the extension, the first on KernelAbstractions
0.10. TreeAMR 0.4 kept 0.3.3's API, which the package needs for the
element centering, for the forests of patches of its M17, which the
annulus runs on, for locating a point in a patch, which the particles in
the ball need, for its M22's positions, formed by `nodeposition` from the
patch's low corner and the block's integer corner, and for `isunified`,
which `unified_tests.jl` asserts. It needs Julia 1.13, as TreeWave does,
and IMEXRungeKutta 1.4 (for `reuse`),
which is not registered and comes from its repository through
`[sources]`, as in TreeHydro; `test/Project.toml` names it the same way,
and the package itself by path, so that a test file runs on its own in
`test/`'s environment. TreeAMR comes from the General registry; the
tests take the shared test code that every release ships
(`test/shared/TreeTests.jl`). The particle needs
ForwardDiff 1 (time and space derivatives by dual numbers), StaticArrays
1.9 (`isbits` 3-vectors) and LinearAlgebra. `.github/workflows/CI.yml`
holds TreeAMR's two GitHub runs ("Tests"): the quick tier on pull
requests and pushes to `main`, Julia 1.13 with `--check-bounds=yes` on
Linux in three jobs, and on a daily schedule when `main` changed (and
every Monday) the gate tier on Linux at one and four threads, on macOS,
with coverage to Codecov on a Linux cell without forced bounds checks,
and a viewer job that renders both blast-wave figures and the annulus
and uploads them, as TreeWave's does.
Every job builds precompiled code for one fixed CPU per OS,
`JULIA_CPU_TARGET=x86-64-v3` on Linux and `apple-m1` on macOS, and put
that target into the cache key, as TreeWave's do: GitHub's Linux runners
have several CPUs, and code built for `native` is refused by a runner
with a different one, so a cache hit could still mean rebuilding
everything. Julia does not refuse a cached file built for a different
target as long as the CPU can run it, which is why the target is in the
key. Each job prints its runner's CPU before the cache step.
Every job also restores PoCL's kernel cache (`~/.cache/pocl`), keyed by
job, cell and OS, and saves it after the tests even when they fail, as
TreeAMR's do: PoCL compiles each CPU kernel on first use and keys it by
the kernel's hash, so the newest earlier cache serves every kernel a
commit did not change, where a fresh runner would compile them all.

## Tests

### The tiers, and where each runs

The suite has the three tiers of TreeAMR's
[`TESTING.md`](https://github.com/eschnett/TreeAMR.jl/blob/main/TESTING.md),
the rules for every Tree* repository, chosen by `TREEWAVEOLDG_TEST_TIER`
(`set_tier!("TreeWaveOLDG")` of the shared module). The default is
`quick`, so a plain `Pkg.test()` runs the quick tier:

| Tier | What it runs | Where, and its budget |
|------|--------------|-----------------------|
| `quick` (default) | every claim at its cheapest instance, but the few below | the laptop before a pull request is opened, five minutes on three cores; GitHub on every pull request and push, three jobs of at most ten minutes |
| `gate` | every claim at every instance: all dimensions, orders and both float types, the particles' runs on a grid, the device tests on the CPU, and the MPI workload at three ranks | one cluster node and one GPU on a pull request's head commit before it is merged (`jobs/gate.toml`, `jobs/gate-gpu.toml`), runs of at most ten minutes; GitHub's scheduled run |
| `full` | the gate, the binary resumed from a checkpoint, the inspiral's particle at rest, and the MPI workload's binary | `jobs/full.toml`, before a milestone's pull request is merged or a release that breaks the API |

**The runner** is TreeAMR's shared `TreeTests` (its
`test/shared/TreeTests.jl`, which Pkg installs with TreeAMR 0.3.4 and
later). `test/runtests.jl` sets the tier and reads `test/test_groups.jl`,
which lists the helper files, then every file with its tier, its seconds
in the quick tier on the laptop and in the gate tier alone on a cluster
core, and whether it starts subprocesses. The runner splits the files
over processes by those weights, within the core budget
`TREE_TEST_CORES` (three by default), under a machine-wide lock; a file
runs whole in one process, after the helper files (`test/helpers/`),
which hold everything two files share. A testset left to a later tier is
marked `@tier :gate` or `@tier :full`, and a loop's instances
`@tier_each` with `dim_tier(D)` (one dimension in the quick tier) or
`p_tier(P)` (`P = 2`); such a testset is still in the summary, holding
one skipped test, and the runner names it at the end. `--plain`,
`--subprocesses` and `--shard=k/n` are the parts GitHub's jobs run, and a
file named on the command line runs alone (`CLAUDE.md`, "Commands").
`device_tests.jl` carries no marks, so that the GPU jobs can run it
without the runner; the suite runs it, on the CPU standing in for a
device, in the gate tier.

**The MPI test** is the one file that spawns. It runs in a process of its
own, after the groups where the budget is under twice `SPAWNING_CORES`
(three in the quick tier, seven in the others) and beside them where it
is not. Its workload has a mode per tier ("Running distributed"): the
quick tier's at two ranks, the line, the refined box and the adaptive
blast; the gate's at three, every case but the binary; the full tier's
the binary too. In the gate it runs once, in `jobs/gate.toml`'s `mpi` run
under the site's MPI; the other two runs pass `--plain`. CI's macOS cells
pass `TREEWAVEOLDG_TEST_MPI=0`.

**What the quick tier keeps, and what is the gate's** (2026-12-07,
[history](HISTORY.md#tests)). The quick tier keeps one instance of every
claim, its cheapest, and the gate takes the rest:

- **The other dimensions and orders.** The right-hand side against the
  dense operator, the truncation in every stage, the stage arithmetic by
  owner, the energy, RK4's limit, the convergence of the sine and
  reflected modes and of the refined forests' standing mode, and the
  refined forests' skew-adjointness and energy keep 1D; the annulus', the
  balls' and the transfer's loops keep `P = 2` or 1D; the seven-patch
  identity map keeps 2D at `P = 2`.
- **`Float32`**, the sine and the reflected mode's.
- **Second instances of a claim that a cheaper testset makes:** the plane
  wave's rate on graded shells, and the source projection's rate in 3D.
- **The particles' runs on a grid**, a minute to four bounds-checked
  each: the remainder of a moving particle on the box, the nested boxes
  and in the ball, the circle stepped from uniform motion's far data,
  hyperbolic motion's total field, the circle's radiation reaction, the
  plane of two charges, the spring-held circle, and the binary's
  symmetry; and the hand-over of a pushed particle and its two ways of
  reading `ä`, each a `Dynamic` compiled again.
- **The `BigFloat` references on nested duals**, about 90 s each: the
  bracket against its naive difference, the source as the windowed
  field's residual (in `particle_tests.jl` and on the exact circle in
  `prescribed_tests.jl`), and the two-body predictor's orbit.
- **The device tests on the CPU**, `device_tests.jl` whole, 230 s
  bounds-checked (on Metal they are the local run's second half, and on
  CUDA the gate's GPU job).

**The claims with no quick instance**, since their cheapest instance is
one of the runs or references above: the evolution of the particles on a
grid (the remainder and force of a moving particle, on the box, the
nested boxes and the ball; hyperbolic motion; the circle's radiation
reaction; the spring-held circle; the binary), the bracket's and the
source's `BigFloat` references, the two-body predictor's orbit, the
outgoing pulse through the radiative sphere and behind a wall (the
radiative boundary's energy rate keeps a quick instance), and the device
plumbing on GitHub (the local run's Metal half has it). The particles'
equations are in the quick tier through their right-hand side, the
stage truncation, the transfer, the near field and the solve of a pushed
particle at rest.

**The full tier** adds what made a gate file longer than its ten minutes:
the binary resumed from a checkpoint (8m22 bounds-checked, after the
binary's 4 minutes in the same file), the inspiral's particle at rest
(about 3.5 minutes, a special case of the moving one, which the gate
keeps), and the MPI workload's binary, three ranks solving its jets,
which took the workload past half an hour on GitHub's macOS runner.

### Measured

- **Before**, 2026-12-03: the suite in one process took 6m50 on the
  laptop at one thread; CI's pull-request cells 1.5–2 hours on Linux and
  about 3.5 hours on macOS; `jobs/suite.toml` 56, 27 and 60 minutes on
  Symmetry.
- **Each file alone**, bounds-checked at one thread on a Fir node with
  the old one-process suite beside it (job 9030018, commit 1 of the
  change): every file passes on its own; the longest were
  `dynamic_tests.jl` 14m56, `mpi_tests.jl` with the binary 8m37,
  `inspiral_tests.jl` 8m13 and `prescribed_tests.jl` 8m01; the old suite
  at four threads 28m11, 10588 passed.
- **The local run** (`Pkg.test()` on three cores, the laptop loaded by
  other work), on TreeAMR 0.4: three groups of 218, 232 and 242 s and
  then the MPI process, 31 s alone once the workload compiles only its
  cases ([Running distributed](#running-distributed)). The Metal half,
  `device_tests.jl` in `Float32` on three threads, 2m09; the CPU standing
  in for the device, 73 of 73 in 2m23.
- **The gate**, on TreeAMR 0.4, on a Nibi node (192 cores, the three runs
  side by side, each process one file; job 30520984), since PoCL runs on
  no Trillium compute node, and one Symmetry H200 (job 640827): bounds-
  checked at one thread 650 s, four threads 530 s, the MPI comparison
  285 s (its workload 280 s at three ranks), the device tests on CUDA
  422 s in `Float64` and 237 s in `Float32`. The slowest file sets each
  run's time: `inspiral_tests.jl` at one thread (642 s), over the ten
  minutes' budget, and `particle_tests.jl` at four (522 s). On TreeAMR
  0.3 on a Fir node the three took 523, 291 and 176 s (`HISTORY.md`).
- **The full tier** on a Fir node, the three runs of `jobs/full.toml`
  side by side (job 9041644): bounds-checked at one thread 988 s, set by
  `dynamic_tests.jl` (983 s), four threads 491 s, and the MPI comparison
  with the binary 553 s (its workload 545 s at three ranks), so the job's
  two hours have room.
- **GitHub's quick jobs**, pull request #30's first run (Linux runners
  of four vCPUs on a budget of three cores, bounds checks forced, no
  cache): the plain files' two shares took 5m29 and 9m00 a job, the
  runner's totals 224 s and 396 s, and the MPI test's job 3m27, its total
  93 s; the rest of each job, two to three minutes, is installing and
  precompiling (100 s of it on the slowest share's EPYC 7763). The shares
  were split by the laptop's weights, which bounds-checked compilation on
  GitHub does not follow (`refined_tests.jl` 183 s there against 28 s on
  the laptop), so the quick tier now weighs a bounds-checked run by
  GitHub's times (`seconds(quick, checked, gate)`), which split the same
  files into groups of 261–272 s.

### What each file claims

- `element_tests.jl`: the nodes integrate to degree `2P-1`, and no
  further; the wide derivative is the paper's matrix for `P = 2, 3, 4`
  and has its structure for every `P`; across a continuous face it is
  exact to degree `P`; it is summation by parts on a periodic line; the
  projector keeps degree `< P`, removes `L_P`, and is idempotent and
  self-adjoint; each type's table is the `BigFloat` one rounded.
- `layout_tests.jl`: the nodes sit where the element says, face nodes
  coincide bit for bit, the quadrature norm is exact on what the element
  represents, and a layout OLDG cannot run on is refused.
- `evolution_tests.jl`: the right-hand side equals the dense global
  operator in 1D, 2D and 3D, and `initial_state` truncates the initial
  `v` exactly when asked; the in-place truncation is `Π ⊗ … ⊗ Π` in 1D,
  2D and 3D, leaves `u` alone and is idempotent; every stage and every
  step of a truncating run has `v` truncated, RK4 without the limiters
  does not, and `wave_integrator` is that truncating run; the stage
  arithmetic by owner is bitwise the broadcast; the right-hand side
  neither writes `u` nor remembers a call; the energy never grows and its loss
  falls at RK4's rate as the step shrinks; RK4's limit is `cfl ≈ 5/√D`
  for `P = 1, 2, 4`, found by power iteration through `wave_rhs!`.
- `sinewave_tests.jl`: order `P` with truncation for `P = 2, 3, 4` in 1D
  and 2D; without it, `u` is more accurate; `P = 1` is first order;
  `Float32` agrees with `Float64`.
- `refined_tests.jl`: on two-level forests in 1D to 3D, periodic with
  the middle refined and reflecting with a corner at the walls refined,
  `⟨g, D_d u⟩_w + ⟨D_d g, u⟩_w = 0` to roundoff; `dE/dt` from
  `wave_rhs!` vanishes, with and without truncation; the right-hand side
  reads no edge or corner ghost; `D_d` is exact to the operators'
  degrees across a coarse-fine face, and not beyond them at coarse
  nodes; positions are TreeAMR's bit for bit and `quadrature_norm` its
  `volume_weighted_norm`; what a refined forest cannot run is refused;
  the standing mode converges at order `P` for `P = 2, 3, 4` in 1D and
  2D, its error in the refined middle between the uniform runs'; the
  energy is lost to RK4 only, at its rate; RK4's limit is the uniform
  forest's at the finest spacing; a reflecting box refined at its walls
  keeps order `P` and its energy; and, as a measured shortfall, the 2D
  L∞ rate at `P = 3` is below `P - ½` (**(open)**).
- `adaptive_tests.jl`: one mode's amplitude vanishes on data below its
  degree, with ghosts and on a refined forest, and the indicator on
  constants only; both fall as `hₑ^mode` on smooth data, where they are
  equal; the indicator scores every mesh coarser than the blast wave's
  `σ` above every finer one, where mode 2 alone does not, and the
  initial adaptation reaches `hₑ = 0.39σ` at the centre, where mode 2
  alone stops at `1.56σ`; the block verdict and its box; a regrid keeps
  `Σ w u` to `1e-13` in 1D to 3D, coarsening brings `v`'s top mode back
  and the truncation removes it; a problem rebuilt after a regrid is a
  fresh one bit for bit, periodic and reflecting; the adaptive blast
  refines the ring to the cap, its energy changes only at regrids that
  change the mesh, and at the recommended thresholds it matches the
  uniform run at the cap to `1.01` with at most 82% (cap 2) and 65% (cap
  3) of its node-steps. About 36 s at one thread.
- `unified_tests.jl`: TreeAMR's `isunified` holds for the state and
  its rate after each of four steps on a refined brick in 2D and 3D, a
  reflecting refined box, the annulus and the seven-patch ball with
  Dirichlet and radiative outer faces, nor of a state gathered after a
  regrid, periodic and reflecting ([A unified state](#a-unified-state)).
  About two minutes alone at four threads, most of it compilation.
- `annulus_tests.jl`: the four-patch annulus — without a metric the
  ring's right-hand side is the brick's bit for bit, for `P = 2, 3`, with
  and without truncation; the coefficient set is the geometry at the
  nodes, `√g` the product of its factors, the positions on the annulus
  and the time step divided by the inner wall's speed; the truncation is
  self-adjoint in `√g`, a projection onto `Q_{P−1}`, leaves `u` alone,
  never raises the kinetic energy, and is the element's along the angle,
  for `P = 2, 3, 4`; `dE/dt` from `wave_rhs!` vanishes to `1e-13` of its
  terms' size, with and without truncation; over a run the energy falls
  by RK4's loss alone, more than 16 times less at half the step; the
  rotating Bessel mode converges at order `P` for `P = 2, 3`; the mode
  has `∂_r u = 0` on both walls; and a forest the geometry does not map,
  a refined one, and the inspiral on patches are refused. About 25 s.
- `extraction_tests.jl`: the waveforms — the spherical harmonics are
  their closed forms for `ℓ ≤ 2`, the rule is orthonormal on every mode
  to `lmax` and recovers a real field's modes to roundoff; the ball's
  inverse map, graded and not, gives every point back through the
  forward map to `10⁻¹³`, in the box of its patch, on faces, edges and
  the sphere; on a refined ball, on spheres in the refined region, across
  its coarse-fine faces, across the cube–shell faces and in the shells,
  and on a brick, the values converge at order above `P + ½` against the
  function filled at the nodes, and the modes' error is within `√(4π)`
  of theirs; on the ball the values are TreeAMR's `interpolate` to
  `10⁻¹³`; other geometries, radii beyond the sphere and too few
  points are refused; the plane's grid is its cell centres, its points
  beyond the ball's sphere and outside a periodic brick are `NaN` and
  the rest TreeAMR's `interpolate` to `10⁻¹³`, converging at order above
  `P + ½` through the cube, its refined levels and the shells; the
  gradient is a quadratic's exactly on a brick and in the ball's cube,
  physical through the cube's scale, and a smooth function's converges at
  order `P`; a sphere reaching the shells is refused it; and the flux of
  `Φ = g(r²)`, `Π = h(r²)` is `−4πR²h(R²)2Rg′(R²)` exactly from exact
  values and converges from the grid's. About 25 s.
- `sevenpatch_tests.jl`: the seven-patch ball — with the identity map
  as a full geometry the Cartesian path's right-hand side is the flat
  one's bit for bit, in 2D and 3D, `P = 2, 3`, and its truncation the
  element's to rounding; the frame is the cofactor of the map's
  Jacobian, exact on the cube, and the shells meet the cube's faces and
  the sphere; a forest the ball does not map, refinement that reaches a
  shell (by `WaveProblem` and by `sevenpatch_forest`), a missing
  `boundary`, Dirichlet data without a full geometry, a reflecting
  forest, and the flat path on the ball are refused; the per-element
  truncation is self-adjoint in `√g`, a projection onto `Q_{P−1}`,
  leaves `u` alone and never raises the kinetic energy; `dE/dt` vanishes
  to `1e-13` of its terms across every glue, with and without
  truncation, for a state that is zero in the shells' outermost
  elements; TreeAMR turns the exchanges across the glues; the plane
  wave converges at order `P` for `P = 2, 3`; under a radiative boundary
  `dE/dt` equals the boundary term `−Σ w|S|(κv² + uv/R)` to `1e-13` of
  its terms, for four conditions with and without truncation, the
  boundary refuses a negative `κ`, a geometry that is not full and one
  without an outer radius, an outgoing pulse leaves the ball, and the
  Neumann wall keeps the energy. On a refined cube (M8b): with the
  identity map on a refined brick the right-hand side is the flat one's
  bit for bit and the truncation and step the same, in 2D and 3D,
  `P = 2, 3`; `dE/dt` vanishes to `1e-13` of its terms across the cube's
  coarse-fine faces and every glue; the cube's blocks take the element's
  projector and hold no tables, the shells theirs, and the truncation is
  self-adjoint in `√g`; the step is the cube's finest blocks' and larger
  than the finest spacing over the fastest speed; a plane wave on the
  refined ball is no less accurate than on the uniform one; and the
  cube's blocks, and the identity map's, take the kernels' flat path, a
  constant sheared frame does not, and the flat path's right-hand side
  equals the general path's bit for bit. On graded shells: the frame is
  still the map's and the shells still meet the cube's faces and the
  sphere; each radial element is `e^{α/M}` times the one inside it; the
  `Float64x2` tables are `BigFloat`'s bit for bit; `dE/dt` vanishes
  across every glue; and the plane wave keeps its rate at `P = 3`.
- `thirteenpatch_tests.jl`: the thirteen-patch ball — the frame is the
  cofactor of the map's Jacobian on all thirteen patches, the inner
  shells meet the cube's faces and the middle sphere, the outer shells
  start at the inner shells' points and end on the sphere, `|x|` is
  linear in `ξ_k` there and `S[k]` radial, the others tangential; a
  seven-patch forest, a forest of other roots, odd `E`, `Rm ≤ √3 Lc`,
  `R1 ≤ Rm`, two roots, a zero root and refinement reaching a shell are
  refused; the declared factors multiply to `√g` and the angular one is
  the same on all six outer shells; the factored truncation equals the
  per-element one built without the factorization to `1e-14`, the 48
  outer blocks share four angular tables, and it is self-adjoint in
  `√g`, idempotent and leaves `u` alone; its tables in `Float64x2` are
  `BigFloat`'s bit for bit; TreeAMR turns the exchanges across both
  layers' glues and the radiative faces are the outer shells'; `dE/dt`
  vanishes to `1e-13` of its terms across every glue, with and without
  truncation, also with a refined cube, and under a radiative boundary
  equals its boundary term; the plane wave converges at order `P` for
  `P = 2, 3`.
- `reflect_tests.jl`: the reflecting box — the Neumann `cos` mode converges
  at order `P` in 1D and 2D, the wall is an exact discrete symmetry
  (energy conserved to the integrator's loss), the parities the wall imposes
  are the ones the field sets carry, and `Float32` agrees at coarse
  resolution.
- `blast_tests.jl`: the exact blast solution at `t = 0` is the initial
  data to `1e-5`; from 8 to 16 blocks per dimension at `P = 3` the L2
  error falls by more than `2³` and the energy lost stays below `1e-6`.
- `particle_tests.jl`: the generated `Φ₀`, `ρ₀` and `B_k`, inside and
  outside, equal `BigFloat` quadrature of their definitions to `1e-14`
  in `Float64`, and so do `δm` and `∬ρρ′|x - x′|`; a particle below
  its classical radius is refused; `□_vΦ_C = ρ` at `v = 0.2` in several
  directions; each order's generated Laplacian is its nested-dual
  Laplacian; `Λ₁` minus the `t′²` coefficient of the displaced `Φ₀` at
  the boosted position has the Laplacian `Q(v·y)²(α′·y)ρ₀′` inside and
  none outside, every `Λ_N` vanishes at `v = 0`, and for a point `Λ₁` is
  `-(Q/8π)v²(v̂·n̂)²(α′·n̂)`; along a motion through rest the bracket is
  `∇²Φ⁽ᴺ⁺¹⁾` at the first order not carried, for orders 0 and 1, order 3
  enters through `-∇²Φ⁽³⁾`, and a point particle's bracket has no
  order-3 part, where without `Λ₁` it would keep `(a·r)²(a·∇Φ₀)`; along
  a motion at `v = 0.19`, inside and outside, the bracket with orders up
  to `N` carried falls as `ε^{N+1}`; the point limits are the
  hyperbolic-motion terms and leave a residual falling as `r³`;
  `rest_frame_derivatives` gives back the `α′`, `B`, `C` of a rest-frame
  worldline seen from a moving lab; each lab-slice order's `Float64`
  Hessian, and its `Float64` closed forms, equal its `BigFloat` closed
  forms to `1e-13`, inside, outside and at the edge; and for uniform
  acceleration seen from a lab where the particle moves, the rest-frame
  derivatives are `gn`, 0 and `-3g³n`, and orders 0–3 with the lab slice
  leave a residual against the Born field on the
  lab's slice falling as `r³`, and without it as `r⁰`; `𝒟Ψ` and the
  bracket equal `BigFloat` finite differences in `t` and `x`; the `Float64` bracket equals the naive
  difference in `BigFloat` to `1e-15 Q|a|/ℓ²` at `v = 0.2` and `0.05`,
  and to `1e-12` relative without the near field, and vanishes to
  `1e-15 Q/ℓ³` without acceleration; the window's step is exactly
  `C^m`, and its closed-form derivatives are its dual-number ones; the
  source equals `∂ₜ²(WΨ̂) - ∇²(WΨ̂) + Σρ` evaluated naively in
  `BigFloat`, and `ParticleSource` is `isbits` and does not allocate;
  and, where `wolframscript` is available, regenerating
  `particle_forms.jl` reproduces it byte for byte.
- `transfer_tests.jl`: the transfer tables are the `BigFloat` ones
  rounded, and the Gauss rules exact to degree `2n - 1`; `(P S)ₙ - S(xₙ)`
  falls at order `P` for `P = 2, 3, 4` in 1D and 2D, and in a coarse 3D
  check; `⟨P S, g⟩_w = ∫ S g_h` to `10⁻¹²` in 1D, 2D and 3D, for a source
  with a compact bump across a face, a Lorentzian peak and a smooth part,
  against a graded composite Gauss rule; the particle's `ρ` against a
  polynomial is exact to `10⁻¹²` from `ℓ/hₑ = 10⁻¹` to `10⁻⁴`, at rest
  and moving, across a corner, and `Σ wₙ (P ρ)ₙ = Q/γ`; the sinh rule
  reaches `10⁻¹²` with `16 + 8 log₁₀(hₑ/ℓ)` points per line; the graded
  rule's contraction is the tensor Gauss rule's, in 1D, 2D and 3D, and on
  the first run's source each band, and the far rule at `r_far`, reach
  `10⁻¹²` at their inner edge in directions spread over the sphere; the
  pairing's second differences in `z` across a face, an edge and a corner
  are the exact ones to `10⁻¹²`, and a source that does not move projects
  the same with a particle on either side of `r_near` and of a face; the
  pairing over the support equals the projection folded over the mesh,
  for `ρ` and `∇ρ`, at rest and moving; `reconstruct` and its gradient
  are exact on polynomials of degree `P` per dimension and give the
  stored value at a node; the ball rule's moments are exact;
  `source_pairing`, the source projected near the support and paired
  without a field, is `project_source!` followed by the continuous or
  plain `pairing` to `10⁻¹²`, for `ρ` and `∇ρ`, on a support straddling
  element faces.
- `inspiral_tests.jl`, a coarse 3D box (`P = 3`, `hₑ = 1/2` and `1/4`,
  one particle of `ℓ = 0.01`): the inspiral's right-hand side is
  `wave_rhs!` minus the projected source on the field part, moves the
  particles as their path says, neither writes `u` nor remembers a call;
  every stage and step has `v` truncated, RK4 without `inspiral_stage!`
  does not, and the stage arithmetic by owner is bitwise the broadcast;
  a particle at rest and one moving at `v = 0.2` keep their remainder
  `(1 - W)Φ_C(z + vt)` to an error that falls by more than 3 from
  `hₑ = 1/2` to `1/4` at `t = 1/4`, their force falls by more than 100,
  and their state follows the path to `10⁻¹³`; `ball_norm` is
  `quadrature_norm` over a ball holding the box and a node's value over
  a ball holding only it.
- `nested_tests.jl`, nested cubes about the centre of a coarse 3D box
  (`P = 3`, the finest of half-width 2 at `hₑ = 1/2` and `1/4`, one
  particle of `ℓ = 0.01`): `wave_forest` refines level by level, each
  level inside its cube and outside the next finer one with `roots·E`
  elements across, balanced, and `refined = true` and a single region
  keep their two-level forest; on a three-level forest the projection,
  the pairing, the force and the initial remainder on the finest level
  equal a uniform box's over the finest cube element for element to an
  ulp, with all three of the transfer's rules in the ball, and the
  initial remainder on the coarser levels is `(1 - W)Ψ̂` at their own
  nodes; a ball or a support that reaches a coarser block is refused by
  `InspiralProblem`, `project_source!` and the pairing, naming the
  level, and one that stays on the finest level is not; `ball_norm`
  inside the finest level is the uniform box's; and a particle moving
  at `v = 0.2` keeps its remainder to an error that falls by more than
  3 from `hₑ = 1/2` to `1/4` at `t = 1/4`, its force falls by more than
  100, and its state follows the path to `10⁻¹³`.
- `ball_inspiral_tests.jl`, the particles in the seven-patch ball's cube
  (`P = 3`, three nested cubes in a cube of half-width 8 at the scale 4,
  the finest at `hₑ = 1/2`, shells to a Sommerfeld sphere at `R1 = 3Lc`,
  one particle of `ℓ = 0.01`), against nested boxes centred on the
  origin with the same physical layout: the frame is the cube's; on the
  finest level the projection and the pairing of a projected field are
  the boxes' bit for bit, with all three of the transfer's rules in the
  ball, and touch no other blocks; the initial remainder, its pairings,
  the force, `ball_norm` and `ball_mean` are the boxes' to `10⁻¹³`; the
  shells hold `(1 - W)Ψ̂` at their nodes' physical positions, and a
  constant has itself as its mean and norm over a ball reaching into
  them; a window's ball or a support leaving the cube is refused by
  `InspiralProblem`, `project_source!` and the pairing, naming the patch,
  and a point outside it by the reconstruction, while one inside is
  not; the thirteen-patch ball has the same frame, and a patched forest
  without its geometry none; and a particle moving at `v = 0.2` to
  `t = 1/8` on the boxes' step has the boxes' error to `10⁻¹⁰` and their
  force to `10⁻¹²`; a circle at `v = 0.3` steps from uniform motion's
  far data, whose remainder beyond the window is under a quarter of the
  order-3 particle field's and whose `Π_r` there under a fiftieth, and
  after 16 steps its force along the motion is the default start's to
  10%. About two minutes on four threads, half of it compiling the
  ball.
- `predictor_tests.jl`: the spring's predicted jets are its circle's to
  `10⁻¹⁴` at `v = 0.05` and `0.2`, and a free particle's acceleration is
  zero; the Taylor polynomial of a two-body orbit's predicted jets, two
  opposite charges in `BigFloat`, follows its RK4 integration to seventh
  order in `t`, with and without Newton's force; Newton's force is equal
  and opposite and enters as an external force does; the predictor's
  inertia is `(M + QΦ_C)γ`, its potential `other_force`'s to `10⁻¹²` in
  uniform motion at `q² = 0.2`; `newtonian_binary`'s
  `G` makes the predictor's acceleration the circle's to roundoff for
  both particles, with `Σ γMv = 0`; and unequal masses and charges that
  alone bind too strongly are refused.
- `dynamic_tests.jl`: at rest the own near field's force and potential
  are M1's coefficients to roundoff, and moving at `v = 0.2` in three
  directions its order-1 force is `−δm γ a`, with a finer rule changing
  nothing at `10⁻¹³`; another particle's field outside it pushes as its
  value and gradient at the centre; under a constant force from rest
  the solve gives `M a = F` to `10⁻⁸` and `ȧ = 0`, and with a hand-over
  `a = S F/M`, `ȧ = Ṡ F/M`, `ä = S̈ F/M`, and the past's jets at `t = 0`
  bit for bit; and a spring-held particle on a circle at `v = 0.3`, from
  the circle's retarded field, gets the circle's `ȧ` and `ä` to `10⁻²`,
  its tangential acceleration `Mγ a·τ̂` is the remainder's tangential
  force to `10⁻³`, and across the motion it leaves the circle by the
  remainder's and the own near field's forces to `10⁻²`;
  `renew_jacobian!` makes the next solve, and only it, find the Jacobian
  afresh; and the binary (`Q = ±0.1`, `v = 0.3`, `d = 1/2`) on coarse
  nested boxes centred on its orbit keeps the half-turn symmetry in its
  solved `a`, `ȧ`, `ä` to `10⁻¹¹`, `10⁻⁹` and `10⁻⁷` (measured `10⁻¹²`, `10⁻¹⁰`, `10⁻⁸`, read through the grid's
  second differences of an unsymmetric field), follows the circle to
  `5·10⁻³`, and over two steps keeps its centre of mass to `10⁻¹³`; the
  same binary stopped after a step and resumed in a fresh `Dynamic` and
  integrator from a copy of its checkpoint (`solve_state`,
  `resume_integrator!`) takes the uninterrupted run's steps, its state
  and jets bit for bit. About two and a half minutes on four threads,
  most of it compiling the source on dual numbers.
- `diagnostics_tests.jl`: on `newtonian_binary`'s circle the orbit's
  separation, frequency, phase, centre of mass and momentum are the
  circle's, and its energy `−K/2d` to `O(v²)`; `dipole_ddot` is the first
  run's `−8.5·10⁻⁵` and zero for equal charges over mass;
  `circular_flux` gives one charge's `γ⁴Q²a²/12π` to rounding, in
  `BigFloat` to `10⁻⁷⁰`, and two opposite charges' `0.96396…` of the
  dipole's at `v = 0.2`; `circular_orbit` gives M6b's binary's speed,
  flux and rate as Wolfram does from the Bessel integrals, follows the
  rate's series in `v` at small `v`, has `Ω_r = Ω/γ` but for the scalar
  interaction's first order, and finds `newtonian_binary`'s circle and
  its energy; `newtonian_binary(…; inspiral = true)` keeps the circle's
  `G` and starts at `circular_orbit`'s `ḋ` and `(dΩ/dd) ḋ`; and the
  eccentricity fit recovers an oscillation's
  amplitude about a falling, curving trend. Seconds.
- `prescribed_tests.jl`: the circle's and hyperbolic motion's `v`, `a`,
  `ȧ`, `ä`, `a⃛` and `a⃜` are the dual-number derivatives of their
  positions; along the exact circle at `v = 0.2` the order-3 source is
  the residual of the windowed particle field in `BigFloat`, to `10⁻⁴⁰`;
  the circle has its radius, speed and `ȧ = -Ω²v`, and hyperbolic motion
  `a = g`, `ä = -3g³` at `t = 0` and proper acceleration `g` later; the
  retarded field is the boosted Coulomb field in uniform motion and
  `INSPIRAL.md`'s closed form at `t = 0` of hyperbolic motion, with
  `∂ₜΦ = 0` there, solves the wave equation away from the particle on
  both paths, its second value is its time derivative, and a point
  behind the particle by more than `1/g` is refused; at `t = 0` of
  hyperbolic motion the initial remainder is the rest of the Legendre
  series beyond orders 2 and 3; on M3b's coarse three-level forest
  (`hₑ = 1/2` and `1/4`, `ℓ = 0.01`, `g = 0.2` to `v = 0.05`), started from
  the retarded field, the error against it away from the particle falls
  by more than 5 and the force by more than 10, and the force at `t = 0`
  is below `10⁻⁸`; on a circle at `v = 0.3` started from the retarded
  field the tangential force is `(Q²/12π)ȧ` to a factor 2, at `t = 0` and
  at `t = 1/8`; and, read without evolving it, the exact remainder of
  hyperbolic motion at `v = 0.05` exerts less than 1% of the force along
  the acceleration it exerts with the `t′²` term put back, and that of
  the circle less than `0.1 F_RR` radially, falling from `hₑ = 1/2` to
  `1/4`, where with the term put back it more than doubles; uniform
  motion's far data (`far = :uniform`) are the default's bit for bit in
  uniform motion, and on a circle at `v = 0.3` beyond `R₂` the boosted
  static field of the particle's `z` and `v`, with a rate that is its
  derivative along the tangent line to `10⁻⁷` and differs from `𝒟Ψ̂₀`;
  they refuse a retarded window; the smoothstep is `3x² − 2x³` and
  `6x⁵ − 15x⁴ + 10x³` at orders 1 and 2, and for `n ≤ 7` in `BigFloat`
  0, ½ and 1 at 0, ½ and 1, its first `n` derivatives zero at 0 and of
  order `(1 − x)^{n+1−d}` at 1, its `(n + 1)`-th
  `(n + 1)! C(2n + 1, n)` at 0, its derivatives those of nested duals and
  its integral an exact Gauss rule's to `10⁻⁶⁰`, on both sides of ½; the
  ramped circle's jets are its positions' derivatives on every piece to
  `10⁻⁶⁰` in `BigFloat`, its speed at most the circle's, and at each
  joint `z` through `z⁽ⁿ⁺¹⁾` continuous and `a⁽ⁿ⁾` jumping by what the
  step says, for `n = 0, 2, 4`; without a past and a departure it is
  the circle bit for bit, and `isbits`; the spun-up past's retarded field
  is the circle's where the retarded time is after `−T`, the charge at
  rest's before `−T − Δ`, and between solves the wave equation; two
  charges on one circle are `ramped_circular_motion`'s at phase 0 and
  `π` bit for bit, half an orbit apart, and `isbits`; the inspiralling
  circle's jets are its positions' derivatives at rest, in the spin-up
  and after it to `10⁻⁶⁰`, its joints continuous through `z⁽ⁿ⁺¹⁾` with
  `a⁽ⁿ⁾` jumping by the warped time's step times the speed there, for
  `n = 2, 4`, from `−T` on its radius and angular velocity are
  `r₀ + ṙt` and `Ω₀ + Ω̇t`, without an inspiral it is the ramped circle
  to rounding, and a pair of them is `isbits`; and on a small
  ball with two charges from their retarded field, the plane's total
  field and rate are that field away from the charges at `t = 0`, to an
  error that falls by more than 4 and 8 from `hₑ = 1/2` to `1/4`; and
  `retarded_gradient` is the boosted Coulomb field's gradient in uniform
  motion to `10⁻¹²`, and the retarded field's centred differences on the
  circle and in hyperbolic motion to `10⁻⁷`.
- `device_tests.jl`, in the gate tier, on the device `TREEWAVEOLDG_TEST_BACKEND=cuda`
  or `metal` names, loaded only then and not a test dependency, or with
  the CPU standing in, as on CI, where it checks the plumbing: the state
  and the spacings come back on the device; the far rule over its list of
  elements is the one over the ball's blocks, bit for bit on the CPU and
  to `sqrt(eps)` on a device with `Float64`; the graded rule's kernels
  are the host's tensor rule, bit for bit on the CPU and to `sqrt(eps)`
  on a device; the nested rule over its listed points is the host's to
  `10⁻¹³` on the CPU and to `sqrt(eps)` on a device, with the particles
  on and off the element corners; an inspiral right-hand side
  and initial state of a particle on a circle, with and without the
  averaging, are the host's to `sqrt(eps)` in the field, the source
  alone too, and exactly in the particles, and so are the forces and
  the state after three RK4 steps, on a device with `Float64`; the
  retarded field of a ramped circle, through its spin-up and its
  departure, filled on a device with `Float64` is the host's; a periodic and a refined
  box's runs, the seven-patch plane wave with Dirichlet data and a pulse
  through the thirteen-patch ball's radiative sphere give the host's
  errors and energies to `sqrt(eps)` in the step counts the host takes;
  and on the thirteen-patch ball one right-hand side, one truncation
  (per element and factored) and the energy are the host's to
  `sqrt(eps)`, and the step is the host's exactly; the waveforms' values
  and modes on a refined ball are the host's to `sqrt(eps)`. In `Float64` and
  `Float32` on CUDA, `Float32` on Metal; about a minute on the laptop's
  GPU.
- `mpi_tests.jl`, in a process of its own, with `mpi_jobs.jl` and
  `mpi_workload.jl`: a run
  over MPI at one, two and three ranks, on three threads and on one, is
  the serial run on one thread, bit for bit in its state, its step, its
  leaves after a regrid, its maxima, the particles' forces and a
  reconstructed value, and to roundoff in its energies and L2 norms,
  exactly at one rank: on a line with a rank without blocks, a refined
  reflecting box, the seven- and thirteen-patch balls, the adaptive
  blast, a particle on nested boxes and in the ball's cube whose
  averaging shares faces between ranks, its spheres' modes and flux, and
  the binary's two dynamic particles, their solved jets and the solve's
  course ([Running distributed](#running-distributed)); in the quick
  tier the line, the refined box and the adaptive blast at one and two
  ranks, 48 s on the laptop.

## Measured results

### Convergence

The standing sine mode (`m = 1`, unit box) to a quarter period, `E = 2`
elements per block, `roots = 2, 4, 8` blocks per dimension, RK4 at
`cfl = 1/2`. Quadrature-weighted L2 errors of `u` and of `v` at the three
resolutions, and the least-squares rate.

| D | P | truncate | `u` errors | rate | `v` errors | rate |
|---|---|---|---|---|---|---|
| 1 | 1 | yes | 5.06e-1 2.72e-1 1.38e-1 | 0.94 | 3.16 1.70 8.67e-1 | 0.93 |
| 1 | 1 | no | 1.10e-1 2.83e-2 7.12e-3 | 1.98 | 4.92e-1 1.17e-1 2.87e-2 | 2.05 |
| 1 | 2 | yes | 1.00e-1 2.69e-2 6.65e-3 | 1.96 | 7.76e-1 1.88e-1 5.45e-2 | 1.92 |
| 1 | 2 | no | 8.08e-2 3.46e-3 4.38e-4 | 3.76 | 6.93e-1 1.13e-1 2.48e-2 | 2.40 |
| 1 | 3 | yes | 1.48e-2 1.70e-3 2.08e-4 | 3.08 | 9.37e-2 1.15e-2 1.29e-3 | 3.09 |
| 1 | 3 | no | 2.77e-3 8.41e-5 2.59e-6 | 5.03 | 4.38e-2 1.01e-2 1.29e-3 | 2.54 |
| 1 | 4 | yes | 1.42e-3 1.02e-4 6.63e-6 | 3.87 | 1.12e-2 7.99e-4 4.90e-5 | 3.92 |
| 1 | 4 | no | 2.32e-4 6.90e-6 1.44e-7 | 5.33 | 1.00e-2 1.08e-4 2.49e-5 | 4.33 |
| 1 | 5 | yes | 1.12e-4 3.23e-6 9.85e-8 | 5.08 | 7.21e-4 1.98e-5 6.26e-7 | 5.08 |
| 1 | 5 | no | 1.36e-5 1.44e-7 1.10e-9 | 6.79 | 2.56e-4 1.20e-5 4.08e-7 | 4.65 |
| 2 | 1 | yes | 4.35e-1 2.61e-1 1.37e-1 | 0.83 | 3.86 2.32 1.21 | 0.83 |
| 2 | 1 | no | 7.80e-2 2.00e-2 5.04e-3 | 1.98 | 4.92e-1 1.17e-1 2.87e-2 | 2.05 |
| 2 | 2 | yes | 1.04e-1 2.56e-2 6.54e-3 | 2.00 | 8.95e-1 2.58e-1 7.34e-2 | 1.80 |
| 2 | 2 | no | 6.73e-2 4.68e-3 3.67e-4 | 3.76 | 2.59e-1 8.05e-2 2.66e-2 | 1.64 |
| 2 | 3 | yes | 1.47e-2 1.71e-3 2.08e-4 | 3.07 | 1.43e-1 1.55e-2 1.87e-3 | 3.13 |
| 2 | 3 | no | 2.89e-3 3.99e-4 4.85e-5 | 2.95 | 5.23e-2 5.70e-3 8.05e-4 | 3.01 |
| 2 | 4 | yes | 1.46e-3 1.02e-4 6.61e-6 | 3.89 | 1.20e-2 9.31e-4 6.38e-5 | 3.78 |
| 2 | 4 | no | 2.87e-4 5.15e-6 1.05e-7 | 5.71 | 1.01e-2 4.11e-4 2.69e-5 | 4.27 |
| 2 | 5 | yes | 1.12e-4 3.23e-6 9.86e-8 | 5.08 | 1.03e-3 2.90e-5 8.78e-7 | 5.10 |
| 2 | 5 | no | 5.42e-6 3.55e-7 1.28e-8 | 4.36 | 5.99e-4 1.66e-5 4.65e-7 | 5.17 |

With truncation the order is `P` for both variables, in 1D and 2D, as
the paper's pointwise bound (eq. 66) says. Without it, `u`'s error is
smaller at every resolution but its rate is irregular, between `P` and
`P + 2`, and `v`'s rate is often below `P`. The paper's choice buys clean
convergence and costs accuracy in `u`. The combined `(u, v)` rates that
`wave_errors` reports and `sinewave_tests.jl` asserts follow `v`, whose
amplitude is `ω = 2π√D` times `u`'s.

The same 1D runs at `dt = h/10` agree with a separate implementation
using dense global matrices to the three digits printed, for `P = 1 … 6`,
with and without truncation.

### Reflecting walls

The same convergence study on a reflecting box (the Neumann `cos` mode of
[`reflect_exact`](@ref), `m = 1`, unit box, to a quarter period), with
the wall's parities on the field sets and the same quadrature:

| D | P | `l2` errors | rate | `E₁/E₀` |
|---|---|---|---|---|
| 1 | 2 | 6.9e-2  1.98e-2  5.72e-3 | 1.8 | 1.0 |
| 1 | 3 | 4.23e-3  4.81e-4  6.0e-5 | 3.07 | 1.0 |
| 2 | 2 | 9.31e-2  2.64e-2  6.05e-3 | 1.97 | 1.0 |

The order is `P` again, in 1D and 2D, and the wall is an exact
discrete symmetry: the energy is conserved to the integrator's own loss
(`E₁/E₀ = 1.0`), as on the periodic box.

### The annulus

The rotating Neumann mode of [The annulus](#the-annulus), `m = 2`,
`n = 1` (`k = 1.3406`), on `1 ≤ r ≤ 2`, to a quarter turn of its
pattern (`t = π/k`), so that every point of it has crossed a glued face.
The four patches each have `(2s, s)` roots for `s = 1, 2, 4, 8`, with
`E = 2` elements per block, so from 8 to 512 blocks; RK4 at `cfl = 1/2`
of [`oldg_timestep`](@ref). The errors are `√g`-weighted L2 errors of
`u` and of `v`, and the rates are least squares in the physical radial
spacing `h = r′h_logical`, from `1/6` to `1/48` at `P = 2`. Measured on
Symmetry (job 593191, one node, EPYC 7543, `bin/symmetry/annulus.sh`,
`bin/annulus.jl`). "both" is the rate of `u` and `v` together, which
`annulus_errors` reports as `l2`. `E` loss is the largest `1 − E₁/E₀`
of the four runs, the coarsest's.

| P | truncate | `u` errors | rate | `v` errors | rate | both | L∞ | `E` loss |
|---|---|---|---|---|---|---|---|---|
| 2 | yes | 1.13e-1 3.13e-2 8.08e-3 2.04e-3 | 1.93 | 9.57e-2 2.65e-2 6.78e-3 1.73e-3 | 1.93 | 1.93 | 1.78 | 7.6e-8 |
| 2 | no | 5.05e-3 1.18e-3 1.31e-4 1.66e-5 | 2.79 | 3.77e-2 1.13e-2 2.40e-3 5.40e-4 | 2.06 | 2.06 | 1.69 | 7.9e-8 |
| 3 | yes | 5.06e-3 6.30e-4 7.77e-5 9.58e-6 | 3.02 | 3.35e-3 4.23e-4 5.35e-5 6.50e-6 | 3.00 | 3.01 | 2.74 | 2.0e-10 |
| 3 | no | 4.32e-4 4.15e-5 4.99e-6 6.54e-7 | 3.12 | 1.94e-3 2.49e-4 2.72e-5 2.95e-6 | 3.13 | 3.13 | 3.14 | 1.6e-10 |
| 4 | yes | 3.77e-4 2.73e-5 1.81e-6 1.16e-7 | 3.89 | 3.26e-4 2.80e-5 2.10e-6 1.32e-7 | 3.75 | 3.82 | 3.37 | 1.4e-11 |
| 4 | no | 4.73e-5 1.68e-6 9.68e-8 2.93e-9 | 4.61 | 1.80e-4 2.33e-5 1.84e-6 1.21e-7 | 3.53 | 3.55 | 3.60 | 1.3e-11 |
| 5 | yes | 3.06e-5 1.28e-6 4.27e-8 1.32e-9 | 4.84 | 2.59e-5 1.31e-6 3.45e-8 9.58e-10 | 4.94 | 4.88 | 4.46 | 1.1e-12 |
| 5 | no | 4.38e-6 6.87e-8 5.70e-9 2.12e-10 | 4.66 | 2.35e-5 1.75e-6 7.69e-8 2.32e-9 | 4.44 | 4.45 | 4.51 | 1.0e-12 |

**What the table shows:**

- **With truncation the order is `P` for both variables,** as on the flat
  box ([Convergence](#convergence)), across the glued faces, the curved
  metric and the walls.
- **Without truncation the pattern is also the flat box's.** `u` is
  more accurate at every resolution and its rate irregular, between `P`
  and `P + 0.8`, and `v`'s rate is near `P`, below it at `P = 4` and 5.
- **The L∞ rates are a third to two thirds of an order below the L2
  ones.**

**The energy against the step.** At `P = 3`, `s = 2`, over a full turn
(`t = 4π/k`), `1 − E₁/E₀` is `1.98e-11`, `6.21e-13` and `1.74e-14` at
`cfl = 1/2, 1/4, 1/8`, with truncation. Without it, it is `1.66e-11`,
`5.21e-13` and `1.71e-14`. Each halving of the step divides it by 32 to
36, RK4's `dt⁵` per step. So the semi-discrete energy is invariant across
the glued faces, and what a run loses is the integrator's. The errors at
the three steps agree to four digits, so the spatial error dominates
there.

**What the suite checks** (`annulus_tests.jl`). The suite's runs take
`m = 1` (`k = 0.6773`) and `s = 1, 2, 4`. Their L2 rates are 1.94 at
`P = 2` (`9.96e-3 2.66e-3 6.78e-4`) and 3.03 at `P = 3`
(`5.32e-4 6.74e-5 7.97e-6`), and the suite asserts `P − 0.3` to
`P + 0.4`.

**Cost.** The largest run, `P = 5` at `s = 8`, has 512 blocks of `12²`
nodes and takes 3438 steps, 34 s on the 64 threads of one node, where 512
blocks give a thread eight each. The series is about seven minutes,
including compilation.

### The seven-patch ball

The plane wave of [The seven-patch ball](#the-seven-patch-ball),
`k = (1.1, −0.7, 0.5)`, `φ = 0.3`, on the ball `Lc = 1`, `R1 = 3`, to
`t = 1`, with the wave itself as the Dirichlet data on the outer sphere.
Every patch has `(2s, 2s)` roots for `s = 1, 2, 3`, with `E = 2`
elements per block, so 56, 448 and 1512 blocks; RK4 at `cfl = 1/2` of
[`oldg_timestep`](@ref). The errors are `√g`-weighted L2 errors of `u`
and of `v`, and the rates are least squares in the cube's physical
spacing `h = 2Lc h_logical/n`, from `1/6` to `1/18` at `P = 2`. Measured
on the laptop (Apple silicon, four threads, `bin/sevenpatch.jl`).
"both" is the rate of `u` and `v` together, `sevenpatch_errors`'s `l2`.
`ΔE` is `1 − E₁/E₀` at the three scales: the energy the wave carries
out through the sphere, not a loss.

| P | truncate | `u` errors | rate | `v` errors | rate | both | L∞ | `ΔE` | seconds |
|---|---|---|---|---|---|---|---|---|---|
| 2 | yes | 6.07e-2 1.63e-2 7.34e-3 | 1.92 | 7.81e-2 2.25e-2 1.04e-2 | 1.83 | 1.86 | 1.58 | 0.016 0.030 0.033 | 0.6 5.3 21.6 |
| 2 | no | 4.97e-2 3.87e-3 9.09e-4 | 3.65 | 9.33e-2 1.45e-2 6.44e-3 | 2.46 | 2.57 | 1.59 | 0.032 0.035 0.036 | 0.6 5.1 20.9 |
| 3 | yes | 8.83e-3 1.15e-3 3.36e-4 | 2.97 | 1.14e-2 1.38e-3 3.84e-4 | 3.09 | 3.04 | 2.76 | 0.035 0.036 0.036 | 2.9 26.7 108.9 |
| 3 | no | 2.32e-3 2.38e-4 7.09e-5 | 3.19 | 6.85e-3 9.03e-4 2.50e-4 | 3.00 | 3.02 | 2.97 | 0.035 0.036 0.036 | 2.4 22.4 83.6 |

**What the table shows:**

- **With truncation the order is `P` for both variables,** across the
  cube–shell glues, the shell–shell quarter turns, a metric that is
  neither diagonal nor separable, and the Dirichlet sphere.
- **Without truncation `u` is more accurate and its rate irregular,** as
  on the flat box and the annulus.
- **The truncation costs time.** At `P = 3`, `s = 3` the truncated run
  takes 30 % longer, its per-element projection against the tensor
  form's rank-one updates.

The test asserts the rates of `s = 1, 2` to `t = 1/4`, at one thread:
1.89 at `P = 2` and 2.90 at `P = 3`.

**The radiative boundary.** The outgoing pulse
`(f(t − r) − f(t + r))/r`, `f(s) = exp(−s²/w²)`, on the same ball with
truncation, `(2s, 2s)` roots for `s = 1, 2`, `E = 2`, RK4 at
`cfl = 1/2`, under a [`RadiativeBoundary`](@ref) (`radiative_errors`),
on the laptop at four threads. The width-1/2 pulse has left the sphere
by `t = 5`; `E₁/E₀` is the energy left, the boundary's term included:

| P | condition | `E₁/E₀` at `s = 1` | at `s = 2` | L2 error at `s = 1` | at `s = 2` | seconds |
|---|---|---|---|---|---|---|
| 3 | Sommerfeld, `κ = 1` with `u/R` | 3.5e-3 | 1.8e-6 | 2.5e-2 | 5.1e-4 | 15 60 |
| 3 | `κ = 1` without `u/R` | 9.9e-3 | 6.3e-3 | 7.2e-2 | 6.7e-2 | 5 61 |
| 3 | `κ = 0` without `u/R` (a wall) | 1 − 2.3e-9 | 1 − 6.4e-11 | 0.54 | 0.55 | 5 62 |

A pulse of width 1, L2 errors and least-squares rates:

| P | to `t` | L2 at `s = 1` | at `s = 2` | rate |
|---|---|---|---|---|
| 2 | 1 | 2.17e-2 | 6.16e-3 | 1.82 |
| 2 | 4 | 2.13e-2 | 7.29e-3 | 1.55 |
| 3 | 1 | 1.77e-3 | 1.82e-4 | 3.28 |
| 3 | 4 | 6.22e-4 | 8.28e-5 | 2.91 |

**What the tables show:**

- **Under Sommerfeld's condition the pulse leaves,** and what it leaves
  behind falls 2000 times from `s = 1` to `s = 2`: the condition is exact
  for the monopole, so the reflection is discretization error.
- **Without the `u/R` term a reflection of about `6e-3` of the energy
  stays** at both resolutions: the first-order condition
  `∂ₜu + ∂ᵣu = 0` is not the monopole's.
- **`κ = 0` keeps the energy to RK4's loss,** a check of the boundary
  term's sign and size; the error is then the reflected pulse's.
- **At `P = 3` the order is `P`** through the crossing of the sphere;
  `P = 2` is not yet in its asymptotic range at these spacings.

The test asserts the energy left at `s = 1`, below `1e-2`, and the wall's
energy to `1e-7`.

Since the truncation's tables are held for the shells only and built on
all threads (M8b), the table's runs give the same errors to every digit
printed, and take less time: 12.8 s at `P = 3`, `s = 2` with
truncation, against 26.7 s.

**A refined cube** (M8b, `bin/nested_ball.jl`, the laptop at four
threads, 2026-11-09). `nested_waves.jl`'s pulse, `λ = 4`, `σ = 2`, through
two nested levels, the finest of half-width `w0 = 2` at `hₑ = 1/4`, 16
elements across each level, `P = 3`, `cfl = 1/2`, to `t = 16`: on the
nested boxes, a periodic box of side 8 (`nested_waves.jl --levels=2
--w0=2 --hdiv=4 --lambda=4`), and in the ball with that box as its cube,
`Lc = 4`, shells of 16 radial elements to a Sommerfeld sphere at
`R1 = 12`. `err` is the L2 error of `u` and `v` together in the ball of
radius 2 about the centre, the finest level's:

| `t` | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| nested boxes, `err` | 4.2e-4 | 6.7e-4 | 3.5e-3 | 3.5e-2 | 0.16 | 0.22 | 0.34 | 0.13 |
| ball, `err` | 4.1e-4 | 4.4e-4 | 2.9e-4 | 2.8e-4 | 1.8e-4 | 2.0e-4 | 1.6e-4 | 1.6e-4 |
| ball, `E/E₀` | 1 | 1 | 1 | 1 | 1 − 2e-8 | 0.9999 | 0.50 | 1.3e-4 |

The pulse's exact maximum in that ball falls from 5.9 to 0.28 by `t = 4`
and below `10⁻⁶` by `t = 9`.

| per node | right-hand side | truncation | problem's bytes |
|---|---|---|---|
| nested boxes (491 520 nodes) | 3.1 ns | 0.27 ns | 55 |
| the same forest, identity map as a full geometry | 5.9 ns | 0.27 ns | 142 |
| ball (2 064 384 nodes, 76 % in the shells) | 13.6 ns | 9.0 ns | 220 |

The right-hand side by pass on the same forest, in ms per call, flat
and as a full geometry with the identity map, whose blocks all take the
flat path ([The seven-patch ball](#the-seven-patch-ball)):

| | `u` exchange | gradient kernel | gradient exchange | Laplacian kernel | whole |
|---|---|---|---|---|---|
| flat | 0.22 | 0.41 | 0.26 | 0.42 | 1.51 |
| full, flat path | 0.22 | 0.57 | 0.66 | 1.13 | 2.92 |

**What the tables show:**

- **Until the periodic box's faces are felt the two agree** (`t = 1`),
  so the cube's coarse-fine face does in the ball what it does on nested
  boxes. Then the box's faces spoil its finest ball (from `t ≈ 2`, the
  faces at 4 and twice the speed of light), and the pulse, which cannot
  leave a periodic box, comes back through it.
- **In the ball the pulse leaves.** The error in the finest ball stays at
  about `2e-4`, half of the error at `t = 1`, through the pulse's
  crossing of the coarse-fine face at 2, the cube's faces at 4, where the
  shells take over, and the sphere at 12, whose return reaches the
  centre from `t ≈ 24`, after this run. The energy holds to `2e-8` while
  the pulse is inside, and `1.3e-4` of it is left at `t = 16`.
- **On the cube's blocks the full geometry costs 1.9 times the flat
  path per node.** The rest is the Cartesian gradient: its exchange,
  with ghosts on every face, costs 2.5 times the three per-dimension
  ones, and the Laplacian kernel 2.7 times the flat one's, reading one
  component of a three-component set with ghosts on every face. Before
  the cube's flat path it cost 7.7 times (`HISTORY.md`, "Multi-patch
  forests"). In the ball the shells, which take the general path, are
  now most of the right-hand side's 13.6 ns per node. The truncation on
  the cube is the flat one's; the shells' per-element solve is what
  makes the ball's 33 times the boxes'.
- **The shells set the step here,** 0.0050 in the ball against the
  boxes' 0.0078, the finest level's `cfl · hₑ/(P+1)²`: their elements
  beside the cube's corners, since two levels are too few to outweigh
  them at `R1 = 3Lc` ([The seven-patch ball](#the-seven-patch-ball)).

**At M3b's scale** (`bin/symmetry/nested_ball.sh`'s layout, one Symmetry
node, EPYC 7532, 64 threads, 2026-11-09): three levels in a cube of
`Lc = 16`, the finest of half-width 4 at `hₑ = 1/8`, and shells of 16
radial elements to a sphere at 48, 71.3 M nodes, 25.2 M of them in the
shells, beside `nested_waves.jl`'s nested boxes with the same cubes,
46.1 M nodes:

| per node | right-hand side | truncation | problem's bytes |
|---|---|---|---|
| nested boxes | 0.78 ns | 0.037 ns | 54 |
| ball | 2.44 ns | 1.20 ns | 178 |

With three levels the finest cube sets the step, `dt = 1/256`, the
boxes' own, as [The seven-patch ball](#the-seven-patch-ball) says. A
right-hand side over the whole ball takes 0.17 s, against 0.036 s on the
boxes, and the ball's truncation, the shells' per-element solve, adds
another 0.085 s. The problem took 930 s to build with the shells' tables
in `BigFloat`, and takes 150 s in `Float64x2` ([Precision](#precision)).

**The pulse at M3b's scale** (`nested_ball.sh`, 2026-11-10), to
`t = 96 = 2R₁`, beside M3b's nested boxes of four levels
(`nested_waves.sh`, job 587560), which share the ball's cube and add a
level of `hₑ = 1` to a periodic box of half-width 32. At `λ = 4` a third
run takes the shells' radial elements at `hshell = 1`, four per
wavelength as on the boxes' coarsest level, where the others have 2,
two per wavelength (96.5 M nodes, 50.3 M in the shells). `err` is the
L2 error of `u` and `v` together in the finest ball, of radius 4:

| `t` | 8 | 16 | 24 | 32 | 40 | 48 | 56 | 64 | 80 | 96 |
|---|---|---|---|---|---|---|---|---|---|---|
| `λ = 16`, boxes | 4.2e-7 | 2.8e-7 | 2.5e-7 | 3.6e-7 | 1.2e-5 | 1.2e-3 | 2.0e-2 | 5.0e-2 | | |
| `λ = 16`, ball | 4.2e-7 | 2.7e-6 | 7.0e-6 | 1.6e-5 | 9.0e-6 | 2.3e-6 | 1.2e-6 | 5.4e-7 | 1.2e-5 | 8.2e-5 |
| `λ = 4`, boxes | 2.3e-6 | 2.0e-5 | 2.3e-6 | 1.6e-3 | 1.6e-3 | 3.6e-4 | 1.2e-3 | 1.9e-2 | | |
| `λ = 4`, ball, `hshell = 2` | 2.3e-6 | 2.0e-5 | 9.2e-6 | 8.3e-3 | 1.5e-2 | 1.1e-2 | 8.5e-3 | 7.2e-3 | 2.6e-2 | 4.5e-2 |
| `λ = 4`, ball, `hshell = 1` | 2.3e-6 | 2.0e-5 | 2.3e-6 | 1.7e-3 | 1.9e-3 | 5.6e-4 | 4.6e-4 | 7.8e-4 | 2.6e-3 | 4.2e-3 |

The energy left at `t = 96`, of its initial value: `1.4e-7` at
`λ = 16`, `0.21` at `λ = 4` with `hshell = 2`, `1.3e-3` with
`hshell = 1`. The exact pulse's maximum in the finest ball is 0.37 at
`λ = 16` and 5.9 at `λ = 4`, at `t = 0`.

- **Inside the cube the ball is the nested boxes,** at `λ = 4` with
  `hshell = 1` to within 20 % through `t = 48`: what the coarse-fine
  faces at 4 and 8 send back is the same in both. Every row is the
  boxes' to the digits shown until the first return from outside the
  cube.
- **The cube–shell faces send back more than the boxes' coarse-fine
  face at the same place.** At `λ = 16` the finest ball's error from
  `t ≈ 12` to 40 is up to `1.6e-5`, against the boxes' `3.6e-7`, whose
  face at 16 joins `hₑ = 1/2` to `hₑ = 1` across a flat face: about
  forty times, as M8a found on the uniform ball ([The radiative
  sphere](#the-radiative-sphere)).
- **After that the ball keeps the pulse out,** where the boxes' periodic
  faces bring it back from `t ≈ 40`. At `λ = 16` the ball's error falls
  to `5e-7` by `t = 64`, when the boxes' is `5e-2`, and rises from
  `t ≈ 76` with the sphere's return, to `8.2e-5` at `t = 96`. At
  `λ = 4` with `hshell = 1` it is `5e-4` to `8e-4` from `t = 48` to 64,
  against the boxes' `1.9e-2` at 64.
- **At two elements per wavelength the shells trap `λ = 4`.** With
  `hshell = 2` the cube–shell faces send back five times as much as
  with `hshell = 1`, and a fifth of the energy stays in the shells to
  the end, falling about 1 % per ten units of time. At `hshell = 1` it
  leaves but for `1.3e-3`. The trapping is the shells' radial
  resolution, not the condition or the coupling.
- **The energy holds as on the boxes** while the pulse is inside: to
  `1e-15` at `λ = 16` until its tail reaches the sphere, and at `λ = 4`
  down by `3e-11` by `t = 24` on both, the truncation's loss on what the
  coarse levels do not resolve.
- **The cost:** a step took 1.13 s at `hshell = 2` and 1.60 s at
  `hshell = 1` (EPYC 7543), and 1.25 s at `hshell = 2` on an EPYC 7532,
  about 16 ns per node, against M3b's 0.28 s on the boxes' 60.8 M nodes,
  4.6 ns per node. An observation, the errors in four balls in physical
  coordinates and the energy, took 110–200 s, about a hundred steps; the
  runs took 14.5 to 17 hours. The problem is 12.7 GB at `hshell = 2` and
  18.8 GB at `hshell = 1`.

**What the cube–shell face sends back** (2026-11-11, Symmetry, EPYC
7543, 64 threads). A uniform cube of half-width 4 at `hₑ = 1/4`, shells
to a sphere at 12, and the pulse at `λ = 8`, `σ = 2`: 32 elements per
wavelength in the cube, as at M3b's `λ = 16`. Only the shells' radial
spacing changes: uniform, so that the jump in radial width across the
cube's faces goes from 8:1 to 1:1, or graded (`--hface`, "Graded
shells" under [The seven-patch ball](#the-seven-patch-ball)) from the
width at the cube to the width at the sphere; beside it, nested boxes of
three levels (`nested_waves.jl --levels=3 --w0=4 --hdiv=4`), whose face
at 4 joins `hₑ = 1/4` to `1/2` across a flat face. `M` is the shells'
radial elements, and `err` the L2 error of `u` and `v` in the centre
ball of radius 2 (`--radii=2`), which the pulse has left by `t ≈ 6`:

| radial width | jump | `M` | per `λ` | `err`, `t = 6` | `t = 8` | `t = 10` | `t = 12` | `t = 16` | energy left at `t = 20` | nodes | step, `dt` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 8:1 | 4 | 4 | 5.3e-3 | 1.3e-2 | 2.2e-2 | 3.1e-2 | 4.7e-2 | 2.9e-2 | 3.7 M | 0.068 s, 0.0045 |
| 1 | 4:1 | 8 | 8 | 3.2e-4 | 4.3e-4 | 6.6e-4 | 3.8e-4 | 1.6e-4 | 1.7e-5 | 5.2 M | 0.101 s, 0.0043 |
| 1/2 | 2:1 | 16 | 16 | 9.6e-6 | 1.2e-5 | 7.2e-6 | 5.7e-6 | 3.2e-6 | 7.7e-9 | 8.4 M | 0.128 s, 0.0037 |
| 1/4 | 1:1 | 32 | 32 | 1.2e-6 | 4.2e-7 | 7.2e-7 | 5.1e-7 | 1.6e-6 | 1.8e-10 | 14.7 M | 0.241 s, 0.0025 |
| 1/2 → 2 | 2:1 | 8 | 16 → 4.7 | 9.6e-6 | 1.3e-5 | 6.1e-5 | 3.8e-4 | 7.3e-3 | 3.3e-3 | 5.2 M | 0.090 s, 0.0036 |
| 1/4 → 2 | 1:1 | 12 | 37 → 5.5 | 5.6e-6 | 9.2e-6 | 8.8e-6 | 2.4e-5 | 1.3e-3 | 7.8e-4 | 6.8 M | 0.146 s, 0.0021 |
| 1/4 → 1 | 1:1 | 16 | 33 → 9 | 2.7e-6 | 8.1e-6 | 8.3e-6 | 6.0e-6 | 7.2e-6 | 3.6e-6 | 8.4 M | 0.131 s, 0.0024 |
| 1/4 → 1/2 | 1:1 | 24 | 34 → 18 | 1.8e-6 | 1.4e-6 | 1.2e-6 | 1.7e-6 | 1.1e-5 | 3.5e-9 | 11.5 M | 0.212 s, 0.0024 |
| boxes | 2:1, flat | | 16 | 8.6e-6 | 1.2e-5 | 7.6e-6 | 2.2e-5 | 1.9e-4 | — | | 0.0078 |

"per `λ`" is the radial elements per wavelength along a shell's axis,
from the cube to the sphere where graded. The boxes' periodic faces at 8
send the pulse back into the ball from `t ≈ 11`.

- **The reflection is the coarse side's radial resolution, not the
  interface.** At 2:1 the cube–shell face sends back what the boxes'
  flat 2:1 face does, to the digits shown, though the shells' radial
  lines bend at the face and the gradient crosses a glue in Cartesian
  components. What a 1:1 face sends back, `≲ 1e-6`, bounds what the bend
  and the glue add. These runs change the jump and the shells'
  resolution together; the H200 scans, which separate them, find the
  jump itself worth less than a factor of two ([Particles in the
  ball](#particles-in-the-ball-1), "What the transitions send back").
- **It falls steeply with the shells' resolution:** about forty times
  from 4:1 to 2:1 and fifteen from 2:1 to 1:1, about `h⁵` to `h⁴`, as
  the error of the coarse side's elements at the pulse's wavelengths
  would. So M3b's layout at `λ = 16`, with shells at 8 elements per
  wavelength, sends back about forty times the boxes' face, as
  measured there; `hshell = 1` should bring it to the boxes'.
- **Grading removes the jump, and the widening sends back little:**
  graded from the cube's width, the face's return up to `t = 10` is
  `1e-6` to `1e-5`, at or below the 2:1 face's, against `3e-4` to `7e-4` for
  uniform shells as wide as the graded ones' outermost element. It grows
  with the grading's steepness, from about twice the uniform 1:1 face's
  at `α = log 2` to about ten times at `log 8`.
- **But the outermost elements set what stays behind.** From `t ≈ 12`
  on, and in the energy left, the graded shells behave as uniform ones
  of their outermost width: at 4.7 to 5.5 elements per wavelength out
  there they keep `1e-3` of the energy, at 9 about `4e-6`, at 18 about
  `4e-9`, as uniform shells at 8 and 16 do. The outgoing wave needs
  about 16 radial elements per wavelength all the way to the sphere for
  less than `1e-8`, and the grading can widen only up to that.
- **So at equal cost uniform 2:1 shells are as good or better.** At
  8.4 M nodes uniform `1/2` and graded `1/4 → 1` send back the same at
  the face, and the uniform ones leave `1e-8` of the energy where the
  graded leave `4e-6`. Graded `1/4 → 1/2` matches uniform `1/4` to two
  or three times at 22 % fewer nodes and 12 % less per step. Grading pays
  only for a 1:1 face, and then little.
- **Finer shells cost steps here,** because with one level in the cube
  the shells' sheared corner elements set the step, and graded shells
  thin them further; with three or more levels, as in M8, the finest
  cube sets it down to about `hshell = hroot`.

### The thirteen-patch ball

Measured on the laptop (Apple silicon, four threads) on 2026-11-10,
[The thirteen-patch ball](#the-thirteen-patch-ball)'s ball with
truncation.

**The plane wave** of the seven-patch ball's table, on the ball `Lc = 1`,
`Rm = 2`, `R1 = 3`, to `t = 1`, with `(2s, s, s)` roots for `s = 1, 2, 3`
and `E = 2` (`bin/sevenpatch.jl --Rm=2`). Every root's radial width is the
cube's at the faces' centres, so it has the seven-patch ball's 56, 448
and 1512 blocks and nodes, and the same sphere. The seven-patch ball was
rerun beside it on the same code (`P = 3`; its table above is from
before M8b's speedups):

| ball | P | `u` errors | rate | `v` errors | rate | both | L∞ | steps | seconds |
|---|---|---|---|---|---|---|---|---|---|
| 13 | 2 | 6.28e-2 1.68e-2 7.58e-3 | 1.92 | 8.09e-2 2.34e-2 1.08e-2 | 1.83 | 1.86 | 1.54 | 239 477 716 | 0.4 4.4 20.1 |
| 13 | 3 | 9.37e-3 1.21e-3 3.52e-4 | 2.98 | 1.24e-2 1.47e-3 4.06e-4 | 3.11 | 3.06 | 2.89 | 424 848 1272 | 1.6 21.6 109.1 |
| 7 | 3 | 8.83e-3 1.15e-3 3.36e-4 | 2.97 | 1.14e-2 1.38e-3 3.84e-4 | 3.09 | 3.04 | 2.76 | 200 399 598 | 0.9 10.3 52.1 |

The test asserts the rates of `s = 1, 2` to `t = 1/4`, at one thread:
1.89 at `P = 2` and 2.91 at `P = 3`.

**The radiative sphere.** The outgoing pulse of width 1/2 to `t = 5`, as
for the seven-patch ball, at `P = 3`, Sommerfeld's condition, both balls
on the same code: the energy left, `E₁/E₀`, is 5.0e-3 and 2.9e-6 at
`s = 1, 2` on the thirteen-patch ball against 3.5e-3 and 1.8e-6 on the
seven-patch one, with L2 errors 2.3e-2 and 5.6e-4 against 2.5e-2 and
5.1e-4.

**The step.** Each layer's own step, its blocks' spacing over their
largest logical speed, relative to the cube's, at `P = 2`, `n = 4`, with
radial roots as wide as the cube's at the faces' centres:

| `Rm/Lc` | 2 | 2.5 | 3 | 4 |
|---|---|---|---|---|
| inner shells | 0.15 | 0.27 | 0.32 | 0.36 |
| outer shells | 0.67 | 0.83 | 1.0 | 1.0 |

The inner shells are the seven-patch ball's with `Rm` for `R1`, and so is
their step (under "The time step" in [The seven-patch
ball](#the-seven-patch-ball)): between `√3 Lc` and `Rm = 2Lc` they are
thin beside the cube's corners. That, not the radial shells, is why the
thirteen-patch ball at `Rm = 2` takes 2.1 times the seven-patch ball's
steps above. The outer shells, without shear, never set the step once
`Rm ≥ 3Lc`; below it their tangential spacing beside the faces' corners
on the middle sphere is the smaller one.

Wider radial elements in the inner shells, thicker beside the cube's
corners, lift the whole ball's step towards about 0.55 of the cube's
(2026-11-10, `P = 3`, `E = 4`, `Lc = 10`, `R1 = 100`, `n = 4` and 8, which
agree; the step depends on `Rm/Lc` and the width ratio alone):

| `Rm/Lc` \ inner radial width over the cube's | 0.67 | 1 | 1.33–1.5 | 2 | 2.67–3 | 4 | 6–8 |
|---|---|---|---|---|---|---|---|
| 2 | 0.10 | 0.15 | 0.20 | 0.28 | | 0.44 | |
| 2.5 | | 0.27 | 0.37 | 0.43 | 0.50 | | 0.56 |
| 3 | | | 0.39 | 0.47 | 0.52 | 0.55 | 0.57 |

Whether the inner shells' radial accuracy holds at those widths is not
measured.

**What the tables show:**

- **The order is `P`** across both layers' glues and the factored
  truncation, with errors within 10 % of the seven-patch ball's on the
  same nodes and sphere.
- **Per step the two balls cost the same here,** 86 and 87 ms at
  `s = 3`: at `E = 2` the truncation is a small part of a step.
- **The sphere keeps 1.4 to 1.6 times more of the pulse** at these
  resolutions, falling about 1700 and 1900 times from `s = 1` to
  `s = 2`, so it is discretization error in either; the outer layer's radial lines do not
  make Sommerfeld's condition better for the monopole, which it is
  exact for on both. Not measured: the dipole, and a larger `R1`, where
  the outer layer's uniform radial spacing at every angle should tell.

**The truncation's cost** on a ball of `16³` blocks, `P = 3`, `E = 4`,
`(4, 1, 4)` roots, `Lc = 4`, `Rm = 8`, `R1 = 24`: 2.23 M nodes, 1.57 M of
them in the outer shells and 0.39 M in the inner ones. Against the same
ball built through a wrapper geometry that declares no factorization
(per-element tables on all twelve shells), with the seven-patch ball of
the same cube and inner shells to separate the outer shells' share:

| outer shells | truncation per node | tables per node | build of all tables |
|---|---|---|---|
| factored | 3.7 ns | 1.3 bytes | 1.8 s |
| per-element | 9.7 ns | 102.5 bytes | 5.2 s |

The factored truncation is 2.6 times faster, as the operation count
(1600 multiply-adds against 4200) has it, and its tables are 80 times
smaller: the 48 outer blocks' radial pairs and four angular tables. The
build time is the inner shells'.

### Refined forests

The standing sine mode (`m = 1`, unit box) to a quarter period, as in
[Convergence](#convergence), on two-level forests with the middle half
refined, `E = 2`, `roots = 4, 8, 16, 32` root blocks per dimension (so
the fine level has the spacing of the uniform forest at twice that), RK4
at `cfl = 1/2` at the finest spacing, with truncation. L2 errors of `u`
and `v` together over the box, with the rate between neighbouring
resolutions, beside the uniform forests at the same `roots`:

| D | P | two-level L2 | rates | uniform L2 | rates |
|---|---|---|---|---|---|
| 1 | 2 | 1.12e-01 3.26e-02 9.12e-03 1.95e-03 | 1.78 1.84 2.23 | 1.34e-01 3.88e-02 1.13e-02 2.22e-03 | 1.79 1.79 2.34 |
| 1 | 3 | 5.66e-03 6.75e-04 8.32e-05 1.04e-05 | 3.07 3.02 3.01 | 8.20e-03 9.27e-04 1.16e-04 1.45e-05 | 3.15 3.00 3.00 |
| 1 | 4 | 3.70e-04 2.37e-05 1.64e-06 8.38e-08 | 3.96 3.85 4.29 | 5.70e-04 3.50e-05 2.34e-06 1.19e-07 | 4.03 3.90 4.30 |
| 2 | 2 | 1.67e-01 4.70e-02 1.09e-02 2.97e-03 | 1.83 2.10 1.88 | 1.83e-01 5.21e-02 1.19e-02 3.26e-03 | 1.82 2.13 1.87 |
| 2 | 3 | 9.63e-03 1.17e-03 1.45e-04 1.86e-05 | 3.04 3.01 2.97 | 1.11e-02 1.33e-03 1.63e-04 2.04e-05 | 3.05 3.03 3.00 |
| 2 | 4 | 5.68e-04 3.97e-05 2.58e-06 1.60e-07 | 3.84 3.94 4.01 | 6.62e-04 4.54e-05 2.91e-06 1.77e-07 | 3.87 3.96 4.04 |

The L2 order is `P`, as on a uniform forest. The same runs' L∞ errors:

| D | P | two-level L∞ | rates | uniform L∞ | rates |
|---|---|---|---|---|---|
| 1 | 2 | 3.10e-01 8.52e-02 2.64e-02 6.07e-03 | 1.86 1.69 2.12 | 2.75e-01 8.21e-02 2.75e-02 5.01e-03 | 1.75 1.58 2.46 |
| 1 | 3 | 2.83e-02 3.06e-03 3.93e-04 4.98e-05 | 3.21 2.96 2.98 | 2.94e-02 3.04e-03 3.93e-04 4.96e-05 | 3.27 2.95 2.99 |
| 1 | 4 | 2.31e-03 7.52e-05 8.22e-06 2.90e-07 | 4.94 3.19 4.83 | 2.23e-03 8.43e-05 8.15e-06 2.93e-07 | 4.72 3.37 4.80 |
| 2 | 2 | 6.81e-01 1.97e-01 4.73e-02 1.32e-02 | 1.79 2.06 1.84 | 6.59e-01 2.05e-01 4.62e-02 1.31e-02 | 1.69 2.15 1.82 |
| 2 | 3 | 4.83e-02 4.94e-03 9.65e-04 1.90e-04 | 3.29 2.36 2.34 | 4.28e-02 5.02e-03 5.84e-04 7.18e-05 | 3.09 3.10 3.03 |
| 2 | 4 | 3.58e-03 4.40e-04 3.15e-05 2.77e-06 | 3.02 3.80 3.51 | 2.31e-03 2.14e-04 1.30e-05 8.65e-07 | 3.43 4.04 3.91 |

In 1D the L∞ error is the uniform coarse run's, within `0.89–1.21`; in
2D it falls short of order `P`, which is the coarse ghost's degree loss
([Accuracy](#accuracy), **(open)**). At `roots = 64` the 2D rates are
`1.28` at `P = 2` and `2.73` at `P = 3`, while the L2 rates are `2.02`
and `2.94`.

Inside the refined region `(1/4, 3/4)^D`, the uniform coarse run, the
two-level forest and the uniform fine run (`2 roots`):

| D | P | roots | L2 coarse, two-level, fine | L∞ coarse, two-level, fine |
|---|---|---|---|---|
| 1 | 2 | 8 | 3.93e-02 1.25e-02 1.13e-02 | 8.21e-02 5.03e-02 2.75e-02 |
| 1 | 2 | 16 | 1.13e-02 2.51e-03 2.23e-03 | 2.75e-02 8.64e-03 5.01e-03 |
| 1 | 3 | 8 | 9.36e-04 2.10e-04 1.16e-04 | 3.04e-03 1.14e-03 3.93e-04 |
| 1 | 3 | 16 | 1.16e-04 1.96e-05 1.45e-05 | 3.93e-04 1.28e-04 4.96e-05 |
| 1 | 4 | 8 | 3.52e-05 4.68e-06 2.35e-06 | 8.43e-05 1.53e-05 8.15e-06 |
| 1 | 4 | 16 | 2.35e-06 2.12e-07 1.19e-07 | 8.15e-06 8.94e-07 2.93e-07 |
| 2 | 2 | 8 | 5.21e-02 1.51e-02 1.19e-02 | 2.05e-01 1.38e-01 4.62e-02 |
| 2 | 2 | 16 | 1.19e-02 4.24e-03 3.25e-03 | 4.62e-02 4.00e-02 1.31e-02 |
| 2 | 3 | 8 | 1.33e-03 3.69e-04 1.63e-04 | 5.02e-03 3.42e-03 5.84e-04 |
| 2 | 3 | 16 | 1.63e-04 6.67e-05 2.04e-05 | 5.84e-04 9.65e-04 7.18e-05 |
| 2 | 4 | 8 | 4.53e-05 1.39e-05 2.91e-06 | 2.14e-04 1.98e-04 1.30e-05 |
| 2 | 4 | 16 | 2.91e-06 1.15e-06 1.77e-07 | 1.30e-05 1.42e-05 8.65e-07 |

In L2 the two-level error lies between the uniform runs', close to the
fine one in 1D; in 2D it is 1.3 to 6.5 times the fine one, since the
coarse part's error reaches the middle within a quarter period. In L∞
the 2D error leaves the bracket at `P = 3` and `4` at `roots = 16`.
`refined_tests.jl` asserts the L2 rates from `roots = 4` to 8, the
brackets at `roots = 4` in the ball of radius `1/4` about the centre
(L2, and L∞ in 1D), and, as a measured shortfall, the 2D L∞ rate at
`P = 3` from `roots = 8` to 16 in that ball (`1.77`, below `P - ½`).

The degree loss, isolated. A refined stripe `(1/4, 3/4) × (0, 1)` has
coarse-fine faces but no corners of the refined region. Its fine part's
L∞ error, with the energy-compatible `R` and with the exact `L²`
projection in its place (an experimental TreeAMR, not the package):

| P | roots | `R`: fine L∞ | rates | exact projection: fine L∞ | rates |
|---|---|---|---|---|---|
| 2 | 4–64 | 4.34e-01 9.15e-02 3.24e-02 8.83e-03 3.86e-03 | 2.25 1.50 1.88 1.19 | 3.83e-01 8.24e-02 2.33e-02 5.29e-03 1.29e-03 | 2.22 1.82 2.14 2.03 |
| 3 | 4–64 | 1.89e-02 2.61e-03 5.58e-04 1.17e-04 2.01e-05 | 2.86 2.22 2.26 2.54 | 1.46e-02 1.62e-03 1.84e-04 2.41e-05 2.89e-06 | 3.17 3.14 2.93 3.06 |
| 4 | 4–32 | 1.13e-03 2.05e-04 1.86e-05 1.54e-06 | 2.47 3.47 3.59 | 1.25e-03 9.82e-05 5.76e-06 3.86e-07 | 3.67 4.09 3.90 |

At `P = 2` and `roots = 128` the `R` run's rate is `1.64`. The L2 error
over the box differs by at most 13% between the two at a quarter period.
At a full period (2D, middle half refined, `roots = 4, 8, 16, 32`):

| P | uniform L2 | two-level, `R` | two-level, exact projection |
|---|---|---|---|
| 3 | 6.85e-04 7.22e-05 4.22e-06 1.23e-07 | 1.54e-03 2.05e-04 3.25e-05 5.55e-06 | 1.32e-03 1.05e-04 7.67e-06 6.08e-07 |
| rates | 3.25 4.10 5.10 | 2.92 2.65 2.55 | 3.66 3.77 3.66 |

At `P = 2` and `4` the full period shows nothing of it: the two-level
L2 error is `0.81–0.82` and `0.83–1.03` of the uniform coarse run's,
with either coarse ghost.

Energy. From a non-separable state over 200 steps at `cfl = 1` and
`1/2` and `1/4` (finest spacing), the relative energy lost falls by
`61.6–63.9` per halving of the step, RK4's `2^6`, on two-level forests
in 1D to 3D, periodic and reflecting, with and without truncation: for
example `1.64e-5`, `2.65e-7`, `4.15e-9` in 2D at `P = 2`. The standing
mode's runs above lose between `2e-8` and `2e-16` of their energy.

Walls. The Neumann mode on a reflecting box with the corner `(0, 1/2)^D`
refined, `roots = 4, 8, 16`:

| D | P | two-level L2 | rates | L∞ rates | `E₁/E₀ - 1` at `roots = 4` |
|---|---|---|---|---|---|
| 1 | 2 | 1.43e-02 3.93e-03 8.77e-04 | 1.86 2.17 | 1.27 2.73 | -3.1e-09 |
| 1 | 3 | 3.57e-04 4.36e-05 5.40e-06 | 3.03 3.01 | 2.85 2.97 | -2.1e-13 |
| 1 | 4 | 1.22e-05 8.16e-07 4.44e-08 | 3.90 4.20 | 3.02 5.06 | -2.2e-14 |
| 2 | 2 | 2.27e-02 5.33e-03 1.44e-03 | 2.09 1.89 | 2.19 1.83 | -1.4e-09 |
| 2 | 3 | 5.95e-04 7.25e-05 9.03e-06 | 3.04 3.00 | 3.11 2.99 | -1.1e-12 |
| 2 | 4 | 1.98e-05 1.28e-06 7.78e-08 | 3.95 4.04 | 4.04 3.91 | -1.2e-13 |

The L2 error in the refined corner lies between the uniform runs' in
every row. With `m = 2`, whose `cos(2πx_d)` does not vanish on the coarse-fine
faces, the 2D L∞ rates at `P = 3` are `3.27, 2.38, 2.34` (to
`roots = 32`), against `3.19, 3.10, 3.01` with the exact projection.

### The RK4 limit

The largest `cfl` (in `dt = cfl · hₑ/(P+1)²`) at which RK4 is stable on
the 1D periodic line, from the eigenvalues of the semi-discrete
Laplacian, `|λ dt| ≤ 2√2`:

| P | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| truncated | 5.66 | 5.20 | 5.24 | 5.17 | 5.10 | 5.03 |
| plain | 5.66 | 5.03 | 4.99 | 4.97 | 4.94 | 4.90 |

The step therefore scales as `hₑ/(P+1)²` with a constant near 5, and in
`D` dimensions as `5/√D`, which `evolution_tests.jl` checks.

On a two-level forest, the middle half refined (`roots = 4`, 3 in 3D,
`E = 2`), the same power iteration through `wave_rhs!` with truncation
gives, as `cfl` at the finest spacing times `√D`, against the uniform
forest at the same `roots`:

| D | P | uniform | two-level | reflecting, corner refined |
|---|---|---|---|---|
| 1 | 1 | 5.66 | 5.75 | 5.76 |
| 1 | 2 | 5.20 | 5.21 | 5.21 |
| 1 | 3 | 5.24 | 5.24 | 5.24 |
| 1 | 4 | 5.17 | 5.18 | 5.18 |
| 2 | 1 | 5.66 | 5.76 | 5.76 |
| 2 | 2 | 5.20 | 5.22 | 5.21 |
| 2 | 3 | 5.24 | 5.27 | 5.24 |
| 2 | 4 | 5.17 | 5.18 | 5.18 |
| 3 | 1 | 5.66 | 6.04 | 6.08 |
| 3 | 2 | 5.20 | 5.29 | 5.28 |

The coarse-fine faces add no mode stiffer than the uniform fine
forest's: the limit is within 2% above the uniform one in 1D and 2D, and
up to 7% above it in 3D, where the fine region is a single refined root
block. `refined_tests.jl` checks the ratio for `D = 1, 2` at
`P = 1, 2, 4` and for `D = 3` at `P = 1`.

### Why the error outruns light

Error in the particle runs has crossed the grid faster than light:
about twice its speed from the periodic box's faces ([Uniform
motion](#uniform-motion)), 1.5 times across the nested boxes' coarse
levels ([Nested boxes](#nested-boxes-1)), 1.7 to 1.9 times through the
ball's shells and about once on the cube's fine levels ([Particles in
the ball](#particles-in-the-ball-1)). `bin/dispersion.jl` (`P = 3`,
`hₑ = 1`, 2026-11-14, laptop) takes the semi-discrete operator itself,
`wave_rhs!` followed by `truncate_state!` on a truncated state, on a
periodic brick, cuts it into the blocks by which an element hears its
neighbours (one on either side along each axis, none diagonally), and
diagonalizes the Bloch matrix `A(θ) = Σ_j A_j e^{-iθ·j}`, `θ = k hₑ`.
Its eigenvalues are `±iω` to `|Re λ| < 2·10⁻⁷`, the roundoff of a
non-normal eigenproblem, so the scheme keeps the energy mode by mode.

**One dimension, with truncation.** Two branches are frozen (`ω = 0`:
`u`'s top mode, which truncation holds fixed, and `v`'s, which it
removes), and three move:

- **The physical branch** has `ω ≈ k` up to `kh = π`, with phase and
  group velocities 1.00001 and 1.00007 at 32 nodes per wavelength
  (`P + 1` nodes per element), 1.0007 and 1.005 at 16, 1.004 and 1.025
  at 12, 1.010 and 1.060 at 10. At `kh = π` it has a gap, from 3.113
  to 3.464.
- **Unfolded past `π`**, it goes on as the second branch, from 3.464 at
  `kh = π` to 7.746 at `2π`, and its slope reaches **1.584** at
  `kh ≈ 4.58`, about 5.5 nodes per wavelength, where `ω ≈ 5.4`. At 6
  nodes per wavelength the group velocity is 1.55.
- **The third branch** runs from 7.746 to 8.641, with slopes below 1.
  Its top, 8.641, is the spectral radius, which with RK4's `2√2` on the
  imaginary axis gives `cfl ≈ 5.2`, as measured ([The RK4
  limit](#the-rk4-limit)).

**Without truncation** a spurious branch leaves `ω = 0` at `kh = 0` with
`ω ≈ 3k`: long waves at **three times** the speed of light. The physical
branch's fastest unfolded part is then 1.36, and the spectral radius
9.105.

**Three dimensions.** On a brick the operator is the sum of the
dimensions' one-dimensional ones: every three-dimensional `ω²` is a sum
`Σ_d μ_d(θ_d)` of one-dimensional branches' `ω²`, to `1.5·10⁻¹²`
(`--D=3`). The group velocity of such a mode is a weighted mean of the
one-dimensional ones, so no direction is faster: along `x` and along
the diagonal the largest is 1.584 again. In units of `hₑ` the relation
does not know the spacing, so the speed is the same at every
resolution and, per axis, on elements of different widths along
different axes: only how much of the data is under-resolved depends on
`hₑ`. That is what M3 found at the box's faces, at every resolution,
and M8c in the shells, nearly whatever their radial width. The shells
are not a brick; their metric is not covered by this.

**Ahead of the group velocity.** A semi-discrete solution has no edge
at the fastest group velocity: `exp(tA)` reaches every element, with a
tail that falls off quickly ahead of the front. `--front` starts `u` as
the compact bump `(1 − (x/a)²)⁵` of half-width `a` on a periodic line of
1024 elements, `v` as zero, takes `exp(tA)` exactly Bloch wave by Bloch
wave (leaving RK4's own error out), and reports the farthest node where
`|u|` exceeds `ε` times the bump's height, as a speed `(x_ε − a)/t`;
in the continuum it is zero beyond `a + t`.

| `a` | `t` | `ε = 10⁻⁴` | `10⁻⁶` | `10⁻⁸` | `10⁻¹⁰` |
|---|---|---|---|---|---|
| 4 | 5 | 1.40 | 2.00 | 2.60 | 3.14 |
| 4 | 10 | 1.50 | 1.90 | 2.13 | 2.50 |
| 4 | 20 | 1.50 | 1.79 | 1.95 | 2.15 |
| 4 | 40 | 1.43 | 1.70 | 1.83 | 1.93 |
| 8 | 10 | 0.93 | 1.70 | 2.10 | 2.30 |
| 8 | 40 | 1.00 | 1.63 | 1.77 | 1.88 |
| 16 | 10 | 0.83 | 1.20 | 1.90 | 2.17 |
| 16 | 40 | 0.96 | 1.07 | 1.70 | 1.80 |

Without truncation, at `a = 4`, the same speeds are 2.5 at `10⁻⁴` and
3.2 to 4.1 below it.

**The verdict.** The fast error is the under-resolved part of the data
(the kinks at the box's faces, the data's jump at a coarse-fine face,
`Ψ̂`'s growth on the coarse shells), carried at up to 1.58 times the
speed of light, and ahead of it a dispersive tail that a small enough
threshold sees at about twice that speed early and less later. The
better resolved the data, the smaller the part and the later a given
threshold sees it: on the cube's fine levels it was the speed of
light. Nothing in the scheme bounds it by one; truncation bounds the
group velocity by 1.58, against 3 without it. A clean time is then
`(L/2 − r)/v` with `v` between 1.58 and about 2 for the thresholds the
runs measure, as M3's `(L/2 − r)/2` assumed. M8d sees the tail at the
particle: M8c's circle and the same circle from the retarded field
everywhere part only through M8c's particle field beyond `r = 48`, and
their forces differ by `10⁻⁸ F_RR` at `t ≈ 10`, `10⁻⁶` at 12 and
`10⁻⁴` at 20, about 5, 4 and 2.4 times the speed of light from 48
(*far data that are the field* in [Particles in the
ball](#particles-in-the-ball-1)). A front of resolved data, the uniform
start's leaving its window, crosses the cube and the shells at the
speed of light.

### The blast wave's error

`uniform_blast` with `E = 2` and `roots = 4, 8, 16` blocks per
dimension, RK4 at `cfl = 1/2`, to `t = 0.4`; L∞ and L2 errors of `u`
and `∂ₜu` together, whose amplitude starts at about `1/σ`. Four threads,
about a second per run at the finest.

| P | truncate | L∞ errors | L2 errors | L2 rate |
|---|---|---|---|---|
| 2 | yes | 3.61 2.44 1.26 | 6.25e-1 5.65e-1 2.62e-1 | 0.63 |
| 2 | no | 4.67 2.60 6.29e-1 | 8.24e-1 5.75e-1 6.12e-2 | 1.88 |
| 3 | yes | 3.22 6.92e-1 2.06e-2 | 5.29e-1 9.02e-2 3.16e-3 | 3.69 |
| 3 | no | 1.75 1.83e-1 2.24e-2 | 3.45e-1 2.12e-2 2.02e-3 | 3.71 |
| 4 | yes | 5.12e-1 2.94e-2 8.83e-3 | 8.40e-2 2.79e-3 2.98e-4 | 4.07 |
| 4 | no | 4.31e-1 7.81e-2 3.60e-3 | 7.32e-2 8.53e-3 2.17e-4 | 4.20 |

The coarse meshes are not yet in the asymptotic range, with 2 to 6
nodes across `σ`, so the rates are rough. In the viewer's default run
(`P = 4`, 16 × 16 blocks) the error of `u` alone at `t = 0.4` is
`1.8e-4` in L∞ and `1.5e-5` in L2, and the energy lost is `4.7e-10`.

### Adaptive refinement

The blast wave (`σ = 0.08`, `E = 2`, truncated, `cfl = 1/2`) from
`roots = 4`, on eight threads of the laptop, each run a second or two.

**The indicator before the mesh resolves the data.** The largest score
over the mesh of the initial Gaussian, centred on an element corner as
in `adaptive_blast`, on uniform meshes; mode `P - 1` alone against the
indicator, which reads modes 1 to `P - 1`:

| P | | roots 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| 3 | mode 2 alone | 2.17e-1 | **2.82e-2** | 5.74e-2 | 2.21e-2 | 6.14e-3 |
| 3 | indicator | 2.17e-1 | 9.58e-2 | 5.74e-2 | 2.21e-2 | 6.14e-3 |
| 4 | mode 3 alone | **4.89e-2** | 7.70e-2 | 1.30e-2 | 1.87e-3 | 2.40e-4 |
| 4 | indicator | 6.22e-2 | 7.70e-2 | 1.30e-2 | 1.87e-3 | 2.40e-4 |

Scanning `hₑ/σ` from 1 to 6 at `roots = 8`, the lowest score at or above
`hₑ = σ` against the score at `hₑ = σ`, centred: mode 2 alone `1.9e-2`
against `6.3e-2`, the indicator `5.7e-2` against `6.3e-2` (`P = 3`);
mode 3 alone `1.5e-3` against `2.8e-2`, the indicator `2.8e-2` (`P =
4`); mode 3 of the plain `P = 3` alone `2.8e-3` against `2.9e-2`, the
indicator `2.9e-2`; mode 4 at `P = 5` alone `3.7e-4` against `1.1e-3`,
the indicator `3.1e-3`. Off-centre (the centre moved by `(0.013,
0.029)`) the two agree.

The initial adaptation (cap 5, `buffer = 2`, `coarsen_tol =
refine_tol/10`) over `σ = 0.04, 0.06, 0.08, 0.10, 0.12` and `roots = 2,
3, 4, 5, 6, 8`, the element width at the centre in `σ`: at `refine_tol =
1e-2` the two give the same width in all 90 cases (`P = 3` mode 2, `P =
4` mode 3, plain `P = 3` mode 3). At `3e-2`, mode 2 alone stops at
`1.56σ` or `1.67σ` in 7 of 30 cases and the plain scheme's mode 3 at
`3.12σ` in 3, where the indicator gives `0.39σ`–`0.42σ` and `0.78σ`;
everywhere else the two agree.

**The thresholds.** Error at the end against the uniform run at the
cap's spacing (L∞ and L2 of `u` and `∂ₜu` together), node-steps as a
fraction of the uniform run's, blocks after the initial adaptation and
at the end, regrids that changed the mesh, and the largest energy change
at a regrid relative to `E₀`. Chunk `0.05` at cap 2 and `0.025` at cap
3, the derived buffer:

| P | cap | refine | coarsen | t | L∞ ratio | L2 ratio | node-steps | blocks | regrids | ΔE at a regrid |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 2 | 1e-2 | 1e-5 | 0.2 | 1.000 | 1.000 | 0.79 | 160 → 244 | 3/3 | 2.7e-11 |
| 3 | 2 | 1e-2 | 1e-5 | 0.4 | 1.001 | 1.000 | 0.90 | 160 → 256 | 4/7 | 2.7e-11 |
| 3 | 2 | 1e-2 | 1e-4 | 0.4 | 1.000 | 1.000 | 0.89 | 160 → 256 | 3/7 | 3.8e-11 |
| 3 | 2 | 1e-2 | 1e-3 | 0.4 | 0.967 | 1.003 | 0.82 | 112 → 256 | 5/7 | 1.7e-7 |
| 3 | 2 | 1e-2 | 3e-3 | 0.4 | 1.467 | 1.110 | 0.77 | 112 → 256 | 6/7 | 1.8e-6 |
| 3 | 3 | 1e-2 | 1e-5 | 0.2 | 1.003 | 1.000 | 0.62 | 412 → 880 | 7/7 | 1.2e-11 |
| 3 | 3 | 1e-2 | 1e-5 | 0.4 | 1.003 | 1.000 | 0.80 | 412 → 1024 | 13/15 | 1.2e-11 |
| 3 | 3 | 1e-2 | 1e-4 | 0.4 | 1.535 | 1.145 | 0.73 | 340 → 1024 | 13/15 | 1.9e-8 |
| 3 | 3 | 1e-2 | 1e-3 | 0.4 | 8.087 | 3.899 | 0.63 | 208 → 916 | 14/15 | 7.3e-7 |
| 4 | 2 | 1e-2 | 1e-5 | 0.2 | 0.999 | 1.001 | 0.77 | 160 → 244 | 2/3 | 1.5e-12 |
| 4 | 2 | 1e-2 | 1e-5 | 0.4 | 0.995 | 0.999 | 0.88 | 160 → 256 | 3/7 | 1.5e-12 |
| 4 | 2 | 1e-2 | 1e-4 | 0.4 | 1.041 | 1.120 | 0.81 | 112 → 256 | 5/7 | 7.0e-9 |
| 4 | 2 | 1e-2 | 1e-3 | 0.4 | 4.209 | 5.377 | 0.64 | 88 → 232 | 5/7 | 1.9e-6 |
| 4 | 3 | 1e-3 | 1e-6 | 0.2 | 1.002 | 1.001 | 0.61 | 388 → 880 | 7/7 | 1.8e-13 |
| 4 | 3 | 1e-3 | 1e-6 | 0.4 | 0.997 | 1.002 | 0.79 | 388 → 1024 | 12/15 | 1.8e-13 |
| 4 | 3 | 1e-3 | 1e-5 | 0.4 | 1.243 | 1.571 | 0.71 | 340 → 1012 | 12/15 | 1.3e-10 |
| 4 | 3 | 3e-3 | 1e-4 | 0.2 | 292.6 | 177.6 | 0.25 | 112 → 484 | 7/7 | 7.6e-6 |

The uniform runs at the cap: `P = 3` L∞ `5.59e-2` and `2.06e-2` at cap 2
(`t = 0.2`, `0.4`), `3.99e-3` and `2.28e-3` at cap 3; `P = 4` `5.43e-3`
and `8.83e-3` at cap 2, `6.68e-4` and `6.06e-4` at cap 3. Over the wider
scan (`refine_tol` `3e-3` to `1e-1`, `coarsen_tol` `1e-4` to `1e-2`):

- `refine_tol = 1e-1` leaves the root mesh as it is (`hₑ = 1.56σ`), and
  no later regrid recovers: L∞ 9.0 at `t = 0.2` (`P = 3`, cap 2), energy
  changes of `3.5e-2` at a regrid.
- At `P = 4`, `refine_tol = 3e-2` stops at level 1 and so does the run,
  with the uniform level-1 run's accuracy (4 times the cap-2 run's).
- At `P = 3` any `refine_tol` from `3e-3` to `3e-2` builds the same mesh
  at cap 2: the cap binds.
- With the peak frozen at its initial value instead of refreshed, the
  ring's score falls as it spreads and blocks around it coarsen: `P =
  3`, cap 3, `1e-2`/`1e-4`, L∞ ratio 1.90 instead of 1.04 at `t = 0.2`
  and 7.7 instead of 1.5 at `0.4`; `P = 3`, cap 2, `1e-2`/`1e-3`, 1.42
  instead of 0.97 at `0.4`. It avoids the last row of the table only by
  never leaving level 2 (7.9 times the cap-3 run).

**The chunk and the buffer**, at the recommended thresholds, L∞ ratio
and node-steps to `t = 0.4` (regrids that changed the mesh, of those
done):

| P | cap | chunk short | middle | long (default) | buffer 0 | buffer 2–4 |
|---|---|---|---|---|---|---|
| 3 | 2 | 1.001, 0.90 (4/31) | 1.000, 0.92 (4/15) | 1.001, 0.90 (4/7) | 4.35, 0.66 | 1.001, 0.90 |
| 3 | 3 | 1.003, 0.79 (23/63) | 1.009, 0.81 (18/31) | 1.003, 0.80 (13/15) | 67.0, 0.46 | 1.102, 0.77 |
| 4 | 2 | 0.995, 0.87 (5/31) | 0.993, 0.86 (5/15) | 0.995, 0.88 (3/7) | 15.6, 0.45 | 1.010, 0.83 |
| 4 | 3 | 0.995, 0.78 (20/63) | 1.012, 0.77 (16/31) | 0.997, 0.79 (12/15) | 77.8, 0.42 | 0.962, 0.76 |

The chunks are `0.0125`, `0.025`, `0.05` at cap 2 and `0.00625`,
`0.0125`, `0.025` at cap 3; the default buffer is 8 at `P = 3` and 9 at
`P = 4`. Buffers of 2 and 4 points build the same meshes as each other,
and 6 the default's. The largest energy change at a regrid stays below
`3e-11` at every chunk.

**The wake.** The exact solution's indicator at `t = 0.4` over the
blocks behind the ring (centres at `r < t - 3σ`), on uniform meshes, the
peak being `0.137`:

| P | level 1 | level 2 | level 3 |
|---|---|---|---|
| 3 | 3.3e-3 | 2.1e-3 | 3.3e-4 |
| 4 | 3.0e-4 | 1.2e-4 | 9.9e-6 |

At the recommended thresholds the whole disc behind the ring is at the
cap at `t = 0.4`, at cap 2 and 3. It leaves the cap in the runs with
`coarsen_tol = 1e-3` at `P = 3` cap 3 (all of it) and `P = 4` cap 2 (61%
of it), whose errors are 8 and 4 times the uniform run's.

**Refining evolved data.** The last row of the threshold table, traced:
the start stopped at level 2, and at `t = 0.075` the centre went to
level 3. Error of `v` at the nodes before the regrid `8.30e-3`, after
the transfer and the truncation `8.30e-3`, at `t = 0.1` `0.124`, with
the largest error at block corners near the centre, behind the ring.
From exact data at `t = 0.075` on the same mesh, `t = 0.1` gives
`1.9e-3`, and on the uniform level-3 and level-2 meshes `1.0e-3` and
`4.5e-3`.

### Threads on Symmetry

`bin/symmetry/benchmark.sh`, job 586013 on `cn085`, 2026-10-30: a
dual-socket AMD EPYC 7532 (Zen 2, 64 cores, 8 NUMA domains), Julia
1.13.3, threads pinned (`JULIA_EXCLUSIVE=1`, `-t N,0`), pages placed by
first touch. 3D, `P = 3`, the standing sine mode on 16.8M nodes, in two
block sizes: 4096 blocks of `16³` (`E = 4`) and 512 of `32³` (`E = 8`).
Each time is the least of five. The "before" columns are the package
before the changes of [The right-hand side](#the-right-hand-side),
[Truncation](#truncation) and [The integrator](#the-integrator)
(`main` at 939be39, OrdinaryDiffEq's RK4 with both limiters), run in the
same job on the same node.

At 64 threads, ms:

| phase | `16³`, before | `16³`, after | `32³`, before | `32³`, after |
|---|---|---|---|---|
| RK4 step | 714 | **72.1** | 688 | **63.5** |
| right-hand side | 24.1 | 12.3 | 17.1 | 10.6 |
|   copy of `u`, and its exchange | — | 0.35 + 1.44 | — | 0.34 + 0.74 |
|   gradient pass, and its exchanges | — | 2.73 + 1.42 | — | 2.45 + 0.96 |
|   Laplacian pass | — | 3.84 | — | 3.63 |
| truncation | 80.2 | 0.73 | 78.2 | 0.70 |
| stage arithmetic (empty RHS) | 234 | 17.1 | 234 | 16.9 |

The step over one thread at the same size:

| threads | 1 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| `16³`, before, s | 10.04 | 1.98 | 1.21 | 0.869 | 0.714 (14.1×) |
| `16³`, after, s | 2.35 | 0.595 | 0.294 | 0.142 | 0.072 (32.6×) |
| `32³`, before, s | 8.21 | 1.57 | 1.06 | 0.809 | 0.688 (11.9×) |
| `32³`, after, s | 1.93 | 0.478 | 0.240 | 0.122 | 0.064 (30.4×) |

What it says:

- **A step is 10–11 times faster at 64 threads**, and 4.3 times faster
  at one: 3.8 ns per node and step at `32³`. Before, the serial stage
  broadcasts (234 ms, flat from 1 to 64 threads), the truncation with
  its serial copy (80 ms, 9× over one thread) and the fifth right-hand
  side made up most of a 64-thread step; the five right-hand sides were
  12–17% of it.
- **Now the right-hand sides are two thirds of a step** (4 × 10.6 of
  63.5 ms), the stage arithmetic a quarter (16.9 ms, 9.9× over one
  thread: RK4's 15 passes over a 268 MB state stream about 240 GB/s),
  and the truncations 4%. Every phase scales; the stage arithmetic least,
  since it is bandwidth-bound and pinned runs below 64 threads fill one
  NUMA domain at a time.
- **The right-hand side is 1.6–2.0 times faster** than before at 64
  threads, and 2.1–2.4 times at one: the exchanges are about a third of
  what they were in points, and the kernels faster with `d` constant.
  It moves about 100 bytes per node, so at `32³` it streams roughly
  160 GB/s, below the node's 410 GB/s nominal bandwidth.
- **`32³` blocks beat `16³`** by 13% on the step at 64 threads, most of
  it in the exchanges, whose points per node halve. At 8 blocks
  per thread there are still enough to balance.
- Pinned runs below 64 threads fill the NUMA domains one after another,
  so only the 64-thread column compares like with like across sizes;
  before and after compare at every count.

**The benchmark ball.** `bin/symmetry/ball_benchmark.sh`, job 595219 on
`cn084`, 2026-11-10, the same EPYC 7532 node type as above, Julia 1.13.3,
threads pinned. The ball is the thirteen-patch one, sized as the
physical runs will be: a constant angular resolution of 16 elements
across each patch (`n = 4`, `E = 4`), `hₑ = 1/2` in the cube and radially
in both layers of shells, so a cube of `Lc = 4`, `Rm = 3Lc = 12` and
`R1 = 100`, roots `(4, 4, 44)`: 4672 blocks of `16³`, `1.91·10⁷` nodes,
1.4 % in the cube, 8 % in the inner shells and 90 % in the outer ones.
`P = 3`, the radiative sphere, truncation on. Its step is 0.32 of the
cube's flat one, `dt = 5.0·10⁻³` at `cfl = 1/2`, set by the inner shells.
Each time is the least of five, in ns per node; the flat box is
`bin/benchmark.jl`'s 4096 blocks of `16³` in the same job:

| phase | 1 | 8 | 16 | 32 | 64 | 1 → 64 | flat box, 64 |
|---|---|---|---|---|---|---|---|
| right-hand side | 104.8 | 18.0 | 9.12 | 4.74 | 2.55 | 41× | 0.71 |
|   gradient pass | 15.8 | 4.03 | 2.05 | 1.03 | 0.53 | 30× | 0.16 |
|   Laplacian pass | 64.6 | 8.41 | 4.24 | 2.30 | 1.16 | 56× | 0.22 |
|   both exchanges, radiative ghosts included | 22.9 | 4.73 | 2.33 | 1.16 | 0.72 | 32× | 0.16 |
| truncation | 30.0 | 6.34 | 3.44 | 2.16 | 1.19 | 25× | 0.04 |
| stage arithmetic | 9.87 | 7.60 | 3.82 | 1.95 | 1.03 | 10× | 1.02 |
| RK4 step | 552 | 106 | 54.4 | 29.7 | 16.1 | 34× | 4.23 |

- **A step takes 0.31 s at 64 threads,** 3.8 times the flat box per node.
  To `t = 2R1 + 3σ ≈ 224`, out to the sphere and back at `λ = 16`, that
  is 44 600 steps and about 3.8 hours; to `t = 90`, 1.5 hours.
- **The right-hand sides are 63 % of a step at 64 threads, the
  truncations 30 %,** the stage arithmetic 6 %, which costs what the flat
  box's does. The Laplacian pass costs 5 times the flat one's, the
  truncation 30 times, and it scales worst: about 190 core cycles per
  node for about 25 multiply-adds, so it is bound by its memory accesses,
  not its arithmetic.
- **The ball scales better than the flat box,** 34× against about 30×
  from one thread to 64; its kernels have more work per byte.
- **The problem takes 151 bytes per node,** 2.9 GB. Its build takes 89 s
  at one thread, 27 s at 16 and 33 s at 64, where the collector binds it.
- **Inner shells four times as wide radially,** roots `(4, 1, 44)`,
  `1.80·10⁷` nodes, take the step to 0.55 of the cube's
  (`dt = 8.6·10⁻³`) and match the benchmark ball per node up to 32
  threads; at 64 their gradient pass took 1.56 ns per node against 1.03
  at 32, and the step 22.1 ns against 16.1. Reruns on `cn108` (EPYC
  7543, 2026-11-20) show the jump comes and goes between runs of one
  layout: through `jobs/ball_benchmark.toml` (job 606984) the benchmark
  ball took 0.519 s a step at 64 threads, its gradient pass 2.0 ns per
  node, while `(4, 1, 44)` took 0.282 s; the old batch script on the same
  node and code (607027) and the spec again (607029) gave the benchmark
  ball 0.316 and 0.299 s, `(4, 1, 44)` 0.277 and 0.281. Up to 32 threads
  all three agree within 3 %. Why a 64-thread run is sometimes 1.6–1.7
  times slower is not explained **(open)**.
- On the laptop (four threads) the same ball takes 1.51 s a step, 79 ns
  per node against the flat box's 17.4: the ratio is 4.5 there.

**On an H200.** `bin/symmetry/gpu.sh`, job 595237 on `cn113`, one NVIDIA
H200 (sm_90, 141 GB), 2026-11-10, Julia 1.13.3, CUDA.jl 6.4.2 with the
13.2 runtime, eight host threads. The device tests pass there, 34 in
`Float64` and `Float32`. In ns per node, the least of five, against
the 64-core node above (job 595219, EPYC 7532):

| phase | flat box, H200 `Float64` | `Float32` | 64 cores | ball, H200 `Float64` | `Float32` | 64 cores |
|---|---|---|---|---|---|---|
| right-hand side | 0.357 | 0.288 | 0.71 | 0.603 | 0.394 | 2.55 |
|   gradient pass | 0.088 | 0.083 | 0.16 | 0.241 | 0.169 | 0.53 |
|   Laplacian pass | 0.228 | 0.170 | 0.22 | 0.257 | 0.129 | 1.16 |
|   both exchanges | 0.029 | 0.023 | 0.16 | 0.091 | 0.083 | 0.72 |
| truncation | 0.030 | 0.018 | 0.04 | 0.090 | 0.074 | 1.19 |
| stage arithmetic | 0.059 | 0.039 | 1.02 | 0.059 | 0.039 | 1.03 |
| RK4 step | 1.61 | 1.26 | 4.23 | 2.84 | 1.92 | 16.1 |

The flat box is `bin/benchmark.jl`'s 4096 blocks of `16³` (512 of `32³`
are within 2 %), the ball the benchmark ball.

- **The benchmark ball steps 5.7 times faster on one H200 than on 64
  cores:** 54 ms a step in `Float64`, 37 in `Float32`. To `t ≈ 224`
  that is 40 minutes, against 3.8 hours. Its build takes 72 s on the
  job's eight host threads.
- **The flat box gains only 2.6 times,** because its Laplacian pass
  costs on the H200 what it costs on 64 cores, 0.23 ns per node, about a
  tenth of the device's bandwidth: it and the gradient pass are now nearly
  90 % of its right-hand side. They read the element's stencil through a
  run-time index into a tuple and form their position with
  `@index(Global, NTuple)`, the two costs TreeAMR removed from its own
  kernels on a device ("The copy kernels on a device" in its `CODE.md`)
  **(open)**.
- **The stage arithmetic is 17 times faster,** one fused broadcast per
  combination near the device's bandwidth, the exchanges 5 to 8 times, and the
  ball's truncation 13 times.
- **`Float32`** saves a third on the ball and a fifth on the flat box.
- **The far rule** of the binary's source at `d/8`, order 3
  (`bin/far_rule.jl`), 6.7 M source evaluations, 87 % of them in the
  window's transition: 0.363 s on the H200 as first ported, 54 ns a
  point, against 0.856 s on 64 cores (job 592110 above; 4.4 s on the
  job's eight host threads). With the source's tables in a device array
  0.168 s, and over the list of far elements 0.122 s (jobs 595357 and
  595366): 7.0 times 64 cores, equal to the host's to `1.7·10⁻¹¹`
  relative, on and off the grid. Its contraction is 0.2 ms of it. With
  the lab slice's Horner chains written out ([The near
  field](#the-near-field)) 0.0546 s (job 595812), on and off the grid,
  equal to the host's as before; the same change takes 64 cores of an
  EPYC 7543 from 0.676 to 0.506 s (job 595813, `cn107`), so the H200 is
  9.3 times 64 cores of the same code, and 12.4 times the code it was
  first held against.
- **An inspiral right-hand side** at `d/8` (`bin/far_rule.jl`'s box,
  4.1 M nodes, its binary on circles, order 3, with the averaging; job
  595833, a scratch script): 2.04 s on the H200 against 5.19 s on the
  job's eight host threads, equal to `6·10⁻¹⁴` relative and the
  particles' rates exactly. On the device the wave equation takes
  1.6 ms, the far rule 55 ms, the averaging 0.06 ms and the plan 1.4 ms;
  the graded and nested rules, then on the eight host threads, took
  1.11 and 0.92 s. With the graded rule on the device (job 595837) it
  takes 20 ms there, 2.5 M points against the far rule's 6.8 M, and the
  right-hand side 0.93 s, equal to the host's as before; the nested
  rule's 0.92 s on the host was nearly all of it. With the nested rule
  on the device (job 595881) the right-hand side takes 0.102 s, 50 times
  the eight host threads' 5.13 s and about 7.4 times what 64 cores of
  an EPYC 7543 take (0.753 s for the projection there, job 595813),
  equal to the host's as before. The nested rule, 1.58 M points, takes
  36 to 53 ms: 18 ms to list its points on the host, 4 ms to copy them,
  8.5 ms for the source at them and 2.5 ms for the sums. The far rule's
  55 ms is now the largest part. An RK4 step takes 0.41 s on the H200
  against 20.7 s on the eight host threads (job 595926), and reading
  both particles' forces 35 ms, from copies of their blocks, against
  32 ms on the host. Launched over one linear index (`launch_points!`),
  the three source passes save 7 % of that (job 595944): the far rule
  50 ms, the graded rule 18 ms, a right-hand side 0.0955 s and a step
  0.383 s. With the register cap another tenth (job 595948): the far
  rule 44 ms, the graded rule 17 ms, a right-hand side 0.0858 s and a
  step 0.339 s, 61 times the eight host threads, equal to the host's as
  before. A prototype of the far rule's pass found 128 the best cap:
  43.5 ms against 45.8 at 168, 46.1 at 112 and 52.1 at 96, and 48.8 ms
  uncapped.

**The source on an H200** (`bin/source_probe.jl`, jobs 595363 and
595800, the last two rows), ns per
point at `n = 2²¹` points, nine tenths in the window's inner ball, one
work item per point:

| order | 0 | 1 | 2 | 3 | 3, all in the transition |
|---|---|---|---|---|---|
| `SVector` tables, one particle | 3.80 | 4.07 | 6.45 | 14.17 | |
| tables in an array, one particle | 0.52 | 0.77 | 1.63 | 5.02 | |
| `SVector` tables, two particles | 7.35 | 8.33 | 13.28 | 28.65 | |
| tables in an array, two particles | 1.45 | 1.86 | 3.94 | 10.56 | 15.08 |
| and Horner written out, one particle | 0.45 | 0.57 | 0.86 | 2.56 | |
| and Horner written out, two particles | 1.32 | 1.58 | 2.46 | 5.46 | 6.89 |

- **The tables in an array save 2.7 to 5 times,** most at the low orders,
  where the copies were nearly all the work.
- **Horner written out halves order 3,** 10.56 to 5.46 ns with both
  particles and 15.08 to 6.89 in the transition, and takes a third off
  order 2. Before, the order-3 term took 255 registers and 24 KB of
  local memory per thread, most of it the tuples its calls of
  `evalpoly` and of four-factor products took through memory
  ([The near field](#the-near-field)); now 8 KB with both particles,
  4.5 KB with the order a compile-time constant, still at 255 registers.
- **A cap of 128 registers now saves a fifth,** 5.03 to 4.07 ns at
  order 3 with the order a constant, where before caps of 64 to 168
  and block sizes of 64 to 256 moved it by at most 7 %.
  KernelAbstractions' CUDA back end takes no register cap, so the far
  rule cannot use one yet **(open)**.
- **The transition costs a quarter more,** 6.89 against 5.46 ns (half
  as much again before): its points carry `∇W` as a further partial,
  and they are 87 % of the far rule's. On one core of an EPYC 7543 the
  same evaluation takes about 2.05 µs (3.70 before; `bin/projection.jl`'s
  `source`), so an H200 does about 375 cores' worth.

### The source bracket

Measured before M5, with `T₂` alone; the suite's check, `10⁻¹⁵ Q|a|/ℓ²`
against the naive difference, holds with the lab slice carried.
`source_bracket` with orders 1–3 carried, against the naive difference
`∂ₜ²Ψ - ∇²Ψ + ρ` evaluated in `BigFloat`: the largest error over twelve
points at `σ = 0.3, 0.9, 1.5, 4` in three directions, for `Q = 0.07`,
`ℓ = 10⁻³` and a particle moving perpendicular to its acceleration, with
`|ä| = 4va`; relative, and in units of `Qa/ℓ²`, the size of the terms the
cancellation-free bracket subtracts.

| `v` | `a` | cancellation-free, relative | in `Qa/ℓ²` | naive, relative |
|---|---|---|---|---|
| 0.2 | 0.08 | `3.1e-9` | `3.3e-17` | `6.1e-4` |
| 0.05 | 0.0025 | `2.9e-6` | `8.1e-17` | `2.1` |

The naive difference loses all its digits at `v = 0.05`, the speed of
`INSPIRAL.md`'s first tests. M1's planned estimate (`HISTORY.md`) of three
digits, `log₁₀(v²/aℓ)`, compared the large terms with `A`, but the
bracket is smaller still: `A`'s order-1 part cancels against `∇²Φ⁽¹⁾`,
and, since M4, the `v²a` part of what is left against `∇²T₂`. The
cancellation-free bracket is good to `10⁻¹⁶` of `Qa/ℓ²`, which is
roundoff in the terms it is formed from. Relative to the bracket that is
up to `3·10⁻⁹` and `3·10⁻⁶` on the line along the acceleration, where
the bracket is now `10⁻⁸` and `10⁻¹¹` of `Qa/ℓ²`; before the `t′²` term
was carried the bracket was larger there and the same error was
`1.7·10⁻¹⁴` and `5.0·10⁻¹³` of it (`HISTORY.md`, "Particles").

### The transfer's cost

`bin/projection.jl`, 2026-10-30, on the laptop (Apple M3 Pro, Julia
1.13.3, four threads) and on Symmetry (job 586064, `cn101`, dual AMD EPYC
7543, 64 threads pinned): the first run of `INSPIRAL.md` (`q² = 0.005`,
`ℓ = 10⁻³`, `v = 0.2`, orders 1–3, the window `R₁ = 1.25`, `R₂ = 2.5`),
`P = 3`, `hₑ = d/8`, in a periodic box of side 5 that just holds the
window: 4.1M nodes, 2.4M of them in the 37 224 elements that meet the
window's ball. Seconds, the least of three runs after a warm-up, with the
source of [The split](#the-split) and the rules of
[Quadrature](#quadrature). The particles sit on element corners, or off
the grid by `(0.31, 0.17, 0.43)hₑ` (`--offgrid`), where a moving particle
generically is.

| | laptop, on corners | laptop, off the grid | Symmetry, on corners | Symmetry, off the grid |
|---|---|---|---|---|
| far elements, points | 31 272, 6.8M | 31 102, 6.7M | | |
| graded elements, points | 5 936, 2.5M | 6 078, 2.7M | | |
| nested elements, points | 16, 2.5M | 44, 1.6M | | |
| one projection | **0.77** | **0.77** | **0.153** | **0.190** |
|   far rule | 0.47 | 0.50 | 0.095 | 0.094 |
|   graded rule | 0.12 | 0.13 | 0.021 | 0.023 |
|   nested rule | 0.18 | 0.14 | 0.036 | 0.068 |
| `wave_rhs!`, whole box | 0.014 | 0.014 | 0.0039 | 0.0039 |
|   its share on the window's nodes | 0.0083 | 0.0081 | 0.0023 | 0.0023 |
| pairing of `ρ`, of `∇ρ` | 0.011, 0.012 | 0.0014, 0.0015 | 0.013, 0.015 | 0.0016, 0.0020 |
| projection and fold of `ρ` | 0.043 | 0.021 | 0.045 | 0.042 |

One evaluation of the source, both particles, is 0.16 µs on the laptop
and 0.40 µs on Symmetry, one thread, against `INSPIRAL.md`'s estimate of
0.3 µs for "roughly ten times the wave equation's work". What it says:

- **The projection is about 70 to 95 times the wave equation's work** on
  the same elements, where the plan's gate is ten. That is the number of
  points: the far rule evaluates the source at 3.4 points per node of its
  elements, the graded rule at 7, and the nested rule at 560 off the
  grid and 2 500 on corners ([Open questions](#open-questions)).
- **The far rule is more than half,** almost all of it the source (0.03 s
  on the laptop with a source that costs nothing). Its `q = P + 3` is
  what the window's transition and the elements far from the particles
  get, where the source is smooth on the scale of the transition. On
  Symmetry it takes 0.094 s where its 6.7M source evaluations, at
  0.40 µs on one thread, would take 0.042 s spread evenly over 64: its
  kernels run each block on the block's owner, and the blocks that meet
  the window's ball are half the box, owned by some of the threads only
  **(open)**.

  **Inconsistent:** [The transfer](#the-transfer) has the far kernels
  range over the ball's blocks only, split evenly over the threads, and
  `HISTORY.md` ("Particles", 2026-11-02) has this item settled in M4;
  here it is **(open)**.
- **The graded rule costs what its source evaluations do,** 0.16 µs a
  point on one thread of the laptop, and scales by 3.9 on four.
- **The nested rule costs about two and a half times its source
  evaluations** on the laptop (0.14 s off the grid, where its 1.6M
  evaluations take about 0.06 s), for its breakpoints and the product
  with the element's basis at every point, on the few dozen elements
  within `hₑ` of a particle. With the particles on corners, the 16
  elements that touch them take 160 000 points each. It is threaded over
  the points of each element's outermost line, handed out one at a time,
  since the element that holds a particle can be a third of its work
  ([Quadrature](#quadrature); `HISTORY.md` has the measurements).
- **The pairing over the support** takes 1.4 to 15 ms for `ρ` and `∇ρ`,
  at 1 to 8 elements whatever the mesh, the most when the support meets
  eight. The `mesh_fold` it replaces, a projection of `ρ` and a fold over
  the 4.1M nodes, takes 21 to 45 ms and grows with the mesh. So the
  pairing stays host-side, over the support's elements, as the plan
  proposed.

### Uniform motion

`bin/symmetry/uniform_motion.sh` on Symmetry, 2026-10-30, jobs 586061,
586064 and 586068 on `cn102`, `cn101` and `cn103`, each a dual AMD EPYC
7543 (Zen 3, 64 cores), Julia 1.13.3, 64 threads pinned. The series' errors
are 586061's and the costs 586064's; 586068 repeated both with the
threaded near pass, the errors to every digit printed and the costs
within 3%. One particle of the first run (`Q² = 0.005`,
`ℓ = 10⁻³`, orders 1–3, the window `R₁ = 1.25`, `R₂ = 2.5`), `P = 3`,
in a periodic box of side `L = 6`, starting `(0.5, 0, 0)` from the
centre, off the element corners, and moving along `y` at `v = 0.2`, or
at rest; RK4 at `cfl = 1/2`. The error is that of `(Φ_r, Π_r)` against
`(1 - W)Φ_C(z + vt)`, the exact remainder, in quadrature-weighted L2 over
a ball, and the force is the remainder's force on the particle.

**Convergence.** At `t = 1/2`, `v = 0.2`, with the least-squares rate:

| `hₑ` | `d/4` | `d/6` | `d/8` | `d/10` | `d/12` | rate |
|---|---|---|---|---|---|---|
| error, ball `R₁` about the centre | 3.25e-6 | 9.18e-7 | 2.60e-7 | 1.40e-7 | 8.16e-8 | 3.43 |
| error, ball `1/2` about the particle | 1.61e-6 | 4.99e-7 | 1.94e-7 | 9.90e-8 | 5.26e-8 | 3.11 |
| error, ball `R₂`, at `t = 1/8` | 7.81e-6 | 8.95e-7 | 4.74e-7 | 2.14e-7 | 5.21e-8 | 4.21 |
| largest force over `t ≤ 1/2` | 2.7e-7 | 2.1e-8 | 3.0e-8 | 9.8e-9 | 2.5e-9 | 3.74 |

against an exact remainder of `1.26·10⁻³` in the `R₂` ball. At rest the
errors agree to two digits and the rates are 3.51, 3.12 and 3.84 over
`d/4 … d/10`, and the force's 3.24. So:

- **The remainder converges at order `P`,** with or without motion, and
  the particle's crossing of element faces, one at `d/12` over the run,
  shows in nothing: the uniformly moving field is exact, the window's
  terms are resolved, and the particle's own field exerts no force.
- **The force is zero to the discretization error,** which falls at
  about order `P` too, irregularly, and is `10⁻⁷` and less: four orders
  of magnitude below the first run's radiation-reaction force, about
  `10⁻⁵`.
- **The particle's state follows its path** to `10⁻¹³`.
- **The `R₂` ball is clean for less than `L/2 - R₂ = 1/2`.** At `t = 1/4`
  its error has stopped falling (`2.2·10⁻⁵` to `7.0·10⁻⁶`, rate 0.97), and
  by `t = 1/2` it grows with resolution (`1.7·10⁻⁴` to `2.8·10⁻⁴`), with
  the L∞ error at the sphere `3·10⁻³`. The faces' error outruns light;
  see the clean time below.

**The clean time.** The same particle at `v = 0.2` to `t = 5`, at `d/4`,
`d/6`, `d/8` and `d/12` (`d/12` to `t = 4.2`, where the job's hour ended),
sampled every `1/16`. When the error in each ball first exceeds three
times its clean level, and the force ten times, against the ball's
distance from the nearest face:

| where | distance | arrives at `d/4`, `d/6`, `d/8`, `d/12` | speed |
|---|---|---|---|
| the `R₂` sphere | 0.5 | 0.25, 0.19, 0.19, 0.19 | 2.0–2.7 |
| the `R₁` sphere | 1.75 | 0.88, 0.81, 0.81, 0.88 | 2.0–2.2 |
| the ball of radius `1/2` about the particle | 1.99 | 0.88, 0.94, 0.94, 0.94 | 2.1–2.3 |
| the particle, its force | 2.49 | 1.19, 1.13, 1.25, 1.19 | 2.0–2.2 |

- **The faces' error travels at about twice the speed of light,** at
  every resolution, so it is a property of the scheme's dispersion and
  not of `hₑ`: the kinks the non-periodic initial data have at the faces
  are under-resolved, and OLDG carries such waves at up to 1.58 times
  the speed of light and the smallest parts of them faster still ([Why
  the error outruns light](#why-the-error-outruns-light)). A
  point at distance `r` from the centre of a box of side `L` is clean
  until about `(L/2 - r)/2`, half the time the speed of light allows.
- **Once there it is the whole error,** `10⁴` times the discretization
  error at `d/12`, and the same at every resolution. From about `t = 2`
  on, it is the net charge's drift: the source carries `∫S = Q/γ`, so in
  the periodic box the mean of `Π_r` falls at `Q/(γV) = 3.2·10⁻⁴` and that
  of `Φ_r` at `1.6·10⁻⁴t²`, which predict `1.25·10⁻³` at `t = 3` and
  `3.0·10⁻³` at `t = 4.9` for the error measured at `1.2·10⁻³` and
  `2.9·10⁻³`, more than the remainder itself.
- **The force after the arrival** is `10⁻⁵` to `3·10⁻⁴`, up to thirty
  times the first run's radiation-reaction force, so no force can be
  measured past the clean time. A uniform drift of `Φ_r` exerts none;
  this is its uneven part, and `vΠ̄_r`.
- **What it sizes.** M4's circle measures the force at `t ≈ 5` at
  `r ≈ 0.5`, which needs `L ≥ 21` in a uniform box; hence
  [Nested boxes](#nested-boxes).

**The cost** at `v = 0.2`, seconds per call, the least of three after a
warm-up, at 64 threads:

| `hₑ` | `d/4` | `d/6` | `d/8` | `d/10` | `d/12` |
|---|---|---|---|---|---|
| nodes | 0.88M | 3.0M | 7.1M | 13.8M | 23.9M |
| `inspiral_rhs!` | 0.042 | 0.069 | 0.117 | 0.200 | 0.311 |
|   `wave_rhs!` | 0.0023 | 0.0034 | 0.0051 | 0.0081 | 0.0148 |
|   `project_source!` | 0.041 | 0.066 | 0.112 | 0.190 | 0.292 |
| `particle_forces` | 0.0036 | 0.0036 | 0.0036 | 0.0036 | 0.0036 |
| RK4 step | 0.17 | 0.29 | 0.48 | 0.82 | 1.28 |

and in bytes per node: the state 16, the wave problem's working arrays
54, the projection's scratch 27, RK4's scratch 80, about 180 in all,
which `INSPIRAL-PLAN.md`'s memory tables use.

- **The source is 20 times the wave equation's work over the whole
  box** of side 6, at every resolution, and over 90% of a step. Over the
  window's elements alone it is about 65 times, and 84 for the binary's
  source ([The transfer's cost](#the-transfers-cost)). A larger box
  dilutes it: in a uniform box of side 24, which M4's circle would need,
  it would be about a third of the wave equation's work.
- **Before the near pass was threaded over its points** (job 586061, on
  the same CPU model), the source took 0.118 s at `d/4` and 0.368 s at
  `d/12`: at `d/4` the element that holds the particle was a third of
  the near work and ran on one thread.

### Nested boxes

The suite's coarse forest on the laptop (Apple M3 Pro, four threads),
not Symmetry, so these are no timings: one particle of `ℓ = 0.01` moving
at `v = 0.2`, the window `R₁ = 1`, `R₂ = 1.75`, `P = 3`, on three nested
cubes with the finest of half-width `w₀ = 2`, which is M3's suite box of
side 4 (`inspiral_tests.jl`), against that uniform periodic box at the
same spacing. L2 errors against the exact remainder in the balls about
the centre, and the force:

| `hₑ` | `t` | box | ball `R₂` | ball `R₁` | force |
|---|---|---|---|---|---|
| 1/2 | 1/8 | uniform, side 4 | 5.23e-4 | 2.57e-4 | 4.29e-6 |
| 1/2 | 1/8 | nested, 3 levels | 5.13e-4 | 2.57e-4 | 4.28e-6 |
| 1/2 | 1/4 | uniform, side 4 | 6.65e-4 | 3.29e-4 | 3.81e-5 |
| 1/2 | 1/4 | nested, 3 levels | 5.89e-4 | 3.29e-4 | 3.81e-5 |
| 1/4 | 1/8 | uniform, side 4 | 1.43e-4 | 5.02e-5 | 1.43e-9 |
| 1/4 | 1/8 | nested, 3 levels | 1.40e-4 | 5.02e-5 | 1.43e-9 |
| 1/4 | 1/4 | uniform, side 4 | 2.02e-4 | 3.13e-5 | 1.45e-7 |
| 1/4 | 1/4 | nested, 3 levels | 9.47e-5 | 3.14e-5 | 1.45e-7 |

- **Inside M3's clean ball the two agree,** in `R₁` and in the force to
  the digits shown, as they must before anything from the faces arrives.
- **In the `R₂` ball the nested boxes are cleaner** once the uniform
  box's faces' error has arrived there, from `t ≈ (2 - 1.75)/2 = 1/8`
  on: at `hₑ = 1/4` and `t = 1/4` the uniform box's error has stopped
  falling with `hₑ` and is twice the nested one's, which falls by 6.2
  from `hₑ = 1/2`. The coarse-fine face at `w₀ = 2` sends back less than
  the periodic face there.
- **Two levels give the same** to four digits or better as three at
  these times, so nothing from the second coarse-fine face, at 4, has
  arrived.

**On Symmetry.** `bin/symmetry/nested_motion.sh` and
`nested_waves.sh`, 2026-11-01, jobs 587559 and 587560 on `cn096` and
`cn098`, each a dual AMD EPYC 7543 (Zen 3, 64 cores), Julia 1.13.3, 64
threads pinned.

**Uniform motion on four levels** about M3's box: the finest cube of
half-width `w₀ = 3` is M3's periodic box of side 6, inside cubes of
half-width 6 and 12 in a periodic box of side 48; M3's particle, window
and settings, at `v = 0.2`. At `t = 1/2`, against M3's uniform box
([Uniform motion](#uniform-motion)):

| `hₑ` | `d/4` | `d/8` | `d/12` |
|---|---|---|---|
| error, ball `R₁` about the centre | 3.25e-6 | 2.60e-7 | 8.16e-8 |
| M3 | 3.25e-6 | 2.60e-7 | 8.16e-8 |
| error, ball `1/2` about the particle | 1.60e-6 | 1.94e-7 | 5.26e-8 |
| M3 | 1.61e-6 | 1.94e-7 | 5.26e-8 |
| error, ball `R₂`, at `t = 1/8` | 7.29e-6 | 4.26e-7 | 4.87e-8 |
| M3 | 7.81e-6 | 4.74e-7 | 5.21e-8 |
| largest force over `t ≤ 1/2` | 2.7e-7 | 3.0e-8 | 2.5e-9 |
| M3 | 2.7e-7 | 3.0e-8 | 2.5e-9 |

- **The same numbers,** except in the `R₂` ball at `t = 1/8`, where M3's
  are 7–10% higher: M3's faces' error, which reaches the `R₂` sphere at
  `t ≈ 0.19`, has begun to arrive.
- **The clean time,** at `d/8` to `t ≈ 15`, sampled every `1/16`. The
  error in the `R₂` ball stays at `2.8–5.0·10⁻⁷`, and in the `R₁` ball at
  `3.1–7.8·10⁻⁷`, until `t = 6.1`. The force stays at or below
  `1.3·10⁻⁷` to `t = 4.9`, then rises, `1.6·10⁻⁷` at 5.0, `9·10⁻⁷` at 5.56,
  `4·10⁻⁶` at 5.63, `10⁻⁴` at 6.1. The error grows outward from the
  particle: first the force, then the ball about the particle from 5.9,
  then the `R₁` and `R₂` balls from 6.1. That is the particle reaching
  the fixed window's `R₁` sphere, which it does at `t = 5.73`, not
  anything from the faces. After it the error is the window's: the force
  `10⁻²` to `3·10⁻²` over `t = 7` to 10, the L∞ error at the particle up
  to 1.5, the error in the `R₁` ball `1.4·10⁻³`, more than the remainder.
  The particle reaches the finest cube's face at `t = 15`, where the
  transfer refuses the forest and the run stopped (by design, but the
  runs on 5 to 7 levels did not run after it). A particle at rest is the
  way to see the faces past `t = 5.7`, below.

**At rest,** the clean time: jobs 587798 and 587799, 2026-11-02, on
`cn103` and `cn106`, dual AMD EPYC 7543 like the first two. The same
particle at `v = 0` at `d/8` to `t = 20`, sampled every `1/16`, on four
levels (outer box of side 48, `2.57·10⁷` nodes) and five (side 96,
`3.19·10⁷` nodes):

| | clean level, both, `t ≤ 14` | five levels, `t ≤ 20` | four levels departs from five by 5% at | four levels at `t = 20` |
|---|---|---|---|---|
| `Φ_r` alone, ball `R₂` | `0.8–2.2·10⁻⁸` | as before | `t = 14.5` | `8.2·10⁻⁷` |
| error, ball `R₂` | `2.8–5.0·10⁻⁷` | as before | `t = 15.1` | `3.5·10⁻⁶` |
| L∞ error, ball `R₂` | `0.4–2.0·10⁻⁵` | as before | `t = 15.9` | `2.2·10⁻⁵` |
| error, ball `R₁` | `2.0–7.8·10⁻⁷` | as before | `t = 16.3` | `4.2·10⁻⁶` |
| error, ball `1/2` about the particle | `1.1·10⁻⁷–1.4·10⁻⁶` | as before | `t = 16.8` | `5.3·10⁻⁶` |
| force | `≤ 2.7·10⁻⁷` | as before | `t = 16.1` | up to `6.4·10⁻⁷` |

- **Nothing comes back from the coarse-fine faces,** at 3, 6 and 12
  (and 24 on five levels): the two runs share them and agree to every
  digit printed until `t ≈ 14`, and the five-level run stays at its
  clean level, without a trend, to the end.
- **The four-level run's outer faces,** at 24, arrive first in `Φ_r`
  alone, at the `R₂` sphere at `t ≈ 14`, then in the `R₁` ball and at
  the particle, about 2 later. Against `(L/2 - r)/2 = 10.75` at the `R₂`
  sphere in M3's uniform box, the error crosses the coarse levels at
  about `21.5/14 ≈ 1.5` times the speed of light. By `t = 20` the error
  of `Φ_r` alone has grown fifty-fold, the force not even threefold: a
  near-uniform drift, which exerts none.
- **The net charge's drift** is not measured apart from this: in M3's
  box it shows from `t ≈ 0.19`, here only with the outer faces' error.
- **The cost** at rest equals that in motion: on four levels a step
  takes 1.12 s, `inspiral_rhs!` 0.272 s of which the source 0.255 s; on
  five 1.21 s, 0.291 s and 0.268 s, the wave equation 0.023 s against
  0.018 s.

**The cost** of the same runs, seconds per call, the least of three
after a warm-up, at 64 threads, against M3's uniform box of the finest
cube:

| `hₑ` | `d/4` | `d/8` | `d/12` |
|---|---|---|---|
| nodes, four levels | 3.21M | 25.7M | 86.6M |
| nodes, M3 | 0.88M | 7.1M | 23.9M |
| `inspiral_rhs!` | 0.050 | 0.270 | 0.890 |
|   `wave_rhs!` | 0.0040 | 0.0174 | 0.0954 |
|   `project_source!` | 0.046 | 0.252 | 0.793 |
| `particle_forces` | 0.0037 | 0.0037 | 0.0052 |
| RK4 step | 0.21 | 1.11 | 3.66 |
| RK4 step, M3 | 0.17 | 0.48 | 1.28 |

- **Each coarser level is 7/8 of the finest one's nodes,** the shell
  between two cubes, so four levels are 3.6 times M3's box.
- **The source costs 2.2 to 2.7 times M3's,** though it integrates the
  same elements: about 8 ns per node of the coarse levels, from its far
  kernels' range over every block and the plan's pass over every block
  on every call. It is still most of the step.
- **The wave equation costs 3.4 times M3's at `d/8`** for 3.6 times the
  nodes, **and 6.4 times at `d/12`.**
- **Bytes per node** are M3's: the state 16, the wave problem 54–62, the
  projection's scratch 27, RK4's 80.

**Outgoing waves through the levels,** the field alone:
`[g(r - t) - g(r + t)]/r`, `g(s) = exp(-(s/σ)²)cos(2πs/λ)`,
`σ = λ/2`, about the centre of nested cubes with the finest of
half-width `w₀ = 4` at `hₑ = 1/8`, 64 elements across every level (the
layout chosen for M4 to M7), on four levels (outer box of
side 64, `6.1·10⁷` nodes) and five (side 128, `7.5·10⁷` nodes), each to
`t = 2^levels·w₀`, sampled every `1/2`. The element width is `1/8` in the
cube of half-width 4, `1/4` to 8, `1/2` to 16, 1 to 32 and 2 to 64. The
L∞ error in the cube's inscribed ball of radius 4, against the exact
solution's largest value there while the pulse passes:

| `λ` | levels | while the pulse passes, `t ≤ 10` | after, `t = 12–24` | from the face at 16, `t ≈ 28–40` | from the face at 32, `t ≈ 60–68` |
|---|---|---|---|---|---|
| 4 | 4, 5 | `3–11·10⁻⁵` of 5.9 | `≤ 1.5·10⁻⁴` | `10⁻³` to `9.5·10⁻³` | (images) |
| 16 | 5 | `1–4·10⁻⁶` of 0.61 | `1.1–2.6·10⁻⁶` | `1.4–2.0·10⁻⁶` | `1.0–1.5·10⁻⁵` |
| 16 | 4 | as five | as five | from `t ≈ 38`, the outer faces | (images) |

- **Four and five levels agree to every digit printed until the outer
  faces at 32 come in,** at `λ = 4` until `t ≈ 40`, so what comes back
  before is the inner faces'.
- **`λ = 4`.** The face at 8, whose coarse side has 8 elements per
  wavelength, sends back about `1.5·10⁻⁴` from `t ≈ 14` against the
  pulse's `0.19` there, `8·10⁻⁴`. The face at 16, with 4 elements per
  wavelength on its coarse side, sends back up to `9.5·10⁻³` at the
  centre at `t ≈ 34` against the pulse's `0.09` there: a tenth, where
  the six faces' reflections meet.
- **`λ = 16`.** The faces at 8 and 16 send back nothing above the
  discretization error while the pulse passed, about `2·10⁻⁶`. The face
  at 32, with 8 elements per wavelength on its coarse side, sends back
  `1.5·10⁻⁵` at `t ≈ 68` against the pulse's about `3·10⁻²` there,
  `5·10⁻⁴`.
- **The periodic images** come in when the outer faces are reached: the
  exact solution is not periodic, so from then on the error is theirs.
- **The energy** is constant to `2·10⁻¹⁰` relative in all four runs.
- **The cost:** about 0.28 s a step on four levels and 0.34 s on five,
  the field alone, measurements included.


### The radiative sphere

`INSPIRAL-PLAN.md`'s M8a: `bin/sphere_waves.jl` through
`bin/symmetry/sphere_waves.sh` on Symmetry, 2026-11-09, Julia 1.13.3, 64
threads pinned, one EPYC 7543 node per job: 594027 (`cn107`, the three
runs at `R₁ = 25`), 594028, 594029 and 594030 (`cn093`, `cn094`, `cn095`,
one run at `R₁ = 50` each). The field alone: the outgoing pulse of
[Nested boxes](#nested-boxes-1) above, `σ = λ/2`, on the uniform
seven-patch ball at `P = 3`, `E = 4`, RK4 at `cfl = 1/2`, truncation on,
Sommerfeld's condition (`RadiativeBoundary(; κ = 1, inverse_r = true)`)
on the sphere, to `t = 2R₁ + 3σ`, sampled every 1. The dipole is the
pulse's `∂_z`, centred, a pure `ℓ = 1` wave about the sphere. Two balls
of the same spacings: the cube's `hₑ = 1/2`, along the sphere at a
shell face's centre `2R₁/(nE) = 1.56`, radially about 1.4 and 1.7:

| `R₁` | `Lc` | roots `(n, m)` | nodes | in the cube | in the shells | steps at `λ = 16` |
|---|---|---|---|---|---|---|
| 25 | 8 | (8, 3) | `6.8·10⁶` | `2.1·10⁶` | `4.7·10⁶` | 9024 |
| 50 | 16 | (16, 5) | `4.8·10⁷` | `1.7·10⁷` | `3.1·10⁷` | 14693 |

The ball of `R₁ = 50` is the plan's: its cube is the half-width-16 level
of M3b's layout for M4 to M7, and its shells take the place of that
layout's two outer levels, `3.1·10⁷` nodes against their `2.9·10⁷`.

The L∞ error in the ball of radius 4 about the centre, against the
exact solution's largest value there (the pulse); "before" is from
`t = 8` until what the sphere sends back can arrive, `2R₁ − 3σ`, and
"from the sphere" the largest value after, at about `2R₁`. The energy
left is the discrete energy with the boundary's term at the end, over
the initial:

| `λ` | `ℓ` | `R₁` | pulse | before | from the sphere | of the pulse | energy left |
|---|---|---|---|---|---|---|---|
| 16 | 0 | 25 | 0.69 | `1.2·10⁻⁴` | `3.4·10⁻⁴` at `t ≈ 41` | `4.9·10⁻⁴` | `2.2·10⁻⁸` |
| 16 | 0 | 50 | 0.69 | `2.0·10⁻⁵` | `1.1·10⁻⁴` at `t ≈ 100` | `1.6·10⁻⁴` | `2.6·10⁻⁸` |
| 16 | 1 | 25 | 0.134 | `2.6·10⁻⁵` | `5.2·10⁻⁴` at `t ≈ 47` | `3.8·10⁻³` | `1.0·10⁻⁵` |
| 16 | 1 | 50 | 0.134 | `4.2·10⁻⁶` | `1.4·10⁻⁴` at `t ≈ 97` | `1.0·10⁻³` | `1.1·10⁻⁶` |
| 4 | 0 | 25 | 5.96 | 0.14 | 0.56 at `t ≈ 51` | `9.4·10⁻²` | `5.6·10⁻²` |
| 4 | 0 | 50 | 5.96 | 0.32 | 0.80 at `t ≈ 100` | 0.13 | 0.18 |

- **The dipole's reflection is Sommerfeld's,** and falls like `1/R₁²`:
  3.8 times from `R₁ = 25` to 50, against `O(ℓ(ℓ+1)/(kR₁)²)`, which
  is `2·10⁻²` and `5·10⁻³` there.
- **The monopole comes back too,** at `1.6·10⁻⁴` of the pulse at
  `R₁ = 50`, though the condition is exact for it: that is the shells'
  and the sphere's discretization, at about 10 elements per wavelength
  along the sphere.
- **"Before" is the cube–shell faces',** not the cube's: it is six times
  smaller at `R₁ = 50`, whose faces are at 16, than at `R₁ = 25`, whose
  faces are at 8, at the same `hₑ`. The faces at 16 send back up to
  `2·10⁻⁵` from `t ≈ 24`; the nested boxes' face at 16, at most
  `2·10⁻⁶`.
- **Against the nested boxes at `λ = 16`:** their face at 32 sends back
  `1.5·10⁻⁵` at the centre at `t ≈ 68`, the ball of `R₁ = 50`
  `1.1·10⁻⁴` (monopole) and `1.4·10⁻⁴` (dipole) at `t ≈ 100`: about
  eight times as much, a third later.
- **At `λ = 4` the shells trap the wave.** With about 1.5 elements
  radially, three per wavelength, the cube–shell faces send back
  2–6·10⁻² to the centre from `t ≈ 24` (the nested boxes' face at 16 at
  most `9.5·10⁻³`), the error there grows to 0.8 by `t ≈ 100`,
  and 18 % of the energy is still in the ball at the end, falling a
  few per cent per ten units of time.
- **The cost:** 0.37 s a step at `R₁ = 25` and 2.35–2.52 s at `R₁ = 50`,
  measurements every 1 included, about 50 ns per node and step; on the
  laptop a measurement costs about eleven steps, so the step alone is
  about 45 ns. The nested boxes take 4.5 ns per node, measurements
  included: the ball costs ten times as much per node. **Memory** is 28
  GB at `R₁ = 50`, 590 bytes per node, against the nested boxes' 180.
- **The setup was serial,** 15 minutes at `R₁ = 25` and 1¾ hours at
  `R₁ = 50`, nearly all of it `element_truncation`: per element, `√g` at
  its nodes in 512-bit `BigFloat`, its Gram matrix and its Cholesky
  factor, one block after another. M8b builds it by block on all threads
  and only for the shells, and then in `Float64x2`
  ([Precision](#precision)), after these runs.

**A difference against exact Dirichlet data does not isolate the
sphere's reflection.** A second problem on the same forest and tables,
with the exact pulse as Dirichlet data on the sphere, stepped alongside
the radiative one (`R₁ = 12`, `Lc = 4`, roots `(4, 2)`, `E = 4`,
`λ = 8`, on the laptop): the two agree to `10⁻¹⁴`–`10⁻⁴` until the pulse
reaches the sphere, and then the Dirichlet run's own error grows to
`1.6·10⁻²` at the centre while the radiative run's stays at `10⁻³`. The
Dirichlet sphere reflects the outgoing discretization error whole, and
that is the larger reflection of the two.

### Particles in the ball

`INSPIRAL-PLAN.md`'s M8c, first runs on the laptop (Apple M3 Pro, four
threads, 2026-11-12, with the cube's map written as the frame's,
`cube_position`), the drivers' small layouts with and without `--ball`
(`bin/ball.jl`), the first run's particle and window, `P = 3`. The
boxes are the cube's own levels in a periodic box of the cube's size:

| run | box | `dt` | at `t` | error | force | mean of `Π_r` in the `R₂` ball |
|---|---|---|---|---|---|---|
| uniform motion, `v = 0.2`, three levels, `w0 = 3`, `hₑ = 1/4` | boxes, side 24 | 1/128 | 1/16 | `err_R2` 5.815319640257994e-6 | 2.192313477147e-9 | 3.161794337080e-8 |
| | ball, `R1 = 36 = 3Lc`, `hshell = 2` | 1/128 | 1/16 | 5.815319640258713e-6 | 2.192313477146e-9 | 3.161794338399e-8 |
| the same, two levels | boxes, side 12 | 1/128 | 1/16 | 5.815319640257875e-6 | 2.192313477148e-9 | 3.161794337650e-8 |
| | ball, `R1 = 12 = 2Lc` | 1/240 | 1/16 | 5.815101035426923e-6 | 2.192179590843e-9 | 3.161869412690e-8 |
| hyperbolic motion, `g = 0.1`, three levels, `w0 = 4`, `hₑ = 1/2` | boxes, side 64 | 1/64 | 1/4 | `err_R1` 3.873512547230e-5 | `Fa` 9.58252193e-7 | |
| | ball, `R1 = 48 = 3Lc`, `hshell = 4` | 1/64 | 1/4 | 3.873512547230e-5 | 9.58252189e-7 | |

- **On the boxes' step the ball gives their numbers:** at `t = 0` the
  remainder's norm in the `R₂` ball is the boxes' bit for bit, and after
  eight steps the error agrees to twelve digits, the force to thirteen
  and the mean of `Π_r` to nine, the rounding of the two right-hand
  sides, the cube's metric terms against the flat box's. Hyperbolic
  motion's force agrees to eight digits.
- **At `R1 = 2Lc` the shells set the step,** 0.53 of the boxes', and the
  numbers differ by the time step's error, `3·10⁻⁵` relative.
- **Which nodes lie on a ball's sphere matters.** With the cube's map
  computed as `Lc(2ξ/n − 1)`, which rounds `2ξ/n` for `n = 12`, the
  nodes at exactly `R₁ = 1.25` or `R₂ = 2.5` from the centre, such as
  `(1.5, 2, 0)`, fell in or out of the ball by an ulp: the remainder's
  norm at `t = 0` differed by `4·10⁻⁶`, `err_R1` by 0.6% and the mean of
  `Π_r` by 2%, none of it the field's. `cube_position` places them
  exactly, as the boxes do.
- **M3b's runs are no reference:** they predate M4's averaging and M5's
  lab slice, and their remainder differs from today's at `t = 0`
  already. `ball_motion.sh` runs the boxes beside the ball.

**On Symmetry** (Julia 1.13.3, 64 threads, 2026-11-12;
`bin/symmetry/ball_motion.sh` and `prescribed.sh`). These are M3b's series
and the particle at rest, three levels in the cube at `w0 = 3`
(`Lc = 12`), shells of `hshell` twice the cube's root element width. The
boxes are the same three levels in a periodic box of side 24, run in the
same job. The series, job 596453 on `cn086`, an EPYC 7532, runs
`v = 0.2` to `t = 0.5`:

| `hₑ` | nodes, boxes / ball | `err_R2`, boxes | ball | force, boxes | ball | mean of `Π_r`, boxes | ball | step, boxes | ball |
|---|---|---|---|---|---|---|---|---|---|
| `d/4` | 2.4 M / 5.1 M | 6.846580496401e-6 | 6.846580496402e-6 | 1.912644046392e-7 | 1.912644046391e-7 | -5.21326005e-8 | -5.21326004e-8 | 0.43 s | 0.58 s |
| `d/8` | 19.5 M / 40.7 M | 2.818224297903e-7 | 2.818224297901e-7 | 3.171513929721e-8 | 3.171513929721e-8 | -1.0009973e-9 | -1.0009978e-9 | 1.62 s | 2.24 s |
| `d/12` | 65.7 M / 137 M | 6.51261e-8 | 6.51268e-8 | 3.818065731e-9 | 3.818065731e-9 | -1.44e-10 | -1.24e-10 | 4.34 s | 7.94 s |

At rest at `d/8`, to `t = 60`: job 596454 on `cn112`, an EPYC 8534P, ran
the ball at `R1 = 36` (`hshell = 1`, 21 M of its 41 M nodes in the
shells) and the boxes; job 596455 on `cn109`, an EPYC 7543, ran the ball
at `R1 = 50` (`hshell = 0.95`, 35 M of 55 M):

| `t` | `err_R2`, boxes | `R1 = 36` | `R1 = 50` | force, boxes | `R1 = 36` | `R1 = 50` | mean of `Π_r`, boxes | `R1 = 36` | `R1 = 50` |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 2.643436662e-7 | 2.643436662e-7 | 2.643436662e-7 | 5.15688428e-8 | 5.15688426e-8 | 5.15688426e-8 | 8.5e-14 | 8.4e-14 | 8.4e-14 |
| 4.5 | 3.0285593e-7 | 3.0285586e-7 | 3.0285586e-7 | 1.45988511e-7 | 1.45988511e-7 | 1.45988511e-7 | 7.005e-10 | 7.002e-10 | 7.002e-10 |
| 6 | 3.41e-7 | 3.30e-7 | 3.30e-7 | 9.6236e-8 | 9.6235e-8 | 9.6235e-8 | -1.8e-9 | 5.9e-10 | 5.9e-10 |
| 10 | 2.2e-5 | 3.31e-7 | 3.31e-7 | 7.3e-8 | 6.01e-8 | 6.01e-8 | -6.2e-6 | 3.1e-10 | 3.1e-10 |
| 30 | 1.6e-3 | 2.44e-7 | 2.44e-7 | 8.3e-7 | 2.39e-8 | 2.38e-8 | -1.4e-4 | -5.8e-11 | -4.5e-11 |
| 60 | 6.3e-3 | 2.12e-7 | 2.11e-7 | 6.4e-7 | 1.02e-8 | 1.10e-8 | -3.1e-4 | 1.1e-10 | 1.1e-10 |

The step took 1.33 s on the boxes and 1.91 s on the ball at `R1 = 36`,
both on `cn112`, and 2.30 s at `R1 = 50` on `cn109`. The runs took about
5.7, 8.4 and 10 hours.

M5's circle at `v = 0.2`, `d/8`, order 3, from the retarded field to
`t = 8`, ran in the plan's ball. That is the ball with M4's three
finest levels in the cube (`w0 = 4`, `Lc = 16`) and `R1 = 50`
(`hshell = 0.94`, 57 M of 103 M nodes in the shells). Job 596456 on
`cn104`, an EPYC 7543, against M5's job 593531 on M4's five nested levels
(75 M nodes, `cn103`, the same CPU):

| | `F_t/F_RR` | `F_r/F_RR` | `F_n/F_RR` | sd of `F_t` | sd of `F_r` | `err_R1` at `t = 8` | `Φ` at `t = 8` | step |
|---|---|---|---|---|---|---|---|---|
| boxes, M5 | 1.04149 | -0.00012 | 0.00002 | 0.00628 | 0.01318 | 4.416182160e-7 | 1.3145584e-8 | 2.25 s |
| ball | 1.04149 | -0.00012 | 0.00002 | 0.00628 | 0.01318 | 4.416182160e-7 | 1.3145584e-8 | 3.12 s |

- **The ball gives the boxes' numbers inside their clean time.** In the
  series at `d/4` and `d/8` the error agrees to twelve digits, the force
  to eleven, and the mean of `Π_r` to `5·10⁻¹⁶` absolute, the rounding of
  a sum that cancels. At rest, over more steps, the error agrees to ten
  digits and the force to eight up to `t = 3`. On the circle every step's force is M5's to `1.3·10⁻⁸ F_RR`,
  from `t = 0` on, and the means, scatters and the field's error are
  M5's to the digits printed. The differences are the rounding of the
  boxes' positions about `(64, 64, 64)`: their particle's position
  error is `2·10⁻¹³` against the ball's `6·10⁻¹⁵` about the origin.
- **At `d/12` the norms agree to four digits and the force to eleven.**
  The step `2Lc/n = 2/3` is not dyadic, so the box's positions,
  from TreeAMR's `block_origin` and spacing, and the cube's,
  `(2Lc/n)ξ − Lc`, round differently. The nodes on the norms' spheres then
  fall in or out by an ulp, as `Lc(2ξ/n − 1)` made them do at `d/4`. The
  force, which reads no sphere, is the boxes'.
- **The boxes' clean time ends at `t ≈ 4`.** The ball's error leaves the
  boxes' at the ninth digit at `t = 4` and the seventh at 4.5, before the
  `(L/2 − R₂)/2 = 4.75` of [Uniform motion](#uniform-motion). By `t = 8`
  the boxes' error is 30 times the ball's, and by `t = 60` it is 30 000
  times. Their mean of `Π_r` drifts to `−3·10⁻⁴` by `t = 60`, at the net
  charge's `Q/V`.
- **In the ball the particle at rest stays clean to `t = 60`,** but for
  the sphere's return (below). The error in the `R₂` ball stays at
  `2`–`3·10⁻⁷`, falling slowly. The
  force falls from `10⁻⁷` to `10⁻⁸`. The mean of `Π_r` stays below
  `10⁻⁹`, with no drift.
- **The sphere's return comes at about half the light-crossing time.**
  `R1 = 36` and 50 agree to rounding up to `t ≈ 5`. Their difference
  then grows slowly, through the cube–shell faces and the shells (of
  width 1 and 0.95), to `10⁻⁹` in the error by `t = 30`, 1% of it. Then
  each run's error rises for a few time units: at `R1 = 36` from
  `2.6·10⁻⁷` to `3.5·10⁻⁷` over `t = 34`–38, and at `R1 = 50` by about
  `3·10⁻⁸` over `t = 48`–51. The force rises by `4·10⁻⁸` and
  `2·10⁻⁸`. These times are `(2R1 − R₂)/2 = 34.75` and 48.75. The
  sphere sends back the remainder's under-resolved error, which crosses
  the shells at about twice the speed of light, as it crosses the
  boxes' faces ([Uniform motion](#uniform-motion)). So the sphere bounds
  a run's clean time at `(2R1 − R₂)/2`, not at `2R1 − R₂`. The return
  falls faster than `1/R1`, 3 times smaller for 1.4 times the radius,
  and at `R1 = 72` it is below the error's scatter (below).
- **Pushing the sphere out costs `R1`, not `R1³`.** The shells keep the
  cube's angular resolution, `48 × 48` elements a face at `d/8`, at
  every radius, so each radial root of four elements adds the same
  `3.5·10⁶` nodes: 21 M at `R1 = 36` (`m = 6`), 35 M at 50 (`m = 10`),
  about `0.9·10⁶` per unit radius. The step stays the finest cube's. A
  box of side `2R1` at the cube's root element width of 1/2 would have
  `4096 R1³` nodes, `5·10⁸` at `R1 = 50`. Nested boxes cost `log R1`,
  but coarsen radially with each level and cannot carry the radiation
  out at a fixed wavelength.
- **The ball costs 1.4 to 1.8 times the boxes per step at the same
  finest levels,** having twice their nodes. Its field kernels are the
  full geometry's, at 2 to 3 times the boxes' cost per node. The source, which is most of the step, does not change. On
  the circle the ball's step is 1.4 times the five-level boxes'.

**What the transitions send back, on an H200** (`bin/symmetry/gpu_scans.sh`,
2026-11-13, Julia 1.13.3, one H200 of `cn111` or `cn113` per job, in
`Float64`; job 597907 ran the device tests first, all 79 passing). What
matters for the ball is what its transitions, the cube's coarse-fine faces
and the cube–shell faces, send back before the sphere's return, and what
resolution keeps it small. The shells keep the cube's angular resolution
at every radius, so that only their radial width is free.

*The pulse* (job 597908): `bin/nested_ball.jl`'s outgoing pulse from the
origin, `σ = λ/2`, three nested cubes at `w0 = 4`, `hₑ = 1/4` (root
elements 1 wide, `Lc = 16`), shells to `R1 = 64`, `dt = 1/128`, to
`t = 60`, before the sphere's return. The shells are uniform, of radial
width 1, 2 or 4 (1:1, 2:1 and 4:1 against the cube's root at the face),
or graded from 1 at the cube to about 4 at the sphere (`--hface=1
--hshell=4`, 24 radial elements). The table gives the RMS error of `u`
and `v` in the balls of radius 16 and 4 about the origin, the largest
over `t = 36` to 60, after the pulse has left them, each divided by the
exact pulse's own largest RMS in that ball (0.043 to 0.056 in the ball
of 16, 0.31 to 0.40 in the ball of 4). "Per `λ`" is the shells' radial
elements per wavelength, from the cube to the sphere where graded:

| `λ` | shells | jump at the face | per `λ` | ball of 16 | ball of 4 |
|---|---|---|---|---|---|
| 16 | 1 | 1:1 | 16 | 9.8e-6 | 9.1e-6 |
| 8 | 1 | 1:1 | 8 | 4.3e-5 | 2.5e-5 |
| 16 | 2 | 2:1 | 8 | 6.5e-5 | 3.5e-5 |
| 4 | 1 | 1:1 | 4 | 1.7e-2 | 3.6e-3 |
| 8 | 2 | 2:1 | 4 | 1.9e-2 | 5.1e-3 |
| 16 | 4 | 4:1 | 4 | 1.1e-2 | 3.8e-3 |
| 4 | 2 | 2:1 | 2 | 0.23 | 3.9e-2 |
| 8 | 4 | 4:1 | 2 | 0.20 | 3.6e-2 |
| 4 | 4 | 4:1 | 1 | 0.23 | 3.9e-2 |
| 16 | 1 → 4 | 1:1 | 16 → 4 | 1.4e-5 | 1.2e-5 |
| 8 | 1 → 4 | 1:1 | 8 → 2 | 2.2e-2 | 2.2e-3 |
| 4 | 1 → 4 | 1:1 | 4 → 1 | 0.25 | 4.6e-2 |

- **What comes back is set by the shells' radial elements per
  wavelength, not by the jump at the cube's face.** At equal resolution
  the jump changes it by less than twice: at 8 per wavelength `4·10⁻⁵`
  at 1:1 and `7·10⁻⁵` at 2:1, at 4 per wavelength `1`–`2·10⁻²` at 1:1,
  2:1 and 4:1 alike. Between 4 and 8 per wavelength it falls about 300
  times, and at 16 it is the cube's own error, `10⁻⁵`. M8b's runs ("What
  the cube–shell face sends back" under [The seven-patch
  ball](#the-seven-patch-ball-1)) varied the jump and the resolution
  together.
- **An under-resolved shell keeps sending back** while the pulse crosses
  it, not one reflected pulse: at 2 or 4 per wavelength the error in the
  ball of 16 stays at its level from `t ≈ 30` to 60.
- **Graded shells hold until what their coarse part sends back
  arrives.** At `λ = 16` the graded shells are as good as uniform ones
  of width 1 to `t = 60`, since they reach 4 per wavelength only near the
  sphere; at `λ = 8` they fall to 4 per wavelength at `r ≈ 33`, and the
  error rises from `t ≈ 35`, to `2·10⁻²` by `t = 60` and still growing.
- **In the cube the same holds.** The cube's 2:1 faces at 16 and 32
  per wavelength on their coarse side send back `6·10⁻⁵` of the pulse in
  the ball of 4; at `λ = 4` the cube's root has 4 per wavelength, and
  the error there is 1% by `t = 20`, before the pulse reaches the shells.
- **So the shells need about 8 radial elements per wavelength of the
  shortest wave the run must carry out, all the way to the sphere,** and
  16 to send back no more than the cube's own error. With the angular
  resolution fixed, pushing the sphere out at that width costs `R1`.
- **The cost:** 3.9 ns per node per RK4 step on the H200, the step in
  proportion to the nodes: 0.095 s on 24.6 M nodes (18.9 M in the
  shells of width 1), 0.039 s on 10.5 M (width 4). A run to `t = 60`,
  7680 steps, took 8 to 17 minutes, the build 60 to 110 s of it.

*The circle* (jobs 597909 to 597911): M5's circle at `v = 0.2` (`Ω = 0.4`,
the radiation's `λ = 2π/Ω = 15.7`), `d/8`, order 3, from the retarded
field inside `rx1 = 48`, blended into the particle field by `rx2 = 54`, in
the plan's cube (three levels, `w0 = 4`, `Lc = 16`, root elements 1/2
wide) with shells to `R1 = 60`, to `t = 40`, `dt = 1/256`. The force's
means over windows of the steps, each divided by `F_RR` (the script's
`rr`), and the error against the retarded field in the ball of radius 8
about the centre, outside the hole about the particle, where the
remainder's own RMS is `7.4·10⁻⁴`:

| shells | jump | per `λ` | nodes, shells | step | `F_t/F_RR`, `t = 2`–8 | 16–24 | 24–28 | error at `t = 8` | 24 | front at 8 | error at 40 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.83 | 3.7:1 | 8.6 | 84 M, 38 M | 0.57 s | 1.04154 | 1.04197 | 1.04165 | 6.2e-8 | 3.7e-7 | `t ≈ 25` | 4.0e-3 |
| 1 | 2:1 | 16 | 115 M, 69 M | 0.67 s | 1.04154 | 1.04160 | 1.04177 | 6.1e-8 | 6.4e-8 | 26.5 | 2.3e-3 |
| 0.5 | 1:1 | 31 | 185 M, 138 M | 1.01 s | 1.04154 | 1.04160 | 1.04178 | 6.1e-8 | 6.2e-8 | 27 | 1.7e-3 |

- **The circle's radiation comes back from the shells of width 1.83, and
  not from those of 1 and 0.5.** The retarded data hold the radiation
  out to `rx1` from the start, so what the cube–shell faces send back
  reaches the ball of 8 from `t ≈ 8`. With shells at 8.6 per
  wavelength the error there grows to six times its earlier level by `t = 24`, and the force
  over `t = 16` to 24 moves by `4·10⁻⁴ F_RR`; at 16 and 31 per
  wavelength the two runs agree to 2% in the error and `10⁻⁵ F_RR` in
  the force, to `t = 28`. The radial force stays below `2·10⁻⁴ F_RR` in
  every window to `t = 28` at width 1 and 0.5, `7·10⁻⁴` at 1.83. The runs
  took 3.1, 3.5 and 5.3 hours, 10 240 steps.
- **Then the initial data's far part arrives, faster than light.** Beyond
  `rx2` the data are the particle field `Ψ̂` of order 3, whose near-field
  terms grow like `r²`: at `t = 0` and `r = 48`, `Ψ̂` is up to
  `1.4·10⁻²` where the retarded field is `1.2`–`1.4·10⁻⁴` and `Ψ̂` of
  order 0 `1.2·10⁻⁴`, and its rate up to `1.4·10⁻²` against `10⁻⁵`.
  What these data send in rises in the ball of 8 from `t ≈ 25` to 27,
  where a signal from
  `rx1` at the speed of light would arrive at 40, then in the ball of 4
  about four time units later and in `R₁` later again: about the speed
  of light inside the cube, about 1.7 to 1.9 times it through the
  shells, nearly whatever their radial width. By `t = 40` it is two to
  five times the remainder there, and the force scatters by up to
  `15 F_RR` from step to step. On the laptop (`hₑ = 1/2`, `R1 = 40`,
  shells of width 2) moving the blend from 24 to 28 delays it by 2, not
  4, and the errors in
  balls of radius 24 down to 4 time it at about twice the speed of light
  through the shells and the cube's root of width 2, and at about the
  speed of light on the level of width 1 inside.
  Its speed is that of the under-resolved part of these data and of the
  dispersive tail ahead of it ([Why the error outruns
  light](#why-the-error-outruns-light)); the cure is data that are the
  field far out ([Particles in the ball](#particles-in-the-ball)), with
  which the circle runs clean to `t = 90` (*far data that are the
  field*, below).

*The particle at rest at a third sphere* (job 597912): the runs at rest
above at `R1 = 72` (`m = 15`, 72.5 M nodes, 53.1 M in the shells), to
`t = 80`. At `t = 3` its error is the CPU runs' to eleven digits, and it
is the run at `R1 = 50`'s to three up to `t ≈ 45`. From `t = 45`
to 80 the error stays at `1.8`–`2.1·10⁻⁷` and the force at
`0.4`–`6·10⁻⁸`, the same scatter as before; at
`(2R1 − R₂)/2 = 70.75` nothing rises above the error's scatter of about
`10⁻⁸`. The sphere's return in the error is about `10⁻⁷` at `R1 = 36`,
`3·10⁻⁸` at 50 and below `10⁻⁸` at 72, about as `R1⁻³` or faster. A
step took 0.52 s, against 2.30 s at `R1 = 50` on an EPYC 7543 (55 M
nodes): about six times the 64 threads' rate per node. The run took
4.5 hours.

*Far data that are the field* (`INSPIRAL-PLAN.md`'s M8d, jobs 598636
and 598637, one H200 each, 2026-11-14): the circle above, in the same
cube with shells of radial width 1, now to `R1 = 100` (`m = 21`,
178 M nodes, 132 M in the shells), to `t = 90`, before the sphere's
under-resolved return at about 98, 23 040 steps at `dt = 1/256`. Two
starts: the retarded field at every node (`--data=retarded`,
`--rx1=200`, beyond the sphere), and uniform motion's field outside the
window (`--data=uniform`, `far = :uniform`), the retarded field inside
it. Both are measured against the retarded field, the force every step
and the error every half time unit in balls about the centre without
the hole about the particle; the remainder's own RMS there is
`1.2·10⁻³` in the ball of radius 4, `7.4·10⁻⁴` in 8, `4.0·10⁻⁴` in 16,
`2.1·10⁻⁴` in 32 and `1.0·10⁻⁴` in 64. `F_t/F_RR` over whole orbits
(`2π/Ω = 15.7`) from `t = 3`, and the errors:

| start | orbit 1 | 2 | 3 | 4 | 5 | `F_t` scatter | error in 8 at `t = 8` | 40 | 90 | in 64 at 90 |
|---|---|---|---|---|---|---|---|---|---|---|
| retarded | 1.041577 | 1.041643 | 1.041679 | 1.041690 | 1.041676 | `4·10⁻³`–`1.4·10⁻³` | 6.1e-8 | 6.5e-8 | 6.1e-8 | 1.6e-8 |
| uniform | 1.041673 | 1.041062 | 1.041977 | 1.041596 | 1.041727 | `1.5·10⁻²` | 1.1e-5 | 7.4e-7 | 5.8e-7 | 1.1e-6 |
| M8c, `rx1 = 48` | 1.041577 | 1.043360 | – | – | – | | 6.1e-8 | 2.3e-3 | – | – |

The scatter is the standard deviation of `F_t/F_RR` from step to step
over `t = 10` to 90; the retarded start's falls from `5.8·10⁻³` on
`t = 3` to 10 to `1.4·10⁻³` on 60 to 90.

- **The retarded field everywhere runs clean to `t = 90`.** Its force
  over each orbit is `1.04163 F_RR` to `6·10⁻⁵`, M8c's value up to
  `t = 25`, and its errors stay within a factor of two of their level at
  `t = 1` in every ball to the end. It is M8c's circle to
  `5·10⁻¹² F_RR` up to `t = 10`; the two forces then part by
  `10⁻⁸ F_RR` at `t ≈ 10`,
  `10⁻⁶` at 12, `10⁻⁴` at 20 and `10⁻³` at 26, as M8c's particle field
  beyond 48 arrives ([Why the error outruns
  light](#why-the-error-outruns-light)). The radial and normal forces
  stay below `5·10⁻² F_RR` and `3·10⁻² F_RR` at every step.
- **Uniform motion's field far out gives the same mean force after a
  start-up of three time units.** Radiation reaction switches on at
  `t = 0`, and the force's means over single time units between
  `t = 0.5` and 3 swing from `−1.4 F_RR` to `2.6 F_RR`; from `t = 3` to
  10 it is the retarded start's to `4·10⁻³ F_RR` at every step. From
  `t ≈ 10` on it carries
  an excess over the retarded start's of RMS `1.5·10⁻² F_RR` and mean
  `−3·10⁻⁷ F_RR` over `t = 10` to 90, strongest near `ω ≈ 7.5`, which
  has not decayed by `t = 90`. Averaged over an orbit it is the retarded
  start's force to `6·10⁻⁴ F_RR`. The excess is the scheme's error: it
  falls in every band of frequency from `d/6` to `d/8`, at about second
  order, and its peak moves with the resolution (*Its convergence*,
  below). At `ω = 7.5` the dispersion relation's group velocity is
  1.27 on the cube's root (`ωhₑ = 3.75`) and 1.12 in the shells
  (`ωhₑ = 7.5`), so it is no mode the scheme traps.
- **The data's front leaves each ball at the speed of light.** The
  window's part of the data's free evolution vanishes once
  `t > r + R₂`, and the uniform start's error in the ball of radius `r`,
  about `10⁻¹` of the remainder at first, is a few `10⁻³` of it by
  `t = 12` for `r = 8`, 20 for 16, 40 for 32 and 70 for 64, against
  `r + R₂` = 11.75, 19.75, 35.75 and 67.75. What it leaves behind is a
  residual of `6·10⁻⁷` to `10⁻⁶` in every ball at `t = 90`, five times
  the retarded start's error in the ball of 4 and 70 times it in the
  ball of 64, which has not fallen by then. In the balls of 32 and 64 it
  is the same at `d/4`, `d/6` and `d/8` to 13 %, so there it is not the
  scheme's error: it is what the sphere sends back in answer to the
  uniform data, not the two starts' solutions' difference, which
  vanishes where `t > r` ([Waveforms](#waveforms-1) below); in the ball
  of 4 it falls with the resolution (*Its convergence*).
- **The reference costs as much as the steps.** A step took 0.96 s and
  1.01 s (the right-hand side 0.18 s and 0.19 s, the wave operator alone
  0.10 s), 6.2 and 6.4 of the runs' 11.2 and 12.4 hours; filling the
  retarded reference on the host's 16 threads at every half time unit
  took most of the rest, about 95 to 110 s per fill, 0.5 to `0.6 µs`
  per node.
- **A step is the wave operator, the projection and the truncation.**
  Phase by phase (job 598940, `cn111`, 2026-11-15), a step of 0.966 s
  is four right-hand sides of 0.18 s, each the wave operator 0.099 s
  (the gradient 0.043 s, the Laplacian 0.044 s, the exchanges the rest)
  and the projection 0.083 s; four truncations of 0.056 s; and 0.01 s
  each for the stages' arithmetic and the forces. Half the projection
  was its plan's pass over the forest, now built once ([On a
  device](#on-a-device)): on `cn113` (job 599012), whose host is slower,
  the projection takes 0.042 s instead of 0.092 s and a step 0.83 s
  instead of about 1.03. The reference is now filled on the device
  ([On a device](#on-a-device)): 2.6 s on `cn111` (job 599075) against
  124 s on its 16 host threads, equal to the host's fill to `1.2·10⁻¹⁵`
  where the field reaches `3.4·10⁻³`, and a step there takes 0.82 s. A
  sample every 128 steps then costs about 110 s with its norms, against
  about 230 s before. The retarded start's run again (job 599116,
  `cn111`) took 5 h 37 min instead of 11 h 11 min, at 0.80 s a step,
  and its force is the first run's to `2.5·10⁻¹¹ F_RR` to `t = 90`. The
  shells' own stable step is 2.07 times the finest level's, so stepping
  them at their own rate would save at most a factor 1.9 on the wave
  operator.

*Its convergence* (jobs 599121 to 599124, one H200 each, 2026-11-15):
both starts again at `d/4` and `d/6`, to `t = 90`, beside `d/8`'s
above; the shells' radial width is twice the cube's root element width
at each (1.91, 1.31 and 1), so that both are refined together. The
errors at `t = 90`; the step-to-step scatter of `F_t/F_RR` over
`t = 10` to 90 for the retarded start, and for the uniform start the
RMS of its excess over the retarded start's at the same resolution; and
the range of the five orbits' means of `F_t/F_RR`:

| start | `hₑ` | nodes | error in 4 | in 8 | in 32 | in 64 | scatter or excess | orbit means |
|---|---|---|---|---|---|---|---|---|
| retarded | `d/4` | `2.3·10⁷` | 1.83e-6 | 9.59e-7 | 2.54e-7 | 2.17e-7 | `2.1·10⁻²` | 1.04063–1.04171 |
| | `d/6` | `7.6·10⁷` | 4.02e-7 | 2.06e-7 | 5.80e-8 | 5.10e-8 | `6.9·10⁻³` | 1.04159–1.04181 |
| | `d/8` | `1.8·10⁸` | 1.23e-7 | 6.14e-8 | 2.04e-8 | 1.61e-8 | `2.6·10⁻³` | 1.04158–1.04169 |
| uniform | `d/4` | | 2.63e-6 | 1.81e-6 | 1.13e-6 | 1.11e-6 | `4.4·10⁻²` | 1.03995–1.04162 |
| | `d/6` | | 1.30e-6 | 1.14e-6 | 1.03e-6 | 1.08e-6 | `2.8·10⁻²` | 1.04132–1.04208 |
| | `d/8` | | 5.66e-7 | 5.80e-7 | 1.00e-6 | 1.08e-6 | `1.5·10⁻²` | 1.04106–1.04198 |

The uniform start's excess by band of `ω` (its RMS over `t = 10` to 90
in `F_RR`, by Parseval over the band's Fourier modes), and the
retarded start's scatter in the same bands:

| `ω` | 0–1 | 1–3 | 3–5 | 5–9 | 9–15 | above 15 |
|---|---|---|---|---|---|---|
| excess, `d/4` | 1.5e-3 | 1.1e-2 | 1.8e-2 | 3.6e-2 | 1.3e-2 | 2.5e-3 |
| `d/6` | 4.1e-4 | 8.2e-3 | 7.6e-3 | 2.2e-2 | 1.2e-2 | 2.6e-3 |
| `d/8` | 1.3e-4 | 2.5e-3 | 5.0e-3 | 1.1e-2 | 7.9e-3 | 8.1e-4 |
| scatter, `d/4` | 9.1e-4 | 5.8e-3 | 3.7e-3 | 2.9e-3 | 2.7e-3 | 2.0e-2 |
| `d/6` | 1.9e-4 | 1.2e-3 | 1.4e-3 | 1.1e-3 | 8.3e-4 | 6.5e-3 |
| `d/8` | 8.4e-5 | 1.3e-4 | 2.2e-4 | 4.0e-4 | 3.3e-4 | 2.6e-3 |

- **The retarded start converges at the scheme's order.** Its errors
  fall at order 3.6 to 3.8 from `d/4` to `d/6` and 3.6 to 4.2 from `d/6`
  to `d/8`, in every ball; its scatter at order 2.8 and 3.3. Its orbit
  means are `γ² = 1.041667` to `1.4·10⁻⁴` from `d/6` on.
- **The uniform start's residual far out is the sphere's, near the
  centre the scheme's.** In the balls of 32 and 64 it does not move with
  the resolution; in the ball of 4 it falls at order 1.7 and then 2.9,
  and there at `d/8` it is half the far residual.
- **The uniform start's excess is the scheme's, and converges slowly.**
  It falls in every band from `d/6` to `d/8`, overall at order 1.1 and
  then 2.2, against the retarded start's 2.8 and 3.3, and at `d/8` it
  is 20 to 30 times that scatter in every band from `ω = 1` to 15. Its
  strongest peak moves up with the resolution, about 5.6 at `d/4`, 6.1
  at `d/6` and 7.5 at `d/8`, more slowly than `1/hₑ`; only `d/8`'s
  stands clearly above the band. Its orbit means stay within
  `7·10⁻⁴ F_RR` of the retarded start's at every resolution. What in the
  uniform data excites it that the retarded data do not is **(open)**;
  the waveforms point at the pulse the uniform data send out of the
  window, whose wake near the centre falls at the same order
  ([Waveforms](#waveforms-1) below).
- **A finer resolution needs several devices.** On the device the runs
  hold 401 bytes per node beside 4.6 GiB (71.2 GiB at `d/8`, 33.0 GiB at
  `d/6`, read while running), so `d/10`, `3.6·10⁸` nodes, would need
  about 137 GiB of the H200's 140, and `d/12`, `6.1·10⁸`, about 232; and
  `d/12` to `t = 90` would take about 27 hours. Three quarters of
  `d/12`'s nodes are in the shells: in the ball to `R1 = 40` it would
  fit in 110 GiB, clean to `t ≈ 35`.

### Waveforms

`bin/symmetry/gpu_scans.sh`'s `SCAN=far` with `--waves`, jobs 599424 to
599429, one H200 each on `cn111` and `cn113`, 2026-11-16: the runs of
*Its convergence* again, both starts at `d/4`, `d/6` and `d/8` to
`t = 90`, with the modes `ℓ ≤ 6` on spheres of radius 10, 20, 30, 50, 70
and 90 every `1/16`, `nθ = 24` ([Waveforms](#waveforms)); 47 min, 2 h
10 min and 5 h 45 min at the three resolutions. The error is
`e = r‖Φ − Φ^ref‖`, `r` times the sphere's L2 norm of the difference over
all modes. For scale, `r|Φ₁₁| = 1.6·10⁻³` (the wave at `Ω = 0.4`),
`r|Φ₂₂| = 2.8·10⁻⁴`, `r|Φ₃₃| = 5.8·10⁻⁵`, and the charge's
`r|Φ₀₀| = 1.95·10⁻²`, at every radius.

The retarded start's reference is the circle's retarded field. The
uniform start's is the retarded field of a charge that moved on the
tangent line until `t = 0` and on the circle since: at `t = 0` every
retarded time is negative, so it is the uniform data beyond the window,
and it is their solution in all space but for the window's part. The
circle forever, M8d's reference for both, differs from it wherever
`t < r`. Its modes were read at the extraction's points after the runs,
with `retarded_field` and a path of the two pieces.

The largest `e` while nothing from the sphere can be there yet: for the
retarded start before `t = 100 − r`; for the uniform start once the
window's pulse has passed (`t > r + R₂ + 2`) and before the sphere's
return could arrive at 1.58 times the speed of light
([Why the error outruns light](#why-the-error-outruns-light)):

| start | `r` | `t` | `d/4` | `d/6` | `d/8` | orders |
|---|---|---|---|---|---|---|
| retarded | 10 | 0–90 | 4.7e-6 | 6.9e-7 | 1.1e-7 | 4.7, 6.4 |
| | 20 | 0–80 | 8.4e-6 | 1.5e-6 | 3.9e-7 | 4.3, 4.6 |
| | 30 | 0–70 | 1.9e-5 | 3.4e-6 | 9.9e-7 | 4.2, 4.2 |
| | 50 | 0–50 | 3.2e-5 | 6.4e-6 | 1.6e-6 | 4.0, 4.9 |
| | 70 | 0–30 | 2.5e-5 | 5.2e-6 | 1.1e-6 | 3.8, 5.3 |
| | 90 | 0–10 | 1.8e-5 | 2.8e-6 | 8.3e-7 | 4.7, 4.2 |
| uniform | 10 | 14.5–57 | 9.4e-6 | 5.7e-6 | 3.2e-6 | 1.3, 2.0 |
| | 20 | 24.5–50.6 | 1.5e-5 | 6.9e-6 | 4.3e-6 | 1.9, 1.7 |
| | 30 | 34.5–44.3 | 2.2e-5 | 1.1e-5 | 5.8e-6 | 1.6, 2.3 |

- **The retarded start's waves are clean until the sphere's return.**
  Its error converges at order 3.8 to 6.4 at every radius, at `d/8`
  below `1.6·10⁻⁶`, `10⁻³` of `r|Φ₁₁|`. Nothing arrives from the cube's
  coarse-fine faces at 4 and 8 or from the cube–shell faces: on the
  sphere of 20, beyond them, `e` stays flat in time and converges at
  order 4.3 and 4.6. Nothing arrives ahead of light.
- **The sphere sends back `4·10⁻⁴` of the dipole wave.** At
  `t = 100 − r` exactly, at every radius, an incoming `ℓ = 1` wave at
  `Ω` arrives in the retarded start, its `(1,1)` part `4·10⁻⁴` of
  `|Φ₁₁|` on average and `7·10⁻⁴` at most, the same at `d/6` and
  `d/8`: about what the first-order condition reflects of an outgoing
  dipole at `kR₁ = 40`, `1/(2(kR₁)²) = 3·10⁻⁴`. At `d/8` it is then the
  largest error from `r = 20` out: `e = 1.3·10⁻⁶` at 20 by `t = 90`,
  against `3.9·10⁻⁷` before it.
- **The phase error grows with the distance the wave has travelled, not
  with the orbits.** The `(ℓ, ℓ)` modes' phase against the reference's,
  averaged over each of the six orbits (period 15.7), grows while
  `t < r`, the time the wave at `r` has crossed the grid, and then
  stays. In `(3,3)`, at `ω = 1.2` the shortest wave looked at, it is at
  `d/8` 2, 4, 6, 6, 6 and `5·10⁻³` rad over the orbits at `r = 50`, and
  0.7, 3, 5, 7, 10 and `10·10⁻³` at `r = 90`, about `1.1·10⁻⁴` rad per
  unit of distance; at `r = 90` in the last orbit it is 0.5 at `d/4` and
  `5·10⁻²` at `d/6`, orders 5.7 and 5.6. In `(2,2)` it is
  `5·10⁻⁴` at `d/8` at `r = 90`, in `(1,1)` `3·10⁻⁵` before the sphere's
  return and the return's `3·10⁻⁴` after it. The amplitudes are within
  `7·10⁻⁴` for `ℓ ≤ 3` at `d/8`. The source's phase is prescribed, so
  nothing accumulates from orbit to orbit; in an inspiral, whose phase
  the force sets, this bounds the field's part only.
- **The uniform start sends a pulse out of the window.** Its data inside
  the window, the accelerated particle field blended into uniform
  motion's, are not the two-piece path's field there, and their free
  evolution crosses each sphere between `t ≈ r − R₂` and `r + R₂`
  (`R₂ = 2.5`): `r` times its amplitude is `2.7·10⁻⁴` at every radius
  and resolution, 17 % of `r|Φ₁₁|`, in `ℓ = 0` to 3 (1.4, 2.4, 1.0 and
  `0.4·10⁻⁴`). Ahead of it, from `t ≈ (r − R₂)/1.58` (42 at `r = 70`,
  55 at 90), the fast modes bring about 1 % of it, falling with the
  resolution where they start and hardly behind. Behind the pulse the
  error near the centre is 10 to 30 times the retarded start's and
  falls at only about second order (the table), as the uniform start's
  excess in the force does ([Particles in the
  ball](#particles-in-the-ball-1) above); that the excess is the pulse's
  wake is likely but **(open)**.
- **The sphere answers the uniform data with a dipole that grows.** At
  `t = 100 − r` at every radius an incoming `ℓ = 1` field arrives, the
  same at all three resolutions to 1 %, not oscillating (its
  frequency below 0.005), and growing about linearly: `r|e₁₁|` is
  `4·10⁻⁵` when it arrives, and by `t = 90` `1.1·10⁻⁴` at `r = 30` and
  `3.6·10⁻⁴` at 90, 7 % and 22 % of `r|Φ₁₁|`; `ℓ = 2` carries a tenth
  of it. On the sphere the two-piece path's field is that of the charge
  on the tangent line, displaced from the centre by `v(R₁ − t)`, 20 at
  `t = 0`: a slowly changing dipole of 40 times the circle's, which, as
  a static multipole, the first-order condition does not absorb
  ([The radiative sphere](#the-radiative-sphere) under "Measured
  results"). The fast modes bring a
  precursor from `t ≈ (100 − r)/1.58`, at `r = 50` from 32, up to
  `1.3·10⁻⁵` at `d/8` and falling at about first order. This is M8d's
  far residual.
- **So only the retarded start gives clean waves.** At `d/8` its waves
  hold `10⁻³` of the dipole wave to `t = 100 − r`, and the sphere's
  return keeps them there after; the uniform start's carry its pulse,
  a wake that falls at second order, and from `t = 100 − r` the
  sphere's growing dipole, which no resolution removes and a larger
  `R₁` only delays.

### Assumed pasts

`bin/symmetry/gpu_scans.sh`'s `SCAN=past`, jobs 600172 to 600182 after
the CUDA device tests (600171), one H200 each on `cn111` and `cn113`,
2026-11-16 and 17: *Waveforms*' retarded start with the circle spun up
from rest instead of the circle forever ([Assumed pasts](#assumed-pasts)),
`T = 30`, `Δ = 10`, at `n = 0` and 4 at `d/4`, `d/6` and `d/8` and
`n = 1` and 2 at `d/4` and `d/6`; 0.80 s a step at `d/8`, as the circle's.
Each is compared with its own retarded field (`bin/waveforms.jl`) and its
force, step by step, with the circle's run at the same resolution, which
shares its grid and steps. At `t = 0` the joints lie in the data between
`r = 30` (`−T`) and 40 (`−T − Δ`), the charge at rest beyond, and they
move out.

The largest `e = r‖Φ − Φ^ref‖` in each sphere's clean window,
`t < 100 − r`, as in *Waveforms*:

| past | `r` | `d/4` | `d/6` | `d/8` | orders |
|---|---|---|---|---|---|
| circle | 10 | 4.7e-6 | 6.9e-7 | 1.1e-7 | 4.7, 6.4 |
| | 30 | 1.9e-5 | 3.4e-6 | 9.9e-7 | 4.2, 4.2 |
| | 50 | 3.2e-5 | 6.4e-6 | 1.6e-6 | 4.0, 4.9 |
| | 70 | 2.5e-5 | 5.2e-6 | 1.1e-6 | 3.8, 5.3 |
| `n = 0` | 10 | 6.9e-6 | 1.7e-6 | 8.1e-7 | 3.4, 2.7 |
| | 30 | 2.5e-5 | 9.4e-6 | 6.4e-6 | 2.4, 1.3 |
| | 50 | 5.6e-5 | 2.7e-5 | 1.9e-5 | 1.8, 1.3 |
| | 70 | 3.4e-5 | 1.9e-5 | 1.6e-5 | 1.4, 0.7 |
| `n = 1` | 10 | 5.8e-6 | 7.8e-7 | | 5.0 |
| | 30 | 2.1e-5 | 3.6e-6 | | 4.3 |
| | 50 | 3.8e-5 | 1.1e-5 | | 3.0 |
| | 70 | 1.5e-5 | 5.5e-6 | | 2.4 |
| `n = 2` | 10 | 5.9e-6 | 7.6e-7 | | 5.1 |
| | 30 | 2.0e-5 | 3.4e-6 | | 4.4 |
| | 50 | 3.9e-5 | 1.0e-5 | | 3.2 |
| | 70 | 1.6e-5 | 2.8e-6 | | 4.3 |
| `n = 4` | 10 | 7.1e-6 | 8.7e-7 | 1.6e-7 | 5.2, 5.9 |
| | 30 | 1.9e-5 | 3.6e-6 | 9.4e-7 | 4.2, 4.6 |
| | 50 | 4.7e-5 | 1.3e-5 | 4.4e-6 | 3.1, 3.8 |
| | 70 | 2.5e-5 | 3.0e-6 | 6.6e-7 | 5.3, 5.3 |

The force's excess over the circle's, the RMS of `ΔF_t/F_RR` and
`ΔF_r/F_RR` over `t = 10` to 90 beside the circle's step-to-step scatter
of `F_t/F_RR` ([Particles in the ball](#particles-in-the-ball-1)), and
the five orbits' means of `F_t/F_RR` against the circle's:

| `hₑ` | circle's scatter | `n = 0` | 1 | 2 | 4 | orbit means, `n = 4` − circle |
|---|---|---|---|---|---|---|
| `d/4` | `2.1·10⁻²` | 1.2e-2, 1.2e-2 | 9.3e-3, 1.0e-2 | 8.9e-3, 9.8e-3 | 1.0e-2, 1.1e-2 | `−8·10⁻⁴` to `3·10⁻⁴` |
| `d/6` | `6.9·10⁻³` | 7.6e-3, 6.0e-3 | 2.9e-3, 2.3e-3 | 2.3e-3, 2.1e-3 | 3.1e-3, 2.3e-3 | `−3·10⁻⁴` to `5·10⁻⁵` |
| `d/8` | `2.6·10⁻³` | 6.9e-3, 5.2e-3 | | | 7.3e-4, 6.6e-4 | `−2·10⁻⁵` to `1·10⁻⁵` |

- **What the joints send in reaches the particle from `t ≈ 15`.** The
  force is the circle's to `10⁻¹¹ F_RR` until `t = 10`; it departs by
  `10⁻⁸ F_RR` from `t = 14.2`, 15.3 and 16.0 at `d/4`, `d/6` and `d/8`
  (`n = 0`), `30 − r_c` at 2.1 to 1.8 times the speed of light, as the
  boxes' fastest modes ([Uniform motion](#uniform-motion)), and by
  `10⁻⁴ F_RR` from 17 to 18 at `n = 0` and 23 to 24 at `n = 4`; the
  inner spheres' error rises from `t ≈ 12` at `r = 10`. That is the part
  of the joints' error that the scheme sends inward: the exact field
  carries the joints out.
- **`n = 0` is not clean.** The jump in `a` at `−T − Δ` and `−T` is a
  jump in the radiation field across the joints' light cones, and its
  error converges at order 0.7 to 1.8 on the spheres it crosses and
  hardly at all at the particle: at `d/8` the force's excess is
  `6.9·10⁻³ F_RR`, 2.6 times the circle's scatter, the inner spheres'
  error 3 to 8 times the circle's, and the balls' error at `t = 90`
  3.4 times in 4 and 5.7 in 16.
- **`n = 4` is as clean as the circle at `d/8`.** Its excess falls at
  order 2.9 and then 5.0 to `7.3·10⁻⁴ F_RR`, 0.28 of the circle's
  scatter, which it leaves at `2.7·10⁻³`; its orbit means are the
  circle's to `2·10⁻⁵ F_RR`; the inner spheres' error is the circle's to
  1.5 times at `r = 10` and equal from 20 on, and the balls' within 21 %
  at `t = 90` from 4 to 16, 1.6 and 2.3 times in 32 and 64, which by then
  the fast modes of the front's return from the sphere can reach. The
  front's error on the sphere of 50
  converges at order 3.1 and 3.8 and is still 2.8 times the circle's at
  `d/8`; on 70 it converges at 5.3: the ramp of `Δ = 10` at `n = 4` has
  steep higher derivatives, so at `d/4` it is no better than `n = 1` or
  2, and better from `d/6` on.
- **`n = 1` and 2 cannot be told from 4 at `d/6`.** Their force excess
  is 0.3 to 0.4 of the circle's scatter there, as `n = 4`'s, and their
  inner spheres the same. Only `n = 1`'s error ahead of the front on 70
  converges slowly, at 2.4, as a kink in the field would; neither was run
  at `d/8`. So `n = 4` is the answer measured, and 2 likely suffices.
- **The sphere returns the charge at rest's dipole.** At `t = 100 − r`
  a static `ℓ = 1` field arrives (frequency below 0.02), the same at
  every `n` and resolution, `2.4·10⁻³` of `|Φ₁₁|` on average at `r = 50`
  against the circle's `4·10⁻⁴` and the uniform start's `8.4·10⁻²`: the
  sphere sees the charge at rest, `r_c` off the centre, until
  `t = 100 − T − Δ = 60`, a static dipole the first-order condition does
  not absorb. It does not grow; a later `T + Δ` would shorten it.
- **For the binary:** a past at rest before `−T − Δ`, spun up with
  `n = 4` (or likely 2) over `Δ = 10` to the orbit at `−T = −30`,
  starts the run as cleanly as the orbit forever at `d/8`: what its
  joints cost at the particle is below the scheme's own scatter there.

**The departure.** `SCAN=depart`, jobs 601825 to 601832, 2026-11-17,
one H200 each: from the past of `n = 4`, the radius shrinks from `t = 0`
with `ε = 10⁻³` over `Δ₂ = 2π/Ω = 15.7`, one orbit, at `n₂ = 0`, 2 and 4
at `d/4` and `d/6` and `n₂ = 0` and 4 at `d/8`; 0.90 s a step at `d/8`.
From `t = Δ₂` the three paths are one, the radius `r_c − εΔ₂/2 −
ε(t − Δ₂)` whatever `n₂`, since `S_{n₂}` integrates to 1/2 on every
order. So there the runs' differences at one resolution are error alone,
in the force as in the waves; and on the spheres the error that is the
departure's own is
`δe = r‖(Φ − Φ^ref) − (Φ₄ − Φ₄^ref)‖`, the run's error less the
`n₂ = 4` run's, which removes what both share. No `--reading` runs were
made: inside the ramp the paths differ, and so do the times at which
they cross faces, which moves the forces' difference between
resolutions by up to `5·10⁻² F_RR`, too much to tell an error of the
departure from.

The largest `δe` where each joint's light reaches the sphere, the
onset's at `t ≈ r` and the ramp's end's at `t ≈ r + Δ₂`:

| `n₂` | joint | `r` | `d/4` | `d/6` | `d/8` |
|---|---|---|---|---|---|
| 0 | onset | 10 | 2.5e-8 | 1.6e-8 | 1.2e-8 |
| | | 20 | 8.3e-8 | 4.7e-8 | 3.5e-8 |
| | ramp's end | 10 | 1.9e-7 | 1.9e-7 | 1.9e-7 |
| | | 20 | 1.8e-7 | 1.9e-7 | 1.8e-7 |
| | | 30 | 1.7e-7 | 1.6e-7 | 1.9e-7 |
| 2 | onset | 10 | 9.3e-10 | 1.3e-10 | |
| | ramp's end | 10 | 7.4e-8 | 7.5e-8 | |
| | | 20 | 6.7e-8 | 6.9e-8 | |

The force after the ramp, `F(n₂) − F(4)` in `F_RR`, beside the past's
step-to-step scatter of `F_t` (`2.2·10⁻²`, `8.7·10⁻³` and `4.2·10⁻³`
over `t = 21` to 30):

| `n₂` | `hₑ` | `Δ₂ + 1` to `Δ₂ + 3`, largest `F_r`, `F_t` | `Δ₂ + 3` to 30, RMS, the larger of `F_r`, `F_t` | 30 to 90, RMS `F_t` per 20 | orbit means from 43, `F_r`, `F_n` |
|---|---|---|---|---|---|
| 0 | `d/4` | 3.8e-3, 5.8e-3 | 1.0e-4 | 6.3e-4 to 1.7e-3 | up to 1.2e-4, 2.8e-4 |
| | `d/6` | 3.0e-3, 5.7e-3 | 8.1e-5 | 8.0e-4 to 1.3e-3 | up to 2.3e-4, 3.2e-4 |
| | `d/8` | 2.5e-3, 5.6e-3 | 4.4e-5 | 9.4e-4 to 1.3e-3 | up to 2.7e-4, 2.8e-4 |
| 2 | `d/4` | 1.6e-3, 9.1e-4 | 1.0e-5 | 1.9e-5 to 3.0e-5 | |
| | `d/6` | 1.7e-3, 9.1e-4 | 4.6e-6 | 5.9e-6 to 8.5e-6 | |

- **`n₂ = 4` is as clean as the circle.** Against the past's run, its
  wave error differs by what converges at orders 4 to 5, for example
  `2.8·10⁻⁷`, `5.3·10⁻⁸` and `1.4·10⁻⁸` on the sphere of 20 at
  `t = 30`, the departure's waves being smaller, and nothing goes out
  from either joint. After the ramp, outside `n₂ = 2`'s impulse, its
  force is `n₂ = 2`'s to `8·10⁻⁵ F_RR` at `d/4` and `4·10⁻⁵` at `d/6`.
- **A jump at the onset costs what the field's own kink costs.** At
  `t = 0` the data are built with the jets after the jump, so the
  remainder takes the jump as the exact one does. What `n₂ = 0` sends
  out from there converges at order 1 to 1.4, as a kink in the retarded
  field does on a grid, and is a fifth to a quarter of the run's own
  error on the sphere of 10 at `d/8`; at `n₂ = 2` it converges at order
  3 to 5. At the
  particle the jump is read at once, as the design said: `F_r` moves by
  `−0.088`, `−0.11` and `−0.13 F_RR` at `t = 0` at `d/4`, `d/6` and
  `d/8` (`−3·10⁻⁶` at `n₂ = 2`), and is down to a few `10⁻³` by
  `t = 0.25` to 0.5.
- **A jump during the run sends out a pulse that no resolution
  removes.** At the ramp's end, `t = Δ₂`, `n₂ = 0` puts out a pulse of
  `δe = 1.9·10⁻⁷`, 1.7 times the `n₂ = 4` run's own error on the sphere
  of 10 at `d/8`, at every resolution. It travels at the speed of light
  and first reaches the sphere of 10 at `t ≈ 23.4`, just after
  `Δ₂ + 10 − R₂ = 23.2`: it starts where the window `W` varies, `R₁` to `R₂`
  about `c`, not at the particle, whose light arrives at 25.2.
  `n₂ = 2` puts out `7.5·10⁻⁸`, the same at `d/4` and `d/6`. The part
  of the pulse that goes inward reaches the particle from `Δ₂ + 1` to
  `Δ₂ + 3`, and moves the force by the same amount at every resolution,
  `5.6·10⁻³ F_RR` at `n₂ = 0` and `1.7·10⁻³` at 2.
  The source is the residual of `WΨ̂` along the jets at each stage.
  `Ψ̂` holds `ä`, and its time derivative holds `a⃛`. So a jump in `ä`
  or below makes `Ψ̂` jump, and a jump in `a⃛` makes `∂_tΨ̂` jump. Either
  puts a `δ′` or a `δ` in time into `□(WΨ̂)` at the joint, which no stage
  sees, and the remainder lacks that impulse's field. At `n₂ = 4` only
  `a⃜` jumps, which is a step in the source, not an impulse. `n₂ = 3`,
  not run, would still jump in `a⃛`.
- **`n₂ = 0` also leaves a lasting error at the particle.** From
  `t ≈ 30` at every resolution, the force differs from `n₂ = 4`'s by
  `1.3·10⁻³ F_RR` RMS at `d/6` and `d/8`, half the circle's scatter at
  `d/8`; its orbit means differ by up to `3·10⁻⁴ F_RR` in `F_r` and
  `F_n`, and by `3·10⁻⁶` in `F_t`. It does not converge. `t ≈ 30` is
  when what the onset sent out could come back from where the cube
  meets the shells, at `|x| = 16`; it was not traced further. At
  `n₂ = 2` nothing lasts: `10⁻⁵ F_RR`, falling with resolution.
- **For the binary:** the force takes over at the run's start, where a
  jump costs only a kink in the field; but a take-over ramp ends during
  the run, and there `a` through `a⃛` must be continuous. `n₂ = 4` over
  `Δ₂ = 2π/Ω`, one orbit, is clean; `n₂ = 2` costs one impulse of
  `1.7·10⁻³ F_RR` at the ramp's end, which does not converge away; `n₂ = 0`
  costs a lasting `10⁻³`.

### The movie

`SCAN=movie` of `bin/symmetry/gpu_scans.sh` ran on one H200 (`cn113`)
on 2026-11-18, Julia 1.13, after job 605550 had built its environment
and passed the 93 device tests. Job 605551 was the run of [The
movie](#the-movie):
- **The layout:** `hₑ = 1/4`, three levels in the cube at `w0 = 4`
  (`Lc = 16`), and shells of radial width 1 (`m = 21`) to `R1 = 100`;
  `3.88·10⁷` nodes.
- **The run:** `dt = 1/128` to `t = 90`, 11 520 steps, frames every
  `1/4` on the default grids, and the waves every `1/16`.
- **Its cost:** 23 s of setup and 6 030 s of steps, 0.52 s a step
  with the frames and the waves, 1 h 44 min in all. The 361 frames take
  3.6 GB.

On the laptop, `bin/orbit_exact.jl` wrote the exact frames in about
1.3 s each on four threads, and the viewer rendered the 361 frames in
45 s, or 68 s with `--grid`.

**The run is the exact field to under 1 % of the picture's scale,
except at the front.** Two numbers set the scale:
- **The run's error:** `r|Φ − Φ_exact|`, over the wide grid within
  `r = 90`, and over the zoomed one beyond 0.1 of the charges.
- **The scale:** the largest `r|Φ − ΣΨ̂₀|`, `7.1·10⁻⁴`.

The error grows from `5·10⁻⁶` at `t = 0` to `2.2·10⁻⁵` at `t = 85` on
the wide grid, 3 % of the scale. That largest error lies at the front,
the steepest part of the field, whose error grows with the distance it
has travelled. Behind the front at `t = 60` the error's 99.5th
percentile is `5·10⁻⁶`. On the zoomed grid it stays below `1.5·10⁻⁵`,
largest about the window's shell and at the edge of the finest level,
where the solution's jumps are. `r|Π − Π_exact|` is at most `2.3·10⁻⁴`
against `rΠ` up to 0.057.

**The waves are the retarded field's.** Once the front has passed,
`r|Φ₂₂|` is `5.7·10⁻⁴` at `r = 10` to 50. Its error is 0.02 %, 0.06 %
and 0.07 % of it at `r = 10`, 30 and 50. `r|Φ₄₄|` is `2.6·10⁻⁵`, with
an error of 0.7 %, 2.5 % and 4.8 %. The front reaches `r` at about
`t = r − 10`, the waves rising to a tenth of their size at 42.5 at
`r = 50`. While the front passes, the error is at most `7·10⁻⁶` in
`r|Φ₂₂|` at `r = 50`, 1.3 % of the amplitude. The monopole `r|Φ₀₀|`,
`0.039`, is the two charges' Coulomb field, to `6·10⁻⁶` of itself.

**The small run** on the laptop (`hₑ = 1/2`, two levels, `R1 = 16`, to
`t = 2`, 31 minutes on four threads) gave the exact field to `3·10⁻⁵` in
`Φ`, against `|Φ|` up to 0.1 on its grids. At that resolution, the
solution's jumps between `r = 1` and 2.5 show in the default quantity,
where subtracting `ΣΨ̂₀` leaves a small signal; at `hₑ = 1/4` they do
not.

**The inspiral** ([The movie](#the-movie)): `jobs/inspiral_movie.jl`'s
`movie-q2-h4` (Symmetry, 2026-11-26, study `twoldg-809642b`, job
614358, one AMD EPYC 7543 node, 64 threads): `q² = 0.2`, `ℓ = 0.04`, the
predictor's `ä` in the source, `d/4`, `1.99·10⁷` nodes, 9216 steps to
`t = 72` in 14.1 hours, 5.5 s a step with a frame every `0.25` and the
reference's beside it. Its 289 frames and the reference's are 5.7 GB;
the viewer made the `.mp4` there (job 615249).

**It inspirals at the leading order's rate times 0.93.** `d` falls from
1 to 0.713 in 5.6 orbits, `ω` rising from 0.400 to 0.662:

| `t` | 0 | 16 | 32 | 48 | 64 | 72 |
|---|---|---|---|---|---|---|
| `d` | 1.000 | 0.972 | 0.910 | 0.839 | 0.766 | 0.713 |

From `t = 20`, `d³` falls at 0.933 of the leading order
`3d²ḋ = −Δq²K/2π`, as M6b's 0.931 (which its fit at the orbital
frequency read 1.5 % low, [Diagnostics](#diagnostics)) and the loss rates of [The breathing
instability](#the-breathing-instability). The release's eccentricity
shows as an oscillation of `ḋ` about its trend of `1.6·10⁻³` rms,
`2.6·10⁻³` at most, an eccentricity of about 0.6 %. Newton's solve takes
3 or 4 iterations to a residual below `10⁻¹²`, and the remainder's force
along the radius stays at `4·10⁻⁵`, against 0.36 when the first run
broke down.

**Its loss rate is the circular power's once the energy holds its order
`v⁴`, less what the predictor's missing drag costs.** Fit
`E = E₀ − κ∫P dt`, with the dipole power `P`, over one orbit, started
every half orbit after the hand-over (`t = 15.7`), and take the mean of
neighbouring fits. Set `κ` against `κ_circ(v)`, the power of two
opposite charges on a circle at the orbit's speed from their retarded
far field, in units of the dipole power (0.9626 at `v = 0.206`, 0.9579
at 0.226). With the energy to order `v²`, as logged, the deficit
`1 − κ/κ_circ` grows from 0.008 to 0.019 over the movie's orbits, about
as `d⁻⁵`, and a fit over one orbit moves by about 0.005 with where it
starts.

`jobs/deficit.jl` (Symmetry, 2026-11-30, study `twoldg-c0ea2a8`, jobs
622176 and 622177, one AMD node each) was to tell whether the speed or
the geometry in units of `d` sets that growth, with two binaries
released at `d = 1` as the movie's was, to two orbits past the
hand-over:
- **`fast`:** `v = 0.226`, the movie's fourth orbit's speed, on the
  movie's grid; 8.6 hours.
- **`scaled`:** `v = 0.2`, with the window, `hₑ` and `ℓ` `4/3` of the
  movie's, the geometry of `d = 0.75`; 6.7 hours.

Neither alone set it: each raised the deficit about 1.5 times. The
paper's session then found the cause (2026-12-01): the energy lacked
the scalar interaction's order `v⁴` ("The energy's velocity terms" under
"The breathing instability"), which on a slowly shrinking circle is
`(99/8)(q²/4π)v²/d` of the loss rate, 0.009 to 0.013 here. With it,
from the logged `a` and `ȧ` (on the movie's log, which lacks them, from
`d` and `ω` on a circle, which differ by 1 % of the term where both
exist; without the Schott term, which moves a fit over a whole orbit
by at most `1.1·10⁻³`), at `d_g`, the separation whose geometry the run
has, `d` times `3/4` in `scaled`:

| run | after the hand-over | `d` | `d_g` | `v` | deficit, logged | with `v⁴` |
|---|---|---|---|---|---|---|
| movie | 10.8 | 0.933 | 0.933 | 0.207 | 0.0084 | −0.0005 |
| movie | 17.8 | 0.906 | 0.906 | 0.210 | 0.0093 | −0.0003 |
| movie | 24.4 | 0.878 | 0.878 | 0.213 | 0.0105 | +0.0005 |
| movie | 30.7 | 0.851 | 0.851 | 0.217 | 0.0122 | +0.0014 |
| movie | 36.7 | 0.823 | 0.823 | 0.220 | 0.0140 | +0.0027 |
| movie | 42.5 | 0.794 | 0.794 | 0.224 | 0.0164 | +0.0040 |
| movie | 47.9 | 0.765 | 0.765 | 0.228 | 0.0194 | +0.0065 |
| `fast` | 9.4 | 0.925 | 0.925 | 0.235 | 0.0127 | +0.0012 |
| `fast` | 15.4 | 0.895 | 0.895 | 0.239 | 0.0146 | +0.0022 |
| `scaled` | 10.8 | 0.933 | 0.700 | 0.207 | 0.0134 | +0.0045 |
| `scaled` | 17.7 | 0.907 | 0.680 | 0.210 | 0.0155 | +0.0060 |

- **The order `v⁴` is most of the deficit.** It takes off 0.009 to 0.013,
  in the movie and in `fast` `0.19v²/d` against the circle's `0.197v²/d`,
  and with it the fits over one orbit no longer alternate with where they
  start: the movie's are +0.0001, −0.0012, +0.0006, +0.0004, +0.0023,
  +0.0031, +0.0048 and +0.0081.
- **What remains grows with the window in units of `d`,** from 0 to
  0.0065 over the movie's orbits; `scaled`, whose window is `4/3` as
  wide in units of `d`, starts at 0.0045. The runs had no drag in the
  predictor, whose `ä`, `a⃛` and `a⃜` therefore miss the radiation
  reaction ("The predictor's drag"). The paper's session's model of `σ`
  without a grid, in that pattern at each orbit's `d` and `v` with the
  window in units of `d`, gives 0.0002 to 0.0047 over the movie's orbits,
  0.0019 and 0.0031 in `fast`, 0.0041 and 0.0052 in `scaled`: at
  `R₂/d = 2.5` the parts of `σ` through `ä` and through `a⃛` and `a⃜`
  cancel, as with the standard window on the prescribed circle ("Which
  `ä` the forces should read"), and at 3.2 they no longer do. In its
  fits, over two orbits weighted by `cos²`, what is left after both is
  within 0.0009 in all three runs.
- **With the drag nothing grows.** `jobs/deficit.jl`'s `drag` (Symmetry,
  2026-12-01, study `twoldg-469bce7`, job 622452, 12.6 hours on one AMD
  node) is the movie's binary on the movie's grid with
  `--predictor-drag=0.93`, logging `a`, `ȧ` and the order `v⁴` in its
  energy. Its orbit is the movie's to `2·10⁻⁶` in `d` at `t = 36`, and
  ends at `d = 0.7124` at `t = 72` against the movie's 0.7134. Its
  deficit, in the same fits with the order `v⁴`, and with the Schott
  term `E_S = −(q²/12π)(v₁ − v₂)⋅(a₁ − a₂)` ("The order `v⁴`" under "The
  breathing instability"):

  | after the hand-over | `d` | `v` | to order `v²` | with `v⁴` | with `v⁴` and `E_S` | movie, with `v⁴` |
  |---|---|---|---|---|---|---|
  | 10.8 | 0.933 | 0.207 | 0.0082 | −0.0008 | −0.0010 | −0.0005 |
  | 17.7 | 0.906 | 0.210 | 0.0086 | −0.0009 | −0.0010 | −0.0003 |
  | 24.3 | 0.879 | 0.213 | 0.0092 | −0.0008 | −0.0011 | +0.0005 |
  | 30.6 | 0.851 | 0.217 | 0.0101 | −0.0007 | −0.0008 | +0.0014 |
  | 36.7 | 0.823 | 0.220 | 0.0109 | −0.0005 | −0.0008 | +0.0027 |
  | 42.4 | 0.794 | 0.224 | 0.0118 | −0.0006 | −0.0009 | +0.0040 |
  | 47.8 | 0.765 | 0.228 | 0.0129 | −0.0002 | −0.0005 | +0.0065 |

  The loss rate is the circular power's to `10⁻³` through `d = 0.765`,
  as the paper's session's model said. It is about `8·10⁻⁴` above it
  throughout, an offset that does not grow with `R₂/d` as a drag
  overcorrected would, and that the runs without the drag share beyond
  the model: the movie and `fast` by about `−7·10⁻⁴` in their first
  orbit, `scaled`, with `hₑ`, `ℓ` and the window `4/3` as large, by
  `+4·10⁻⁴` to `+9·10⁻⁴`. It is an error of order `10⁻³` of the grid,
  `ℓ` or the window, not of the drag's 0.93. What the drag removes, 0.0003 growing to 0.0067, is 1.0 to 1.4
  times that model's 0.0002 to 0.0047, as on the prescribed circle
  ("Which `ä` the forces should read"). With `E_S` the fits over one
  orbit alternate by about 0.0009 with where they start, by less
  without; the neighbours' means do not.

**The waves are the retarded field's of the recorded path.** Behind the
front, `|Φ₁₁|` falls as `1/r` from `2.1·10⁻³` at `r = 10` to
`5.1·10⁻⁴` at 40, and rises by 8 % as the orbit tightens. Its error
against the reference is 0.03 % to 0.4 % of it at `r = 10` and 0.4 % to
0.8 % at 20 to 40. `|Φ₃₃|` is 25 times smaller, with errors of 0.1 % to
0.7 %.
In the plane at `t = 72` the error of `r(Φ − ΣΨ̂₀)` against the
reference is about `10⁻⁴` against the spiral's `0.02`, in rings that
follow the shells and the nested cubes' edges; on the zoomed grid it is
largest in the window's shell, `1.25 ≤ r < 2.5`. The viewer made the
movie, 289 frames of `1600 × 1000` at 30 per second, and its error movie
in four minutes on Symmetry (`bin/output/inspiral.mp4`,
`inspiral-error.mp4`).

**The first run broke down.** With the solved `ä` in the source (job
607865, study `twoldg-7cf5e7f`), the breathing grew from `10⁻⁶` of
`|a|` at `t = 1` to order one at `t ≈ 17`, where Newton's solve failed
([The breathing instability](#the-breathing-instability)). On an H200
(`jobs/inspiral_movie_gpu.toml`) the driver runs, at 55 to 58 s a step,
the solve's projections on the host's 8 threads, ten times the AMD
node's.

### Prescribed paths

`bin/symmetry/prescribed.sh` on Symmetry, 2026-11-02, Julia 1.13.3, 64
threads pinned, one dual-socket AMD node per job, in two series. **The
first**, without the `t′²` term in the particle field: jobs 587903
(`cn093`), 587923 (`cn096`), 587926 (`cn093`), 587927 (`cn098`), 587928
(`cn101`) and 587929 (`cn103`) on EPYC 7543 (Zen 3), and 587930, 587933
and 587934 (`cn086`, `cn087`, `cn086`) on EPYC 7532 (Zen 2). **The
second**, with it: jobs 587990, 587991,
587992 and 587993 (`cn096`, `cn101`, `cn103`, `cn109`) on EPYC 7543, and
587989 and 587994 (`cn083`, `cn084`) on EPYC 7532. The runs of
[Prescribed paths](#prescribed-paths): the layout for M4 to M7, five
levels, `P = 3`, the first run's particle and window, `v = 0.05` on the
circle of radius 0.5 (`Ω = 0.1`, radiation reaction
`(Q²/12π)|ȧ| = 6.63·10⁻⁸`, written `F_RR` below), `g = 0.1` in hyperbolic
motion to `t = 0.50`. The two `d/16` circles (587992 with the term,
587933 without) ran through a closing of the SSH tunnel to Symmetry and
were collected whole once it was reopened.

**The circle's force, from the retarded field.** The tangential (`F_t`,
along `v`) and radial (`F_r`) components, each divided by the
radiation-reaction force along `v`, `(Q²/12π)ȧ·v̂ = -F_RR` (the script's
`rr`), so that `F_t/F_RR = 1` is radiation reaction opposing the motion
and a positive `F_r/F_RR` points inward, here and in the readings below;
averaged over every step of `t = 2` to 8, leaving out `0.25`
about each face crossing; `sd` is the standard deviation of the single
steps about that mean. Orders 2 and 3 give the same numbers to the
digits shown, in both series, so one row stands for both:

| `hₑ` | first series, `F_t/F_RR` | `F_r/F_RR` | with the `t′²` term, `F_t/F_RR` | `F_r/F_RR` | sd of `F_t` | sd of `F_r` | `F_n/F_RR` |
|---|---|---|---|---|---|---|---|
| `d/4` | 0.97 | 0.30 | 0.949 | 0.14 | 2.5 | 4.8 | -0.06 |
| `d/6` | 0.98 | 0.22 | 0.975 | 0.001 | 1.25 | 2.4 | -0.01 |
| `d/8` | 1.03 | 0.28 | 0.993 | -0.004 | 0.61 | 0.94 | -0.004 |
| `d/12` | 1.06 | 0.33 | 1.003 | 0.000 | 0.105 | 0.14 | -0.007 |
| `d/16` | 1.06 | 0.42 | 1.002 | 0.000 | 0.022 | 0.045 | -0.006 |

- **With the `t′²` term carried, the gate's two conditions hold at
  order 3:** the tangential force converges to radiation reaction, 0.95
  to 1.003, against `γ² = 1.0025` for the relativistic correction (see
  [the circle at `v = 0.2`](#prescribed-paths-1) below), and
  the radial force to zero, below 0.005 `F_RR` from `d/6` on. The single
  steps' scatter about the mean, the window's discretization error,
  falls at about second order to `d/8`, fourth to `d/12` and fifth to
  `d/16`.
- **Without it the radial force stayed at 0.2–0.4 `F_RR`,** 0.42 at
  `d/16`, and the tangential one drifted above 1 as the elements shrank
  (1.06 at `d/12` and `d/16`), as the reading below predicts.
- **Orders 2 and 3 agree** to 1% of `F_RR` and better at every
  resolution, in both series, in the force and in the error: at this
  speed and radius the order-3 terms, `ä = Ω²|a|` and `a³`, are too small
  for the grid to see, so the rates 1 and 2 cannot be told apart on the
  circle. Hyperbolic motion shows them (below).

**The exact remainder's force, read without evolving it**
(`--reading`, jobs 587930, 587934 and 587994): the circle's at `t = 0`
and hyperbolic motion's at `t = 0.50`, with the `t′²` term carried and
with it put back into the remainder, as in the first series, in units
of `F_RR` for the circle and absolute for hyperbolic motion. The first
series' diagnostic, which took the term out of the remainder in the
script, and the second series' readings with the term carried agree to
every digit printed:

| `hₑ` | `d/4` | `d/6` | `d/8` | `d/12` | `d/16` |
|---|---|---|---|---|---|
| circle `F_t/F_RR`, with the term | 1.051 | 1.041 | 1.033 | 1.021 | 1.012 |
| without it | 1.091 | 1.100 | 1.125 | 1.157 | 1.079 |
| circle `F_r/F_RR`, with the term | -0.005 | -0.004 | -0.003 | 0.000 | 0.002 |
| without it | 0.144 | 0.254 | 0.374 | 0.550 | 0.545 |
| hyperbolic `F_a`, with the term | -5.6e-10 | -5.6e-11 | -2.4e-10 | -7.9e-10 | -9.4e-10 |
| without it | 7.9e-7 | 7.6e-7 | 7.8e-7 | 1.38e-6 | 2.13e-6 |

- **The first series' radial force was the `t′²` term of `Φ_C`'s
  lab-slice re-expansion.** Without it, the circle's radial force read
  from the exact remainder grows with resolution, 0.14 to 0.55 `F_RR`,
  and hyperbolic motion's is `10⁻⁶`; with it they are below 0.005 `F_RR`
  and `10⁻⁹`. Its `r⁰` structure is not resolved by any `hₑ ≫ ℓ`, and the
  grid reads it the more strongly the finer it is, as `INSPIRAL.md`'s
  table says of any `r⁰` structure. Order 2 reads the same, to `10⁻³`.
- **With it the tangential reading converges to radiation reaction,**
  1.051 to 1.012 at `d/16`, against `γ² = 1.0025`; without it it is
  8–16% high and does not converge.

**Face crossings.** The largest `|F_t|` and `|F_r|` within 0.25 of a
crossing of the face plane `x = c + 0.5` (slow, at 0.011 across the
face) and of the `y` planes (at 0.04–0.05, the largest over them), in
units of `F_RR`, order 3 (order 2 gives the same), in the first series
and with the `t′²` term:

| `hₑ` | `x`, `|F_t|` | `x`, `|F_r|` | `y`, `|F_t|` | `y`, `|F_r|` | with the term: `x`, `|F_t|` | `x`, `|F_r|` | `y`, `|F_t|` | `y`, `|F_r|` |
|---|---|---|---|---|---|---|---|---|
| `d/4` | 136 | 612 | 810 | 445 | 129 | 581 | 839 | 461 |
| `d/6` | 40 | 184 | 192 | 163 | 32 | 147 | 187 | 145 |
| `d/8` | 22 | 64 | 48 | 27 | 34 | 75 | 81 | 45 |
| `d/12` | 11 | 56 | 25 | 20 | 4.1 | 19 | 14 | 4.4 |
| `d/16` | 8.9 | 31 | 27 | 18 | 5.1 | 4.4 | 1.6 | 0.9 |

- **Every crossing still gives an impulse above radiation reaction**
  with the term carried, lasting while the support straddles the face,
  `2ℓ` over the speed across it, 0.18 for the slow `x` crossing; at
  `d/4` the run steps through it as a smooth bump of 0.15 time units, not
  a single step. With the term the impulses fall with resolution, at
  about third to fourth order from `d/8` to `d/12` (the slow crossing's
  radial one 75 to 19, the `y` crossings' tangential one 81 to 14); in
  the first series the slow crossing's radial impulse stopped falling
  there, at 64 and 56. At `d/16` the slow crossing's radial impulse is
  4.4 with the term, a rate of about 5 from `d/12`, and 31 without; its
  0.25 shares a `y` crossing 0.16 later, so its row holds both. The
  four `y` crossings apart from it, and the two faster `x` crossings,
  give at most 1.6 `F_t` and 0.9 `F_r` with the term, 27 and 18
  without.
- **The likely cause** is the pairing over a support that straddles a
  face: `∫(∇ρ)Φ_r,h` holds the jump of `Φ_r,h` across the face times `ρ`
  on it, of size `Q[Φ_r,h]/ℓ`. Without the `t′²` term the jump of its
  unresolved `r⁰` structure did not shrink with `hₑ`; with it, the jump
  of the discretization error is what is left. The averaged reading
  below takes that term away, and with it the impulses.

**The averaged reading** (`--continuous`, now `--plain --both`; jobs
588208, `cn104`, `d/4` to `d/8`, and 588209, `cn083`, `d/12`, to
`t = 8`, and 588210, `cn108`, `d/16` to `t = 4`; 2026-11-02, with the
`t′²` term, order 3; `cn083` is an EPYC 7532, the others 7543). The
force as the pairing reads it is the same to the bit as in the runs
above; beside it, the force read from the field made continuous by
averaging shared nodes. The largest `|F_t|` and `|F_r|` within 0.25 of
the slow `x` crossing and of all the other crossings, in units of
`F_RR`, plain and averaged; then the averaged force's mean over the
window and the scatter of both:

| `hₑ` | slow `x`, plain | averaged | others, plain | averaged | averaged `F_t/F_RR` | `F_r/F_RR` | sd of `F_t`, plain → averaged | sd of `F_r` |
|---|---|---|---|---|---|---|---|---|
| `d/4` | 129 / 581 | 5.4 / 8.0 | 839 / 461 | 7.3 / 9.2 | 0.912 | 0.027 | 2.5 → 1.96 | 4.8 → 3.4 |
| `d/6` | 32 / 147 | 1.9 / 2.7 | 187 / 145 | 5.8 / 4.4 | 0.966 | 0.001 | 1.25 → 1.07 | 2.4 → 1.8 |
| `d/8` | 34 / 75 | 1.6 / 1.9 | 81 / 56 | 2.6 / 1.5 | 0.997 | 0.009 | 0.61 → 0.40 | 0.94 → 0.65 |
| `d/12` | 4.1 / 19 | 1.20 / 0.62 | 14 / 4.4 | 1.31 / 0.31 | 1.002 | 0.001 | 0.105 → 0.066 | 0.143 → 0.111 |
| `d/16` (to `t = 4`) | 5.1 / 4.4 | 1.18 / 0.20 | 1.5 / 0.34 | 1.08 / 0.10 | 1.003 | 0.000 | 0.030 → 0.015 | 0.067 → 0.027 |

The `d/16` row's mean and scatter are over `t = 2` to 4, where the plain
reading gives 1.003 and 0.003; its slow crossing's window also holds a
`y` crossing.

- **Averaging takes the impulses away.** They are 20 to 100 times
  smaller at every resolution, and from `d/12` on the largest `|F_t|`
  near a crossing, 1.1–1.3, is radiation reaction itself and its
  scatter, and `|F_r|` stays below 0.7. The slow crossing's radial
  impulse falls 8.0, 2.7, 1.9, 0.62 and 0.20 from `d/4` to `d/16`, at
  about third to fourth order from `d/8`. What is left is the jump of
  the gradient, which the support reads over the crossing as a step
  from one element's gradient to the other's, as the design's "Face
  crossings" estimates ([Prescribed paths](#prescribed-paths)).
- **The means do not change** beyond the scatter: from `d/8` on the
  averaged and the plain reading agree to 0.01 `F_RR`, and at `d/4`, where
  the scatter is twice the force, to 0.04. The scatter away from
  crossings falls by a third to a half, so most of it is not the faces.
- **These runs read through the averaging and wrote without it,** so
  their averaged force was not the gradient of the discrete interaction
  energy. The runs below write the source through it too ([The
  averaging](#the-averaging)).

**The averaged source and force** (the default,
[The averaging](#the-averaging); `--both`, jobs 588573, `cn092`, EPYC
7532, `d/4` to `d/8`, 588574, `cn099`, 7543, `d/12`, and 588575, `cn092`,
`d/16`, all to `t = 8`, with the `t′²` term, order 3). The force, and
the force read from the same field without the averaging (`plain`),
as in the table above:

| `hₑ` | slow `x`, force | plain | others, force | plain | `F_t/F_RR` | `F_r/F_RR` | sd of `F_t` | sd of `F_r` |
|---|---|---|---|---|---|---|---|---|
| `d/4` | 5.1 / 7.4 | 141 / 634 | 6.1 / 7.5 | 672 / 368 | 0.927 | 0.022 | 1.69 | 2.99 |
| `d/6` | 1.8 / 2.5 | 30 / 138 | 5.2 / 3.9 | 156 / 125 | 0.970 | 0.001 | 0.93 | 1.59 |
| `d/8` | 1.5 / 1.7 | 28 / 67 | 2.4 / 1.3 | 71 / 50 | 0.998 | 0.008 | 0.35 | 0.57 |
| `d/12` | 1.17 / 0.56 | 3.7 / 18 | 1.28 / 0.28 | 12 / 3.8 | 1.002 | 0.001 | 0.057 | 0.098 |
| `d/16` | 1.17 / 0.17 | 4.9 / 3.0 | 1.13 / 0.11 | 1.6 / 1.0 | 1.002 | -0.001 | 0.014 | 0.024 |

- **The gate's impulse condition holds from `d/12` on:** near every
  crossing the largest `|F_t|` is radiation reaction and its scatter,
  and `|F_r|` stays below 0.6 `F_RR`. The slow crossing's radial
  impulse falls 7.4, 2.5, 1.7, 0.56 and 0.17 from `d/4` to `d/16`.
- **Writing the source through the averaging helps a little more than
  reading through it alone:** the impulses and the scatter are 5–15%
  below the read-only runs', and the field itself jumps less, as the
  plain reading of it shows (28 and 67 at `d/8`'s slow crossing, against
  34 and 75 with the source written plain).
- **The means are the same,** 0.998 and 1.002 `F_RR` at `d/8` and `d/12`
  against `γ² = 1.0025`, and the radial force below 0.01.
- **It costs nothing measurable:** a step takes 0.896 s at `d/8` on an
  EPYC 7532 against 0.880 s without (job 587989), and 1.96 s at `d/12`
  on a 7543 against 2.00 s (587990). At `d/16` it took 5.06 s on a 7532,
  where the run without it had a 7543 (4.36 s, 587992), so the two are
  not compared.

**The circle from instantaneous data,** `(1 - W)Ψ̂`, in the first series
(job 587929, order 3, averages over 2 time units): at `d/4` `F_t/F_RR`
is -0.1 to 0.2 to `t = 8`, where the run from the retarded field has 0.9
to 1.2, then falls, -0.1 to -0.7 at `t = 10–18`, -1.6 at 20, -2.9 at 30,
and back to -1.1 at 38, and `F_r/F_RR` falls from about 0.3 to -7.2 at
38; at `d/8`, to `t = 16`, `F_t/F_RR` is 0.0 to 0.1 to `t = 8` and -0.1
to -0.6 from there, and `F_r/F_RR` 0.2 to 0.5 throughout (the first
series' radial offset). The junk does not
leave: the instantaneous field lacks the radiation-reaction field near
the particle for at least `t ≈ 8`, and what arrives from `t ≈ 10` pushes
the force the other way, by more as time goes on. Where it comes from
is not measured apart: the near zone's edge at `1/Ω = 10`, beyond which
`Ψ̂`'s near-field terms, which the instantaneous data carry everywhere,
no longer resemble the retarded field, and the coarse-fine face at 4,
whose reflection of the start-up junk returns from about `t ≈ 8`, both
fit. Neither is radiation reaction within the clean time of the
layout, so the convergence series starts from the retarded field.

**Hyperbolic motion.** The remainder's force along the acceleration,
`F_a`, at times `t` (where `v = gt`), in the first series and with the
`t′²` term:

| `hₑ` | order | first series, `t = 1/4` | `t = 1/2` | with the term, `t = 0` | `t = 1/8` | `t = 1/4` | `t = 1/2` |
|---|---|---|---|---|---|---|---|
| `d/4` | 3 | 1.2e-7 | 7.0e-7 | -7.8e-12 | -3.5e-10 | -5.2e-11 | -2.2e-8 |
| `d/6` | 3 | 2.1e-7 | 1.18e-6 | -3.8e-12 | -3.2e-10 | -1.24e-9 | -8.3e-9 |
| `d/8` | 3 | 2.8e-7 | 1.50e-6 | -2.1e-12 | -3.4e-10 | -1.34e-9 | -2.3e-9 |
| `d/12` | 3 | 3.8e-7 | 1.68e-6 | -7.0e-13 | -3.5e-10 | -1.34e-9 | -3.6e-9 |
| `d/16` | 3 | 4.2e-7 | 1.64e-6 | -7.3e-13 | -3.7e-10 | -1.33e-9 | -2.8e-9 |
| `d/4` | 2 | 1.2e-7 | 7.0e-7 | 1.73e-9 | 2.2e-9 | 2.1e-9 | -2.0e-8 |
| `d/8` | 2 | 2.9e-7 | 1.51e-6 | 1.12e-9 | 1.4e-9 | 9.4e-11 | -7.1e-11 |
| `d/12` | 2 | 3.8e-7 | 1.68e-6 | 5.6e-10 | -6.1e-11 | -8.3e-10 | -2.6e-9 |

- **With the `t′²` term the force along the acceleration falls by two
  to three orders,** from `1.6·10⁻⁶` to a few `10⁻⁹` at `t = 1/2`. What
  is left with order 3 grows as `t²`, that is as `v²`, and is the same at
  every resolution from `d/6` on, `-1.34·10⁻⁹` at `t = 1/4`: a
  continuum force of the remainder, not a grid error, from the parts of
  the lab slice not carried yet (M5's) or the finite-size terms beyond
  them. M5 settled it: it was the lab slice (below). Without the term
  the force grew as `v²` and with resolution until `d/12`, the term's
  reading.
- **At `t = 0` the rates are those of "Why the near field must be
  analytic".** There the remainder is the time-symmetric field beyond
  the orders carried, and nothing has evolved: with order 2 the force
  falls at first order, `1.7·10⁻⁹` to `5.6·10⁻¹⁰` from `d/4` to `d/12`
  (rate 1.0), and with order 3 at second order, `7.8·10⁻¹²` to
  `7.0·10⁻¹³` (rate 2.2), where it stops at `d/16`. After the start the
  `v²` force above covers them.
- **`Φ_r + Φ_p` is the retarded field away from the particle.** The
  error of `(Φ_r, Π_r)` at `t = 1/2` in the ball `R₁` without the ball of
  radius 1/4 about the particle is the same in both series: `3.3·10⁻⁶`,
  `9.4·10⁻⁷`, `2.8·10⁻⁷`, `1.2·10⁻⁷` and `8.7·10⁻⁸` from `d/4` to `d/16`
  with order 3, falling by 12 from `d/4` to `d/8`, against an exact
  remainder of `7.7·10⁻⁷` there in the first series and `9.7·10⁻⁸` with
  the term (whose part of the remainder is now in the particle field).
  With order 3 the error of `Φ_r` alone stops at `2.7·10⁻⁸` at every
  resolution, where order 2's falls to `1.4·10⁻⁹`: the bracket then
  omitted `d⁴a·∂_äΦ⁽³⁾`, and in hyperbolic motion `d⁴a = 45g⁵` at
  `t = 0`, a source error of about `3·10⁻⁷r²` over the window, which over
  `t = 1/2` leaves about this much in `Φ_r`. On the circle at `v = 0.05`
  `d⁴a` is `Ω⁴|a| = 5·10⁻⁷`, a thousand times smaller. The bracket holds
  it since the trajectory carries `a⃜` ([The particle](#the-particle));
  these runs have not been repeated with it.
- **The first series' `d/8` order-3 row is job 587903's,** run before
  the far kernels moved to the ball's blocks and before the retarded
  field's root-finding was made type-stable, which changed neither.

**The cost,** seconds per call at 64 threads, the least of three after
a warm-up, order 3, with the `t′²` term (EPYC 7543; `d/12` from the
circle, the others from hyperbolic motion, which costs the same), and the
first series' (7543, but `d/16` on a 7532):

| `hₑ` | `d/4` | `d/6` | `d/8` | `d/12` | `d/16` |
|---|---|---|---|---|---|
| nodes | 9.4M | 31.9M | 75.5M | 255M | 604M |
| `inspiral_rhs!` | 0.057 | 0.099 | 0.179 | 0.417 | 0.905 |
|   `wave_rhs!` | 0.0059 | 0.028 | 0.073 | 0.190 | 0.452 |
|   `project_source!` | 0.051 | 0.070 | 0.103 | 0.225 | 0.452 |
| RK4 step | 0.24 | 0.42 | 0.74 | 1.96 | 4.33 |
| first series, step | 0.20 | 0.38 | 0.68 | 1.83 | 4.75 |
| first series, `project_source!` | 0.042 | 0.062 | 0.087 | 0.189 | 0.475 |
| before the far kernels' change, step | | | 1.40 | 4.64 | |
| before it, `project_source!` | | | 0.269 | 0.892 | |

- **The `t′²` term costs the source 18–20%** (0.087 to 0.103 s at `d/8`
  and 0.189 to 0.225 s at `d/12`, both on 7543s), a fifth invariant on
  the nested dual numbers, and a step 7–9%. On a 7532 the source at
  `d/8` takes 0.134 s.
- **The far kernels over the ball's blocks** cut the source by 3.1 at
  `d/8` and 4.7 at `d/12` and a step by 2.1 and 2.5: the "before" rows
  are job 587903, on `cn093` like 587926's `d/8`. The source's cost is
  now of the ball's blocks, as on M3's uniform box (0.112 s at `d/8` on
  its 7.1M nodes), and no longer of the forest
  ([Nested boxes](#nested-boxes-1)).
- **A circle to `t = 8`** takes 2048 steps at `d/8`, about 30 minutes,
  and 4096 at `d/16`, about 5.5 hours.

**Hyperbolic motion with the lab slice** (M5; branch
`inspiral-m5-labslice` against `main` at `16217a9`, 2026-11-05,
Julia 1.13.3, 64 threads, EPYC 7543 throughout: readings jobs 590189–91
and 590195–97, evolutions 590192–94 and 590198–200, on `cn097`, `cn106`
and `cn110`). The layout and `g = 0.1` as above, at the times where
`v = 0.05`, 0.1 and 0.2 (`t = 0.501`, 1.005 and 2.041). The exact
remainder's force along the acceleration, read without evolving it
(`--reading`), with the lab slice carried and on `main`:

| `hₑ` | order | `v = 0.05` | 0.1 | 0.2 | `main`, 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|---|---|
| `d/4` | 3 | -4.2e-12 | -7.0e-12 | 2.3e-12 | -5.7e-10 | -8.2e-10 | 3.7e-9 |
| `d/6` | 3 | -1.4e-12 | -5.9e-12 | -4.0e-12 | -6.0e-11 | -2.9e-9 | -9.9e-9 |
| `d/8` | 3 | -6.0e-13 | -1.3e-12 | 2.5e-12 | -2.4e-10 | -1.3e-9 | 1.3e-8 |
| `d/12` | 3 | -6.6e-13 | 1.5e-12 | 7.3e-13 | -7.9e-10 | 3.6e-9 | 1.0e-8 |
| `d/4` | 2 | 1.1e-9 | -2.1e-9 | -3.3e-10 | 5.0e-10 | -3.6e-9 | 1.7e-9 |
| `d/6` | 2 | 4.9e-10 | -1.2e-9 | -1.5e-9 | 3.7e-10 | -4.6e-9 | -1.3e-8 |
| `d/8` | 2 | -6.8e-11 | -1.6e-10 | -1.1e-9 | -3.7e-10 | -1.7e-9 | 1.1e-8 |
| `d/12` | 2 | -6.9e-10 | -7.7e-10 | -2.2e-10 | -1.5e-9 | 2.6e-9 | 9.5e-9 |

- **The `v²` force is gone at order 3.** With the lab slice the reading
  is a few `10⁻¹²` at every speed and resolution, the size of the
  `t = 0` reading above, where `main`'s grows with `v` to `10⁻⁸` at
  `v = 0.2` and does not fall with resolution. So `main`'s force was the
  continuum force of the lab slice it did not carry, as M4 guessed. The
  force across the acceleration reads the same: at most `5·10⁻¹²` with
  the lab slice, up to `4·10⁻⁸` on `main`.
- **Order 2 reads about `10⁻⁹`** at every speed, with or without, since
  it does not carry `Λ₃`; with the lab slice it no longer grows with `v`.

**The evolutions** to `t = 2.041` (`v = 0.2`) at `d/4` and `d/8`, orders
2 and 3, from the retarded field. The field's error is `main`'s to
three digits at every time (`err_R1` `2.4·10⁻⁷` at `t = 1/2` and
`6.1·10⁻⁷` at the end at `d/8`, order 3), so the lab slice's terms are
below the evolution's own error away from the particle. The force along
the acceleration, every step, order 3:

| `t` | 0.125 | 0.25 | 0.5 | 1.0 | 1.5 | 2.04 |
|---|---|---|---|---|---|---|
| `d/8`, lab slice | -1.9e-11 | -1.5e-10 | 8.5e-10 | -1.0e-8 | -6.9e-8 | -2.5e-8 |
| `d/8`, `main` | -2.1e-10 | -8.2e-10 | -7.4e-10 | -9.6e-9 | -5.1e-8 | -2.3e-8 |
| `d/4`, lab slice | 2.8e-11 | 1.3e-9 | -2.3e-8 | -6.6e-8 | -1.7e-7 | -4.9e-8 |
| `d/4`, `main` | -2.3e-10 | 4.1e-10 | -2.6e-8 | -6.8e-8 | -1.7e-7 | -1.9e-8 |

- **Up to `t ≈ 1/4` the evolved force is the reading's,** five to ten
  times below `main`'s at `d/8`. After that both grow alike to
  `10⁻⁸`–`10⁻⁷`, and the force across the acceleration with them,
  `3·10⁻⁷` at `d/4` and `3.5·10⁻⁸` at `d/8` averaged over `t = 1/2` to 2,
  falling by 8.5 from `d/4` to `d/8`: the evolved field's
  discretization error, which the exact remainder does not have. The
  evolutions therefore cannot show the lab slice beyond `t ≈ 1/4` at
  these resolutions; the readings do.
- **The cost**, seconds per call at 64 threads after a warm-up (each
  job's own node; the order-3 `d/8` pair on `cn097` and `cn110`):

| `hₑ`, order | `project_source!` | `main` | RK4 step | `main` |
|---|---|---|---|---|
| `d/4`, 3 | 0.394 | 0.053 | 1.64 | 0.25 |
| `d/4`, 2 | 0.133 | 0.038 | 0.59 | 0.21 |
| `d/8`, 3 | 0.845 | 0.103 | 3.71 | 0.75 |
| `d/8`, 2 | 0.273 | 0.074 | 1.44 | 0.63 |

  The source costs 8.2 times `main`'s at order 3 and a step 4.9 times,
  as the per-point measurement above predicts ([The near
  field](#the-near-field)). A circle to `t = 8` at `d/8` would take
  about 2.1 hours rather than 30 minutes, and at `d/16` about a day.
  These are before the two fixes below, which bring the step at `d/8`
  to 2.85 s, a circle to `t = 8` to about 1.6 hours.
- **The full suite on Symmetry** (job 590202, `cn108`, EPYC 7543) took
  60 minutes on one thread, 61 with `--check-bounds=yes` and 28 on four
  threads, mostly compiling the `BigFloat` particle tests; with the two
  fixes below (job 591958, `cn094`, EPYC 7543) 60, 61 and 21 minutes;
  with the shared powers (job 592135, `cn087`, the slower EPYC 7532) 67,
  67 and 25 minutes, all passing.

**Where the lab slice's projection goes** (`bin/projection.jl`, the
first run of [The transfer's cost](#the-transfers-cost), `d/8`; job
591880, `cn095`, EPYC 7543, 64 threads pinned, 2026-11-06, the branch at
orders 0–3 and `main` at order 3 in the same job). Seconds, the least of
three; the source in µs per point, both particles, one thread, in the
inner ball:

| | order 0 | 1 | 2 | 3 | `main`, 3 |
|---|---|---|---|---|---|
| source, µs | 0.69 | 1.01 | 2.22 | 5.72 | 0.48 |
| projection, off the grid | 0.290 | 0.400 | 0.915 | 2.175 | 0.211 |
|   far | 0.124 | 0.179 | 0.409 | 1.008 | 0.099 |
|   graded | 0.038 | 0.057 | 0.124 | 0.288 | 0.026 |
|   near | 0.132 | 0.181 | 0.340 | 0.810 | 0.079 |
| projection, on corners | 0.243 | 0.325 | 0.705 | 1.657 | 0.167 |
|   near | 0.067 | 0.096 | 0.179 | 0.407 | 0.039 |

The far rule evaluates 6.72M points, the graded 2.66M and the nested
1.58M off the grid (2.54M on corners), as in M2. Of the nested rule's
points 27 648 lie inside a particle's support off the grid and 221 184
on corners: 0.25% and 1.9% of all the projection's points.

- **Each pass costs ten times `main`'s,** as the source does at order 3
  (5.72 against 0.48 µs); the far rule is half the projection, the
  nested rule a third off the grid.
- **A quarter of the order-3 source, and nearly all of order 0's, was
  `ParticleSource`'s loop over the particles,** which copied each
  12.9 KB `ParticleJets` for every point: on the laptop the source cost
  843 ns at order 0 and 2779 ns at order 3 through it, 35 and 2006 ns
  with the particles indexed by constants and the call inlined, and 306
  and 2244 ns with the loop unrolled through `map`; in the window's
  transition 3198 and 2520 ns at order 3. `main`'s jets were small
  enough that the copy did not show. The call now sums the particles by
  constant index with `s` passed, not captured, and is itself not
  inlined (36 and 1979 ns): inlined, it made the source differ by an ulp
  between two projections the compiler compiled apart.
- **The nested rule was not spread over the threads:** its 1.58M points
  take 0.14 s of source on 64 threads and its own work about 0.07 s
  (`main`'s near pass less its source), against 0.81 s. Its 1 664 items,
  the points of each element's outermost line, are fine enough (the
  largest is 0.46% of the work), but `Threads.@threads :dynamic` cut them
  into one contiguous chunk per thread, and the items near a particle,
  which lie together, went to one or two chunks. They are now handed out
  one at a time (`:greedy`). Splitting the items over the first two
  lines instead was tried and dropped: it allocated 3.2 GiB per call,
  against 107 MiB, and gained nothing on four threads.
- **The graded rule** takes 0.29 s against 0.24 s for its evaluations
  spread evenly, and **the far rule** 1.01 s against about 0.7 s,
  counting the transition's evaluations at the laptop's 15% more.

**After the two fixes** (job 591952, `cn094`, EPYC 7543, 2026-11-06; the
branch before them, with them, and `main`, one after another on the
node; off the grid; the step of hyperbolic motion at `d/8` as above):

| | before, order 3 | with them, order 3 | `main`, 3 | before, order 0 | with them, 0 | `main`, 0 |
|---|---|---|---|---|---|---|
| source, µs | 5.74 | 5.01 | 0.48 | 0.69 | 0.087 | 0.064 |
| projection | 2.182 | 1.343 | 0.212 | 0.304 | 0.043 | 0.058 |
|   far | 1.022 | 0.890 | 0.101 | 0.125 | 0.024 | 0.020 |
|   graded | 0.309 | 0.265 | 0.027 | 0.038 | 0.006 | 0.005 |
|   near | 0.822 | 0.166 | 0.079 | 0.131 | 0.008 | 0.022 |
| hyperbolic step | 3.74 | 2.85 | | | | |
|   `project_source!` | 0.827 | 0.624 | | | | |

- **The projection at order 3 costs 38% less, and a step 24% less;**
  it is now 6.3 times `main`'s, the step 3.8 times (0.75 s, job 590199).
  The nested rule takes five times less, 0.17 s, about what its
  evaluations and its own work take; at order 0 it is now cheaper than
  `main`'s, which had the same chunking.
- **What is left is the source's arithmetic,** 5.0 µs a point for both
  particles at order 3 against 0.48 on `main`, two thirds of it in the
  far rule. A far rule of `q = P + 1` does not pay: the far rule's
  points are the window's, where `q = 4` errs by `10⁻⁵`–`4·10⁻⁴`
  relative, and the 24 elements inside `R₁` where it would do are 0.08%
  of them ([Quadrature](#quadrature), "The window's edge"). All of the
  far and graded rules' points, and 98% to 99.75% of all, lie outside
  the particles' supports, where each of the lab slice's groups is
  already `r^p` times a polynomial in `ℓ²/q`.

**The shared powers** (job 592110, `cn087`, EPYC 7532, 2026-11-06; the
branch before and with them and `main`, one after another on the node,
as above; this node is slower than the one above). The generated lab
slice forms the powers of `v·y`, `α′·y` and `r` once per evaluation
rather than in every group ([The near field](#the-near-field)):

| | before, order 3 | with them, 3 | `main`, 3 | before, 0 | with them, 0 |
|---|---|---|---|---|---|
| source, µs | 6.68 | 4.82 | 0.67 | 0.105 | 0.105 |
| projection | 1.668 | 1.240 | 0.281 | 0.045 | 0.046 |
|   far | 1.120 | 0.856 | 0.135 | 0.028 | 0.029 |
|   graded | 0.322 | 0.238 | 0.036 | 0.007 | 0.007 |
|   near | 0.195 | 0.151 | 0.110 | 0.008 | 0.008 |
| hyperbolic step | 3.47 | 2.71 | | | |
|   `project_source!` | 0.775 | 0.585 | | | |

- **The projection at order 3 costs 26% less, and a step 22% less;**
  the projection is now 4.4 times `main`'s on this node. The source
  costs 28% less here, where on the laptop it costs 43% less (940 to
  540 ns for one particle outside it).
- **What is left** is the order-3 term on the bracket's dual numbers,
  274 of the 540 ns on the laptop, most of it its polynomials in
  `ℓ²/q`. Far from a particle their later coefficients do not
  matter: at points from `300ℓ` to `900ℓ` out the first four reproduce
  the term to roundoff, and the term costs 190 ns with them. Where to stop needs a bound
  relative to the whole field rather than to each group, whose
  point-limit coefficient can vanish: against the largest point-limit
  contribution, a later coefficient's reaches 180 times it at order 3
  and `3·10⁵` times at order 1, where the point limit vanishes for some
  directions **(open)**.

**Horner written out** (job 595813, `cn107`, EPYC 7543, 2026-11-11;
`bin/projection.jl --hdiv=8`, order 3, 64 threads; after and before
one after the other on the node, before as the old `_lab_evaluate`
defined over the new). The generated lab slice writes each group's
polynomial as a `muladd` chain and nests its products, instead of
calling `evalpoly` and an n-ary `*` ([The near field](#the-near-field)),
with the same results to the bit:

| | before | after |
|---|---|---|
| source, µs | 3.70 | 2.05 |
| source inside a support, µs | 3.58 | 1.84 |
| projection | 1.092 | 0.753 |
|   far | 0.676 | 0.506 |
|   graded | 0.180 | 0.115 |
|   near | 0.169 | 0.105 |

- **The projection costs 31 % less and the source 45 % less;** the far
  rule 25 % less, the graded and nested rules 36 and 38 %.
- **This node is faster than `cn087`**, on which the far rule took
  0.856 s before; held to the same node and code, one H200 runs the far
  rule 9.3 times faster than 64 cores ([Threads on
  Symmetry](#threads-on-symmetry)).

**The circle at `v = 0.2`** (M5; `--v=0.2`, Julia 1.13.3, 64 threads).
Orders 2 and 3 without `a⃜`, branch `inspiral-m5-labslice` at `31d065b`,
2026-11-07: jobs 592979, `cn091`, EPYC 7532, `d/4` and `d/6`; 592980,
`cn103`, 7543, `d/8`; 592981, `cn112`, 8534P, `d/12` at order 3; 592982,
`cn095`, 7543, `d/12` at order 2; 592983, `cn103`, and 592984, `cn108`,
7543, `d/16` at orders 3 and 2. Order 3 with `a⃜`, 2026-11-08: jobs
593531, `cn103`, `d/8`; 593554, `cn103`, `d/4` and `d/6`; 593555,
`cn107`, `d/12`; 593556, `cn094`, `d/16`; all EPYC 7543. The circle of
[Prescribed paths](#prescribed-paths) from its retarded field, the
radius 0.5 kept, so `Ω = 0.4`, `|a| = 0.08`, `|ȧ| = 0.032` and
`F_RR = (Q²/12π)|ȧ| = 4.24·10⁻⁶`; to `t = 8`, half an orbit. The forces
in units of `F_RR` as above, averaged over every step of `t = 3` to 8;
no crossing is left out, since at this speed the support crosses a face
in a step or two and the averaged reading leaves no impulse above the
scatter. At `t = 0` every run reads `F_t = 1.0417`, and `F_r` is
0.0024–0.0030 at order 2 and below `10⁻⁴` at order 3; `F_n` stays below
`5·10⁻⁴` throughout. `sd` is the single steps' scatter about the mean,
the same at both orders and with or without `a⃜`; `Φ` the error of `Φ_r`
in the clean ball at `t = 8`:

| `hₑ` | order 2, `F_t/F_RR` | `F_r/F_RR` | order 3, `F_t/F_RR` | `F_r/F_RR` | with `a⃜`, `F_t/F_RR` | `F_r/F_RR` | sd of `F_t` | sd of `F_r` | `Φ`, order 2 | order 3 | with `a⃜` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `d/4` | 1.0389 | 0.0075 | 1.0407 | -0.0256 | 1.0392 | -0.0014 | 0.034 | 0.107 | 3.3e-7 | | 3.2e-7 |
| `d/6` | 1.0417 | 0.0062 | 1.0432 | -0.0243 | 1.0417 | -0.0001 | 0.018 | 0.031 | 6.0e-8 | | 5.9e-8 |
| `d/8` | 1.0414 | 0.0050 | 1.0430 | -0.0243 | 1.0415 | -0.0001 | 0.0065 | 0.013 | 1.3e-8 | 2.5e-6 | 1.3e-8 |
| `d/12` | 1.0417 | 0.0037 | 1.0432 | -0.0242 | 1.0417 | -0.00003 | 0.0010 | 0.002 | 1.9e-9 | | 1.8e-9 |
| `d/16` | 1.0417 | 0.0029 | 1.0432 | -0.0242 | 1.0417 | -0.00001 | 0.0003 | 0.0005 | 4.9e-10 | | 4.9e-10 |

- **The tangential force is `γ²F_RR`, 1.0417.** For the force the
  code reads, `F = -(Q/γ)(∇̄Φ_r + vΠ̄_r)`, the regular field
  `∂_μΦ_R = (Q/12π)(ȧ_μ - a²u_μ)` gives on the circle, where `a⁰` and
  `ȧ⁰` vanish, `∇Φ_R = (Q/12π)(γ³ȧ - a²γv)` and `Π_R = (Q/12π)a²γ`; the
  `a²` parts cancel, and `F = -γ²(Q²/12π)ȧ`. So the relativistic
  correction is `γ² - 1`: 4.2% here, 0.25% at `v = 0.05`, where the
  earlier blocks' 1.002–1.003 agree with `γ² = 1.0025` rather than
  `γ⁴ = 1.005`, against which they were first set. With `a⃜` it is
  1.0417 to five digits from `d/12` on, at order 2 as at 3.
- **M5's gate holds with `a⃜`:** at order 3 the radial force converges to
  zero, `-0.0014` at `d/4` and below `10⁻⁴` from `d/6` on, within the
  scatter's error of the mean, and the tangential one to `γ²F_RR`, as at
  `v = 0.05`.
- **At order 2 the radial force falls with resolution,** 0.0075 to
  0.0029 from `d/4` to `d/16`, at a rate of about 0.6 to 0.8, 30 to 300
  times order 3's: this circle tells the two orders apart, which the one
  at `v = 0.05` could not. The field's error does not; it is the same
  at both orders, falling at about fourth to fifth order, so it is the
  evolution's, not the source's.
- **At order 3 without `a⃜` the radial force converged to `-0.024 F_RR`,**
  not to zero, the same at every resolution from `d/6` on, after a
  transient at `t = 1`–3 (`F_t` up to 1.058, `F_r` to -0.032) that also
  did not depend on `hₑ`. The continuum source was wrong: along the
  exact circle, `S` minus the exact `□(WΨ̂) + ρ` was `-6.3·10⁻⁷` against
  `S = -8.3·10⁻⁷` at `|x - z| = 0.58`, and `6.9·10⁻⁷` against
  `-4.8·10⁻⁶` at 1.2, where `S` and the residual of the path's Taylor
  polynomial agreed to `10⁻⁷²`; order 2's was exact, and at `v = 0.05`
  the difference was `10⁻¹⁰`. The Taylor polynomial stopped at `a⃛`, so
  `C`'s `ä` had no second time derivative ([The particle](#the-particle)).
  With `a⃜` the source is the exact residual to `10⁻⁴⁰` (a test), the
  transient is gone (`F_t` within 0.002 of 1.0417 over each of
  `t = 1`–2 and 2–3 from `d/6` on), and the field's error at `d/8` falls
  from `2.5·10⁻⁶` to order 2's.
- **A step** takes 0.58, 1.18, 2.25, 6.09 and 13.3 s at order 3 from
  `d/4` to `d/16` on an EPYC 7543, against 1.02 s at order 2 at `d/8`
  and 6.3 s at `d/16`; carrying `a⃜` costs nothing measurable (2.22 s
  without it at `d/8`). The `d/16` order-3 run took 16 hours.

### The equations of motion

`bin/symmetry/dynamic.sh` on Symmetry, 2026-11-19 and 20, Julia 1.13.4,
64 threads pinned, one AMD node per job: the series, jobs 606324 to
606328 (`cn104`, `cn096`–`cn099`, EPYC 7543), the solve as it was before
the Jacobian was found again after the hand-over; and on the code with
that change, job 606429 (`cn097`, EPYC 7543) and the conditioning runs
606769 and 606770 (`cn090`, `cn091`, EPYC 7532). The layout is
[Prescribed paths](#prescribed-paths-1)'s: five levels, `P = 3`, the
first run's particle and window, the circle of radius 0.5 at `v = 0.05`
(`F_RR = 6.63·10⁻⁸`) and at `v = 0.2` (`F_RR = 4.24·10⁻⁶`), both from
the circle's retarded field, to `t = 8`. The particle is held by the
spring of that circle (`spring_circle`), and the force takes over over
`onset = 2` with `n2 = 4`, or at once (`onset = 0`); the prescribed
circle runs on the same grid and steps (`--prescribed`). The spring at
`d/12` ran out of its eight hours at `t = 6.90`.

**The spring's force is the circle's.** The forces in units of `F_RR`
with Prescribed paths' signs (`F_t/F_RR = 1` is radiation reaction),
averaged over `t = 2` to 8 (to 6.9 at `d/12`), leaving out `0.25` about
each face crossing, `sd` the single steps' scatter of the spring's; and
the spring's force minus the circle's step by step over the same
times, rms and largest:

| `hₑ` | spring `F_t` | `F_r` | circle `F_t` | `F_r` | sd of `F_t` | sd of `F_r` | `ΔF_t` rms, max | `ΔF_r` rms, max |
|---|---|---|---|---|---|---|---|---|
| `d/4` | 0.921 | -0.044 | 0.926 | -0.022 | 1.69 | 2.99 | 0.068, 0.33 | 0.25, 0.75 |
| `d/6` | 0.973 | -0.002 | 0.972 | -0.002 | 0.93 | 1.59 | 0.010, 0.041 | 0.026, 0.084 |
| `d/8` | 0.998 | -0.008 | 0.998 | -0.008 | 0.35 | 0.57 | 0.007, 0.018 | 0.013, 0.035 |
| `d/8`, `onset = 0` | 0.998 | -0.008 | 0.998 | -0.008 | 0.35 | 0.57 | 0.007, 0.018 | 0.015, 0.037 |
| `d/12` | 1.002 | -0.002 | 1.002 | -0.002 | 0.059 | 0.106 | 0.002, 0.005 | 0.002, 0.005 |
| `d/8`, `v = 0.2` | 1.041 | 0.001 | 1.041 | 0.000 | 0.005 | 0.008 | 0.002, 0.005 | 0.002, 0.006 |

- **M6a's condition holds:** the particle that moves under its forces
  reads the prescribed circle's force at every resolution, and the two
  part by less than the scatter of either, falling with `hₑ` to
  `0.002 F_RR` at `d/12`. The means converge as the circle's of
  Prescribed paths did, to `F_t = F_RR` and `F_r = 0` at `v = 0.05`,
  and to `γ²F_RR = 1.0417` at `v = 0.2`. Today's circle scatters less
  than Prescribed paths' (1.69 against 2.5 at `d/4`), whose series ran
  before the averaging of [The averaging](#the-averaging), probably the
  reason; not checked.
- **What the force moves it by:** by `t = 8` the orbit's radius has
  fallen by `5`–`10·10⁻⁷` and its speed by `3.5`–`4.3·10⁻⁷` at
  `v = 0.05`, and by `4.4·10⁻⁵` and `1.4·10⁻⁵` at `v = 0.2`, against
  `10⁻¹²` and roundoff for the prescribed circle: radiation reaction
  slowing a particle that the spring holds, of the size of `F_RR t/M`.
  Not yet compared with the spring's orbit under radiation reaction in
  closed form.
- **The hand-over is clean either way:** after `t = 2` the abrupt one
  and the ramp of `onset = 2` cannot be told apart at `d/8`; during its
  first half time unit the abrupt one's `F_t` departs from the circle's
  by up to `0.009 F_RR`, the ramp's by less than `5·10⁻⁴`.
- **An earlier comparison read a gap of several `F_RR`** after
  `t ≈ 0.5` at `d/4`. It compared against M4's records of the circle,
  which predate M5; against the circle on today's code the gap is the
  table's.

**The `ä` system's conditioning** (the code with the Jacobian found
again, `v = 0.05`, `onset = 0`, `t = 0` to 0.25): `cond(∂Ë/∂ä) = 1` to
the digits printed, and `δm_h/M`, the norm of `∂Ë/∂ä − MγI` over `M`,

| `hₑ` | `d/4` | `d/6` | `d/8` | `d/12` |
|---|---|---|---|---|
| `δm_h/M`, median | `7.2·10⁻¹⁰` | `7.2·10⁻¹⁰` | `7.2·10⁻¹⁰` | `7.2·10⁻¹⁰` |
| largest | `1.0·10⁻⁹` | `1.0·10⁻⁹` | `1.1·10⁻⁹` | `1.1·10⁻⁹` |

- **The grid's self-inertia does not grow as `hₑ` falls,** against
  `INSPIRAL.md`'s estimate `δm_h ~ Q²/hₑ`: with order 3 carried, the
  source's dependence on `ä` cancels near the particle, and what is
  left does not see the elements. So M6a's gate, an ill-conditioned
  `ä` system, does not fire, and the stability question's part that
  M6a can answer is answered for this particle: the solve is no nearer
  singular on a finer grid.
- **Later in a run the recorded `δm_h/M` is 1–2·10⁻⁸** at `v = 0.05`
  (job 606429 after the ramp, and the series' `onset = 0` run) and up
  to `6·10⁻⁷` at `v = 0.2`. The solve keeps its Jacobian while the
  chord iteration converges, and the record measures it against the
  current `γ`: a speed that has moved by `4·10⁻⁷` moves `γ` by
  `2·10⁻⁸`. Probably that, not the self-inertia; not checked.
- **The series' runs with `onset = 2` recorded the blend's Jacobian,**
  `δm_h/M = γ − 1 = 1.252·10⁻³` and `2.06·10⁻²` at every step, since the
  solve then kept the first step's for good (`HISTORY.md`, 2026-11-19).
  With it Newton took a median of 4 iterations and up to 8 (11 at
  `v = 0.2`); found again after the ramp, 3 and up to 4, as with
  `onset = 0` throughout. The source was projected once per solve in
  every run.

**Cost**, seconds per step on 64 threads, the series' (EPYC 7543):

| `hₑ` | nodes | spring | circle | difference |
|---|---|---|---|---|
| `d/4` | `9.4·10⁶` | 2.83 | 0.52 | 2.3 |
| `d/6` | `3.2·10⁷` | 3.65 | 0.93 | 2.7 |
| `d/8` | `7.5·10⁷` | 5.06 | 1.71 | 3.4 |
| `d/12` | `2.5·10⁸` | 10.85 | 4.71 | 6.1 |
| `d/8`, `v = 0.2` | `7.5·10⁷` | 5.78 | 1.73 | 4.1 |

The solve near the particle costs the same at every `hₑ`, about 2 s per
step; what grows is `LΠ`, a second `wave_rhs!` over the whole mesh in
each of RK4's four stages, about the circle's step again at `d/12`.
`LΠ` is read only on the support's elements and their neighbours, so a
Laplacian of `Π_r` on those alone would take the growing part away
**(proposed)**.

### The flux

**The retarded field against the dipole power** (`bin/flux.jl`, on the
laptop, seconds): a charge `Q = √0.005` on a circle of radius 0.5 about
the spheres' centre, through spheres of radius 4, 6, 8 and 12 at
`t = 0` and `1.3`, `nθ = 24`. Every sphere and both times give the same
flux to the digits printed, and `F/P − 1` is `γ⁴ − 1`:

| `v` | `F/P − 1` | `γ⁴ − 1` |
|---|---|---|
| 0.05 | `5.0188·10⁻³` | `5.0188·10⁻³` |
| 0.1 | `2.0304·10⁻²` | `2.0304·10⁻²` |
| 0.2 | `8.5069·10⁻²` | `8.5069·10⁻²` |

So the flux is `γ⁴Q²a²/12π`, and the dipole formula holds to `O(v²)`.

**The grid against the retarded field** (`jobs/flux.jl`, Symmetry,
2026-11-20, job 607078 on one H200 of `cn111`, `Float64`, the three runs
in turn in 2 h 10 min): M8e's circle in the ball, `v = 0.2`, radius 0.5
about `o`, from the retarded field (`--data=retarded`, `rx1 = 100`), three
levels, `R1 = 50`, to `t = 32`; the flux every `1/16` through spheres
about the cube's centre, `1.7·10⁻²` from the circle's. Over the two
whole orbits from `t = 0`, the mean of the grid's flux against the mean
of the retarded field's at the same points, and the largest pointwise
error, relative, with the orders between successive resolutions:

| `R` | `d/4` mean | `d/6` | `d/8` | orders | `d/4` max | `d/6` | `d/8` | orders |
|---|---|---|---|---|---|---|---|---|
| 4 | `2.2·10⁻⁴` | `9.4·10⁻⁵` | `4.5·10⁻⁵` | 2.1, 2.6 | `6.7·10⁻²` | `1.3·10⁻²` | `5.5·10⁻³` | 4.0, 3.0 |
| 6 | `6.1·10⁻⁴` | `2.6·10⁻⁴` | `1.9·10⁻⁴` | 2.1, 1.2 | `1.4·10⁻²` | `2.2·10⁻³` | `7.3·10⁻⁴` | 4.5, 3.9 |
| 8 | `6.5·10⁻⁴` | `3.7·10⁻⁴` | `1.6·10⁻⁴` | 1.4, 2.8 | `6.7·10⁻³` | `1.4·10⁻³` | `5.7·10⁻⁴` | 3.9, 3.1 |
| 12 | `2.5·10⁻³` | `1.1·10⁻³` | `7.1·10⁻⁴` | 2.0, 1.6 | `5.2·10⁻³` | `1.9·10⁻³` | `1.1·10⁻³` | 2.5, 2.1 |

- **M6b's flux check passes:** the grid's flux converges to the retarded
  field's, the mean at about second order and the pointwise value at
  second to fourth, and the retarded field's mean is the dipole power
  times `1.0851`, `γ⁴` but for `10⁻⁵` from the sphere being off the
  circle's centre. Over the orbits from `t = 8` the mean errors differ
  by up to a fifth, with the same orders.
- **Why the mean converges slower than the points:** the pointwise error
  changes sign over the sphere and over the orbit, so it cancels in the
  mean, and what is left is the part that does not; it is largest on the
  sphere at 12, which lies on the cube's coarsest level, at four times
  the finest `hₑ`. Not traced further.

### The binary

`jobs/binary.jl` on Symmetry, 2026-11-20 and 21, Julia 1.13, 64 threads
pinned, one AMD node per run: `d/4` (job 607090, `cn085`, EPYC 7532),
`d/4` at half the step (`--cfl=0.25`, 607121, `cn087`, EPYC 7532),
`d/6` (607122, `cn091`, EPYC 7532), and the past's circle at `d/4`
(`--prescribed`, 607096, `cn093`, EPYC 7543); and `d/8` over MPI
(`jobs/binary_mpi.jl`, 2026-11-21 and 22), four ranks on four AMD nodes,
one of 64 threads each: job 607847 (`cn093`, `cn098`, `cn099`, `cn110`)
to step 7090 of 8192, where it failed (below), and job 608520 (`cn106`
to `cn109`) from its checkpoint at step 6025, whose records over the
1065 steps both ran are the first job's to the bit. The binary of [Initial
data](#initial-data): `M = 1`, `Q = ±√0.005`, `ℓ = 10⁻³`, `d₀ = 1`,
`v = 0.2`, `G = 0.08204`, `K = 0.08164`, from the retarded field of the
spun-up past, the force taking over over `t = 0` to `15.71` (one orbit),
to `t = 32`. The first `d/4` run predates the threaded quadrature, which
gives the same numbers.

**The orbit is the same in all four runs.** Over the orbit after the
hand-over, `t = 15.71` to `31.42`, and to `t = 32` for the drifts:

| | `d/4` | `d/4`, `Δt/2` | `d/6` | `d/8` |
|---|---|---|---|---|
| `ḋ`, the orbit's mean | `−8.0845·10⁻⁵` | `−8.0842·10⁻⁵` | `−8.0855·10⁻⁵` | `−8.0855·10⁻⁵` |
| `ΔE` per unit time | `−3.2883·10⁻⁶` | `−3.2877·10⁻⁶` | `−3.2881·10⁻⁶` | `−3.2881·10⁻⁶` |
| eccentricity | `1.95·10⁻⁴` | `1.96·10⁻⁴` | `1.95·10⁻⁴` | `1.95·10⁻⁴` |
| centre of mass from `o`, largest | `4.2·10⁻⁷` | `4.7·10⁻⁷` | `1.2·10⁻⁷` | `1.6·10⁻⁸` |
| momentum, largest | `1.0·10⁻⁷` | `9.4·10⁻⁸` | `2.2·10⁻⁸` | `5.5·10⁻⁹` |

`ḋ` at `d/6` and `d/8` agree to `6·10⁻⁶` of it, `ΔE` per unit time to
`2·10⁻⁵`.

- **The inspiral is at the leading order to `O(v²)`:** `ḋ` is 0.931 of
  `dipole_ddot` at the orbit's mean separation (`−8.68·10⁻⁵`). That is
  the fit's, at the orbital frequency rather than the radial one, which
  reads it 1.5 % low; to all orders in `v` the rate is 0.9446 of the
  leading order ([Diagnostics](#diagnostics)). The flux
  of the two charges is 0.964 of the dipole power at `v = 0.2`
  ([Diagnostics](#diagnostics)), and the energy's relation to `d` has
  `O(v²)` terms too, which `circular_orbit` sums; the flux balance is
  M7's.
- **The energy and the flux:** the orbit loses `3.288·10⁻⁶` per unit
  time; the grid's flux through the sphere at 4, averaged from
  `t = 19.7` to 32, short of an orbit, is `3.285·10⁻⁶` at `d/4` and
  `3.284·10⁻⁶` at `d/6` and `d/8`, and the past's
  circle radiates `3.273·10⁻⁶`. The orbit's energy counts no field
  energy, so this is a check of size, not a balance.
- **The eccentricity** is the fit of `c₀ + c₁t + A cos ωt + B sin ωt` at
  `ω = 0.4006` over the orbit after the hand-over, whose residual is
  `1.4·10⁻⁶`; from `t = 8` it is `2.0·10⁻⁴`. The hand-over leaves it, the
  same at every resolution and step.
- **The centre of mass drifts as the grid's error,** at about third order
  from `d/4` to `d/6`, falling seven-fold from `d/6` to `d/8`, and not
  with the step; the circle's stays at `2·10⁻¹⁵`.

**The forces after the hand-over** are the circle's. Per particle, the
remainder's force along the velocity, the inward radius and their
normal, mean and scatter over `t = 15.71` to 32:

| | `d/4` | `d/4`, `Δt/2` | `d/6` | `d/8` | circle, `d/4` |
|---|---|---|---|---|---|
| `F_t` | `−7.88·10⁻⁶`, `7·10⁻⁸` | `−7.88·10⁻⁶`, `5·10⁻⁸` | `−7.88·10⁻⁶`, `2.3·10⁻⁸` | `−7.88·10⁻⁶`, `1.2·10⁻⁸` | `−7.85·10⁻⁶`, `5·10⁻⁸` |
| `F_r` | `−3.8·10⁻⁷`, `9·10⁻⁸` | `−3.7·10⁻⁷`, `6·10⁻⁸` | `−3.7·10⁻⁷`, `3.3·10⁻⁸` | `−3.7·10⁻⁷`, `1.2·10⁻⁸` | `−3.7·10⁻⁷`, `5·10⁻⁸` |
| largest `|F_n|` | `1.0·10⁻⁷` | `1.0·10⁻⁷` | `4.9·10⁻⁸` | `1.8·10⁻⁸` | `9.9·10⁻⁸` |

The scatter halves from `d/6` to `d/8`; the means are the same to the
digits shown.

The tangential force opposes the motion at 1.86 times a single charge's
`F_RR = 4.24·10⁻⁶` on the same circle, the other charge's field adding
to it; the two particles agree to `10⁻³` of it.

**What was checked for instabilities in the higher derivatives.** Other
self-force schemes report them in the highest derivatives they evolve,
from a third-order equation in time whose runaway solutions an error
excites. Here no equation of higher order in time is solved: `a`, `ȧ`
and `ä` come from `E`, `Ė` and `Ë` at each stage, algebraically given
the state, and `a⃛` and `a⃜` from the predictor's point particles. That
is an argument, not a demonstration; the runs check it as follows.

- **`a`, `ȧ`, `a⃛` and `a⃜` are smooth and the same in every run** to the
  digits recorded, `|a|` rising from `0.0800` to `0.0802` as the orbit
  shrinks. `ȧ`'s departure from the circle's `ω n̂ × a`, `10⁻⁴` to
  `7·10⁻⁴` of it, is the same in every run to a tenth, the inspiral's.
- **The solved `ä` jumps where the particle's support straddles an
  element face.** Its departure from the circle's `−ω²a`, rms over `|ä|`,
  by the distance of the particle's centre from the nearest face of the
  finest level, from `t = 4` to 32, particle 1's:

  | distance | steps at `d/4` | `d/4` | `d/4`, `Δt/2` | `d/6` | `d/8` |
  |---|---|---|---|---|---|
  | below `2ℓ` | 4 % | 0.41 (3.1) | 0.39 (3.1) | 0.19 (1.7) | 0.065 (0.64) |
  | `2ℓ` to `5ℓ` | 7 % | 0.015 | 0.015 | 0.015 | 0.007 |
  | `5ℓ` to `10ℓ` | 14 % | 0.015 | 0.015 | 0.013 | 0.007 |
  | `10ℓ` to `20ℓ` | 21 % | 0.013 | 0.013 | 0.014 | 0.006 |
  | beyond | 54 % | 0.010 | 0.010 | 0.007 | 0.004 |

  with the largest in parentheses. The finer the elements, the more
  steps lie near a face: at `d/8` the rows hold 7, 10, 19, 30 and
  34 %. A face crossing lasts `2ℓ/v`, about a
  step; the pairing reads the field's jump there (as the force's
  impulses of [The averaging](#the-averaging) do), and `Ë` its second
  derivative in time, so `ä` takes the impulse at its largest. It halves
  from `d/4` to `d/6` and falls threefold to `d/8`, is the same at half
  the step, and does not grow: per window of four time units its rms
  moves between 0.9 % and 16 % at `d/4`, 1.4 % and 6.5 % at `d/6`, and
  0.7 % and 3 % at `d/8`, with no trend. It does not reach
  the orbit, which `ä` enters only through the source's jets. Away
  from the faces it is 1 to 2 %, the less the farther from a face, less
  at `d/6`, and half of that at `d/8`; see the next item. Both are
  mostly the ringing that the window's source excites, which the window
  twice as wide removes (see "In the binary the wider window" below).
- **Two experiments on `ä`** (`jobs/addot.jl`, Symmetry, 2026-11-21,
  `d/4`): particles of `ℓ = 2·10⁻³` to `t = 16` (job 607661, 2 h 29 min),
  and the source written with the predictor's `ä` in place of the solved
  one to `t = 32` (`Dynamic(…; source_addot = :predicted)`, job 607662,
  5 h 20 min), each against the `d/4` run above. The departure as in
  the table, but by the distance of `o − (d/2)â` from the nearest face
  across the orbit's plane, which puts a tenth more in the first row
  (0.44 at `d/4` from `t = 4` to 32), over `t = 4` to 16. The first row
  is by each run's own `ℓ`, the others by the distance alone (below
  `2·10⁻³`, `ℓ = 2·10⁻³` gives 0.22):

  | distance | `ℓ = 10⁻³` | `ℓ = 2·10⁻³` | predicted `ä` in the source | `d/6` |
  |---|---|---|---|---|
  | below `2ℓ` of the run | 0.52 (3.7) | 0.15 (1.25) | 0.52 (3.7) | 0.18 (1.6) |
  | `2·10⁻³` to `5·10⁻³` | 0.021 | 0.021 | 0.021 | 0.018 |
  | `5·10⁻³` to `10⁻²` | 0.019 | 0.019 | 0.019 | 0.016 |
  | `10⁻²` to `2·10⁻²` | 0.018 | 0.018 | 0.018 | 0.016 |
  | `2·10⁻²` to `4·10⁻²` | 0.014 | 0.014 | 0.014 | 0.010 |
  | beyond | 0.011 | 0.011 | 0.011 | 0.006 |

  - **The jump at a face is the particle's size's:** doubling `ℓ` cuts
    it 3.4-fold, and its largest 2.9-fold, about the `ℓ⁻²` of the
    field's jump across the support read through `Ë`.
  - **The departure away from the faces is not:** at `ℓ = 2·10⁻³` it is
    the `ℓ = 10⁻³` run's to the digits shown, at every distance. It
    falls from `d/4` to `d/6` by up to 1.8, most far from the faces, and
    falls with the distance from a face. So it is the grid's error, not
    the tail of the crossings' impulse, and not noise of the size `ℓ⁻²`
    sets.
  - **It is the field's ringing at a frequency of the grid, read times
    `ω²`** (from the same runs' records, 2026-11-21, `t = 16` to 32,
    the face crossings' spikes clipped). Split along `â`, the velocity
    and the normal, it has a mean below `10⁻³` of `|ä|` in each, and no
    dependence on where in its element the particle is. But it is
    smooth from step to step, a lag-one autocorrelation of 0.95. Its
    spectrum lies at `ω ≈ 30` to 40 at `d/4` and 45 to 60 at `d/6`,
    `ω hₑ ≈ 8` to 10, the same at half the step; the orbit's `Ω` is
    0.4. In that band, `ä`'s departure over `ȧ`'s is 47 at `d/4` and 68
    at `d/6`, about the band's `ω`. `ä`'s departure over `ω²`,
    `5·10⁻⁸` and `2.4·10⁻⁸`, is the remainder's force in the band, rms
    `F_t` `4.0·10⁻⁸` and `1.6·10⁻⁸`, `F_r` `4.7·10⁻⁸` and `2.2·10⁻⁸`.
    The prescribed circle's force has the same band, `F_t` `4.0·10⁻⁸`
    to the digits printed. So one ringing of the grid's field near the
    particle, at about 1 % of `F_RR` in the force, is what `ȧ` reads
    times `ω` and `ä` times `ω²`; the motion does not cause it. The
    force's part falls by 2.4 from `d/4` to `d/6`, but `ω²` grows by
    2.25, so `ä`'s part falls little: the inward part not at all (rms
    0.74 % and 0.77 %), the tangential from 0.78 % to 0.56 %, the
    normal from 0.51 % to 0.28 %. At `d/8` the band lies at `ω ≈ 50` to 100,
    centred at 69, `ω hₑ ≈ 8.6`, and the force's part falls by 2.3 from
    `d/6`, `F_t` `7.1·10⁻⁹` and `F_r` `1.0·10⁻⁸`, while the band's `ω` grows
    by only 1.2. So `ä`'s part falls by about two from `d/6` to `d/8` in
    each direction, the inward by 2.1, the tangential and the normal by
    1.75, with a lag-one autocorrelation of 0.94 as before.
  - **The ringing is at the grid's own frequencies, not the motion's**
    (`jobs/ringing.jl`, Symmetry, 2026-11-21, jobs 607835
    and 607836, 45 min each on one AMD node). The past's circle,
    prescribed, at `d/4` at `v = 0.1` and 0.05 to `t = 16`, beside the
    circle at 0.2. The remainder's force, its spikes clipped at five
    median deviations, from `t = 8` to 16:

    | `v` | 0.2 | 0.1 | 0.05 |
    |---|---|---|---|
    | `F_t`'s mean `ω`, `ω∈[2,120)` | 34.7 | 37.1 | 32.7 |
    | `F_r`'s | 33.8 | 34.9 | 33.1 |

    So the band does not move with `v`, as a source's projection
    beating against the elements would, `ω ∝ v/hₑ`: it is the grid's
    own modes at `ω hₑ ≈ 8` to 9. Nor does its amplitude follow the
    motion. In `ω∈[20,60)` it is `F_t`, rms, by time:

    | `t` | 0–2 | 2–4 | 4–8 | 8–12 | 12–16 | 16–24 | 24–32 |
    |---|---|---|---|---|---|---|---|
    | circle, `v = 0.2` | `4.1·10⁻⁸` | `2.9·10⁻⁸` | `9.1·10⁻⁸` | `9.4·10⁻⁸` | `6.7·10⁻⁸` | `4.7·10⁻⁸` | `2.4·10⁻⁸` |
    | circle, `v = 0.1` | `2.8·10⁻⁸` | `1.3·10⁻⁸` | `7.9·10⁻⁸` | `9.0·10⁻⁸` | `4.0·10⁻⁸` | | |
    | circle, `v = 0.05` | `1.5·10⁻⁸` | `1.5·10⁻⁸` | `4.7·10⁻⁸` | `1.3·10⁻⁷` | `4.6·10⁻⁸` | | |
    | binary `d/4` | `4.1·10⁻⁸` | `2.9·10⁻⁸` | `9.1·10⁻⁸` | `9.5·10⁻⁸` | `7.5·10⁻⁸` | `5.2·10⁻⁸` | `2.6·10⁻⁸` |
    | binary `d/6`, `ω∈[30,90)` | `6.5·10⁻⁹` | `2.1·10⁻⁸` | `4.1·10⁻⁸` | `3.1·10⁻⁸` | `2.3·10⁻⁸` | `1.7·10⁻⁸` | `1.6·10⁻⁸` |

    It grows from `t ≈ 4`, the same at every speed while `F_RR` goes as
    `v⁴`, and falls fourfold by `t = 24` to 32. So the particle's
    motion does not drive it. `ä`'s departure away from the faces
    follows it after the hand-over, rms over steps beyond `2ℓ` from a
    face:

    | `t` | 16–20 | 20–24 | 24–28 | 28–32 |
    |---|---|---|---|---|
    | `d/4` | 1.33 % | 0.98 % | 0.57 % | 0.55 % |
    | `d/4`, `Δt/2` | 1.33 % | 0.99 % | 0.58 % | 0.56 % |
    | `d/6` | 1.11 % | 0.47 % | 0.56 % | 0.62 % |

    Before the hand-over the blend holds `ä` near the past's, so its
    departure there says little of the field.
  - **The ringing is the window's** (`jobs/ringing.jl`, Symmetry,
    2026-11-21, jobs 607891 and 607909, 1.4 h and 1.7 h on one AMD
    node). The circle at `v = 0.2` and `d/4` again, on two levels at
    `w0 = 8` in the same cube, so that the coarse-fine faces are 8 from
    the orbit's centre instead of 4; and on those levels with the
    window twice as wide, `R₁ = 2.5`, `R₂ = 5` (`--window`). `F_t` in
    `ω∈[20,60)`, rms, `10⁻⁸`:

    | `t` | 0–1 | 1–2 | 2–3 | 3–4 | 4–5 | 5–6 | 6–7 | 7–8 | 8–9 | 9–10 |
    |---|---|---|---|---|---|---|---|---|---|---|
    | `w0 = 4`, window 1.25–2.5 | 1.9 | 5.0 | 1.6 | 3.2 | 6.1 | 11.4 | 7.3 | 9.9 | 5.7 | 7.0 |
    | `w0 = 8`, window 1.25–2.5 | 1.9 | 5.0 | 1.7 | 3.3 | 4.5 | 10.0 | 7.6 | 9.8 | 5.5 | 7.6 |
    | `w0 = 8`, window 2.5–5 | 0.0 | 0.0 | 0.2 | 0.1 | 0.1 | 0.2 | 0.1 | 0.3 | 0.2 | 0.4 |

    `F_r` behaves the same way. Moving the coarse-fine faces changes
    nothing, so the ringing does not come in from the coarser levels.
    Nor could it come from the cube's faces at 16 by `t ≈ 4`: at
    `ω hₑ ≈ 8` to 9 the grid's modes are on its slowest branch, slower
    than light ([Why the error outruns
    light](#why-the-error-outruns-light)). At `d/6` it grows from
    `t ≈ 4` too, so its timing is not the grid's. The window twice as
    wide removes it, 30 to 50 times less from `t = 0` on, while the mean
    `F_t` over `t = 2` to 10 is the same to `3·10⁻⁴`. So it is the
    source `□(WΨ̂)` between `R₁` and `R₂`, whose window's derivatives
    the wider window makes 2 to 16 times smaller, that the grid at
    `hₑ = 1/4` resolves poorly and answers at its own high frequencies.
    Why it grows from `t ≈ 4` and then falls is not understood
    **(open)**. The wider window costs twice the step, 4.45 s against
    2.29 s on 64 threads, the source being projected over eight times
    the volume.
  - **In the binary the wider window takes both the jump at the faces
    and the departure away from them** (`jobs/binary.jl`'s
    `binary-w8-win`, Symmetry, 2026-11-22, job 608223, 10.7 h on one
    AMD node). The binary at `d/4` to `t = 32` on `circle-w8-win`'s
    levels and window, against the `d/4` and `d/6` runs above. `ä`'s
    departure as in the experiments' table, from `t = 4` to 16:

    | distance | `d/4` | `d/6` | `d/4`, window 2.5–5 |
    |---|---|---|---|
    | below `2ℓ` | 0.52 (3.7) | 0.18 (1.6) | 0.018 (0.13) |
    | `2·10⁻³` to `5·10⁻³` | 0.021 | 0.018 | 0.0010 |
    | `5·10⁻³` to `10⁻²` | 0.019 | 0.016 | 0.0010 |
    | `10⁻²` to `2·10⁻²` | 0.018 | 0.016 | 0.0012 |
    | `2·10⁻²` to `4·10⁻²` | 0.014 | 0.010 | 0.0010 |
    | beyond | 0.011 | 0.006 | 0.0009 |

    and beyond `2ℓ` after the hand-over, 0.22 %, 0.11 %, 0.03 % and
    0.15 % over `t = 16` to 20, 20 to 24, 24 to 28 and 28 to 32,
    against `d/4`'s 1.33 % to 0.55 % in the table above. The force's
    band `ω∈[20,60)` is 25 to 125 times less than `d/4`'s window by
    window, `F_t` `3·10⁻¹⁰` to `4·10⁻⁹`. So the jump at a face is
    mostly the ringing's too: the pairing reads the field's jump across
    the face times `ℓ⁻²`, and that jump is mostly the ringing's. What
    is left, 2 % at the faces (at most 15 %) and 0.1 % away from them,
    is not analysed **(open)**. `jerkgap`'s median falls from 0.46 to
    0.013 and its largest from `8·10²` to 34; Newton takes at most 4
    iterations instead of 7. The orbit is the `d/4` run's: `ḋ` to
    `2·10⁻⁴` of itself, the separation to `3·10⁻⁷`, the centre of mass
    `7·10⁻⁸` against `4·10⁻⁷`; `dmhgrid` is `1.6·10⁻⁷`. The levels
    needed to keep the window's ball on the finest level hold `8.8·10⁷`
    nodes against `2.0·10⁷`, and the step costs 9.4 s against 4.6.
  - **The source's `ä` does not feed back:** with the predictor's `ä` in
    the source, the solved `ä` is the same as with its own, in every row.
  - **Nor does it move the orbit:** over the orbit after the hand-over,
    `ḋ` is the same to `10⁻⁵` of itself, `ΔE` per unit time and the mean
    `F_t` to `10⁻⁴`, the mean `F_r` to 1.3 %. The separation differs from
    the `d/4` run's by at most `9·10⁻⁷`, about twice what half the step
    changes (`3.6·10⁻⁷` at `t = 32`), against the `1.7·10⁻³` the orbit
    shrinks. The solve converges as before (at most 6 iterations,
    `δm_h/M` the same).
- **`jerkgap`, the solved `ä`'s rate against the predictor's `a⃛`,** has a
  median of 0.5 and a largest of `10³` (`3·10³` at half the step): the
  `ä` above divided by a step. It measures the noise, not `a⃛`.
- **Newton's solve:** at most 7 iterations, 2.9 on average, at most two
  projections of the source, a residual below `4.6·10⁻¹⁴`, in every run
  and throughout; at `d/8` at most 4 iterations and one projection.
- **`δm_h/M` from a fresh Jacobian** is `γ − 1 = 2.06·10⁻²` while the
  blend holds the past (the blend's Jacobian), and after the hand-over
  `3.89` to `3.91·10⁻⁴` in every run, at `d/4`, `d/6`, `d/8` and half
  the step, with the other particle's `ä` block at `2.57·10⁻⁴`, against
  M6a's
  `7·10⁻¹⁰` for one particle. **It is the other charge's potential, not
  the grid:** the equation's mass is `m = M₀ + QΦ̄ₑ` ([The equations of
  motion](#the-equations-of-motion)), and `QΦ̄ₑ` holds `other_force`'s
  `γ∫ρ₁Ψ̂₂`. On the binary's circle at `d = 1` that is `3.8269·10⁻⁴`,
  `q²/(4πdγ²)`, so `Ë`'s `ä` block is `MγI` plus `γQΦ̄_b = 3.9058·10⁻⁴`,
  isotropic. The other particle's `ä` enters through `Ψ̂₂`'s order-3
  near field at particle 1, `diag(0.94, −2.57, −1.79)·10⁻⁴` along the
  separation, the velocity and the normal, of norm `2.5693·10⁻⁴`. Those
  are the analytic parts of the residual alone, without a grid
  (scratch computation, 2026-11-21). The runs' fresh values times `d(t)`
  are these to `4·10⁻⁴` of them (median, every run and resolution), and
  to `4·10⁻³` at the worst step at `d/4` and `6·10⁻⁴` at `d/6`, as the
  orbit shrinks. So the grid's part is at most `1.5·10⁻⁶ M`, and
  typically `1.5·10⁻⁷ M`. `δm_h/M` as recorded measures the grid's
  self-inertia only for a lone particle. For the binary `dmhgrid<k>`
  does, `‖∂Ë/∂ä − mI‖/M` with the mass the equation has besides the
  grid's, `m = σ(M + Q_b)γ + (1 − σ)M` at the hand-over's `σ`
  (`jobs/binary.jl`'s `dmhgrid-h4`, the `d/4` run to `t = 20`,
  Symmetry, 2026-11-21, job 607890, 3.0 h). After the hand-over its
  median is `1.73·10⁻⁷` and `1.71·10⁻⁷` for the two particles, with one
  step at `1.6·10⁻⁶`, as the old rows' analysis gave; during the
  hand-over it grows with `σ`, `5·10⁻¹⁰` at `t < 4`, `9·10⁻⁸` at `t = 8` to 12.
  The `ä` system stays within `4·10⁻⁴` of `MγI`, its condition number
  within `6·10⁻⁴` of 1.
- **At larger charge the binary is unstable,** not in its higher
  derivatives but through the source's order-3 near field. The solved
  `ä` writes into `□(WΨ̂)` a mode the predictor's `a⃛` and `a⃜` do not
  follow, and the field it leaves acts back on both particles. The
  separation then oscillates at `ω ≈ 8`, growing from
  `q² ≈ 0.02` on, 1.4 per unit time at `q² = 0.2`; at `q² = 0.005` the
  loop's gain is a quarter of what it needs, `|G(8i)| = 0.26` against
  `Mγ = 1.02`. See [The breathing
  instability](#the-breathing-instability).
- **Not checked:** anything beyond `t = 32`, one orbit after the
  hand-over; and other speeds.

**Cost**, seconds per step on 64 threads, from the runs' wall clock:

| run | nodes | steps | s/step |
|---|---|---|---|
| binary `d/4`, quadrature serial (EPYC 7532) | `2.0·10⁷` | 4 096 | 9.2 |
| binary `d/4`, `Δt/2`, threaded (EPYC 7532) | `2.0·10⁷` | 8 192 | 4.6 |
| binary `d/6`, threaded (EPYC 7532) | `5.1·10⁷` | 6 144 | 6.8 |
| binary `d/4`, window 2.5–5, threaded (EPYC 7543) | `8.8·10⁷` | 4 096 | 9.4 |
| circle `d/4` (EPYC 7543) | `2.0·10⁷` | 4 096 | 1.3 |
| binary `d/8`, four ranks on four nodes | `1.0·10⁸` | 8 192 | 5.9 |

Threading the support's quadrature halved the binary's step; what is left
beyond the circle's, about 3.3 s at `d/4`, is two particles' solves and
`LΠ`. The runs record a step's parts (`solve_seconds`). On one node
(`jobs/binary_profile.toml`, job 607832, the first steps) a step takes
3.7 s at `d/4`, 2.4 of it the solve, and 9.0 s at `d/8`: 4.6 the field
and the source, 4.3 the solve, of which `LΠ` 2.3, the projections 1.0
and the residuals 1.0. Over four nodes `d/8` takes 5.9 s, 6.2 in the
resumed job: the field and `LΠ` split, to about 2.1 and 0.6 s, the
projections stay at 0.95, and the residuals rise to 2.3, their pairings'
gathers collective ([Running distributed](#running-distributed)). Its
setup takes 3 minutes against 6 on one node, and the whole run would
have taken 13.5 hours.

**The first `d/8` job failed after 11.7 hours** in the MPI library, not
the run: on `cn099`, UCX could not register memory for InfiniBand
(`ibv_reg_mr … Cannot allocate memory`), Open MPI's daemon lost a node,
and `mpiexec` then hung until the job's time ran out, so SimLaunch's
restart chain, which continues a job that exits for its time, did not
start the next. The step's time shows no growth before it, about 6 s
throughout. Whether memory grows with the residuals' many gathers of
fresh buffers, which UCX registers and caches, is not traced, and the
owner dropped the question (2026-11-27); the resumed job ran its 2 167
steps without it.

The quarter ball the owner suggested (2026-11-20), the half-spaces
`x ≥ 0` and `z ≥ 0` with a reflection and a half-turn, would cut the
mesh by four and, with the second particle the first's image, halve the
solve; it would need the transfer to fold across both faces
**(proposed)**, should a run need `d/12` or finer, which M7's did not
([The orbits](#the-orbits)).

### The breathing instability

**The dynamic binary is unstable at large charge.** The movie's binary
(`bin/inspiral_movie.jl`, Symmetry job 607865, study `twoldg-7cf5e7f`):
[The binary](#the-binary)'s, at `q² = 0.2` and `ℓ = 0.04`, at `d/4`,
with the force taking over over one orbit. Its solve failed at
`t ≈ 16`. From `t ≈ 9` the relative acceleration along the separation,
`a_rel·n`, is a clean sinusoid at `ω = 7.7`, and the separation follows
it as `−a_rel/ω²`. It grows from `2.8·10⁻⁵` at `t = 9` to 0.13 at
`t = 15.5`, 1.3 per unit time. It is the particles' relative motion
along their separation, the breathing: at `t ≈ 16` it is 0.14 against
`2·10⁻³` for the centre of mass's. At `q² = 0.005` the binary shows
none to `t = 32`.

`jobs/instability.jl` (Symmetry, 2026-11-22, Julia 1.13, 64 threads,
one AMD node per run, studies `twoldg-9eb52ee`, jobs 608250 to 608266,
and `twoldg-c5c889b`, job 608367) maps it. Each run is
`bin/binary.jl`'s binary with `--q2` in its ball: three levels at
`w0 = 4`, shells to `R₁ = 50`, the orbit's plane halfway between element
faces. The force takes over over `onset = 4`, the run goes to `t = 20`,
and every step writes a row. The growth is the slope of the log of
`a_rel·n`'s envelope, band-passed to `ω = 5.5` to 11, from `t = 5` until
the envelope reaches `4·10⁻³`. `ω` is the median of sine fits over
windows of two time units. The model's column is
`bin/breathing_loop.jl`'s fastest mode, explained below.

| run | differs by | growth | `ω` | model `λ`, `ω` |
|---|---|---|---|---|
| `q1-h2` | `q² = 0.2`, `ℓ = 0.04`, `d/2` | 1.44 | 7.8 | 1.46, 7.74 |
| `q1-h2-dt2` | half the step | 1.44 | 7.8 | |
| `q1-h2-w8` | two levels at `w0 = 8` | 1.38 | 7.8 | |
| `q1-h4` | `d/4` | 1.2 to 1.3 | 7.9 | |
| `q1-h4-dt2` | `d/4`, half the step | 1.32 | 7.9 | |
| 607865 | `d/4`, `onset = 15.7` | 1.3 | 7.7 | |
| `q1-h2-movie` | `onset = 15.7` | 1.3 to 1.6 | 7.8 | |
| `q2-h2` | `q² = 0.05`, `ℓ = 0.01` | 0.62 | 8.2 | 0.52, 7.92 |
| `q2-h4` | the same at `d/4` | 0.46 to 0.52 | 7.9 | |
| `q2-l04-h2` | `q² = 0.05`, `ℓ = 0.04` | 0.52 | 8.3 | |
| `q3-h2`, `q3-h4`, `q3-l04-h2` | `q² = 0.0125` | none | | none (−0.23) |
| `q1-h2-w8-win` | window `2.5–5`, two levels | 0.24 | 4 to 5 | 0.11 to 0.32 |
| `q1-h2-o2` | order 2 | none | | none |
| `q1-h2-o1` | order 1 | none | | none |
| `lone-q1-h2` | one particle, spring circle | 0.65 to 0.73 | 8.6 | 0.77, 7.93 |
| `q1-h2-pred` | the predictor's `ä` in the source | none | | none |

The `q3` runs' envelopes fall at 0.07 to 0.12 per unit from about
`10⁻⁵`. The two runs at orders 1 and 2 fall at 0.14 and 0.19 from
`3·10⁻⁵`. With the predictor's `ä` in the source, the envelope
falls at 0.17 per unit from `6·10⁻⁵` to `5·10⁻⁶` at `t = 20`, where
the same run with the solved `ä` had reached 0.1 at `t = 8`. Newton
takes at most 5 iterations, and `dmhgrid` stays below `1.8·10⁻⁵`. The two at the movie's `onset` grow from `t ≈ 9`, while the
force is still taking over.

- **Neither the grid nor the step sets it.** At `q² = 0.2`, `d/2` and
  `d/4` agree to the fit's scatter. Half the step at `d/2` gives the
  same envelope to two digits. Two levels at `w0 = 8`, with the
  window's ball on the finest level, give the same growth. `ω ≈ 8` in
  every run, at every charge, resolution and step.
- **Nor does `ℓ`:** at `q² = 0.05`, `ℓ = 0.01` and 0.04 differ by less
  than `d/2` and `d/4` do.
- **The charge sets it.** The growth rises with `ln q²`: 1.4, 0.5 and
  none at `q² = 0.2`, 0.05 and 0.0125. That is the mark of a loop whose
  gain is `∝ q²` and whose delay is fixed.
- **The grid's self-inertia is small,** so the guess of a grid feedback
  `∝ q²/(M hₑ)` does not hold. `dmhgrid` after the hand-over, before
  the mode is large, is `2.1·10⁻⁴` at `q² = 0.2`, `d/2`, `10⁻⁵` at `d/4`
  and `7·10⁻⁷` at `q² = 0.0125`. It falls fast with `hₑ` and grows
  later with the mode. The rest of `δm_h`, the other charge's potential
  and the cross block, is [The binary](#the-binary)'s, `∝ q²`.
- **The solved jets move with the mode; the predictor's do not.** In
  the band, `ȧ ≈ 0.85 s a` and `ä ≈ 1.0` to `1.3 s² a`, near the rates
  of `a e^{st}`, so the solved jets are about consistent. The
  predictor's `a⃛` and `a⃜`, functions of the positions and velocities,
  have nothing in the band.

**The mechanism.** `bin/breathing_loop.jl` models the loop without a
grid. The source `S = □(WΨ̂)` is written with `𝒟`, the derivative along
the jets' polynomial ([The split](#the-split)). It is the field's only
if the jets' actual rates are those `𝒟` reads. A solved `ä` that
oscillates at a frequency the predictor's `a⃛` and `a⃜` do not have
leaves the total field `Φ_r + WΨ̂` with an error source

    □Φ = −ρ + σ,   σ = (∂ₜ² − 𝒟²)(WΨ̂) ≈ W (s⁴ ∂_äΨ̂ + s³ ∂_ȧΨ̂)·δa

for a perturbation `δa e^{st}`. `σ` is spread over the window's ball,
and its retarded field acts on both particles. The equation of motion
`Mγ δa = −Q∇Φ` closes the loop: `G(s) = Mγ`, where `G` is the force of
`σ`'s retarded field per unit `δa`. At `ω = 8` and `q² = 0.2`:

- **The order-3 near field's `ä` term carries it.** `∂_äΨ̂` grows like
  `r²` away from the particle, until the window cuts it off. The gain
  comes from `R ≈ 0.5` to 2.5 about the particle:

  | `R` | 0 to 0.5 | 0.5 to 1 | 1 to 1.5 | 1.5 to 2 | 2 to 2.5 | beyond |
  |---|---|---|---|---|---|---|
  | `ä` term | 1.97 | 11.0 | 26.1 | 21.6 | 20.1 | 2.4 |

  Their phases rotate as `e^{−sR}` and sum to `|G(8i)| = 10.5` at
  `−3°`, a positive feedback ten times the threshold. `∂_ȧΨ̂` along the
  separation vanishes at rest, and at `v = 0.2` only the lab slice
  gives it, `10⁻¹⁸` of the `ä` term.
- **The two particles' terms add in the breathing mode:** own `4.95`
  and the other's `5.55 − 0.74i`. In the centre of mass's mode they
  subtract, to `|G| = 1.1`, which is why the breathing grows and the
  centre of mass does not. The lone particle has the own term alone
  and grows half as fast.
- **The delay is the window's,** the light-crossing time of `σ`'s
  region, so `ω` is fixed at about 8 and the growth rises as
  `ln(q²/q²_c)`. The model's threshold is `q²_c ≈ 0.02`: `λ = 0.014`
  at `q² = 0.02`, 0.23 at 0.03.
- **Orders 1 and 2 have no `ä` term,** and the model has no growing
  mode for them. With the predictor's `ä` in the source the mismatch
  moves down a rate, `σ ≈ W (s² ∂_aΨ̂ + s³ ∂_ȧΨ̂)·δa`, and
  `|G(iω)| ≤ 0.19`.
- **The window's width lowers the gain but does not remove it.** At
  `2.5–5`, `|G(8i)| = 3.2` with its phase rotating faster. Several
  modes grow at 0.11 to 0.32, between `ω = 3` and 16, and the run grows
  at 0.24 at `ω ≈ 4` to 5. The growth is the model's; which frequency
  the run picks is not explained. Half the window, `0.625–1.25`, is
  worse, 2.5 at `ω = 8.2` and 3.9 at 19.5.

The model reproduces the growth to 10 to 20 % and the frequency to a
few percent, at every charge, and the stable cases. It leaves out the
grid; the terms of `𝒟∂_äΨ̂`, smaller by about `v/sR`; the jets'
departure from consistency; and the physical forces on the
perturbation, of order `q²` and `G M/d³`, far below `s²`. It also has
slower modes, at `λ ≈ 0.7` to 1.0 near `ω = 12` to 17, which the
fastest outgrows. In the centre of mass's mode it has a real root at
`λ = 16`, which no run shows **(open)**. It is the other particle's
order-3 `ä` term acting on the particle directly: the solved source's
gain grows as `0.0043ω²` at phase 0 out to `ω = 80`, and `other_force`
gives `∂F₁/∂ä₂ = 0.0042` for an `ä₂` along the separation at
`q² = 0.2`, about `q²d/16π`, so that `√(Mγ/0.0042) ≈ 15.5`. No window
removes that part. So the model identifies the loop, not every number.

**What the predictor's `ä` costs.** `jobs/addot_error.jl` (Symmetry,
2026-11-23, study `twoldg-1d156bd`, jobs 609515 to 609528, the layout
above) runs the binary with the solved and the predicted `ä` side by
side at `q² = 0.005` and 0.01, where both are stable, at `d/2` and
`d/4`, and with the predicted `ä` at `q² = 0.2`. Over `t = 4.5` to 20,
about an orbit after the hand-over, the two particles' mean forces are
measured against the dipole's, `P/2v` with `P = q²d²ω⁴/12π`, and the
orbital energy lost against `∫P dt`:

| `q²` | `hₑ` | `ä` | `F_t`/dipole | `F_r`/dipole | `ΔE/∫P` | `d(20)` |
|---|---|---|---|---|---|---|
| 0.005 | `d/2` | solved | 0.9254 | 0.088 | 0.9656 | 0.998754 |
| 0.005 | `d/2` | predicted | 0.9251 | 0.085 | 0.9653 | 0.998756 |
| 0.005 | `d/4` | solved | 0.9251 | 0.0439 | 0.9647 | 0.998779 |
| 0.005 | `d/4` | predicted | 0.9257 | 0.0439 | 0.9653 | 0.998779 |
| 0.01 | `d/2` | solved | 0.9245 | 0.091 | 0.9659 | 0.997508 |
| 0.01 | `d/2` | predicted | 0.9252 | 0.085 | 0.9666 | 0.997513 |
| 0.01 | `d/4` | solved | 0.9257 | 0.0441 | 0.9664 | 0.997558 |
| 0.01 | `d/4` | predicted | 0.9257 | 0.0437 | 0.9664 | 0.997557 |
| 0.2 | `d/2` | predicted | 0.9281 | 0.085 | 1.0081 | 0.949891 |
| 0.2 | `d/4` | predicted | 0.9287 | 0.035 | 1.0085 | 0.950013 |

- **Below the threshold the choice does not show.** In each pair,
  solved and predicted agree in `F_t` and `ΔE` to `7·10⁻⁴` or better,
  within the scatter of the means, with signs that change from pair to
  pair. `d(20)` agrees to `5·10⁻⁶` at `d/2` and `7·10⁻⁷` at `d/4`.
  `F_r` differs by 4 to 7 % at `d/2`, where it is twice `d/4`'s, and by
  under 1 % at `d/4`; that difference is the grid's, not the choice's. So
  the predicted `ä`'s error there is below `10⁻³` of the radiation
  reaction, below what the runs resolve.
- **At `q² = 0.2` there is no solved run to compare,** since the solved
  run is unstable. `F_t`/dipole is 0.928 at `d/2` and 0.929 at `d/4`,
  0.3 % above the small charges', and `ΔE/∫P` is 1.008 against 0.966,
  each the same at both resolutions. Averages from `t = 4.5` hold the
  release's transient ("The release" below): from `t = 8` the same run
  gives `ΔE/∫P` 1.032. The shifts hold the orbit's own
  `O(q²)` changes along with whatever the predicted `ä` costs. Unless
  the two cancel, it costs at most `3·10⁻³` of `F_t`.
- **The solved and the predictor's `ä` differ most at face crossings.**
  Below the threshold `|δä|/|ä|` is 10 to 30 % rms, with peaks of 2 to
  8 at the face crossings. It is alike in the solved and predicted
  runs, does not grow with `q²`, and falls by up to half from `d/2` to
  `d/4`: the face crossings' jump of [The binary](#the-binary). At
  `q² = 0.2` the ringing brings it to about 50 %.
- **`bin/addot_error.jl` does not reproduce this** **(open)**. It
  estimates the error from a run's rows: `F_σ`, the force of the
  retarded field of `σ = W(∂ₜ² − 𝒟²)Ψ̂` with the jets' rates taken by
  differences across rows, and `ΔF`, the own and the other particle's
  forces with the solved `ä` less with the source's. Below the
  threshold it gives `F_σ` of 10² to 10³ times `F_t` in the solved runs
  and 10 to 50 % in the predicted ones, against the `10⁻³` measured.
  The cause is in the solved jets, which jump from step to step:
  differenced across rows, the jumps make a source at frequencies the
  grid does not carry, and the continuum's retarded field counts it in
  full. At `q² = 0.2` it gives `F_σ ≈ 1 %` and `ΔF` a few percent of
  `F_t`, with signs that change with resolution. Those numbers are
  plausible but unchecked. To be useful, the estimator would need the
  jets low-passed to what the grid carries.

**Which `ä` the forces should read.** With the predicted `ä` the
source takes one `ä` and the forces in the equation of motion another,
the solved one. `jobs/addot_mismatch.jl` (Symmetry, study
`twoldg-d230e36`, job 620635, 2026-11-29, `twoldg-470f994`, job
621912, and `twoldg-4625bc5`, job 621954, 2026-11-30) measures what
each choice costs, with no solve in the loop. `bin/addot_mismatch.jl` runs the binary's prescribed circle
(`d = 1`, `v = 0.2`, `q² = 0.005`) twice side by side from the
circle's retarded field, to `t = 12`. With the standard window the grid
is four nested cubes at `w0 = 4`. With the wide window, `2.5–5`, it is
three at `w0 = 8`, the same box, so that the window's ball stays on the
finest level.

One run writes the source with the path's jets. The other misstates its
`ä` by `|δä| = ε|ä|`:

- along `ä` (`--direction=a`): `ä`, `a⃛` and `a⃜` scaled by `1 + ε`,
  so that `δä = −εä`;
- along `ȧ` (`--direction=adot`): `εΩ` times `ȧ`, `ä` and `a⃛` added
  to them, so that `δä = −εΩȧ`;
- in the pattern of the predictor's missing drag (`--direction=drag`):
  `εΩ`, `4εΩ` and `13.5εΩ` times `ȧ`, `ä` and `a⃛` added to them, so
  that `δä = −εΩȧ` again, with `a⃛` and `a⃜` off by 4 and 13.5 times
  as much of themselves, as the predictor's are ("The predictor's
  drag" below).

In the first two the rates stay consistent with `ä`, so `σ` has no part
through `∂Ψ/∂ä`; in the third it has.

The paths are the same, so the first run's force is the right one.

- Forces that read the actual `ä`, as `dynamic_residual` does, are off
  by `Dgrid`: the second run's grid force less the first's.
- Forces that read the source's `ä` are off by `Fsig = Dgrid − dF`.
  Here `dF` is the own and the other particle's closed forms with the
  actual `ä`, less the same with the source's.

The table gives particle 1's forces along `δä`'s own direction: along
the acceleration for `δä` along `ä`, along `v` for `δä` along `ȧ`. They
are in units of the radiation reaction `(q²/12π)|ȧ|`, as means from
`t = 4` to 12, or from 6 with the wide window. Particle 2's are the
same, and `ε = −1` gives `ε = 1`'s rows negated to seven digits. A run
took 16 minutes on a node at `d/2`, 49 at `d/4` and 24 with the wide
window.

| `δä` along | window | `ε` | `hₑ` | `dF` | `Dgrid` | `Fsig` | across |
|---|---|---|---|---|---|---|---|
| `ä` | standard | 1 | `d/2` | −0.319 | −0.833 | −0.514 | −0.022 |
| `ä` | standard | 1 | `d/4` | −0.319 | −0.835 | −0.516 | −0.022 |
| `ä` | standard | 0.25 | `d/2` | −0.080 | −0.208 | −0.128 | −0.0055 |
| `ȧ` | standard | 1 | `d/2` | −0.158 | −0.778 | −0.621 | +0.023 |
| `ȧ` | wide | 1 | `d/2` | −0.158 | −1.426 | −1.269 | +0.226 |
| drag | standard | 1 | `d/2` | −0.119 | −0.110 | +0.009 | −0.020 |
| drag | standard | 0.25 | `d/2` | −0.030 | −0.028 | +0.002 | −0.005 |
| drag | wide | 1 | `d/2` | −0.119 | +4.467 | +4.586 | −1.928 |

`across` is the component along the other direction, `v` or the
acceleration, the same for both readings, since `dF` has none there.

- **The remainder does not keep the near field of `δä`.** At `t = 0`
  both runs hold the same total field, and `Fsig` is −0.002 along `ä`
  and −0.0005 along `ȧ`: the grid reads `dF`, the other particle's
  `Φ⁽³⁾[δä]`, to 0.5 % at `d/2`. Within a light crossing of the window,
  `Fsig` overshoots, along `ä` to −0.65 at `t ≈ 1.5`, and then settles
  and stays: by `t ≈ 2.5` with the standard window, by `t ≈ 5` with the
  wide one. Had the remainder kept `Φ⁽³⁾[δä]`, `Fsig` would have stayed
  near zero.
- **Nor does the field become the near field of the source's `ä`.**
  That would make `Fsig ≈ −dF`, and the sign is the other. Most of the
  error comes from where the window cuts `σ` off. The wide window
  doubles both `Fsig` and the time it takes to settle, as that cut's
  field would.
- **Neither reading is right, and the source's `ä` is the nearer.**
  The error is `0.84 δä/ä` of the radiation reaction along `ä` and
  `0.78` along `ȧ` when the forces read the actual `ä`, and `0.52` and
  `0.62` when they read the source's. With the wide window it is 1.43
  and 1.27 along `ȧ`. The two readings differ by `dF`, which is half as
  large along `ȧ` as along `ä`. In the drag pattern the standard
  window's error is `0.110 δä/ä` reading the actual `ä` and `0.009`
  reading the source's; with the wide window the two are alike, 4.47
  and 4.59, and the actual `ä` is the nearer by `dF`.
- **It is `σ`'s error, not the grid's.** `d/2` and `d/4` agree to
  0.5 %, and the error is linear in `ε` to three digits, in the drag
  pattern too, where `a⃜` is off by 13.5 times itself.
- **The predictor's `a⃛` and `a⃜` cancel its `ä` in the standard window
  and swamp it in the wide one.** Along `ȧ` with consistent rates the
  error is a drag (−0.78 and −1.43 along `v`). With the predictor's
  rates, `σ`'s part through `∂Ψ/∂ä` takes it to −0.110 in the standard
  window and turns it to a push of +4.47 in the wide one. A model of
  `σ`'s three parts, through `∂Ψ/∂a`, `∂Ψ/∂ȧ` and `∂Ψ/∂ä`, without a
  grid (the scalar particles' paper's) gives `Fsig` +0.007 and across
  −0.02 in the standard window, and +4.0 and −1.7 in the wide one: it
  leaves out most terms of order `v²` and is 10 to 15 % short there.
- **What the predictor's bias costs.** The solved `ä` departs from the
  predictor's by `−0.035q²` of `|ä|` toward `ȧ`, against about
  `0.005q²` along `ä` ("The predictor with the potential" below), and
  its `a⃛` and `a⃜` by `−0.14q²` and `−0.45q²`: the drag pattern at
  `ε = 0.035q²`. At `q² = 0.2` it moves the force along `v` by
  `−8·10⁻⁴` of the radiation reaction in the standard window when the
  forces read the solved `ä`, and by `6·10⁻⁵` when they read the
  predictor's; in the wide window by +3.1 % and +3.2 %, a push. Through
  its `ä` alone, the rows along `ȧ` would have made it a drag of 0.54 %
  and 0.43 % in the standard window and about 1.0 % and 0.9 % in the
  wide one; the earlier estimate, 0.6 % and 0.36 %, took the
  coefficients along `ä` and assumed they turn with `δä`, which holds
  for `Dgrid` to 7 %, but not for `Fsig` or `dF`.
- **It accounts for the predictor's drag runs.** `F_t`/dip is in units
  of the dipole's force `P/2v`, twice the radiation reaction of one
  particle, so an error `Xε` moves it by `Xε/2`. The drag takes `β` up
  by `6.8·10⁻³` at `q² = 0.2` and `1.7·10⁻³` at 0.05 ("The predictor's
  drag" below), and `Dgrid` makes the wide window's `F_t`/dip rise by
  0.015 and 0.0038. It rose by 0.019 and 0.0043. In the standard window
  it predicts −0.0004 at 0.2, and it moved by +0.0002, in the noise.
  So with the solve in the loop the shift is 1.1 to 1.3 times this
  test's, which leaves out how the orbit answers it. An earlier reading
  of these runs found them to disagree: it took the coefficients of `ä`
  alone and compared them with `F_t`/dip without the factor 2.

**Two cures side by side.** `jobs/cures.jl` (Symmetry, 2026-11-24, study
`twoldg-76d6e08`, jobs 610103 to 610110) runs the same binary two more
ways, at `q² = 0.2` and 0.01, at `d/2` and `d/4`:
- `win`: the window twice as wide, `2.5–5`, with the predictor's `ä`
  in the source, on two levels at `w0 = 8` so that the window's ball
  stays on the finest level;
- `o2`: the near field to order 2, with the solved jets.

Measured as above, with `δä` the rms of `|ä − ä_pred|/|ä|` from
`t = 4.5` on and the cost against the order-3 run with the standard
window at the same charge and resolution:

| `q²` | run | `hₑ` | growth | `F_t`/dip | `F_r`/dip | `ΔE/∫P` | `d(20)` | `δä` | cost |
|---|---|---|---|---|---|---|---|---|---|
| 0.01 | `win` | `d/2` | none | 0.9261 | 0.0462 | 0.9670 | 0.997558 | | 1.2 |
| 0.01 | `win` | `d/4` | none | 0.9261 | 0.0467 | 0.9670 | 0.997558 | 0.004 | 2.1 |
| 0.01 | `o2` | `d/2` | none | 0.9248 | −0.080 | 0.9664 | 0.997503 | | 0.8 |
| 0.01 | `o2` | `d/4` | none | 0.9254 | −0.121 | 0.9663 | 0.997557 | 0.12 | 0.8 |
| 0.2 | `win` | `d/2` | none | 0.9496 | 0.0998 | 1.0317 | 0.949340 | 0.04 | 1.0 |
| 0.2 | `win` | `d/4` | none | 0.9497 | 0.1004 | 1.0316 | 0.949336 | 0.025 | 1.5 |
| 0.2 | `o2` | `d/2` | none | 0.9238 | −0.041 | 1.0125 | 0.947312 | 2.0 | 0.7 |
| 0.2 | `o2` | `d/4` | none | 0.9227 | −0.130 | 1.0074 | 0.950128 | 0.8 | 0.7 |

At order 3 with the standard window, the solved `ä`'s `δä` is 0.12 at
`q² = 0.01`, `d/4`. The predicted `ä`'s is 1.6 to 2.4 at `q² = 0.2`,
`d/2`, and 0.6 to 0.7 at `d/4`.

- **Both hold the binary at `q² = 0.2`.** The breathing mode's envelope
  stays at `10⁻⁷` to `10⁻⁶` with the wide window and the predicted `ä`,
  10 to 60 times below the standard window's predicted run at `d/2`.
  Order 2 is at `10⁻⁵` falling at `d/2`, and at `10⁻⁶` at `d/4`.
- **The wide window quiets the solved jets.** The solved `ä` stays within
  2.5 to 4 % of the predictor's at `q² = 0.2`, and within 0.4 % at 0.01.
  With the standard window the ringing and the face crossings put it at
  60 to 240 % and 12 %. So the source with the predictor's `ä` departs
  little from the solved one there.
- **With the wide window the answer stops depending on the resolution.**
  `d/2` and `d/4` agree to `10⁻⁴` in `F_t`/dip, to 1 % in `F_r`, and to
  `4·10⁻⁶` in `d(20)`, at both charges. At `q² = 0.01` it agrees with
  order 3 and the standard window at `d/4` to `6·10⁻⁴` in `F_t` and
  `ΔE`, and to 6 % in `F_r`.
- **At `q² = 0.2` the wide window inspirals 1.3 % further.** It gives
  `F_t`/dip 0.950 and `ΔE/∫P` 1.032. The standard window with the
  predicted `ä` gives 0.928 and 1.008, and order 2 gives 0.923 and 1.007
  to 1.013. Each is the same at `d/2` and `d/4`. `d(20)` is 0.94934
  against 0.95001 and 0.95013 at `d/4`. From `t = 8` it is 2 % in
  `ΔE/∫P`, and it is the window's, not the `ä`'s ("The release" below).
- **Order 2 loses the radial force.** At `q² = 0.01` its `F_r`/dip is
  −0.08 at `d/2` and −0.12 at `d/4`, against order 3's 0.044 to 0.047,
  the wrong sign and not converging. `F_t` and the orbit agree with
  order 3 to `10⁻³`. It is the cheapest, at 0.7 to 0.8 of order 3's
  cost, and its solved jets ring as order 3's do.

**Which window is right.** `jobs/cures.jl` (Symmetry, 2026-11-25, study
`twoldg-51a42e7`, jobs 610699 to 610704) runs the binary at
`q² = 0.05`, `ℓ = 0.01`, where the wide window holds it with either
`ä` (the model's gain is 0.81, its slowest mode decaying at 0.05 per
unit): the wide window with the predicted and with the solved `ä`, and
the standard window with the predicted `ä`, at `d/2` and `d/4`.
`jobs/instability.jl`'s `q2-h<n>` is the standard window with the
solved `ä`, whose mode grows. Measured as above from `t = 4.5` to 20,
and `ΔE/∫P` also to 12, where `q2-h4`'s envelope is still below
`5·10⁻⁵`:

| window | `ä` | `hₑ` | growth | `F_t`/dip | `F_r`/dip | `ΔE/∫P` | `ΔE/∫P` to 12 | `d(20)` |
|---|---|---|---|---|---|---|---|---|
| standard | solved | `d/2` | 0.62 | | | | | |
| standard | solved | `d/4` | 0.52 | | | | 0.9738 | |
| standard | predicted | `d/2` | none | 0.9252 | 0.079 | 0.9751 | 0.9660 | 0.987574 |
| standard | predicted | `d/4` | none | 0.9262 | 0.042 | 0.9752 | 0.9732 | 0.987729 |
| wide | solved | `d/2` | none | 0.9251 | 0.061 | 0.9744 | 0.9713 | 0.987718 |
| wide | solved | `d/4` | none | 0.9253 | 0.062 | 0.9744 | 0.9714 | 0.987719 |
| wide | predicted | `d/2` | none | 0.9295 | 0.058 | 0.9789 | 0.9790 | 0.987711 |
| wide | predicted | `d/4` | none | 0.9295 | 0.058 | 0.9788 | 0.9792 | 0.987710 |

These averages start at `t = 4.5`, inside the release's transient,
and the reading of them first given here, that the wide window with the
predicted `ä` lost its energy 0.45 % too fast from a bias of that `ä`,
does not hold ("The release" below). What stands:

- **The predictor's `ä` is low by about `0.07q²` of itself.** The mean
  of `(ä − ä_pred)·ä_pred/|ä_pred|²` from `t = 4.5` on is `7·10⁻⁴` at
  `q² = 0.01`, `3.7·10⁻³` at 0.05 and `1.45·10⁻²` at 0.2, the same at
  `d/2` and `d/4` and with either `ä` in the source. The predictor's
  inertia was 90 to 95 % of it; the departure toward `ȧ`, about
  `−0.035q²`, remains ("The predictor with the potential" below).
- **The bias does not set the energy.** Removing it from the source
  changes nothing measurable ("The corrected `ä`" below).

**The release.** `newtonian_binary` tunes `G` so that the predictor's
force holds the past's circle, but the predictor's inertia is `Mγ`,
while the equation of motion's is `(M₀ + QΦ̄)γ` with the other charge's
potential in `QΦ̄`, about `q²/4πd` (`other_force` gives `0.0765q²` at
`d = 1`). So the released binary's acceleration was short of the
circle's by about `0.076q²`, and the orbit eccentric: `d` first
rises, to 1.0030 at `t ≈ 7.4` at `q² = 0.05` and 1.012 at 0.2, then
falls, to 0.98696 and 0.948 near `t = 18`. Evaluating `predicted_jets`
with the inertia `M + QΦ̄` and `G` scaled to keep the forces gives `ä`
shifts along itself of `6.7·10⁻⁴`, `3.3·10⁻³` and `1.23·10⁻²` at
`q² = 0.01`, 0.05 and 0.2, 85 to 95 % of the measured bias, and shifts
`a⃛` and `a⃜` by about `0.5q²` and `1.5q²` of themselves; it gives no
tangential part, so the bias's tangential part, `−0.035q²`, is
something else. The other particle's acceleration field, of the same
order, is not in that estimate **(open)**. The predictor now takes the
other particles' potential into its inertia ([The equations of
motion](#the-equations-of-motion)), which removes that part of the
eccentricity and leaves another of half its size ("The predictor with
the potential" below). The runs below are of the predictor before.
Measured from `t = 8`, past
the departure, `ΔE/∫P` of the runs above, of `jobs/addot_error.jl`'s,
of the corrected `ä` below and of order 2, at `d/4` (the wide window's
corrected runs to `t = 20` at `d/2`, since those at `d/4` had not
finished; at `q² = 0.05` the standard window's solved run, whose mode
grows, to `t = 12`, beside the others to 12):

| `q²` | standard, solved | standard, predicted | standard, corrected | wide, solved | wide, predicted | wide, corrected | order 2 |
|---|---|---|---|---|---|---|---|
| 0.01 | 0.9676 | 0.9676 | | | 0.9681 | | 0.9676 |
| 0.05, to 12 | 0.9913 | 0.9908 | 0.9899 | 0.9953 | 0.9943 | 0.9948 | |
| 0.05 | grows | 0.9815 | 0.9804 | 0.9829 | 0.9835 | 0.9833 | |
| 0.2 | grows | 1.0317 | 1.0283 | grows | 1.0516 | 1.0517 | 1.0302 |

- **The choice of `ä` does not show.** At `q² = 0.05` the wide window's
  solved and predicted runs agree to 0.06 % from `t = 8` to 20, and the
  standard window's to 0.06 % to 12. In successive windows of four
  units the sign of the difference changes. The `0.45 %` of the table
  above was the transient between `t = 4` and 6, where the energies
  depart and then run parallel.
- **The window does, and more with the charge.** The wide window's
  `ΔE/∫P` is above the standard window's by 0.05 % at `q² = 0.01`,
  0.2 % at 0.05 and 2 % at 0.2, with either `ä`; at 0.2 by 0.6, 2.1
  and 3.2 % in the windows `8–12`, `12–16` and `16–20`, a spread the
  energy's missing velocity terms made; fitted with them, the loss rate
  is 2.2 % above at 0.2, 0.9762 against 0.9553 ("The energy's velocity
  terms" below). Why is not known **(open)**.
- **The standard window's three stable schemes agree at `q² = 0.2`** to
  0.35 %: the predicted `ä` 1.0317, the corrected 1.0283, order 2
  1.0302.
- **`ΔE/∫P` swings from window to window** between 0.95 and 1.12 at
  `q² = 0.2`, with the eccentricity, through the energy's missing
  velocity terms ("The energy's velocity terms" below).

**The predictor with the potential.** `jobs/inertia.jl` (Symmetry,
2026-11-25, study `twoldg-6cbfa89`, job 611495) reruns five of the runs
above with the predictor's inertia `(M + QΦ_C)γ`: the standard window
with the predictor's `ä` at `q² = 0.05` and 0.2, `d/2` and `d/4`, and
the solved `ä` at 0.01, `d/4`; and the wide window with the
predictor's `ä` at 0.05 and 0.2, `d/2` (study `twoldg-fd16d96`, job
613433). The eccentricity `e` is fitted to the
radial velocity, `ḋ = c₀ + c₁t + A cos φ + B sin φ` with `φ = ∫ω dt`
from `t = 4.5` to 20, about one orbit, as `√(A² + B²)/(ω̄ d̄)`
(`eccentricity_fit` on `d` needs two orbits). `α` is the median from
`t = 8` of the fit of the solved `ä`'s departure along the predictor's,
over both particles; in the standard window at `d/2` it scatters too
much to read. Before → now:

| `q²` | `hₑ` | `e` | `α` | `ΔE/∫P` from 8 | 8–12 | 12–16 | 16–20 | `d(20)` |
|---|---|---|---|---|---|---|---|---|
| 0.01 | `d/4` | 0.00080 → 0.00039 | `1.1·10⁻³` → `4.1·10⁻⁴` | 0.9676 → 0.9656 | 0.9687 | 0.9651 | 0.9631 | 0.997305 |
| 0.05 | `d/2` | 0.00403 → 0.00187 | | 0.9877 → 0.9779 | 0.9908 | 0.9757 | 0.9729 | 0.986209 |
| 0.05 | `d/4` | 0.00399 → 0.00195 | `6.6·10⁻³` → `3.9·10⁻³` | 0.9815 → 0.9718 | 0.9862 | 0.9686 | 0.9609 | 0.986337 |
| 0.2 | `d/2` | 0.0159 → 0.0084 | | 1.0370 → 0.9919 | 1.0423 | 0.9829 | 0.9603 | 0.943125 |
| 0.2 | `d/4` | 0.0157 → 0.0075 | `2.8·10⁻²` → `1.8·10⁻²` | 1.0317 → 0.9970 | 1.0521 | 0.9839 | 0.9600 | 0.942078 |
| 0.05 | `d/2`, wide | 0.00400 → 0.00194 | `3.6·10⁻³` → `1.9·10⁻⁴` | 0.9834 → 0.9671 | 0.9830 | 0.9657 | 0.9577 | 0.986408 |
| 0.2 | `d/2`, wide | 0.0157 → 0.0075 | `1.5·10⁻²` → `1.4·10⁻³` | 1.0515 → 0.9717 | 1.0323 | 0.9602 | 0.9327 | 0.943483 |

- **The inertia's part of the eccentricity is gone, and another
  remains.** `e` falls from `0.080q²` to `0.039q²` at every charge and
  both resolutions. As vectors `(A, B)` the difference is `0.074q²` to
  `0.078q²`, the estimate's `0.076q²`, at a phase 1.7 rad from what
  remains, which it partly hid before. `d` now falls from the release
  on. The rest is M6b's ("The binary" under "Measured results"): the
  circle is released without the inspiral's radial velocity `ḋ`, which
  leaves `e` of `|ḋ|/ωd`, 0.81 to 0.87 of it here (the onset takes up
  some), at a quarter orbit from the inertia's part, and at
  `q² = 0.005` M6b's `1.95·10⁻⁴`, `0.039q²`.
- **The bias of the predictor's `ä` along itself is 90 to 95 % gone,**
  as estimated: in the wide window, whose fits scatter by 0.01 to 0.03
  per solve, `α` falls from `0.073q²` to `0.004q²` at `q² = 0.05` and from
  `0.075q²` to `0.007q²` at 0.2. Its part toward `ȧ` stays, `−0.036q²` and
  `−0.033q²` (`−0.039q²` and `−0.046q²` before), which the estimate
  left out. It is the radiation reaction, which the predictor leaves
  out: with a drag of 0.93 times the dipole's in `predicted_jets`, at
  the states of the wide window's runs, the departures across `ä`, `a⃛`
  and `a⃜`, `−0.035q²`, `−0.14q²` and `−0.45q²` of themselves, vanish
  to 0.003, 0.01 and `0.1q²` (the second review, 2026-11-26; "The
  predictor's drag" below). In the standard window the fits scatter by 0.04
  to 0.4 per solve, from the face crossings, and its medians, which fall
  by only 35 to 60 %, measure those.
- **The windows still differ at 0.2, now the other way,** and the
  standard window is the robust one. With the energy's velocity terms
  (below) the wide window loses energy at 0.9346 of the dipole power at
  `q² = 0.2` against the standard window's 0.9591, 2.6 % below, where
  before it was 2.2 % above; at 0.05 0.9578 against 0.9627. Its
  `F_t`/dip from `t = 8` is 0.898 against 0.922 at 0.2. The new
  predictor moved the standard window's rate by 0.4 % at 0.2 and the
  wide window's by 4.3 %, its `F_t`/dip from 0.945 to 0.898 against the
  standard window's 0.928 to 0.922; at `q² = 0.01` the two windows agree
  to `10⁻⁴` in `F_t`/dip. So the wide window's answer leans on the
  predictor ten times as much, through the predictor's `a⃛` and `a⃜`,
  which lack the radiation reaction: a drag in the predictor brings it
  to 0.5 % of the standard window's ("The predictor's drag" below). Its
  eccentricity is the standard window's.
- **The `ΔE/∫P` above swing from window to window** at 0.2, 1.052,
  0.984 and 0.960 in `8–12`, `12–16` and `16–20` at `d/4`, because the
  energy lacked its velocity terms; with them the windows agree to
  about 1 % and a fit over `8–20` to 0.06 % between `d/2` and `d/4`
  (below).
- **The resolutions agree less in `d(20)` at 0.2,** to `10⁻³` against
  `1.2·10⁻⁴` before; at 0.05 to `1.3·10⁻⁴`. The difference oscillates,
  `+3·10⁻⁴` at `t = 8`, `+10⁻³` at 12, `+2·10⁻⁴` at 16, `−10⁻³` at 20,
  so it is the release's eccentricity, 0.0084 at `d/2` against 0.0075,
  not the rate of the inspiral; why the release depends on the
  resolution is not known **(open)**.
- **The breathing mode decays or sits at the floor in all seven:** at
  0.2 from `4·10⁻⁶` to `7·10⁻⁷` at `d/4` and at −0.14 per unit at `d/2`,
  at 0.05 at the floor, `10⁻⁷` to `5·10⁻⁷`, at `d/4` and at −0.12 at
  `d/2`, and with the wide window at the floor at both charges. The run
  at 0.2, `d/4` took 4.1 hours on a node, the wide window's at `d/2`
  2.6.

**The energy's velocity terms.** Until 2026-11-26 `orbit_diagnostics`'
energy was `Σ M(γ − 1) − K/d`, without the scalar interaction's
`−(Q₁Q₂/4πd) V` ([Diagnostics](#diagnostics), "The orbit"), which on an
eccentric orbit swings with `v²` and `d`: the "transient" of `ΔE/∫P`
above and its swings in "The release" are that. The second review found
it (2026-11-26). Adding `V` to the logged energy, a fit of
`E = E₀ − κ∫P dt` from `t = 8` to 20, with the dipole power from the
solved accelerations, `P = q²|a₁ − a₂|²/12π`, leaves residuals four to
ten times smaller, and with `c` times the velocity terms the review's
fit gives `c = 0.89` to 1.02. The
spread of `ΔE/∫P` over two-unit windows falls from 0.041 to 0.006 at
`q² = 0.2` (`d/4`), from 0.011 to 0.0014 at 0.05 and from 0.0025 to
0.0005 at 0.01. The loss rate `κ`, before the predictor's potential →
now, at `d/4` unless marked:

| `q²` | standard | standard, `d/2` | wide, `d/2` | others before |
|---|---|---|---|---|
| 0.01 | 0.9636 → 0.9637 | | | wide 0.9638, order 2 0.9636 |
| 0.05 | 0.9620 → 0.9627 | 0.9608 → 0.9625 | 0.9637 → 0.9578 | wide solved 0.9631, corrected 0.9609 |
| 0.2 | 0.9553 → 0.9591 | 0.9524 → 0.9585 | 0.9762 → 0.9346 | order 2 0.9531, corrected 0.9524, wide at `d/4` 0.9762 |

The standard window's rate falls with the charge as `−0.023q²`, the
wide window's now as `−0.15q²`. Logs from 607e557 on hold the energy
with `V`; the scripts that read earlier ones add it from `z` and `v`.

**The order `v⁴`.** `V` is the time-symmetric interaction
`∬ dτ₁dτ₂ δ((t₁ − t₂)² − r²)` expanded about `t₁ = t₂` to order `v²`.
Its order `v⁴` holds the accelerations, so its energy, a second-order
Lagrangian's, holds `ȧ` too (`interaction_energy4`); on a circle the
interaction's energy is `−(Q₁Q₂/4πd)(1 + 3v²/2 − 33v⁴/8)`. Without the
last term a slowly shrinking circular orbit of charges `±q` seems to
lose energy too slowly by `(99/8)(q²/4π)v²/(Md)` of the rate, 0.04q² at
`d = 1`, `v = 0.2`. The paper's session found it (2026-12-01): it is
most of the inspiral's growing deficit against the circular power, and
the predictor's drag takes off the rest ([The movie](#the-movie-1) under
"Measured results"). `orbit_diagnostics`
adds it given the accelerations and their rates, and `bin/binary.jl` and
`bin/inspiral_movie.jl` pass the solved ones: logs with an `energy4` row
hold it in `energy`, and `energy4` alone. The loss rates above and in
"The predictor's drag" are fits without it.

Refitted with it, from the logs' `z`, `v`, `a` and `ȧ` (studies
`twoldg-6cbfa89`, `fd16d96`, `607e557`, `c9b9501`, `51a42e7`, `76d6e08`
and `1d156bd`, fetched 2026-12-01; recomputed to order `v²` the fits
give the tables above to the digit), from `t = 8` to 20, at `d/4` unless
marked, against `κ_circ` at the fit's mean speed, 0.2002 to 0.2049 ([The
movie](#the-movie-1) under "Measured results"). The fit needs the Schott
term too, `E_S = −(q²/12π)(v₁ − v₂)⋅(a₁ − a₂)`: the radiation reaction
does the work `−P − dE_S/dt`, so `E + E_S` is what falls at the rate
`P`. `E_S` averages out over an orbit, but these fits span three quarters
of one, where it moves `κ` by up to 0.0034. With both, after the paper's
session (2026-12-01), which found the Schott term missing here:

| run | `q²` | `κ`, `v²` | with `v⁴` | with `v⁴` and `E_S` | `κ/κ_circ` |
|---|---|---|---|---|---|
| standard, solved `ä` | 0.01 | 0.9637 | 0.9640 | 0.9638 | 0.9999 |
| standard | 0.05 | 0.9627 | 0.9643 | 0.9634 | 0.9997 |
| standard, `d/2` | 0.05 | 0.9625 | 0.9643 | 0.9634 | 0.9997 |
| standard | 0.2 | 0.9591 | 0.9662 | 0.9628 | 1.0000 |
| standard, `d/2` | 0.2 | 0.9585 | 0.9651 | 0.9614 | 0.9986 |
| standard, drag | 0.2 | 0.9591 | 0.9662 | 0.9628 | 1.0000 |
| wide, `d/2` | 0.05 | 0.9578 | 0.9594 | 0.9585 | 0.9946 |
| wide, `d/2` | 0.2 | 0.9346 | 0.9414 | 0.9381 | 0.9744 |
| wide, `d/2`, drag | 0.05 | 0.9622 | 0.9639 | 0.9629 | 0.9992 |
| wide, `d/2`, drag | 0.2 | 0.9544 | 0.9614 | 0.9580 | 0.9950 |
| standard, before the potential | 0.05 | 0.9620 | 0.9660 | 0.9650 | 1.0012 |
| standard, before | 0.2 | 0.9553 | 0.9711 | 0.9679 | 1.0044 |
| order 2, before | 0.2 | 0.9531 | 0.9690 | 0.9658 | 1.0022 |
| wide, before | 0.2 | 0.9762 | 0.9921 | 0.9888 | 1.0261 |

- **The standard window loses the circular power,** to `3·10⁻⁴` at `d/4`
  at all three charges, and its fall with the charge, `−0.023q²`, is
  gone. Starting the fit anywhere from `t = 6` to 10 moves `κ/κ_circ` by
  at most `6·10⁻⁴` at `d/4`, and by up to `1.7·10⁻³` at `d/2`. Without
  `E_S` the fits over less than an orbit rose with the charge by
  `0.018q²`, which had been read here as the eccentricity.
- **The predictor's inertia `Mγ` was off by about 0.4 %** at 0.2, and
  the potential's correction moves the standard window's `κ` by −0.0051
  where the fits to order `v²` gave +0.0038.
- **The wide window stays below,** 2.6 % at 0.2 without the predictor's
  drag and 0.5 % with it, 0.08 % at 0.05 with it; the term and `E_S` are
  the same in both windows.

**The predictor's drag.** The predictor leaves out the radiation
reaction, so its `ä`, `a⃛` and `a⃜`, which the source takes, depart from
the solved motion's across themselves by `−0.035q²`, `−0.14q²` and
`−0.45q²`. `DipoleDrag(centre, q², κ)` is an external force
`−κ P/(2v²) v` with the circle's dipole power `P = q²d²ω⁴/12π`, and
`Dynamic`'s `predictor_external` gives it to the predictor alone; the
solve reads it only through the source, moving `a`, `ȧ` and `ä` by
`6·10⁻⁸` to `10⁻⁶` in the test, where reading the drag would move them
by `6·10⁻⁴`. `bin/binary.jl --predictor-drag=κ` sets it, and
`jobs/drag.jl` (Symmetry, 2026-11-26, study `twoldg-607e557`) runs
`κ = 0.93`, the grid's `F_t`/dip, with the wide window at `d/2` at
`q² = 0.05` and 0.2, and the standard window at `d/4` at 0.2. Their
logs hold the energy with its velocity terms. Without → with the drag:

| run | `q²` | `κ` | `F_t`/dip | `β` | `d(20)` |
|---|---|---|---|---|---|
| wide, `d/2` | 0.05 | 0.9578 → 0.9622 | 0.9194 → 0.9237 | `−1.8·10⁻³` → `−1.2·10⁻⁴` | 0.986408 → 0.986348 |
| wide, `d/2` | 0.2 | 0.9346 → 0.9544 | 0.8984 → 0.9175 | `−6.5·10⁻³` → `+2.8·10⁻⁴` | 0.943483 → 0.942339 |
| standard, `d/4` | 0.2 | 0.9591 → 0.9591 | 0.9218 → 0.9220 | noise | 0.942078 → 0.942085 |

- **The drag removes the departure toward `ȧ`,** `β` the median from
  `t = 8` of each solve's fit, as the review's evaluation said: the
  rest is what the drag's `κ = 0.93` and the circle's power leave.
- **It brings the windows together.** The wide window's loss rate
  rises by 0.5 % at 0.05 and 2.1 % at 0.2, to 0.05 % and 0.5 % below
  the standard window's, from 0.5 % and 2.6 %; its `d(20)` comes to
  `2.6·10⁻⁴` of the standard window's, from `1.4·10⁻³`. So the wide
  window's lean on the predictor was its `a⃛` and `a⃜` (and `ä`) without
  the radiation reaction. With the motion prescribed, the same error
  pushes the wide window's force along `v` by `+4.47ε` and leaves the
  standard window's nearly alone (the breathing instability's "Which
  `ä` the forces should read"). The 0.5 % left at 0.2, about
  `−0.025q²`, is not explained **(open)**.
- **The standard window does not notice it:** its loss rate is the same
  to `10⁻⁴`, `F_t`/dip to `2·10⁻⁴` and `d(20)` to `7·10⁻⁶`; likely
  because its window is closer to the particles, where the higher
  derivatives' terms of the source weigh less.
- **The rest is unchanged:** the eccentricity, `α`, and the breathing
  mode, at the floor in all three. The runs took 2.5, 3.1 and 4.1
  hours.

**The corrected `ä`.** `Dynamic(…; source_addot = :corrected,
source_tau = τ)` writes the source with the predictor's `ä` plus
`μ₁ ä_p + μ₂ (|ä_p|/|ȧ_p|) ȧ_p`, in the basis of the predictor's `ä_p`
and `ȧ_p`. `μ` is a running mean over `τ` of each solve's least-squares
fit of the solved `ä`'s departure from `ä_p` in that basis. It moves
only at a solve later in time than the last, so that a step's stages
weigh as their spacing, and only once the force has taken over
(`handover = 1`): during the onset the fits reach 20 and more, and a mean
that took them in drove the smoke run's Newton solve to NaN by
`t = 0.03`. Through the onset the source is the predictor's `ä`. In
`bin/breathing_loop.jl` (`--source-addot=corrected`) its gain is
`G_pred + (G_solved − G_pred)/(1 + sτ)`. With `τ = 2` that holds
`q² = 0.2` with either window, its slowest modes decaying at 0.25 and
0.34 per unit.

`jobs/cures.jl`'s `cor-q<k>-<window>-h<n>` (Symmetry, 2026-11-25, study
`twoldg-c9b9501`, jobs 611197 to 611204) run it with `τ = 2` at
`q² = 0.05` and 0.2, with both windows, at `d/2` and `d/4`. They are
measured as above from `t = 4.5` to 20, `μ₁` and `μ₂` at the end. The
wide window's runs at `d/4` agree with `d/2` to `5·10⁻⁴` in `ΔE/∫P`:

| `q²` | window | `hₑ` | growth | `F_t`/dip | `F_r`/dip | `ΔE/∫P` | `d(20)` | `μ₁` | `μ₂` |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 | standard | `d/2` | −0.17 | 0.9279 | 0.116 | 0.9779 | 0.987407 | 0.04 | −0.06 |
| 0.05 | standard | `d/4` | −0.07 | 0.9254 | 0.044 | 0.9744 | 0.987743 | 0.0035 | −0.0040 |
| 0.05 | wide | `d/2` | −0.02 | 0.9296 | 0.062 | 0.9789 | 0.987713 | 0.0033 | −0.0021 |
| 0.05 | wide | `d/4` | −0.02 | 0.9296 | 0.062 | 0.9788 | 0.987713 | 0.0036 | −0.0019 |
| 0.2 | standard | `d/2` | −0.15 | 0.9412 | 0.168 | 1.0229 | 0.947693 | 0.39 | −0.13 |
| 0.2 | standard | `d/4` | −0.14 | 0.9266 | 0.041 | 1.0060 | 0.950183 | 0.028 | −0.008 |
| 0.2 | wide | `d/2` | −0.02 | 0.9511 | 0.118 | 1.0329 | 0.949337 | 0.015 | −0.009 |
| 0.2 | wide | `d/4` | floor | 0.9507 | 0.118 | 1.0323 | 0.949367 | 0.015 | −0.008 |

- **It holds the binary everywhere.** The breathing mode's envelope
  decays in every run, or stays at the floor: at `q² = 0.2`, `d/4`,
  with the standard window from `9·10⁻⁶` to `10⁻⁶`, and with the wide
  window at 3 to `7·10⁻⁷` from `t = 6` on, where a fit gives +0.03 per
  unit from the floor's scatter alone. The standard window with the
  predictor's `ä` alone (`q1-h2-pred`) also decays at 0.2, so the onset,
  through which the source takes it, is safe.
- **It is no more accurate than the predicted `ä`.** From `t = 8`
  ("The release") the standard window gives `ΔE/∫P` 1.0283 at
  `q² = 0.2` against the predicted `ä`'s 1.0317 and order 2's 1.0302,
  and 0.9804 at 0.05 against 0.9815. Its `d(20)`, 0.950183 against order
  2's 0.950128, is a crossing: the difference is `−2.2·10⁻⁴` at
  `t = 12` and `−0.9·10⁻⁴` at 16, and order 2's own `d(20)` moves by
  `2.8·10⁻³` from `d/2` to `d/4`. It costs 4.7 hours on a node at 0.2,
  as the predicted `ä` does, against about 9 for the wide window.
- **With the wide window it changes nothing.** `μ` comes out where the
  bias's mean is: at `q² = 0.05` `μ₁ = 0.0039` and `μ₂ = −0.0019` on
  average from `t = 4.5` on, at 0.2 0.016 and −0.009. Yet `ΔE/∫P` stays
  at the predicted run's. So the bias does not set the energy.
- **Its margin shrinks as `q²/τ`.** In the model, with the standard
  window, the slowest mode at `q² = 0.2` decays at 0.54 per unit with
  `τ = 4` and 0.25 with `τ = 2`, and grows at 0.08 with `τ = 1`; with
  `τ = 2` it grows at 0.03 at `q² = 0.35` (`ℓ = 0.05`), where the
  predicted `ä`'s decays at 0.99.
- **Its mean is state outside the state vector,** in `Dynamic`'s
  scratch and advanced by the solve; `solve_state` carries it, so a
  checkpoint does (`bin/binary.jl`'s `--checkpoint`).
- **At `d/2` the standard window's mean is noise.** The face crossings'
  solved `ä` is not zero on average, the fits scatter by 0.35 to 1.2 per
  solve, and `μ₁` wanders to 0.5 at `q² = 0.05` and 1.2 at 0.2.
  The run stays stable, but `F_t`/dip scatters by 2 to 6 %. At `d/4`
  the scatter is 0.12 to 0.44 and `μ` stays within about 0.04. Between `d/4`
  and `d/2` it is not measured; an inspiral at `hₑ = 1/4` from `d = 1`
  to 0.7 ends at `d/2.8` **(open)**.

**The cure is not chosen** **(open)**; see [Open
questions](#open-questions).

### The orbits

For the repeat with independent instantaneous field and momentum
splits, see [Five radial periods with local quintic elements](#five-radial-periods-with-local-quintic-elements).
That comparison uses each historical phase series with its own
initial past throughout.

M7's series (`INSPIRAL-PLAN.md`): `bin/binary.jl --inspiral`, the
binary of [The binary](#the-binary) from the past that already inspirals
([Initial data](#initial-data)), at `G = 0.082072`, `d₀ = 1`,
`v = 0.2`, `q² = 0.005`, the force taking over over `t = 0` to 15.71,
to `t = 96.5` in the ball of `R1 = 100`: three nested cubes at `w0 = 4`
in the cube of `Lc = 16`, shells of radial width 1, data the retarded
field out to `rx1 = 200`. `bin/orbits.jl` reads five radial periods
`2π/Ω_r = 16.04` after the hand-over.

- **On Trillium** (2026-12-03 and 04, study `twoldg-f5ec52f`, Julia
  1.13.4, a whole node of 192 cores per rank), with the energy's order
  `v⁴` in the rows: `d/4` (job 3012554, 12 353 steps in 8 h 55 min),
  `d/6` (3012568, 18 529 steps in 18 h 55 min), the past's circle at
  `d/4` (`--prescribed`, 3012573, 2 h), and `d/8` over MPI on four
  nodes (3012577), cancelled at `t = 52.9` after 22 h 46 min.
- **On Symmetry** (2026-11-29 to 12-03, study `twoldg-32406b4`, Julia
  1.14.0-beta1, 64 threads per AMD node), before the energy had the
  order `v⁴`: the same four runs, `d/8` to the end (jobs 620372, 621987
  and 622714). Its rows here have the circle's value of the order,
  `−(33/8)(κ/d)v⁴` with each row's `d` and `v`, added to the energy.

**The two agree.** Through `t = 52.9`, the Trillium `d/8`'s rows, and
over all five orbits those of `d/4` and `d/6`, give every number below
the same as Symmetry's to the digits printed, `10⁻⁷` of the rate: the
circle's value of the order `v⁴` is the logged one to that, and the
two Julias and CPUs do not show. So `d/8` is Symmetry's, whose first two
orbits Trillium repeated. A step took 2.6 s at `d/4` and 3.7 s at `d/6`
on Trillium, against 4.7 and 7.3 on Symmetry.

**`ḋ` matches `circular_orbit`'s.** Per radial period, the rows' mean
`ḋ` over the mean of `circular_orbit`'s at the rows' `d`, less one, and
the orbital energy's loss against the flux through the sphere at `R`
over the same period shifted by `R`, less one; a flux reaches the end of
the run only through the fourth period at `R = 12`:

| orbit | `t` | `ḋ/ḋ_c − 1`, `d/4` | `d/6` | `d/8` | `F₄/Ė − 1`, `d/4` | `d/6` | `d/8` | `F₁₂/Ė − 1`, `d/4` | `d/6` | `d/8` |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 15.7–31.7 | `1.7·10⁻⁴` | `−0.4·10⁻⁴` | `−0.9·10⁻⁴` | `0.6·10⁻⁴` | `1.2·10⁻⁴` | `1.3·10⁻⁴` | `1.8·10⁻³` | `0.9·10⁻³` | `0.6·10⁻³` |
| 2 | 31.7–47.8 | `0.7·10⁻⁴` | `−1.0·10⁻⁴` | `−0.8·10⁻⁴` | `1.8·10⁻⁴` | `2.2·10⁻⁴` | `1.7·10⁻⁴` | `2.0·10⁻³` | `1.0·10⁻³` | `0.6·10⁻³` |
| 3 | 47.8–63.8 | `0.5·10⁻⁴` | `−1.8·10⁻⁴` | `−1.0·10⁻⁴` | `1.4·10⁻⁴` | `2.5·10⁻⁴` | `1.6·10⁻⁴` | `1.9·10⁻³` | `1.0·10⁻³` | `0.6·10⁻³` |
| 4 | 63.8–79.9 | `−2·10⁻⁶` | `−1.2·10⁻⁴` | `−1.3·10⁻⁴` | `1.8·10⁻⁴` | `1.6·10⁻⁴` | `1.3·10⁻⁴` | `2.0·10⁻³` | `0.9·10⁻³` | `0.6·10⁻³` |
| 5 | 79.9–95.9 | `1.7·10⁻⁴` | `−1.5·10⁻⁴` | `−1.7·10⁻⁴` | — | — | — | — | — | — |

The spheres at 6 and 8 lie between those at 4 and 12: at `d/4` 4.4 to
`5.7·10⁻⁴`, at `d/6` 2.7 to `4.5·10⁻⁴`, at `d/8` 2.2 to `2.9·10⁻⁴`.

- **`ḋ`** is `circular_orbit`'s to `1.8·10⁻⁴` in every period at every
  resolution; at `d/6` and `d/8` it is below by `1.2·10⁻⁴` and
  `1.1·10⁻⁴` on average over the five, the two agreeing to `9·10⁻⁵`
  per period. That is the size of the adiabatic `(ḋ/d)/Ω`, `2·10⁻⁴`,
  which the formula leaves out ([Diagnostics](#diagnostics)); whether it
  is that is not traced **(open)**.
- **The flux balances the energy** to `10⁻³` per period at every
  resolution through the spheres at 4, 6 and 8, at most `5.7·10⁻⁴` at
  `d/4`; through the sphere at 12 at `d/6` (to `1.02·10⁻³`) and `d/8`,
  not at `d/4`. There the residual falls as the flux's own error
  against the retarded field does on M6b's circle, `2.5·10⁻³`,
  `1.1·10⁻³` and `7.1·10⁻⁴` ([The flux](#the-flux)): the sphere at 12
  lies on the cube's coarsest level, at four times the finest `hₑ`.
  Extrapolated at second order from `d/6` and `d/8`, the four periods'
  mean residual is `1.0·10⁻⁴` at 4, `1.7·10⁻⁴` at 6, `0.3·10⁻⁴` at 8
  and `1.5·10⁻⁴` at 12, the flux above the loss; what it is, the
  energy's `κv⁶` terms or the field's energy near the particles, is not
  traced **(open)**.
- **What the order `v⁴` did** (pull request #28): without it the
  residual was `2.0·10⁻⁴` larger at every sphere, period and
  resolution, at `d/8` 3.3 to `3.7·10⁻⁴` at 4 and 7.8 to `8.3·10⁻⁴` at
  12, as `(99/8)(|κ|/Md)v²` predicts; `ḋ` against the formula moved by
  `3·10⁻⁵`, the formula's own shift.
- **The eccentricity** fitted at `Ω_r` from the hand-over on is
  `1.03·10⁻⁵` at `d/4` and `1.00·10⁻⁵` at `d/6` and `d/8`, twenty times
  below M6b's `1.95·10⁻⁴` from the circle. The Lagrangian's orbit
  released with `circular_orbit`'s `ḋ` keeps `9·10⁻⁸`
  ([Initial data](#initial-data)); the rest is of the size of the
  predictor's circle's gap to the Lagrangian's at the order `v⁴`,
  `1.9·10⁻⁵` in speed, not traced further. The fit's trend, whose
  curvature it fits over all five periods, has `ḋ` at their start 1.9
  to `3.8·10⁻⁴` below the formula's; the periods' means are the measure.

**The phase converges faster than second order.** The largest
difference of the unwrapped phase over each period between successive
resolutions, and the order from the ratio at the period's end:

| orbit | `d/4 − d/6` | `d/6 − d/8` | order |
|---|---|---|---|
| 1 | `5.9·10⁻⁶` | `1.9·10⁻⁷` | 8.3 |
| 2 | `1.2·10⁻⁵` | `7.9·10⁻⁷` | 7.3 |
| 3 | `2.1·10⁻⁵` | `1.1·10⁻⁶` | 9.3 |
| 4 | `3.0·10⁻⁵` | `4.6·10⁻⁷` | — |
| 5 | `4.1·10⁻⁵` | `7.3·10⁻⁷` | — |

`d/4` drifts from `d/6` by about `10⁻⁵` rad per period, and `d/6` and
`d/8` stay within `1.1·10⁻⁶` of each other, about `3·10⁻⁸` of the 32 rad
the binary turns, without growing after the third period, so that from
the fourth the ratio gives no order. "Expected accuracy" in `INSPIRAL.md`
predicts second order with the near field's orders 1–3; `d/6` is
already at a floor, whose source is not traced, and `d/12` is not
needed. The quarter ball and the cheaper `LΠ` that M7 might have needed
for it stay proposals ([Possible extensions](#possible-extensions)).

**The past's circle** (`--prescribed`) runs the past's path beyond
`t = 0`, its rates fixed at those of `d = 1`: its `ḋ` stays
`−8.1862·10⁻⁵` while `circular_orbit`'s grows to `−8.303·10⁻⁵` by the
fifth period, and its `Ω` grows linearly, so it leaves the circular
orbits and its energy against its flux is no balance (1.1 % in the first
period, 3.3 % in the fourth).

### The instantaneous M7 split

The binary driver selects the independent order-three field and momentum
split with `--instantaneous --inspiral`. The evolved variables are the
two grid remainders and each body's position and velocity. Write
$H=W\sum_b\Psi_b(z_b,v_b,a_b,j_{0b},b_{0b})$, using the original
finite lab-sliced field, its leading dipole evaluated with the solved
acceleration. The analytic momentum is $K=D_0 H$. The two grid rates are

$$
\dot\phi=\pi+(K-DH),\qquad
\dot\pi=\Delta_h\phi+(\Delta H-\rho-DK).
$$

Both parenthesized sources go through the original support-split
projection and shared-node averaging. The momentum rate also goes
through the momentum truncation used at RK stages. Inside the window,
the boosted static term obeys
$\Delta_x\Phi_C-\rho=(v\cdot\nabla_x)^2\Phi_C$. This identity
uses the finite body at its actual position and velocity.

For the prescribed control, $j_0=-\omega^2v$ and $b_0=-\omega^2a$.
For the equal-mass binary, let $r=z_1-z_2$, $u=v_1-v_2$ and
$g=a_1-a_2$. Use $\lambda=\Omega_0^2(d_0/|r|)^3$, normalized to
the initial M7 circle. Body 1 has $j_0=-\lambda u/2$ and
$b_0=-(\lambda g+\dot\lambda u)/2$, with
$\dot\lambda=-3\lambda(r\cdot u)/|r|^2$. Body 2 takes the opposite
vectors. This choice follows the local circular frequency scale as the
separation changes. Both derivatives include the dependence of the
proxy coefficients on the relative state.

The direction $D_0$ advances $(z,v,a)$ at $(v,a,j_0)$, and $D$ at
$(v,a,j)$ with the actual jerk. To evaluate $DK$, first displace the
state along $D$, recompute the proxy at the displaced state, then
differentiate $H$ along the resulting $D_0$. The mixed partial gives
$DK$ at fixed spatial position. The solver first zeros the full
finite-body force residual, with the original bare mass and own static
field convention. It then zeros the first derivative of the same
hand-over residual. That derivative includes the moving density
kernels, the analytic field and momentum, the hand-over weight and
the projected grid rates evaluated at the trial jerk. Each correction
divides a body’s residual by $M[(1-\sigma)+\sigma\gamma]$, with
$\sigma$ the hand-over weight. The solver recomputes the complete
residual after the correction. Production used an absolute tolerance
of $10^{-10}$ on the largest component of the scaled residual. Each
stage starts from the prescribed past evaluated at that time.

Initial data add $H_{\rm old}-H$ and $K_{\rm old}-K$ to the original
retarded-past remainders before nodal momentum truncation. This keeps
the physical initial prescription, including its finite-size correction.
At fixed mesh the limiter can remove a different highest mode of
the new momentum remainder. The old measurements above retain their
original split. `jobs/instant_orbits_h{4,6,8}.jl` use the M7 extraction,
restart and final-time settings with separate run and flux names.

**Source control.** Symmetry job 632064 evaluated both sources inside
the finite body, outside its support, in the window transition and
outside the window. `bin/instantaneous_control.jl` compares the second
source against a high-precision spatial Hessian of the field, the density
and an independently differentiated momentum. At the core probe, distance
$3.8794\times10^{-4}$ from the centre, the absolute differences were
$3.75\times10^{-10}$ on the circle and $7.53\times10^{-10}$ with
the second harmonic. On the latter path the first source was
$-2.09572\times10^{-5}$ there, within $5.7\times10^{-14}$ of the
chain-rule reference. All four circle probes gave zero for the first
source. An earlier double-precision Hessian comparison (632062)
lost digits in the subtraction of the density in the core. The short
binary check (632066) used an accelerated hand-over ending at
$t=0.03125$ and reached $t=0.0625$.

**Initial data and force closure.** Symmetry job 632075 checked both
bodies straddling a Cartesian face. Before momentum truncation the
reconstructed initial fields agreed at four points from the core to
outside the window, with a maximum difference of $1.78\times10^{-15}$
in $\Phi$ and zero in $\Pi$. The independent check displaces each
particle and the two actual grid vectors, re-evaluates the finite-body
force integral, and differences the full hand-over residual. With
$\epsilon=10^{-4},5\times10^{-5},2.5\times10^{-5}$ the derivative
residual norms during hand-over were $1.17\times10^{-8}$,
$2.89\times10^{-9}$ and $7.08\times10^{-10}$. After hand-over they were
$1.22\times10^{-9}$, $3.13\times10^{-10}$ and $9.57\times10^{-11}$.
The algebraic residuals were $1.31\times10^{-13}$ and $6.03\times10^{-12}$
at these two test states. The check is `bin/check_instant_force.jl`.

**Prescribed face crossing.** The primary circle has radius $0.5$ and
$\omega=0.4$. The second path adds $A\cos(\nu t+0.3)n$, with
$A=0.08$, $\nu=2\omega$ and $n=(0.6,0.8,0)$. Its jerk differs from
$j_0$ by $A\nu(\nu^2-\omega^2)\sin(\nu t+0.3)n$, and its second
derivative of acceleration differs from $b_0$ by
$A\nu^2(\nu^2-\omega^2)\cos(\nu t+0.3)n$. Both paths cross an element
face at $t=0.25$. The measurements below compare the full scalar force
(the finite-body analytic contribution plus the grid contribution)
between splits at 17 equally spaced times from 0 to 0.5. The field
columns give maximum absolute differences over those times and two
fixed probes, one near the orbit and one in the window transition.

| Path | Element width | $\max\lvert\Delta\Phi\rvert$ | $\max\lvert\Delta\Pi\rvert$ | Initial $\lVert\Delta F\rVert$ | Crossing $\lVert\Delta F\rVert$ | $\max\lVert\Delta F\rVert$ |
|---|---:|---:|---:|---:|---:|---:|
| Circle | 1/2 | 8.67e-19 | 4.28e-18 | <4e-18 | 4.39e-19 | 3.47e-18 |
| Circle | 1/4 | 8.67e-19 | 7.85e-18 | <4e-18 | 3.47e-18 | 3.47e-18 |
| Circle | 1/8 | 8.67e-19 | 2.71e-17 | <4e-18 | 3.58e-18 | 3.58e-18 |
| Two frequencies | 1/2 | 1.40e-7 | 1.47e-6 | 1.15e-7 | 1.09e-6 | 1.92e-6 |
| Two frequencies | 1/4 | 2.83e-8 | 7.30e-7 | 7.61e-8 | 1.87e-6 | 2.11e-6 |
| Two frequencies | 1/8 | 1.05e-8 | 2.95e-7 | 1.05e-7 | 2.49e-6 | 3.82e-6 |
| Two frequencies | 1/16 | 2.44e-10 | 2.14e-8 | 9.17e-9 | 2.02e-6 | 5.28e-6 |

Against the retarded point field on the two-frequency path, the maximum
$\Phi$ differences are $1.22\times10^{-5}$, $2.33\times10^{-6}$ and
$3.55\times10^{-8}$, and those in $\Pi$ are $1.29\times10^{-4}$,
$5.27\times10^{-5}$ and $1.62\times10^{-6}$. On that path the maximum
force change from width $1/4$ to $1/8$ is $1.90\times10^{-7}$ for the
exact split and $3.85\times10^{-6}$ for the instantaneous split. The
force discrepancy on these meshes grows during evolution, including
at the face. At width $1/16$, the retarded field and momentum errors
fall to $5.72\times10^{-9}$ and $1.05\times10^{-7}$. The maximum force
change from $1/8$ to $1/16$ is $1.73\times10^{-8}$ for the exact split
and $3.66\times10^{-6}$ for the instantaneous split. The peak difference
between splits grows at each refinement. All four widths exceed the body radius
$0.001$. The first-order force trend in the earlier one-element pilot
(631956) used a different mismatch applied only at order three. The
evolved controls are Symmetry jobs 632067, 632068, 632070–632073 and 632115.

**Restart.** An uninterrupted short binary and the same binary restarted
from a checkpoint produced bitwise-identical orbit, acceleration, jerk
and flux records on Symmetry. Job 632088 tested the production snapshot,
which serialized the last stage's diagnostic values. Job 632105 repeated
the comparison with those values omitted from the checkpoint. Both
versions recompute the force closure from the evolved state at each
stage. The quick CPU regression suite passed in job 632100, including
independent checks of the two sources and the relative-state predictor.

**Which historical series to compare.** Reprocessing the three
`twoldg-32406b4` runs together recovers the published phase maxima in
every period (including $7.34\times10^{-7}$ rad for $d/6-d/8$ in
period five). Combining the later Trillium $d/6$ with the earlier
Symmetry $d/8$ instead gives $4.10\times10^{-6}$ rad in that period.
The two versions of `circular_orbit` supplied slightly different
pasts. Their initial separation rates were $-8.186429022468496\times10^{-5}$
(Symmetry) and $-8.186164610243002\times10^{-5}$ (Trillium). All three
new runs use the later M7 past. The partial original Trillium $d/8$
therefore also provides a matched-past phase comparison through its
last sample; it covers two complete radial periods. Reprocessing the
older energies adds $(33/8)(Q_1Q_2/4\pi d)v^4$ to the logged energy,
with negative $Q_1Q_2$ for this binary. This reproduces the published
$d/8$ flux residuals, including $1.32\times10^{-4}$ at $R=4$ and
$5.91\times10^{-4}$ at $R=12$ in period one.

The production snapshot is `e9f3e07`, Trillium study
`m7-instant-e9f3e07`. The first allocations were jobs 3068701 ($d/4$),
3068700 ($d/6$) and 3068703 ($d/8$ across four nodes). The study uses
the archived `twoldg-f5ec52f` serial and MPI manifests, with the MPI
environment's package path set to the new solver. Both use Julia
1.13.4 and TreeAMR 0.3.3. The original and instantaneous runs have
distinct study, orbit and flux names. Within the new study on scratch,
`analysis/` holds the joined reference rows and flux. `bin/collect_m7.py`
checks the time and extraction grids against the expected samples
through 96.5 and joins at the recorded restart time. Its inputs are one
SimLaunch run directory and an output prefix. `bin/orbits.jl` reads
the resulting `.rows` and `.flux` files using the same analysis as M7.
`bin/compare_m7_phase.jl` reads the matched-resolution pairs.
`bin/format_m7_comparison.py` takes the published reanalysis and the
new `orbits.jl` report, verifies all three widths and the extraction
coverage, and places the two series side by side. The study's final
analysis target is `analysis/instantaneous-comparison.md`.

**Coarse production result.** The $d/4$ run recorded every one of the
12,353 orbit samples and 1,545 flux samples through $t=96.5$. The process
then received SIGBUS and Slurm recorded a failure. The sampling and
finiteness checks passed, and the M7 analysis recovered all five periods
from the saved output. Here $F_R/E-1$ compares the retarded-time mean
flux at radius $R$ to the mean energy loss over the same emission period.

The first $d/6$ allocation saved step 9454 at $t=49.23958333$ before
a SIGBUS during process exit. The first $d/8$ allocation stopped at
step 8952 and $t=34.96875$ with a checkpoint on each of its four ranks.
The continuations were submitted as Trillium jobs 3081510 and 3081498.
Both were cancelled while pending on December 11 to work on force
accuracy. The supervisor was stopped, and the restart files for both
resolutions were verified in the original study.
The serial continuation points to a private installation of the original
Julia 1.13.4, after the site's default switched to 1.13.5. The MPI
wrapper already named its 1.13.4 executable explicitly.

| Period | Instantaneous $\langle\dot d\rangle$ | Original Symmetry $d/4$ | New rate / formula − 1 | $F_4/E-1$ | $F_6/E-1$ | $F_8/E-1$ | $F_{12}/E-1$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | −8.217163e-5 | −8.219106e-5 | −6.67e-5 | 1.75e-4 | 5.46e-4 | 5.61e-4 | 1.95e-3 |
| 2 | −8.239575e-5 | −8.239569e-5 | 7.05e-5 | 9.06e-5 | 4.66e-4 | 4.74e-4 | 1.86e-3 |
| 3 | −8.260876e-5 | −8.260821e-5 | 5.55e-5 | 1.31e-4 | 5.14e-4 | 5.17e-4 | 1.92e-3 |
| 4 | −8.282200e-5 | −8.281967e-5 | 2.68e-5 | 1.64e-4 | 5.47e-4 | 5.48e-4 | 1.95e-3 |
| 5 | −8.304985e-5 | −8.305065e-5 | 1.57e-4 | — | — | — | — |

The fitted eccentricity is $1.006\times10^{-5}$, compared with the
published $d/4$ value $1.029\times10^{-5}$. All fifth-period retarded
extraction windows extend beyond the final sample.

<!-- m7-instant-e9f3e07-final-comparison -->

#### Leading errors in the instantaneous split

Write $g=H_e-H$ and $k=K_e-K$, with subscript $e$ denoting the
prescribed exact-jet split on the same path. The exact change in the two
remainder variables is $(g,k)$. Substituting it in the two remainder
equations recovers $(Dg,Dk)$. In particular, for an instantaneous
function of $(z,v,a)$ the first source is
$S_1=(D_0-D)H=\sum_b(j_{0b}-j_b)\cdot\partial_{a_b}H$.
The derivative here includes the acceleration dependence of the proxy
coefficients. Both source terms are essential for this identity.

**Which term the mesh must represent.** Symmetry job 633255 used the
two-frequency control at its crossing, with $\ell=0.001$. It measured
angular RMS differences over 96 directions at each radius. Between
$r=0.016$ and $r=0.032$ the order-two field difference grew from
$4.46\times10^{-8}$ to $8.93\times10^{-8}$. The additional order-three
piece grew from $2.34\times10^{-9}$ to $9.34\times10^{-9}$. The momentum
difference and first source each remained nearly constant at
$2.55\times10^{-5}$ and $2.46\times10^{-5}$, respectively. The
second-source difference halved from $3.97\times10^{-4}$ to
$1.98\times10^{-4}$. Here the order-two lab-slice jerk mismatch carries
an $r f(\hat n)$ term, in addition to the order-three $r^2 f_3(\hat n)$
term. The angular dependence matters because the force reads a gradient.
For $\ell\ll h$, interpolation of these structures on a particle element
can give force errors of orders $h^0$ and $h^1$, respectively. Schematically, the corresponding
force terms scale as $Q^2 C_j (j-j_0)$ and $Q^2 h C_b (b-b_0)$, with
angular and velocity dependence in the coefficients and mixed terms
at order three. Keeping the actual acceleration removes the independent
order-one dipole error proportional to self-inertia. A first uncancelled
$r^3$ field term would instead give a local $O(h^2)$ gradient error. These
are local scalings for an unresolved body. The fixed-width body is
regularized inside its support. The current force transfer assumes
$2\ell<h$ and would need to integrate over more elements to test a
fully resolved core at fixed $\ell$. A point-charge retarded field is an
off-body reference. Comparing the two splits at fixed $\ell$ cancels the
choice of finite-body model from the continuum comparison.

The angular coefficient can be read from the exterior order-two
lab-slice polynomial. Let $y=\Lambda(v)(x-z)$, $R=|y|$,
$n=y/R$, $s=v\cdot n$, $\delta j=j-j_0$ and
$\delta B=\gamma^3\Lambda(v)\delta j$. Where $W=1$ the leading
field difference for $\ell\ll R$ is

$$
g_2=\frac{Q R}{\pi}(\delta B\cdot n)
               \left(\frac{s^3}{24}-\frac{s}{8}\right).
$$

The order-two rest-frame term depends only on acceleration and
cancels. The two pieces displayed here come from the exterior
$(v\cdot y)(B\cdot y)/R$ and $(v\cdot y)^3(B\cdot y)/R^3$
terms of the lab slice. The finite-radius corrections have additional
powers of $\ell^2/R^2$. The leading first source is
$S_{1,0}=-(Q/8\pi)(1-s^2)\,n\cdot\gamma^2\Lambda(v)\delta j$,
from the acceleration derivative of the order-one field.
Since $k=Dg-S_1$, its degree-zero part is
$k_0=-v\cdot\nabla_x g_2-S_{1,0}$. This makes the parity of the
leading error explicit. The field difference is even in $n$, while
its gradient and the leading momentum difference are odd. Symmetric
sampling about the particle can therefore suppress the leading force error.
In job 633590 the angular RMS residual of the displayed $g_2$ against
the point-limit order-two field was below $1.7\times10^{-20}$ on all
six shells. With $\ell=0.001$ the residual fell from
$1.32\times10^{-11}$ to $6.62\times10^{-12}$ when the lab radius
doubled from 0.016 to 0.032, as the first $O(\ell^2/R)$ correction
predicts. At 0.016 the RMS residuals of $k_0$ and $S_{1,0}$ against
the complete finite-radius expressions were $9.40\times10^{-8}$ and
$3.66\times10^{-8}$, respectively.

**Readout versus evolution.** Job 633252 applied the actual force
pairing to the nodal interpolants of $g$ and the truncated $k$, at the
same 17 particle positions used by the evolution. Subtracting the
analytic finite-body force of $(g,k)$ isolates the error of representing
and reading the change of split at one instant. Its initial value matched
the evolved comparison to $3.5\times10^{-16}$ across the four grids.
At $h=1/8$ and $1/16$ its maximum was $1.67\times10^{-7}$ and
$2.67\times10^{-7}$, respectively. Subtracting this vector error from
the evolved vector error at each time left maxima of $3.89\times10^{-6}$
and $5.51\times10^{-6}$. The larger discrepancy developed after the
initial transformation. In the readout test the incremental order-three
force contribution fell from $3.79\times10^{-8}$ at $1/8$ to
$3.78\times10^{-9}$ at $1/64$. The lower-order contribution depended
on the particle's position within the element.

A separate test (633285) fixes the mesh phase as well as comparing the
same physical time. At interior fractional coordinates $(.23,.37,.43)$
and fixed $\ell/h=1/32$, the interpolated force error through order two
was $1.255\times10^{-7}$ at $h=1/8$ and $1.250\times10^{-7}$ at
$h=1/64$. The incremental order-three error fell from
$3.00\times10^{-8}$ to $3.74\times10^{-9}$ over the same eightfold
refinement. With $\ell=0.001$ fixed, the interior order-two error also
changed little, from $1.259\times10^{-7}$ to $1.238\times10^{-7}$.
Faces and edges had different coefficients. The exactly centered corner
had strong symmetry cancellations. This frozen test demonstrates the
underresolved $h^0$ and $h^1$ terms without fitting a slope to different
particle positions.

**First-equation projection.** Let $P$ be support-split source projection
followed by shared-node averaging, and $T$ the element projector onto
the momentum space. The production snapshot uses
$\dot\phi_h=\pi_h+P S_1$, with $T\pi_h=\pi_h$. Its highest field modes
therefore integrate $(1-T)P S_1$. Projecting the source as $TP S_1$
gives the field rate the same degree as the momentum, as described in
[Sources and truncation](INSPIRAL.md#sources-and-truncation). The option
`Instantaneous(motion, proxy; truncate_first=true)` applies this
operation at every source evaluation, including inside the jerk solve.

Peak two-frequency force differences from the exact-jet control and
the differences at the face crossing are shown below. Both columns
in each pair use the same reference and physical data.

| Element width | Baseline peak | Projected peak | Baseline crossing | Projected crossing |
|---|---:|---:|---:|---:|
| $1/2$ | 1.923e-6 | 4.027e-7 | 1.094e-6 | 9.081e-8 |
| $1/4$ | 2.112e-6 | 2.588e-7 | 1.869e-6 | 1.583e-8 |
| $1/8$ | 3.821e-6 | 2.960e-7 | 2.493e-6 | 5.960e-8 |
| $1/16$ | 5.281e-6 | 3.702e-7 | 2.019e-6 | 1.205e-7 |

Symmetry jobs 633251, 633226, 633227 and 633250 used the projected
source. At $1/16$ the projection reduced the peak by a factor of 14.3.
The three finest projected peaks show no positive convergence order.
The projected physical force changed by $2.15\times10^{-7}$ from
$1/4$ to $1/8$ and $2.21\times10^{-7}$ from $1/8$ to $1/16$.
The corresponding exact-jet differences were $1.90\times10^{-7}$
and $1.73\times10^{-8}$. At $1/16$ the maximum split
differences at the two field probes fell to $1.71\times10^{-10}$ in
$\Phi$ and $2.56\times10^{-8}$ in $\Pi$. The projected field errors
against the retarded point reference there were $5.78\times10^{-9}$
and $1.05\times10^{-7}$.

At $h=1/4$, halving the RK4 step changed the split-force difference by
at most $2.61\times10^{-11}$ (633228). The unfiltered peak was
$2.11\times10^{-6}$. Increasing the far Gauss order from 6 to 9, the
near sinh, middle, and inner orders from 48/16/24 to 64/24/36, and
the four graded orders from 14/10/8/7 to 20/16/12/10 changed the split
difference by at most $1.43\times10^{-14}$ (633258). The single-frequency circle has $S_1=0$ and is
insensitive to this projection. Increasing the physical radius to $0.03125$ at fixed grid
gave unfiltered peak split differences of $1.86\times10^{-6}$ at
$h=1/4$ and $3.12\times10^{-6}$ at $1/8$ (633237, 633238). Changing
the radius changes the physical finite-body problem, so each of these
compares two splits at its own radius. The original OLDG wave analysis describes
the one-degree difference between the field and its time derivative.
[Miller and Schnetter, appendix D](https://arxiv.org/pdf/1604.00075#page=27)

**Absolute finite-body force.** A charge in uniform translation has
the exact boosted finite-density field $\Phi_C$, with
$\Pi_C=-v\cdot\nabla\Phi_C$. Its self-force vanishes by reflection
symmetry of the support integrals. Jobs 633580–633585 used
$v=(0.12,0.16,0)$ and initialized both splits with that physical
solution. The field probes and the moving support lie within its
causal domain on the periodic box over $0\le t\le0.5$. The reference
uses the exact zero jerk. The instantaneous variant deliberately uses
$j_0=-0.16v$ although $a=j=0$, which excites the order-two error.
Here the numbers are absolute total-force norms measured against zero.

| Width | Exact-jet peak | Baseline peak | Projected peak | Baseline crossing | Projected crossing |
|---|---:|---:|---:|---:|---:|
| $1/2$ | 3.470e-6 | 3.417e-6 | 3.401e-6 | 3.115e-6 | 3.052e-6 |
| $1/4$ | 1.953e-7 | 6.737e-6 | 4.969e-7 | 4.605e-6 | 4.324e-7 |
| $1/8$ | 1.947e-8 | 3.378e-6 | 5.715e-7 | 2.961e-6 | 1.514e-7 |

At $1/8$ the exact-jet force norm at the crossing was
$9.51\times10^{-10}$. The projected instantaneous reconstruction's
maximum errors against the boosted field at the two probes fell from
$1.04\times10^{-5}$ to $8.35\times10^{-8}$ in $\Phi$ and from
$1.03\times10^{-4}$ to $1.37\times10^{-6}$ in $\Pi$ over the three
meshes. Projecting the first source reduced the absolute force error
on both finer grids. The projected peak no longer decreased from
$1/4$ to $1/8$. The test is available with
`bin/instantaneous_control.jl --crossing --uniform`.

**Discrete equation residual.** For a prescribed path form the nodal
change $C_h=(I_hg,TI_hk)$, where $I_h$ samples at the field nodes.
The discrete right-hand sides, including the stage projection, give
the residual $f_{h,\mathrm{inst}}(u+C_h)-f_{h,e}(u)-\partial_t C_h$.
The prescribed grid equations are affine, so choosing zero reference
remainder gives the same residual as choosing the evolved one.
`bin/instantaneous_split_residual.jl` differentiates the two nodal
functions at fixed spatial position and uses the production source
rules. On the single-frequency control the volume RMS of each equation
in a radius-0.75 ball around the particle was below $3.1\times10^{-17}$
both before and at the crossing (633569). For the two-frequency case
at the crossing the first-equation RMS at $h=1/8$ fell from
$1.09\times10^{-7}$ to $4.46\times10^{-8}$ with projection. The
second-equation RMS was $1.64\times10^{-6}$ in both cases. Applying
the force pairing to the residual at that instant gave
$2.12\times10^{-5}$ before projection and $3.09\times10^{-6}$ after.
At $h=1/4$ that last diagnostic increased from $1.83\times10^{-5}$ to
$2.63\times10^{-5}$ even as the evolved peak force difference decreased
(633570, 633571). A pointwise residual is a forcing rate. Its
propagation and cancellations over time enter the force error.

**Binary jerk predictor.** Jobs and scripts for the alternative use the
same evolved variables and the actual acceleration in the leading term.
For a nonradial equal-mass binary let $s=(r\cdot u)/r^2$,
$u_\perp=u-sr$, $g_a=a_1-a_2$,
$B=(g_a\cdot u_\perp)/|u_\perp|^2$ and
$L=-(g_a-Bu)\cdot r/r^2$. Assume the two coefficients of the in-plane
acceleration $-Lr+Bu$ locally vary as $|r|^{-3}$. Differentiating that
model gives relative jerk $J=-Lu+3Lsr+Bg_a-3Bsu$. Use $(J/2,-J/2)$
for the two bodies. The next proxy coefficient is the chain derivative
of the *entire instantaneous* $J(r,u,g_a)$ in the direction $(u,g_a,J)$.
This differentiates the inferred coefficients. The predictor needs
nonzero transverse relative velocity, and projects out any independent
out-of-plane acceleration in its fit. Putting the solved jerk directly
in the order-two field would bring its actual time derivative into
$DH$. The fitted predictor keeps the differentiated force closure at
the level of jerk.

On Trillium, `bin/replay_m7_jerk.jl` compared each predictor with the
recorded force-solve jerk at 249 common times from 16 to 31.5. The
positions and velocities in a row are the accepted state, while its
acceleration and jerk come from the last RK stage at the same time.
The table gives the RMS Euclidean error per body. The simple central
variant differentiates $-\lambda r$, adding $3\lambda sr/2$ to body
1's baseline jerk. The point-force variants differentiate the existing
relativistic point acceleration along the recorded velocity and
acceleration, with the optional analytic dipole drag coefficient set to 1.

| Jerk model | $d/4$ | $d/6$ | $d/8$ |
|---|---:|---:|---:|
| Baseline | 1.720e-5 | 1.637e-5 | 1.637e-5 |
| Central | 6.930e-6 | 3.765e-6 | 3.829e-6 |
| Point forces | 6.867e-6 | 3.573e-6 | 3.637e-6 |
| Point forces with dipole drag | 6.031e-6 | 1.732e-6 | 1.839e-6 |
| Instantaneous radial and tangential fit | 5.871e-6 | 1.274e-6 | 1.423e-6 |

The fitted predictor reduced the $d/4$ RMS from $1.70\times10^{-5}$ to
$3.00\times10^{-6}$ over $16\le t\le96$. Its maximum over that interval
increased from $8.48\times10^{-5}$ to $9.10\times10^{-5}$. Job 633256
tested it with the projected source inside the full binary closure.
The independent centered-difference residual at step $2.5\times10^{-5}$
was $7.25\times10^{-10}$ during hand-over and $7.77\times10^{-11}$
after hand-over.

On four M7 checkpoints, Trillium jobs 3081633 and 3081773 rebuilt
the production problem and solved the force again at the accepted RK
state. The times were 81.40625 and 90.9375 on $d/4$, and 46.15104 and
49.23958 on $d/6$. Across both bodies the largest change from last-stage
to accepted-state jerk was $2.11\times10^{-9}$, while the baseline
predictor missed the accepted jerk by $1.63$ to $1.83\times10^{-5}$.
Tightening the scaled solve tolerance from $10^{-10}$ to $10^{-12}$
at each fixed state changed the acceleration by at most
$9.79\times10^{-11}$ and the jerk by at most $7.91\times10^{-12}$.
At these four times the predictor dominated both the stage-sampling
and force-solve errors. The phase comparison measures their cumulative
effect together with the spatial and time integration errors.

**Total force on the prescribed M7 past.** A second binary control uses
the M7 inspiralling past for both bodies, shifts the orbit so that body
1 crosses an element face at $t=1/4$, and evolves from 0 to 0.5 on the
periodic control box. All variants start from the same physical retarded
data. The force includes the grid, own field and companion field. The
entries are maximum Euclidean differences from the exact-jet split on
the same mesh over both bodies and 17 times. The crossing columns
give the difference on body 1 at the crossing itself.

| Alternative | Peak $d/4$ | Peak $d/6$ | Peak $d/8$ | Crossing $d/4$ | Crossing $d/6$ | Crossing $d/8$ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3.628e-9 | 2.004e-9 | 1.213e-9 | 2.794e-9 | 7.621e-10 | 2.317e-10 |
| Project first source | 3.057e-10 | 1.126e-10 | 2.157e-10 | 1.215e-10 | 3.148e-11 | 5.970e-11 |
| Change jerk predictor | 3.065e-11 | 1.684e-11 | 1.009e-11 | 2.339e-11 | 6.561e-12 | 2.202e-12 |
| Both changes | 2.578e-12 | 9.686e-13 | 1.780e-12 | 9.648e-13 | 4.181e-13 | 6.107e-13 |

The prescribed predictor gap peaked at $1.617\times10^{-5}$ with the
baseline and $1.368\times10^{-7}$ with the relative force fit. The
corresponding peak errors in $b_0$ were $6.414\times10^{-6}$ and
$1.096\times10^{-7}$ against the known second derivative of acceleration. These
same-path comparisons isolate the discretization's response to changing
the split. The cross-resolution comparison below measures a further
contribution to the error in the physical force. The implemented
options for the dynamic driver are `--instantaneous --truncate-first`
and `--instantaneous --relative-proxy`, independently or together.
The log label records both choices and restart checks require matching
arguments. Symmetry jobs 633242, 633243, 633273, 633274, 633563 and
633564 ran the comparisons with `bin/instantaneous_binary_accuracy.jl`.

Refining the mesh changes the physical force even when the split is
held fixed. In job 633565 the peak $d/4$ to $d/6$ changes were
$1.17143\times10^{-7}$ for the exact-jet control,
$1.14935\times10^{-7}$ for the baseline and $1.17143\times10^{-7}$
with both changes. For $d/6$ to $d/8$, job 633592 measured
$3.25000\times10^{-8}$ for the exact-jet control,
$3.34594\times10^{-8}$ for the baseline and $3.25000\times10^{-8}$
with both changes. At the crossing the exact-jet $d/4$ to $d/6$ refinement difference
on body 1 was $5.74\times10^{-8}$ radially and $2.70\times10^{-9}$
tangentially. The measured split sensitivity is smaller than this
common mesh dependence, even for the baseline. The signed trapezoidal
integral of $\sum_b v_b\cdot(F_b-F_{b,e})$ over the 17 samples at
$d/6$ was $5.65\times10^{-12}$ for the baseline and
$-5.44\times10^{-14}$ with both changes.
`bin/compare_binary_forces.jl` uses the prescribed velocities for
this scalar-force diagnostic. The orbital energy and retarded flux
balance in the released binary are measured separately.

**Orbital sensitivity.** The first complete radial period of the
unmodified instantaneous M7 runs had maximum matched-past phase shifts
against the original Trillium runs of $5.34\times10^{-6}$,
$6.24\times10^{-7}$ and $7.98\times10^{-7}$ rad at $d/4,d/6,d/8$.
The new interresolution maxima were $1.84\times10^{-6}$ and
$8.22\times10^{-8}$ rad, compared with $5.9\times10^{-6}$ and
$1.9\times10^{-7}$ rad in the published first period. The mean shrinkage rates were
$-8.217163\times10^{-5}$, $-8.217270\times10^{-5}$ and
$-8.216962\times10^{-5}$. The sign and size of the successive changes
provide no stable order estimate from this period.

The five $d/4$ matched-past phase maxima by period were
$(5.34,9.95,13.69,17.07,20.41)\times10^{-6}$ rad. At $d/6$ the
second-period maximum was $2.28\times10^{-6}$ rad and the mean shrinkage
rate was $-8.238497\times10^{-5}$. The first-period $d/6$ flux-to-loss
residuals at $R=4,6,8,12$ were $5.47\times10^{-5}$,
$2.05\times10^{-4}$, $2.63\times10^{-4}$ and $8.32\times10^{-4}$.
Trillium job 3081576 analyzed the first allocations with Julia 1.13.4
and reproduced the earlier common first-period analysis byte for byte.

**Short released-orbit comparison.** Changing only the projection leaves
the continuum functions $H,K$ and the algebraic acceleration equation
the same. This permits a comparison from a common accepted checkpoint
with both grid remainders and both particle states identical. The
first-source projection enters the differentiated force through the
grid rates, so the initial jerk can already differ. Trillium job
3081936 restarted $d/4$ at $t=90.9375$ and evolved both versions for
0.375. The baseline reproduced every saved position, velocity,
separation and phase in the production interval bit for bit. The
projected branch initially had identical force and acceleration.
The maximum differences during the interval were $1.49\times10^{-9}$
in total scalar force, $2.08\times10^{-7}$ in accepted-state jerk,
$6.31\times10^{-11}$ in separation and $3.59\times10^{-11}$ rad
in phase. The maximum force differences on the two steps bracketing
each body's face crossing were $5.17\times10^{-10}$ and
$1.30\times10^{-9}$, respectively. Job 3082113 repeated the comparison
at $d/6$ starting at $t=46.15104167$. The unprojected replay again
matched production bit for bit, with identical initial force and
acceleration across treatments. The maximum changes were
$4.45\times10^{-9}$ in force, $1.37\times10^{-7}$ in jerk,
$2.02\times10^{-10}$ in separation and $5.94\times10^{-12}$ rad in
phase. The two crossing brackets reached $1.79\times10^{-10}$ and
$4.01\times10^{-9}$ in force difference. The signed differences in
$\int\sum_b v_b\cdot F_b\,dt$ were $3.60\times10^{-11}$ at $d/4$
and $3.68\times10^{-11}$ at $d/6$. These are two different segments
of the released orbit. Measuring a refinement rate or secular phase
shift requires common time intervals across the resolutions.
`bin/m7_projection_segment.jl` and `bin/compare_m7_projection_segment.py`
use the production mesh and timestep and compare accepted steps.

The independent-split plane diagnostic now adds $H$ and $K$ inside the
window. The earlier plane reader added the old field and its rate.
The crossing measurements above reconstructed $H,K$ explicitly, and
M7 extracted the flux outside the window at all four radii. The
projection and plane tests passed (633254), as did the final CPU quick
suite (633402). A short free binary using both options gave identical
orbit, solved acceleration, jerk and flux rows across a checkpoint
restart (633401).

**Next accuracy checks.** A matched released binary with the projected
source and each candidate predictor would test whether the prescribed
improvement carries to secular observables. Use identical physical
initial data and hand-over, compare phase and period-integrated work
with the original same-past series, and examine the radial and tangential
forces separately around crossings. Translating the inner mesh relative
to the same orbit would test how much of the secular error comes from
mesh phase. For an accelerated absolute force benchmark, a separately converged
retarded integral of the moving finite density on a prescribed path
would test errors common to both splits. It must match the initial-data
prescription as well as the body profile. One way is to add the
homogeneous wave with Cauchy data equal to the difference between
the M7 initial data and the finite-density retarded solution at
$t=0$. The force comparison would then use the same support average
of that total field and momentum. The fixed-in-element tests measured
the error with an underresolved body. A fixed-radius study with several
elements through the body would require extending the transfer's support
enumeration.

### Force accuracy at an element crossing

The two prescribed tests use a periodic cube of side 6, the M7 charge
and finite radius, the standard 1.25–2.5 window, and an element-face
crossing at $t=1/16$. The two transverse positions in element units
are $(0.23,0.43)$ and $(0.47,0.11)$. Translate the path and window
together to keep the continuum problem at the particle identical.
The outer periodic seam is outside the physical domain of dependence.
The main series uses $P=3$, RK4 with $\Delta t=h/64$, and 17 common
samples through $t=1/8$. Both remainder sources are active. The
reference discretization uses the projected first source and
$j_0=-0.16v$, $b_0=-0.16a$.

**Uniform translation.** For $v=(0.12,0.16,0)$ the physical solution
is the boosted finite profile and its translating rate, and the
exact force vanishes. Let $U_*(t)$ be the nodal projection of the
exact two remainders, including the momentum truncation. Using the
linear limited wave operator $A_h$ and the two discrete loads $s_h$,
form $R=A_h U_*+s_h-\dot U_*$ at each RK stage. Evolve two zero-data
waves forced respectively by $(R_1,0)$ and $(0,R_2)$, and a third
independent wave from $U_*(0)$ with the usual loads. Reading the
force on $U_*$ measures the instantaneous representation error.
Its vector sum with the two propagated grid forces can be compared
directly with the total force of the third evolution.
The diagnostic is `bin/translation_defect.jl`.

**Changing the first source and the force transfer.** The representation
and first-equation contributions motivated a paired experiment.
Use $H_b,K_b$ computed with zero proxy jerk and zero proxy second
derivative of acceleration as an auxiliary analytic field. It retains
the same position, velocity and actual acceleration. Let
$C=(I_h(H-H_b),T I_h(K-K_b))$, where $T$ truncates the momentum.
The first source can then be assembled as
$s_{1,b,h}+C_\pi-\dot C_\phi$. The actual derivative in this
expression is evaluated at the RK stage. The second equation uses
the original projected source throughout. In the force readout use
$F_b+B_h(u+C)$, where $F_b$ is the analytic support force of the
auxiliary field, $u=(\phi_h,\pi_h)$ and $B_h$ is the usual grid force
pairing. This cancels the representation error of the *known increment*
between the two analytic splits in the particle force. It requires
no knowledge of the physical retarded force. On uniform translation
the auxiliary split happens to be the exact local field. The accelerated
test checks how much benefit survives when that coincidence ends.
`bin/force_transfer_control.jl` varies the first source and readout
independently on prescribed motion.

**Absolute accelerated reference.** The centre drifts along $y$ with
$z(t)=0.16t$ before zero and $z(t)=0.16t+0.012(1-\cos 2t)^2$ afterwards,
up to the constant used to place the crossing. The acceleration contains
two frequencies. The position matches the incoming line through its
third time derivative. The physical Cauchy data are therefore exactly
the boosted finite field and its translating momentum. Subtract the
chosen $H,K$ from both data before projection.

`bin/finite_retarded_force.jl` independently integrates the retarded
Green function on rays from each target point inside the lab-sliced
support,
$\Phi(x,t)=-(4\pi)^{-1}\int d\Omega\int_0^{r_{\rm exit}}r\,
\rho(x+r n,t-r)\,dr$. The lab time and spatial derivatives use the
same integrals of the corresponding density derivatives. The density
vanishes at the ray exit. Integrating the tangent-line solution with
the same quadrature and subtracting it reduces cancellation in the
force. That solution's exact integrated force is zero. Axial symmetry
removes the target azimuthal integral. Translating and accelerating
controls use the same fixed proper radius $0.001$ at every $h$.

The physical force integrates the reconstructed total field. The
driver reports the effective force with its own instantaneous boosted
profile subtracted. Although the spatial force of that profile vanishes
by parity, differentiating its Lorentz contraction at fixed lab
position gives $F_C=-\tfrac12\delta m\,\gamma(v\cdot a)v$ for this
profile. In the rest ball angular averaging gives a factor $1/3$,
and $\int \rho\,y\cdot\nabla\Phi_0=-\tfrac12\int\rho\Phi_0
=\tfrac32\delta m$. A direct finite-support integral of the velocity
derivative of the boosted field verifies the expression. At the final
sample $F_{C,y}=-3.00027486\times10^{-5}$ and the full retarded
force is $-2.3446298775\times10^{-3}$. Subtract $F_C$ on the reference
side to compare like forces. Adding it to the numerical force gives
the identical error against the full physical reference.

Increasing the target quadrature from 8 to 12 points per coordinate
changed the reference force by at most $5.12\times10^{-11}$. With 12
target points, increasing the angular order from 12 to 20 changed it
by $1.17\times10^{-13}$ and increasing the ray radial order from 10
to 16 by $7.87\times10^{-14}$. The two finest combined rules
$(16,28,16)$ and $(20,36,20)$ differed by $2.21\times10^{-14}$.
Integrating the field gradient against the density or integrating the
field against the negative density gradient agreed in the force to
$2.50\times10^{-14}$ on the finest rule.

The table gives the largest sampled Euclidean force error over both
face offsets. The final two columns give the largest error exactly at
the crossing. “Adjusted” uses both the modified first source and the
support-moment correction. The degree-five run uses the reference
discretization with half the degree-three timestep.

| Motion | $h$ | Reference $P=3$ peak | Adjusted $P=3$ peak | Reference $P=5$ peak | Reference $P=3$ crossing | Adjusted $P=3$ crossing |
|---|---:|---:|---:|---:|---:|---:|
| Translation | 1/2 | 7.35e-7 | 1.19e-7 | — | 2.96e-7 | 2.11e-8 |
| Translation | 1/4 | 7.05e-7 | 9.19e-8 | — | 3.02e-7 | 6.17e-8 |
| Translation | 1/8 | 9.32e-7 | 9.23e-8 | — | 3.67e-7 | 5.67e-8 |
| Axial acceleration | 1/2 | 6.94e-6 | 7.46e-6 | 3.64e-6 | 6.71e-6 | 6.65e-6 |
| Axial acceleration | 1/4 | 4.94e-6 | 4.30e-6 | 3.54e-6 | 4.30e-6 | 4.25e-6 |
| Axial acceleration | 1/8 | 3.02e-6 | 2.57e-6 | — | 1.51e-6 | 1.69e-6 |

The independent error decomposition closed to $2.28\times10^{-13}$
in force across all translation runs. At $h=1/8$ the peaks of the
instantaneous representation, propagated first equation, and propagated
second equation were $6.45\times10^{-7}$, $6.45\times10^{-7}$ and
$9.23\times10^{-8}$. Their directions and times differ. Adjusting both
terms leaves a force close to the second contribution. At $h=1/8$ the
larger absolute error in the trapezoidal signed work
$\int v\cdot\delta F\,dt$ fell from $5.74\times10^{-9}$ to
$2.37\times10^{-10}$.

On axial acceleration the larger absolute signed-work error at $h=1/8$
grew from $4.21\times10^{-9}$ to $6.68\times10^{-9}$. At $h=1/4$,
degree five gave a crossing error of $2.28\times10^{-7}$ and a largest
absolute work error of $1.07\times10^{-8}$, compared with
$4.30\times10^{-6}$ and $5.39\times10^{-8}$ at degree three.
The degree-five peak changed little between the two widths. Halving
the degree-three step at the first offset and $h=1/4$ moved the force
by at most $6.46\times10^{-12}$ in the reference discretization and
$5.69\times10^{-12}$ in the adjusted one. Substituting the exact
prescribed trajectory derivatives in the original split at this offset
gave peak errors of $8.42\times10^{-6}$ and $4.65\times10^{-6}$ at
$h=1/2,1/4$. The short axial test includes a wave emitted at the onset
of the acceleration and only the early part of the two-frequency motion.

**Original curved trajectory.** The 0.08-amplitude control in
`bin/instantaneous_control.jl` has an established retarded initial-data
prescription. Inside the past domain of dependence it uses the point
retarded Cauchy data plus the difference of the finite and point-model
order-three analytic Cauchy data. `bin/curved_retarded_force.jl`
integrates the moving finite density on the cone ending at every
target-support quadrature point. At every positive sample the entire
source part of this cone lies after zero. The homogeneous contribution
from the point-retarded Cauchy data vanishes there by the retarded
solution formula. On the initial sphere only the finite-minus-point
Cauchy correction $(g,p)$ remains. The Kirchhoff average of
$g+t(\partial_n g+p)$ supplies its field, and the average of
$2\partial_n g+p+t(\partial_n^2g+\partial_n p)$ its momentum.
The code evaluates these spatial derivatives at fixed initial data
by automatic differentiation. At zero it reads the initial force
directly. The maximum sampled homogeneous correction to the force
after zero was $4.97\times10^{-14}$. This establishes the initial-data
match for this specific control.

Increasing the curved target rule from 9 to 12 points in radius and
polar angle changed the force by at most $6.86\times10^{-11}$. At target
order 12, raising the source angular order from 16 to 22 and its radial
order from 12 to 16 changed the force by less than $6.4\times10^{-15}$
each. Raising the target order again to 16 changed the positive-time
samples by at most $5.58\times10^{-15}$ and the initial sample by
$4.48\times10^{-12}$. Seventeen samples at intervals of $1/32$ cover
the original $t=1/4$ crossing and end at $t=1/2$.

The initial curved force also exposed a precision issue. In job 635009
translating the same trajectory by $(4,4,4)$ changed the double-precision
force obtained from the continuum Cauchy prescription by about
$1.16\times10^{-9}$. Subtracting the point fields near the centre is
sensitive to roundoff in the relative coordinates. At 128-bit precision
the two origins gave the same displayed force. Jobs 635031 and 635032
recomputed the initial reference at that precision and obtained
$(0.029229215015453235,0.010456365234825906,0)$ to displayed precision
at target orders 12 and 16. Job 635036 uses exact harmonic displacements
along the rays. Its 17 forces agreed with the local sixth-degree
trajectory expansion in job 635032 to $1.44\times10^{-15}$. The table
uses the exact harmonic result with the high-precision initial sample.

The table gives absolute peak errors and force errors at the original
face crossing. The exact-jet column uses the prescribed trajectory's
known derivatives in the reference split. All other columns retain the
harmonic proxy in $H,K$.

| $h$ | Projected $P=3$ peak | Adjusted $P=3$ peak | Projected $P=5$ peak | Exact-jet $P=3$ peak | Projected $P=3$ crossing | Adjusted $P=3$ crossing |
|---:|---:|---:|---:|---:|---:|---:|
| 1/2 | 3.83e-6 | 3.82e-6 | 2.84e-7 | 3.66e-6 | 3.44e-6 | 3.63e-6 |
| 1/4 | 3.03e-7 | 1.33e-6 | 1.48e-7 | 1.83e-7 | 6.41e-8 | 6.22e-7 |
| 1/8 | 2.96e-7 | 2.98e-7 | — | 1.79e-8 | 5.93e-8 | 2.90e-7 |
| 1/16 | 3.70e-7 | — | — | 2.15e-9 | 1.20e-7 | — |

The exact-jet peak decreased by a factor of 8.3 on the last
halving of $h$. The projected instantaneous peak stayed near
$3\times10^{-7}$ across the three finer widths. On the axial test the
zero-jerk auxiliary field modestly improved the fine-grid peak. On
this curved motion it increased the $h=1/8$ crossing error by a factor
of 4.9, and changed the signed work error from $-3.58\times10^{-10}$
to $-6.17\times10^{-9}$. At $h=1/4$, degree five lowered the crossing
error to $2.39\times10^{-8}$, while the magnitude of the signed work
error grew from $1.65\times10^{-10}$ to $2.09\times10^{-9}$. Higher
degree improves peak accuracy in both accelerated tests on the two
widths measured. These short controls provide no evidence for a
uniform improvement in accumulated work, or a secular orbital error
estimate. The coupled M7 baseline remains the production reference.

**Projecting all initial support moments.** A separate test keeps the
usual sources and force readout. `bin/force_moment_projection.jl`
adjusts the initial nodal remainders to preserve four known continuum
field moments, $\int\rho\phi$ and $\int\nabla\rho\,\phi$, and the
momentum moment $\int\rho\pi$. Five local basis functions are sufficient.
With $y=(x-z)/h$ and $b=(1-|y|^2/4)_+^4$, use $b\,y_i$ and $b$ for the
field and $b$ for the momentum. Read each projected basis function
with the actual force transfer to build a five-by-five moment matrix.
Solving it for the difference between the target and the original grid
moments gives a compact correction. On a prescribed path its subsequent
effect is exactly the homogeneous evolution of this correction by
linearity. Across both widths the matrix condition numbers were below
8.2 and the largest residual in the five constraints was $4.14\times10^{-21}$
with the 24-by-16 target rule.

The corrected translation and axial initial forces were within
$4.2\times10^{-21}$ of zero. For uniform motion at $h=1/8$ the worst
later force was still $9.08\times10^{-7}$, compared with
$9.32\times10^{-7}$ for the original initialization, and the crossing
error increased from $3.67\times10^{-7}$ to $3.75\times10^{-7}$.
For axial acceleration the peak at the same width changed from
$3.02\times10^{-6}$ to $3.01\times10^{-6}$. For curved motion it
increased from $2.96\times10^{-7}$ to $3.30\times10^{-7}$.
Exact initial support moments alone do little for the subsequent
crossing in these tests.

The Slurm output and SimWatch records are under
`/mnt/beegfs/eschnetter/claude/m7-instant/<job>/` on Symmetry. The
translation decomposition used jobs 634856–634861. Jobs 634874–634878
and 634908–634910 measured the axial reference. Jobs 634884–634901
tested the changed transfer, 634920–634925 and 634942–634943 checked
degree, timestep and exact derivatives, and 634983–634992 tested the
constrained initial data. The curved reference used 634953–634955,
634962–634964 and 634969. The curved transfer and degree runs were
634956–634958 and 634965–634966. Jobs 634979 and 634980 reproduced the
archived coarse curved force to $4.34\times10^{-20}$ and the axial
exact-jet rerun bit for bit. Sharing the ray quadrature and initial-data
functions in the final diagnostics reproduced the axial reference bit for
bit, the curved reference to $4.16\times10^{-15}$ and the initial
moment force corrections to $1.48\times10^{-18}$ (635002–635005).

The following command reproduces the reductions from the job directories on Symmetry.

```sh
python3 bin/analyse_force_transfer.py /mnt/beegfs/eschnetter/claude/m7-instant \
  --ref 634910 --translation $(seq 634856 634861) --transfer $(seq 634884 634901) \
  --degree-five 634920 634942 634922 634943 --exact-jet 634921 634923 \
  --timestep-pair 634892 634924 --timestep-pair 634891 634925 \
  --initial $(seq 634983 634992) --curved-ref 635036 \
  --curved-archive 633251 633226 633227 633250 --curved-exact-only 632115 \
  --curved-transfer 634956 634957 634958 --curved-degree-five 634965 634966
```

### Raising the degree near the particle

The longer control follows the same curved two-frequency motion and uses the
physical Cauchy data, window, instantaneous split and finite body of the
short test. The interval is $0\leq t\leq3$. The second mesh offset translates
both the trajectory and the window by $(0.073,-0.053,0.041)$. A block-aligned
cube of side 2 stays fixed at the centre of the computational box. It contains
the particle's entire support at every observation, including face crossings.

`bin/local_degree_arc.jl` evolves field degrees $P=5$ inside this cube and
$P=3$ outside, with momentum in $Q_{P-1}$ on each element. Both remainder
sources use the same harmonic proxy and actual derivative as the earlier
projected-source control. The momentum and its source are projected into the
momentum space, as is the first-equation source. Prescribing the motion
removes errors from the orbit integrator and force closure from this test.

`bin/local_degree_space.jl` interpolates each cubic field and quadratic
momentum to degree-five Gauss–Lobatto nodes, assembles the existing wave
operator and source, then projects the rates back using the quadrature mass
matrix. Both traces on a face use the same quadrature grid, including where
the polynomial degree changes. The initial projection retains all cubic
field modes. The uniform **matched cubic** control uses these same
transfers, quadrature, source and force readout everywhere. Comparing it
with **local quintic** isolates the change of approximation space. The
**native cubic** and **uniform quintic** controls use the original solver
at the indicated degree. The compact cubic blocks store $4^3+3^3$
values per element. Quintic blocks use the native nodal storage with
the top momentum modes truncated. At side 8 the enriched volume fraction
is $1/64$. Counting independent polynomial coefficients gives 4.3% more
than the matched cubic space. The prototype still assembles on a global
degree-five workspace.

At widths $h=1/2,1/4$, the interface checks in
`bin/check_local_degree.jl` reproduced a quadratic field within
$2.28\times10^{-13}$ and its Laplacian through the degree interface within
$1.31\times10^{-9}$. The low-to-high evaluation followed by mass projection
differed from the identity by at most $2.23\times10^{-16}$ per matrix entry.
A field of elementwise Legendre degree five and momentum of degree four
was retained on enriched blocks and projected out of cubic blocks, with
maximum discrepancy $8.33\times10^{-17}$. The homogeneous energy-rate
residual, normalized by the sum of absolute terms, was below
$2\times10^{-18}$.

All four comparisons use the same 213 output times. These include
$k/64$, the exact times at which a moving particle coordinate crosses an
element face, and samples $1/128$ before and after each crossing. At $h=1/2$
each offset has two crossings. At $h=1/4$ the offsets have four and three.
The stage timestep is at most $h/32$. The crossing statistic is the largest
$\lVert F_h-F_{\rm ref}\rVert_2$ at the crossings of that mesh and offset.
The signed work error integrates $v\cdot(F_h-F_{\rm ref})$ by the
trapezoidal rule on the common time grid. The independent reference uses
the finite-body cone integral and the homogeneous initial-data correction
above. Raising its quadrature orders from $(12,16,12)$ to $(16,22,16)$
changed the reference by at most $6.84\times10^{-15}$ across the 19
checked samples, including every crossing. At the original 17 times through
$t=1/2$, the new $h=1/4$ native cubic and uniform quintic forces agreed with
the archived runs to $1.99\times10^{-12}$ and $7.09\times10^{-10}$.

The first experiment extends the original side-8 periodic box in time.
The continuum past cone stays inside the box through $t=3$. The retarded
Cauchy data have a jump across the periodic seam, and discrete modes
can propagate faster than the continuum wave. Two controls separate this
outer-data effect from changing the polynomial degree. First, move the
seam to a box of side 12 at fixed element width and relative mesh position.
Second, in that larger box, the smoothed control multiplies both continuum Cauchy data by a fixed
$C^6$ radial window before any nodal momentum truncation. The window is
one through radius 3.75 and zero beyond radius 5.8. The support radius,
the maximum path excursion and the elapsed time sum to less than 3.75.
Consequently the independent force reference is the same for all three
exterior prescriptions. The source window stays at 1.25–2.5 throughout.

The original side-8 box gave the following errors. Both force columns take
the maximum over the two offsets. The last two columns keep the sign of
the terminal work error at each offset.

| $h$ | Space | Peak force error | Crossing force error | Work, offset 1 | Work, offset 2 |
|---|---|---:|---:|---:|---:|
| 1/2 | Native cubic | 4.63e-5 | 4.05e-6 | +1.91e-7 | −3.87e-7 |
| 1/2 | Matched cubic | 8.79e-5 | 2.45e-5 | +1.48e-7 | −5.18e-7 |
| 1/2 | Local quintic | 1.25e-4 | 3.72e-5 | −5.22e-7 | −2.28e-7 |
| 1/2 | Uniform quintic | 1.41e-4 | 2.59e-5 | −4.08e-7 | +5.60e-7 |
| 1/4 | Native cubic | 1.36e-4 | 3.14e-5 | +2.22e-6 | −8.72e-7 |
| 1/4 | Matched cubic | 2.55e-4 | 1.80e-4 | +9.60e-7 | +1.14e-7 |
| 1/4 | Local quintic | 3.69e-4 | 1.69e-4 | −1.42e-6 | +4.18e-7 |
| 1/4 | Uniform quintic | 1.87e-4 | 3.94e-5 | +5.62e-7 | −4.34e-8 |

At the first offset and $h=1/2$, moving the seam to side 12 reduced
the native cubic peak from $3.49\times10^{-5}$ to $6.43\times10^{-6}$.
The largest crossing error stayed at $3.44\times10^{-6}$. The uniform
quintic crossing error fell from $8.54\times10^{-6}$ to
$6.86\times10^{-7}$ in the same domain check. The fine-grid peaks in the
side-8 box are consequently poor estimates of the intrinsic near-field
error. In the side-8 local quintic test at $h=1/2$, doubling the enriched
cube's side from 2 to 4 moved the crossing maximum from
$6.69\times10^{-6}$ to $6.56\times10^{-6}$ and reversed the sign of the
terminal work. Halving the step at fixed cube size changed the crossing
force vector by at most $1.11\times10^{-7}$ and the terminal work by
$2.35\times10^{-9}$.

The side-12 control with smooth exterior data also compares a cube of
side 6. It encloses the entire $1.25$–$2.5$ source-window transition at
both offsets. It raises the degree on one eighth of the volume, which
increases the number of independent coefficients by 34.3% over matched
cubic and uses 35.9% of the uniform quintic coefficient count. Varying
the cube size changes both the region resolved at higher degree and the
position of the degree interface.

| $h$ | Space | Peak error, offsets 1 / 2 | Crossing error, offsets 1 / 2 | Signed work, offsets 1 / 2 |
|---|---|---:|---:|---:|
| 1/2 | Native cubic | 1.04e-5 / 8.71e-6 | 3.44e-6 / 3.52e-6 | +2.34e-7 / +1.2e-7 |
| 1/2 | Matched cubic | 7.92e-6 / 6.28e-6 | 4.54e-6 / 2.45e-6 | +2.09e-8 / −3.49e-8 |
| 1/2 | Local quintic, side 2 | 1.04e-5 / 7.82e-6 | 4.72e-6 / 2.48e-6 | −9.37e-8 / −1.19e-7 |
| 1/2 | Local quintic, side 6 | 1.6e-6 / 1.55e-6 | 7.05e-7 / 3.3e-7 | −9.55e-9 / −2.18e-8 |
| 1/2 | Uniform quintic | 1.55e-6 / 1.46e-6 | 7.17e-7 / 4.43e-7 | −1.12e-8 / −2.5e-8 |
| 1/4 | Native cubic | 7.33e-7 / 8.53e-7 | 3.68e-7 / 4.8e-7 | −5.56e-9 / −9.38e-9 |
| 1/4 | Matched cubic | 1.42e-6 / 2.05e-6 | 7.77e-7 / 1.01e-6 | −8e-9 / −3.56e-9 |
| 1/4 | Local quintic, side 2 | 1.99e-6 / 1.71e-6 | 1.07e-6 / 7.84e-7 | −7.16e-9 / −7.02e-10 |
| 1/4 | Local quintic, side 6 | 3.88e-7 / 5.83e-7 | 4.84e-8 / 1.29e-7 | −8.84e-9 / −1.58e-9 |
| 1/4 | Uniform quintic | 3.71e-7 / 5.83e-7 | 3.73e-8 / 1.29e-7 | −8.88e-9 / −1.61e-9 |

The side-2 cube raised the peak force error over matched cubic at both
coarse offsets and the first fine offset. Enclosing the source window in
the side-6 cube reduced both peak and crossing errors at all four
width/offset combinations. Relative to matched cubic, the crossing error
fell by factors of 6.4 and 7.4 at $h=1/2$ and 16.0 and 7.8 at $h=1/4$.
The side-6 peak errors were within 6% of the uniform quintic peaks in
all four comparisons. Halving $h$ reduced the worst crossing error over
the two offsets from $7.05\times10^{-7}$ to $1.29\times10^{-7}$ and the
worst sampled peak from $1.60\times10^{-6}$ to $5.83\times10^{-7}$.
Estimating asymptotic order would require more widths.

The largest absolute accumulated work error reached *during* the arc
also fell relative to both cubic controls at all four combinations.
Endpoint cancellation changes that ranking. At the first fine offset the
side-6 cube gave $-8.84\times10^{-9}$ at $t=3$, against
$-8.00\times10^{-9}$ for matched cubic and $-5.56\times10^{-9}$ for
native cubic. At the second fine offset the corresponding values were
$-1.58\times10^{-9}$, $-3.56\times10^{-9}$ and $-9.38\times10^{-9}$.
Full-window enrichment is the stronger force-accuracy candidate tested
here. Its application to a moving binary and its effect on secular phase
and energy loss still require a coupled control. The fixed-region
prototype measures accuracy with a common fine-grid workspace. Timing a
production mixed-degree implementation is a separate question.

Doubling the sampling cadence gives 403 times, including the original
213. Both independent reference evaluations agreed at every common
sample to the stored precision. In the smooth side-12, side-2 enrichment
test at $h=1/2$, offset 1, halving the RK4 step changed the terminal work
on the old samples by $+1.36\times10^{-9}$. Adding the new work samples
changed it by $-1.12\times10^{-9}$, giving $-9.35\times10^{-8}$.
The side-8 uniform quintic case at $h=1/4$, offset 2, showed stronger
cancellation. Doubling the sampling cadence moved its signed terminal
work from $-4.34\times10^{-8}$ to $-7.65\times10^{-8}$. The denser
quadrature accounts for $-3.32\times10^{-8}$ of this change. Small
terminal work in the side-8 table is sensitive to the sampling of fast
oscillations.

**Reproduction on Symmetry.** The numerical experiments use
`bin/local_degree_arc.jl`. For example, the following arguments select
the fine run with quintic elements across the source window at the
second mesh offset.

```sh
sbatch -J degree-window bin/symmetry/instantaneous.sh bin/local_degree_arc.jl \
  --mode=local --halfwidth=3 --hdiv=4 --offset=2 --box=12 --smooth-outer
```

The archive is `/mnt/beegfs/eschnetter/claude/m7-instant/<job>/rows.tsv`.
Jobs 635224–635231 and 635241–635248 cover the side-8 series.
Jobs 635258–635259 and 635300–635301 check the interface. Jobs 635261
and 635263–635265 enlarge the box, 635266 halves the step, and 635267
widens the enriched cube in the original box. The smooth side-12 series
uses 635276–635283, 635296–635297, 635334–635336 and 635342–635348.
Jobs 635232–635235 provide the common reference and 635260 checks its
quadrature. Jobs 635309–635312 give the reference at double output
cadence for 635313 and 635314. The following commands regenerate the
force and work histories.

```sh
root=/mnt/beegfs/eschnetter/claude/m7-instant
python3 bin/analyse_local_degree_arc.py "$root" \
  --reference $(seq 635232 635235) --check-reference 635260 \
  --series $(seq 635224 635231) $(seq 635241 635248) 635261 $(seq 635263 635267) \
           $(seq 635276 635283) 635296 635297 $(seq 635334 635336) $(seq 635342 635348) \
  --pair 635224 635261 --pair 635241 635266 --output "$root/degree-arc-reduction"
python3 bin/analyse_local_degree_arc.py "$root" --cadence=128 \
  --reference $(seq 635309 635312) --series 635313 635314 \
  --output "$root/degree-arc-reduction"
```

### Short coupled binary with full-window enrichment

`bin/coupled_degree_check.jl` evolves the two particles along with the
remainder field and momentum. The masses, charges, radius, initial separation
and speed, inspiralling past, order-three independent split, binary predictor
and 1.25–2.5 source window are the M7 values. This check uses a smooth hand-over
ending at $t=1/4$ and runs to $t=1$ so the face crossings occur during free
evolution. Its measurements of force, phase and work cover $1/4\leq t\leq1$.
The periodic cube has side 8. A $C^6$ initial-data taper starts at radius
2.75 and ends at 3.75 about the binary's initial centre. The code checks
that the past cone of either finite particle stays inside the untapered
region through the end of the experiment.

The second placement translates the binary and both windows. The $y$
offset places body 1 on the central face of the mesh at $t=1/2$ or $3/4$
on the incoming prescribed trajectory. In the evolution its actual crossing
is located from the adjacent accepted positions and velocities by cubic
Hermite interpolation. The force comparison uses common observation times
every $1/64$. It includes the nearest nominal crossing sample and records
its measured distance to the face. Orbit and separation differences below
are between independently evolved binaries.

The total force reported below is the right-hand side of the free
particle equation, $F_k+(I-v_k v_k^T)F_{N,k}$, with $F_{N,k}$ the
Newtonian force. At each output the comparison takes the larger of
the two particles' vector-norm differences. The reduction also records
the scalar force alone.

The fixed side-6 enriched cube encloses the source-window transition for
both placements. The compact evolution interpolates its remainders to the
common integration grid at each RK4 stage. Inside each iteration for the
jerk, it restricts **both sourced grid rates** to the evolved polynomial
spaces and interpolates them back before differentiating the particle force.
The same restricted rates advance the compact state. The native cubic and
uniform quintic runs use the original spatial operators. The matched cubic
control applies the same integration grid and transfers as the enriched
run with cubic fields everywhere. The force tolerance is $10^{-12}$.
An independent centred difference of the full algebraic force equation
displaces the grid and particle state along their actual rates. It checks
the differentiated closure at $t=3/8,1/2,3/4,1$, including the two nominal
crossing times.

For a directly testable work balance, let $m_k=M_{0k}+Q_k$ be the effective
mass in the force equation and $F_k$ its reconstructed scalar force after
the analytic own-field subtraction. With the Newtonian attraction $G$, use

$$
E_{\rm mech}=\sum_k M_k(\gamma_k-1)-GM_1M_2/d,\qquad
P_{\rm scalar}=\sum_k\left[\gamma_k^2 v_k\cdot F_k+
(M_k-m_k)\gamma_k^3 v_k\cdot a_k\right].
$$

Contracting the unblended force equation with $\gamma_k^2 v_k$ cancels
Newtonian work against the derivative of the potential, giving
$\Delta E_{\rm mech}=\int P_{\rm scalar}\,dt$. The diagnostic computes the
energy from the two endpoint states, and integrates the measured power
using composite Simpson quadrature. The peak accumulated work difference
uses each completed pair of quadrature intervals. The reduction also
records the M7 velocity- and
acceleration-corrected orbital energy. Mechanical work includes
energy exchanged with the near field. Measuring radiated energy at
retarded time would require longer evolution and wave extraction.

The standard step is $h/32$. The fine full-window run at the first
placement is repeated with half that step. The $h=1/6$ references use
uniform quintic fields and quartic momenta. Each reference uses the
same continuous initial data at the same placement as its comparison.
Spatial differences at matched times include the feedback of field
error into the subsequent particle trajectories. The reference is
itself a finite-resolution solution. Translating all physical data
relative to the mesh supplies a second comparison, since the continuum
binary is translation invariant.

The longer jobs checkpoint the compact evolved state and RK step index.
The saved maximum algebraic residuals and iteration count are for
reporting. Restart uses the original step sequence and recomputes the
force closure. In jobs 635418 and 635494–635495 an uninterrupted run
and a one-step restart gave identical printed values at the shared
endpoint and the following step. The existing instantaneous tests
passed all 34 assertions in Symmetry job 635479. In job 635473 both the
grid and particle rates for native cubic agreed bit for bit with the
package `inspiral_rhs!` at $t=0,1/4,3/8,1/2$.

The table gives maximum absolute discrepancies against the uniform
quintic $h=1/6$ evolution at the same placement. Each entry takes the
worse of the two placements. The crossing column uses the observation
nearest the central face. The other columns cover the free interval.
Phase is in radians.

| $h$ | Field space | Total force at crossing | Peak total force | Peak phase | Peak separation | Peak accumulated work |
|---|---|---:|---:|---:|---:|---:|
| 1/2 | Native cubic | 9.60e-7 | 2.19e-6 | 2.29e-7 | 6.00e-7 | 7.20e-8 |
| 1/2 | Matched cubic | 1.25e-6 | 4.20e-6 | 5.59e-8 | 8.30e-8 | 5.05e-8 |
| 1/2 | Full-window quintic | 4.74e-7 | 3.52e-6 | 1.87e-8 | 4.01e-8 | 2.25e-8 |
| 1/2 | Uniform quintic | 6.35e-8 | 6.77e-7 | 1.36e-8 | 2.64e-8 | 8.76e-9 |
| 1/4 | Native cubic | 7.67e-8 | 1.49e-7 | 2.49e-9 | 5.13e-9 | 1.69e-9 |
| 1/4 | Matched cubic | 1.18e-7 | 7.28e-7 | 3.31e-9 | 2.74e-9 | 4.62e-9 |
| 1/4 | Full-window quintic | 3.60e-8 | 6.88e-7 | 2.49e-10 | 4.91e-10 | 1.42e-9 |
| 1/4 | Uniform quintic | 5.37e-9 | 2.77e-8 | 7.91e-11 | 1.29e-10 | 1.17e-10 |

At $h=1/4$ full-window enrichment reduced the crossing force discrepancy
relative to matched cubic by factors of 28.8 and 2.07 at the first and
second placements. The orbital phase stayed within
$2.49\times10^{-10}$ radians of the reference. Body 1 crossed
at $t=0.500000104$ and $0.750000401$. Its distances from the face at the
nominal samples were $2.03\times10^{-8}$ and $7.67\times10^{-8}$,
respectively, compared with particle radius $10^{-3}$. The two translated
uniform $h=1/6$ references differed by at most $3.51\times10^{-9}$ in
total force and $2.32\times10^{-11}$ radians in phase.
This measures the placement sensitivity of the reference.

The largest enriched force difference occurred after the crossings.
It reached $6.88\times10^{-7}$ at $t=0.984375$ in the first placement
and $1.08\times10^{-7}$ at $t=1$ in the second. Native cubic had a
smaller peak at the first placement. Uniform quintic on the same
$h=1/4$ mesh reached only $2.77\times10^{-8}$ and $1.06\times10^{-8}$.
This makes the low-degree exterior and its coupling to the enriched
region candidates for a test that moves the degree interface with the
physical source window and mesh width held fixed.

The two reference values of the free-interval scalar work were both
$-2.4831\times10^{-6}$ and differed by $5.82\times10^{-12}$. At $h=1/4$
the enriched runs' signed work differences were $-1.42\times10^{-9}$
and $+2.01\times10^{-12}$. Their mechanical energy changes minus
integrated work were $+4.68\times10^{-10}$ and $-3.80\times10^{-13}$.
Thinning the output by two changed the integrated work magnitudes by
$7.28\times10^{-11}$ and $9.17\times10^{-12}$. The second placement's
terminal work difference is smaller than this quadrature sensitivity.
The enriched runs' changes in M7 corrected orbital energy differed
from their respective references by $-7.31\times10^{-10}$ and
$+2.92\times10^{-11}$.

In the standard-step enriched runs the largest force and jerk equation
residuals over all RK stages and both placements were, respectively,
$9.67\times10^{-13}$ and $1.38\times10^{-12}$ across the two widths.
The solver tests the largest component of the inertia-scaled correction.
The reported residual is the Euclidean norm of the unscaled equation.
Independently differencing that equation at $h=1/2$ gave worst derivative
residuals of $7.09\times10^{-8}$, $1.77\times10^{-8}$ and
$4.44\times10^{-9}$ for displacements $10^{-4}$, $5\times10^{-5}$
and $2.5\times10^{-5}$. At $h=1/4$ the same sequence was
$6.65\times10^{-10}$, $1.94\times10^{-10}$ and $1.08\times10^{-10}$.

Halving the RK4 step from $1/128$ to $1/256$ at the first fine placement
changed the measured total force by at most $2.48\times10^{-8}$,
including $1.35\times10^{-10}$ at the crossing. The enriched peak
relative to the finer spatial reference went from $6.88\times10^{-7}$
to $7.09\times10^{-7}$. The peak phase difference between time steps
was $2.08\times10^{-11}$ radians, and their terminal integrated works
differed by $3.71\times10^{-12}$. The late force discrepancy persists
under time refinement. The free trajectory accumulated 0.3000 radians
in this check. A five-period phase or radiation-loss measurement requires
a longer evolution.

The Slurm wrapper is `bin/symmetry/coupled_degree.sh`. For example, the
following arguments run the side-6 enriched cube, $h=1/4$, at the second
placement. The reducer accepts the raw per-job directories on Symmetry
and checks a repeated endpoint for each resumed job.

```sh
sbatch bin/symmetry/coupled_degree.sh --mode=local --hdiv=4 --offset=2
root=/mnt/beegfs/eschnetter/claude/coupled-degree
out="$root/reduced-dec11"
mkdir -p "$out"
python3 bin/analyse_coupled_degree.py "$root" \
  --runs 635423 635424 $(seq 635427 635440) 635470 635483 635487 \
  --references 635483 635487 \
  --segments 635483 635484 635485 635486 --segments 635487 635488 635489 635490 \
  --segments 635470 635471 635472 --pair 635424 635470 --pair 635483 635487 \
  --history-dir "$out/history" --output "$out/coupled-binary-summary.tsv"
```

### Moving the degree interface and the initial taper

The late force discrepancy in the short coupled binary first appeared
with a quintic cube of half-width 3 and an initial-data taper spanning
radii 2.75–3.75. Along the coordinate axes the degree interface lay
inside that transition. To vary these two locations independently,
repeat the same evolution in a periodic box of side 12, keeping the
physical source window at 1.25–2.5 throughout. The enlarged box
preserves the positions relative to the element faces at each placement.
The two particle positions and velocities and both compact grid
remainders still constitute the entire evolved state.

At each of $h=1/2$ and $h=1/4$ and both placements, compare quintic
cubes of half-widths 3, 4 and 5 and uniform quintic. Cross each space
with two taper intervals, 2.75–3.75 and 4.75–5.75, and two polynomial
smoothness orders, $C^6$ and $C^8$. The taper multiplies both initial
remainders before discretization. Increasing the order at fixed width
flattens the ends and steepens the centre of the transition. Both
native and matched cubic provide additional controls at $C^6$. Six
more $h=1/4$ runs widen the $C^6$ taper to 3.75–5.75 at the same outer
radius, for all three enrichment widths and both placements.

The common reference for each placement uses uniform quintic at
$h=1/6$ in the side-12 box with the $C^6$ taper at 4.75–5.75. All
tapers are outside the continuum domain of dependence of the particles
through $t=1$. Discrete wave modes can propagate faster, as measured in
[Why the error outruns light](#why-the-error-outruns-light). Comparing
the forces from two taper choices on the same mesh measures sensitivity
to the exterior initial data directly. Comparing two widths at fixed
taper changes the resolved exterior volume as well as the position of
the interface.

**Direct comparisons at fixed mesh width.** For each mixed space, subtract
the total force of a uniform-quintic run with the same box, placement,
taper and step. Take the maximum vector norm over the two particles,
both placements and the 49 free-evolution samples. This measures the
contribution of changing the degree in the exterior. It includes the
effect of that change on the subsequent orbit.

| $h$ | $C^6$ initial taper | Half-width 3 | Half-width 4 | Half-width 5 |
|---|---|---:|---:|---:|
| 1/2 | 2.75–3.75 | 3.49e-6 | 3.06e-8 | 9.77e-11 |
| 1/2 | 4.75–5.75 | 2.70e-8 | 2.34e-8 | 2.42e-8 |
| 1/4 | 2.75–3.75 | 7.08e-7 | 1.96e-10 | 8.26e-15 |
| 1/4 | 4.75–5.75 | 7.37e-10 | 7.18e-11 | 5.86e-10 |

At $h=1/4$ and half-width 3, enlarging the box alone changed the
total force by at most $1.04\times10^{-9}$ relative to the side-8
experiment. Keeping the near taper and moving the interface to 4
reduced the difference from uniform quintic by over three orders of
magnitude. Keeping the interface at 3 and moving the taper out reduced
it by a factor of 961. With the far taper, the half-width 5 interface
enters the taper again along the axes, and its peak rises relative to
half-width 4. The effect is small at this distance. The large late
peak depends on the combination of the nearby transition and the
low-degree exterior. These tests vary both the initial projection and
the subsequent evolution of that exterior.

At half-width 3 with the near taper, replacing $C^6$ by $C^8$ raised
the same-mesh peak from $3.49\times10^{-6}$ to $4.99\times10^{-6}$
at $h=1/2$, and from $7.08\times10^{-7}$ to $1.03\times10^{-6}$ at
$h=1/4$. Higher endpoint smoothness alone gave no improvement in these
peaks. For the far $C^6$ taper at half-width 3 the peak difference
in accumulated work from the same-mesh uniform run decreased from
$2.67\times10^{-10}$ to $1.18\times10^{-12}$ on refinement.

**Comparison with the finer reference.** Each entry below is the
largest absolute difference from the corresponding $h=1/6$ reference
over both placements. The crossing column samples the total force at
$t=0.5$ or $0.75$ as before. Peak work uses all completed Simpson
panels from $t=0.25$. The table uses $C^6$ tapers.

| $h$ | Taper | Quintic half-width or space | Peak total force | Crossing | Peak phase (rad) | Peak accumulated work |
|---|---|---|---:|---:|---:|---:|
| 1/2 | 2.75–3.75 | 3 | 3.51e-6 | 4.73e-7 | 1.88e-8 | 2.26e-8 |
| 1/2 | 2.75–3.75 | 4 | 6.56e-7 | 6.28e-8 | 1.35e-8 | 8.44e-9 |
| 1/2 | 4.75–5.75 | 3 | 4.64e-7 | 6.60e-8 | 1.18e-8 | 5.32e-9 |
| 1/2 | 4.75–5.75 | 4 | 4.55e-7 | 6.62e-8 | 1.17e-8 | 5.15e-9 |
| 1/2 | 4.75–5.75 | 5 | 4.45e-7 | 6.61e-8 | 1.17e-8 | 5.08e-9 |
| 1/2 | 4.75–5.75 | Uniform quintic | 4.49e-7 | 6.62e-8 | 1.17e-8 | 5.05e-9 |
| 1/4 | 2.75–3.75 | 3 | 6.89e-7 | 3.60e-8 | 2.49e-10 | 1.42e-9 |
| 1/4 | 2.75–3.75 | 4 | 2.79e-8 | 5.36e-9 | 7.91e-11 | 1.18e-10 |
| 1/4 | 2.75–3.75 | 5 | 2.79e-8 | 5.36e-9 | 7.91e-11 | 1.17e-10 |
| 1/4 | 3.75–5.75 | 3 | 2.00e-8 | 5.58e-9 | 8.25e-11 | 5.54e-11 |
| 1/4 | 4.75–5.75 | 3 | 2.00e-8 | 5.58e-9 | 8.25e-11 | 5.55e-11 |
| 1/4 | 4.75–5.75 | 4 | 1.98e-8 | 5.58e-9 | 8.23e-11 | 5.46e-11 |
| 1/4 | 4.75–5.75 | 5 | 1.98e-8 | 5.58e-9 | 8.23e-11 | 5.41e-11 |
| 1/4 | 4.75–5.75 | Uniform quintic | 1.98e-8 | 5.58e-9 | 8.23e-11 | 5.45e-11 |
| 1/4 | 4.75–5.75 | Native cubic | 1.48e-7 | 7.66e-8 | 2.50e-9 | 1.70e-9 |
| 1/4 | 4.75–5.75 | Matched cubic | 6.98e-7 | 1.18e-7 | 3.23e-9 | 4.46e-9 |

At $h=1/4$ and half-width 3, moving the taper out reduced the peak
force discrepancy by a factor of 34.5, the crossing discrepancy by
6.45, the phase discrepancy by 3.01 and the accumulated work discrepancy
by 25.6. At the first placement the peak moved from $t=0.984375$ to
$0.75$, and the mechanical energy change minus integrated work fell
from $4.69\times10^{-10}$ to $1.66\times10^{-12}$. Doubling the taper
width at fixed outer radius 5.75 gave nearly the same results.

With the far taper, the spread of the three $h=1/4$ peak force
discrepancies was $1.5\times10^{-10}$. The two translated fine
references themselves differed by up to $3.95\times10^{-9}$ in total
force and $2.31\times10^{-11}$ radians in phase. The width ranking
therefore has little support as an absolute accuracy ranking.
Half-width 3 suffices to recover nearly the uniform-quintic accuracy
in this short test with a distant taper. The test isolates an error
in the small periodic control. M7's large ball uses a different
exterior and a much longer time interval.

All 88 evolutions reached $t=1$ with 65 observations and 12 independent
directional-derivative checks each. The largest force and jerk equation
residuals were $1.03\times10^{-12}$ and $1.42\times10^{-12}$ or less.
The nominal crossing samples were within $1.04\times10^{-7}$ of the
face. The worst independent derivative residual at displacement
$2.5\times10^{-5}$ was $7.70\times10^{-9}$, $5.80\times10^{-10}$
and $1.03\times10^{-10}$ for the three successive mesh widths.

**Reproduction.** Trillium job 3101134 ran the first placement with
the near $C^6$ taper and all three half-widths at $h=1/4$. Job 3101236
ran both placements with the wider taper. Fir ran the remaining 37
$h=1/4$ cases and the two $h=1/6$ references, jobs 10187271 and
10187274. Nibi ran all 40 cases at $h=1/2$. All runs used TreeAMR 0.3.7
with Julia 1.13.4 on Trillium and 1.13.5 on Fir and Nibi. The archived
side-8 comparison used Julia 1.14.0-beta2 on Symmetry, so the box-size
comparison also includes any platform differences.

The archive root on Trillium is
`/scratch/eschnett/claude/tw-coupled-dec12`. The `fir` and `nibi`
subdirectories contain the corresponding per-job rows and job lists.
Each case directory records the element width denominator, placement,
space or half-width, both taper radii in hundredths and continuity
order. For example, the following run uses half-width 4 and the far
taper at placement 2. The analysis commands compare all side-12
outputs against the two fine references, matching by placement.

```sh
julia --project=. -t 48,0 bin/coupled_degree_check.jl --mode=local \
  --box=12 --hdiv=4 --offset=2 --halfwidth=4 \
  --taper-start=4.75 --taper-end=5.75 --taper-continuity=6
root=/scratch/eschnett/claude/tw-coupled-dec12
reducer="$PWD/bin/analyse_coupled_degree.py"
cd "$root"
cases=$(find 3101134 3101236 fir nibi -name rows.tsv -printf '%h\n' | sort)
python3 "$reducer" "$root" --runs $cases \
  --references fir/10187271/6-1-u-475-575-6 fir/10187274/6-2-u-475-575-6 \
  --output "$root/analysis/side12.tsv"
```

### Local quintic elements on the M7 ball

The one-period accuracy comparison uses the old instantaneous cubic run
as a baseline, the relative-force predictor with the projected first
source on the original cubic mesh, and this same split with a local
quintic cube. The archived M7 under [The orbits](#the-orbits) is a
separate comparison. All four start from the inspiralling past. The two
new variants keep the original finite-body force, order-three analytic
field, $K=D_0 H$, actual-time differentiation of both sources, and
algebraic closure. The quintic degree applies to the grid. No extra
analytic multipole, force correction, evolving trajectory coefficient or
history has been added.

**Spatial operator.** `bin/enriched_ball.jl` places a quintic Cartesian
cube of half-width 3 or 4 at the origin. This version uses native cubic
quadrature outside it, including the nested levels and curved shells.
The periodic prototype above used quintic quadrature everywhere. On the
ball the grid state packs the two remainders on the inner blocks, the
two particles' positions and velocities and the two remainders on the
active exterior blocks. The two temporary wave workspaces communicate
before each gradient and divergence pass. The exterior's covered blocks
never enter the integrator or checkpoint. All six faces of the inner
brick have their ghost values replaced before each derivative.

Let $P_i$ evaluate a cubic face trace at the quintic nodes on subface
$i$, with one subface on a matching mesh and four at the first 2:1
refinement boundary. Given the diagonal GLL face weights $W_c,W_{f,i}$
including the physical area, the incoming cubic trace of fine data is

$$
  \sum_i W_c^{-1} P_i^T W_{f,i} f_i .
$$

Using this pair for both the field and the normal gradient makes the
internal surface terms cancel in the discrete integration by parts.
The adjoint preserves polynomials through degree two on the coarse
side. The standard stage truncations retain momentum through degree four
inside and degree two outside. At $d/6$ the width-3 interface needs
blocks with two elements per axis. This changes the grouping of
elements while keeping the physical element widths. The single-rank
CPU implementation requires the analytic window and an element of
clearance inside the enriched cube. Thus the full source projection,
averaging, and both differentiated particle pairings use the inner
space. At every trial jerk the two sourced inner rates include the
wave contribution after face exchange. Only the converged rates enter
RK4. Initial data use the same physical past on both meshes and apply
both remainder changes before limiting. The source window remains
$C^4$. The extraction uses the original quadrature on every sphere
and reads each point from its active element. Even the sphere at 4
has points inside the width-3 cube.

**Diagnostics.** `--accepted-forces` solves for $a$ at the accepted
state and records the scalar and total forces and effective mass.
It stops before the jerk solve and leaves last-stage diagnostics
untouched. The force components use the inward separation direction
and the transverse component of the relative velocity, normalized.
`bin/m7_period.jl` compares at common times and at each body's
coordinate-face crossings from both trajectories, located with cubic
Hermite interpolation of positions and velocities. Force values at
those times use four-point interpolation. Differences include the
response of the orbit. They estimate sensitivity or inter-resolution
disagreement, not absolute continuum errors. The instantaneous baseline
logged the grid force in the oblique basis of the inward radius,
velocity and their cross product. Its total-force estimate inverts
that basis and uses the logged **last-stage** acceleration in the
analytic part. On the new runs the analysis compares that procedure
with direct accepted-state measurements.

**Short checks.** Trillium job 3101829 ran four $d/4$ cases on the
full ball through $t=0.25$ with a shortened hand-over ending at 0.125.
The first centre crossing is during hand-over. At fixed source window
1.25–2.5 the force components agreed there to the precision of the
output when moving either the degree boundary from 3 to 4 or the
first refinement boundary from 4 to 6. The latter change leaves the
second boundary, cube and shells fixed. Narrowing the window to
1.125–2.25 changed the crossing components by $1.31\times10^{-9}$
radial and $2.37\times10^{-10}$ tangential. After the short hand-over
the peaks for that change were $1.87\times10^{-8}$ and
$1.96\times10^{-9}$. Moving the degree boundary alone gave peaks
$1.83\times10^{-14}$ and $4.84\times10^{-16}$ there. The maximum
mechanical work defect over the four free segments was
$1.47\times10^{-14}$. These early measurements cannot establish how
the mesh interfaces affect the later orbit.

**Restart and operator checks.** Trillium job 3101882 compared a
$d/6$ width-3 run through 0.125 with a restart after step 10, while
the hand-over was still active until 0.0625. All 1,488 non-timing
evolution rows and the entire four-radius flux file were identical.
`bin/check_enriched_ball.jl` checks the Laplacian of a quadratic on both
sides of each interface, and the relative symmetry defect
$|\langle u,\Delta v\rangle-\langle\Delta u,v\rangle|$ divided by
the larger magnitude or one, using two fields supported in the
Cartesian patch and the physical GLL weights. On the width-3 mesh it
also tests the full force equation along the actual grid and particle
rates, off the prescribed past, by a centred difference. It checks
that the accepted-state readout returns the full solve's acceleration
without replacing the stage diagnostics.

On Trillium at $d/2$ (3102008), the worst quadratic error over both
interfaces was $1.38\times10^{-10}$, and the largest symmetry defect
was $2.83\times10^{-14}$. The norm of the directional derivative fell
from $1.11\times10^{-10}$ to $2.66\times10^{-11}$ and
$1.52\times10^{-11}$ as the displacement halved from $10^{-4}$ to
$2.5\times10^{-5}$. The force and jerk residuals at this test state
were $1.21\times10^{-12}$ and $2.28\times10^{-12}$. The $d/4$
check (3102037) gave a maximum quadratic error of $5.13\times10^{-10}$,
a symmetry defect of $2.10\times10^{-14}$ or less and derivative
norms $1.13\times10^{-10}$, $3.63\times10^{-11}$ and
$3.28\times10^{-11}$. The latter two are close to the scale of
the jerk residual, $2.02\times10^{-11}$.

**One-period protocol.** Use `jobs/m7_period.sh` with the
original serial manifest, Julia 1.13.4 and TreeAMR 0.3.3. The archived
reference is `studies/m7-instant-e9f3e07` under
`/scratch/eschnett/claude`. The new root is `tw-m7-period-dec12`
beside `studies`. The cubic jobs use `--instantaneous --relative-proxy
--truncate-first --accepted-forces`. The combined runs add
`--degree-width=3`. Both preserve `--inspiral`, the one-orbit hand-over,
$R_1=100$, $h/32$ steps and a 1/16 flux cadence. They run to 44, so
even $R=12$ covers the first radial period shifted by $R$, which ends
at 43.7471662. The archived five-period jobs stay separate. For the
sensitivity runs use the same data to 8 and change one option at a
time to `--degree-width=4`, `--finest=6` or `--window=1.125,2.25`.

`bin/m7_period.jl ROOT REFERENCE` joins segments at their restart
steps and checks time and extraction grids. It uses the same period
means and four-point phase and energy interpolation as `bin/orbits.jl`.
The separation difference divided by the exact period is a second
estimate of the shrinkage rate. The eccentricity fit uses $\Omega_r$
and a quadratic trend over the first period and separately over
the interval from hand-over through 44. Both fits cover less than
two full periods, so the secular curvature and oscillation can be
difficult to separate. Neither should replace a five-period fit.
The analysis outputs `period.tsv`, `work.tsv`, `differences.tsv`,
`crossings.tsv` and `trace.tsv`. Run `gnuplot bin/m7_period.gp` in
the output directory with the path to the script adjusted accordingly.
The reference-only reduction in job 3102008 reproduced the published
first-period phase difference $5.93\times10^{-6}$ rad and the
instantaneous baseline's $1.84\times10^{-6}$ rad.

**Sensitivity through $t=8$.** The first refinement boundary at 4
has time to send a signal to the particles, and the particles can
still respond to the analytic window throughout. The force at
each observation is the full unblended right-hand side, while the
evolution is still in the standard one-orbit hand-over. These
measurements cannot establish the size of the effect after release.
For each change below, keep the other two settings fixed at width
3, refinement at 4 and window 1.25–2.5. The last two force columns
sample both trajectories' sets of 17 crossing times. Each force
column gives the maximum absolute difference over both bodies or
over the body crossing its face.

| Change at $d/4$ | Radial | Tangential | Crossing radial | Crossing tangential | Peak phase (rad) |
|---|---:|---:|---:|---:|---:|
| Quintic half-width 4 | 2.16e-8 | 8.18e-9 | 1.14e-8 | 5.68e-9 | 2.06e-11 |
| First refinement boundary at 6 | 4.40e-9 | 6.09e-9 | 1.95e-9 | 4.26e-9 | 6.97e-11 |
| Window 1.125–2.25 | 8.18e-8 | 4.47e-8 | 3.44e-8 | 4.45e-8 | 3.95e-9 |

The longer interval resolves a width dependence absent at the first
crossing. The window variation gives the largest changes here.
Moving both window radii also alters the taper width. This comparison
does not isolate which radius matters or identify an optimal window.
The standard width-3 run on Nibi (30285026) and Fir (10374512)
gave identical sampled separations and unwrapped phases to 8. The
peak inter-site force component difference was $2.08\times10^{-17}$.
Nibi jobs 30278207–30278209 made the three changes in table order.

**Locations.** The seven initial Trillium submissions for these longer
runs were cancelled while pending when the corresponding cases
started on Fir or Nibi. The Trillium verification jobs above ran.
Fir jobs 10374513 and 10374511 are the projected relative cubic
$d/4$ and $d/6$ runs. Jobs 10374512 and 10374510 are the width-3
runs in that order. The projected cubic $d/6$ run checkpointed at
step 8053, $t=41.94270833$. Fir job 10523615 resumed at that step
and advanced the final 395 steps. Each site used the same manifest,
numerical code from `e7bb7b6` and a full CPU node of 192 cores. For the two additional
sites, the wrapper reads `fir` or `nibi` from the staged `m7-site`
file. The comparison inputs on Trillium are in
`/scratch/eschnett/claude/tw-m7-period-dec12/joined` under
`cubic4`, `cubic6`, `local4`, `local6`, `match4`, `wide4`,
`outward4` and `window4`. Each input subdirectory contains a
directory per job ID with `rows.tsv`, `flux.tsv` and `args`.
Checkpoints remain at the run site.

### One radial period with local quintic elements

**The main gain came from changing the local polynomial degree.**
For the first radial period, $15.70796327$ to $31.74716621$, the
peak $d/4$ versus $d/6$ phase difference was $3.59\times10^{-8}$ rad
with local enrichment, compared with $1.81\times10^{-6}$ using the
same split on cubic elements everywhere. This is a factor of 50.3.
The two cubic instantaneous variants gave similar inter-resolution
phase and force differences. Two mesh widths measure disagreement
but cannot establish the convergence order or exclude a common bias.

All rows use the same inspiralling Trillium past and the same
analysis interval, including the archived rows. **Published** is the
original M7 in [The orbits](#the-orbits), with the order-$v^4$ energy
in the Trillium data. **Baseline** is the instantaneous cubic
`BinaryProxy` run with unprojected first source. **Projected** uses
`RelativeForceProxy` and projects the first source to the momentum
degree. **Local** adds the width-3 quintic cube to Projected.
The baseline-to-projected change tests two choices together.

| Method | Mesh | Mean $\dot d$ | $\langle\dot d\rangle/\langle\dot d_c\rangle-1$ | $e$, first period | $e$, release to 44 |
|---|---|---:|---:|---:|---:|
| Published | $d/4$ | −8.21910442e-5 | +1.685e-4 | 1.01414e-5 | 1.01444e-5 |
| Published | $d/6$ | −8.21735904e-5 | −4.265e-5 | 1.00811e-5 | 1.00387e-5 |
| Baseline | $d/4$ | −8.21716319e-5 | −6.666e-5 | 9.97547e-6 | 1.00508e-5 |
| Baseline | $d/6$ | −8.21726955e-5 | −5.365e-5 | 9.93871e-6 | 9.86007e-6 |
| Projected | $d/4$ | −8.21771490e-5 | +5.006e-7 | 1.01085e-5 | 1.02119e-5 |
| Projected | $d/6$ | −8.21786239e-5 | +1.850e-5 | 1.00711e-5 | 1.00220e-5 |
| Local | $d/4$ | −8.21760243e-5 | −1.319e-5 | 1.00891e-5 | 9.99556e-6 |
| Local | $d/6$ | −8.21760484e-5 | −1.291e-5 | 1.00841e-5 | 9.99535e-6 |

The projected cubic result closest to the circular formula is the
coarser one. Refining changes the mean by $1.47\times10^{-9}$, compared
with $2.41\times10^{-11}$ for Local. Using the difference of interpolated
separations at the exact period endpoints gives a Local disagreement of
$3.93\times10^{-11}$. Both mean-rate conventions put the Local mesh
difference well below the common offset from the circular formula.
For Local the change of fitting interval affects the eccentricity more
than refinement does.

**Phase and total force.** The phase maximum uses the original sampled
$d/4$ times. The signed endpoint uses interpolation at the exact end
time. The force columns are peak absolute differences over the
period or at crossings on either mesh (33 coarse and 49 fine events).
The published comparison files contain orbit and flux data only.

| Method | Peak phase (rad) | End phase (rad) | Peak separation | Radial | Tangential | Crossing radial | Crossing tangential |
|---|---:|---:|---:|---:|---:|---:|---:|
| Published | 5.934e-6 | +5.936e-6 | 1.112e-6 | — | — | — | — |
| Baseline | 1.835e-6 | +1.695e-7 | 4.620e-7 | 2.787e-7 | 2.643e-7 | 1.265e-7 | 1.254e-7 |
| Projected | 1.809e-6 | +1.010e-7 | 4.579e-7 | 2.775e-7 | 2.625e-7 | 1.265e-7 | 1.265e-7 |
| Local | 3.595e-8 | +3.596e-8 | 1.319e-8 | 1.163e-8 | 1.228e-8 | 6.280e-9 | 1.122e-8 |

The endpoint alone misses most of the cubic phase excursion. Relative
to Projected, Local reduced the two peak force differences by factors
23.9 and 21.4, and the crossing differences by 20.1 and 11.3. Its
tangential crossing difference remains nearly as large as its peak
over all times. At fixed resolution the maximum phase difference
between Local and Published was $5.08\times10^{-6}$ rad at $d/4$
and $8.21\times10^{-7}$ at $d/6$. The largest discrepancy between
the baseline-style force estimate and direct accepted forces on
any of the four new datasets was $2.19\times10^{-10}$. This checks
the estimator on the new runs only.

**Retarded flux.** Each flux column is mean outward flux divided by
mean orbital energy loss minus one, on the same interval shifted by
$R$. The energy uses the original last-stage jet convention. Each
joined new run has 705 flux rows, including $t=0$ and 44.

| Method | Mesh | Mean loss | $R=4$ | $R=6$ | $R=8$ | $R=12$ |
|---|---|---:|---:|---:|---:|---:|
| Published | $d/4$ | 3.298977e-6 | 6.17e-5 | 4.39e-4 | 4.65e-4 | 1.83e-3 |
| Published | $d/6$ | 3.298653e-6 | 1.20e-4 | 2.70e-4 | 3.28e-4 | 8.95e-4 |
| Baseline | $d/4$ | 3.298587e-6 | 1.75e-4 | 5.46e-4 | 5.61e-4 | 1.95e-3 |
| Baseline | $d/6$ | 3.298853e-6 | 5.47e-5 | 2.05e-4 | 2.63e-4 | 8.32e-4 |
| Projected | $d/4$ | 3.298531e-6 | 1.92e-4 | 5.63e-4 | 5.77e-4 | 1.97e-3 |
| Projected | $d/6$ | 3.298810e-6 | 6.76e-5 | 2.18e-4 | 2.76e-4 | 8.45e-4 |
| Local | $d/4$ | 3.298705e-6 | 9.20e-5 | 5.10e-4 | 5.25e-4 | 1.92e-3 |
| Local | $d/6$ | 3.298754e-6 | 2.38e-5 | 2.35e-4 | 2.93e-4 | 8.62e-4 |

Local improves the innermost balance relative to both instantaneous
cubic runs. At $d/6$ the residuals at 6, 8 and 12 are slightly larger.
The coarser exterior and extraction are unchanged there. To distinguish
errors in outgoing waves from the orbital energy approximation, a
useful control would compare those same spheres with retarded fields
for the prescribed inspiralling past on a finer exterior.

**Work and cost.** The mechanical check integrates the scalar power
above, using accepted-state forces and masses on complete Simpson
panels inside the free period. Peak absolute discrepancies were
$3.14\times10^{-10}$ and $6.45\times10^{-11}$ for Projected, and
$5.19\times10^{-11}$ and $5.06\times10^{-11}$ for Local. The latter
barely changed under refinement. The largest free-stage force-equation
residual recomputed at accepted states was $1.24\times10^{-11}$ or
less. This work test is independent of the flux balance.

| Method | Mesh | Active spatial nodes | Steps to 44 | Step time sum (h) | Fir allocation time |
|---|---|---:|---:|---:|---:|
| Baseline | $d/4$ | 38,797,312 | 5,632 | 8.07 | — |
| Baseline | $d/6$ | 93,782,016 | 8,448 | 20.89 | — |
| Projected | $d/4$ | 38,797,312 | 5,632 | 8.69 | 8 h 48 min |
| Projected | $d/6$ | 93,782,016 | 8,448 | 24.79 | 25 h 11 min |
| Local | $d/4$ | 40,898,560 | 5,632 | 7.23 | 7 h 21 min |
| Local | $d/6$ | 100,873,728 | 8,448 | 20.30 | 20 h 33 min |

The sum of `step_seconds` excludes setup, reporting, extraction and
checkpoint writes. The allocation times include these costs and the
second $d/6$ cubic allocation. The baseline ran on Trillium. On Fir
the Local step sums were 17% and 18% smaller than Projected. Local
repeats the trial source projections and limiters on the inner grid
only. These are single runtimes, without a repeat timing study.

Trillium analysis job 3120323 joined and checked the runs. From the
repository root, its numerical reduction can be repeated as follows.

```sh
src=$PWD
base=/scratch/eschnett/claude/tw-m7-period-dec12
mkdir -p "$base/reanalysis"
cd "$base/reanalysis"
julia --project="$src" -t 192,0 "$src/bin/m7_period.jl" "$base/joined" \
  /scratch/eschnett/claude/studies/m7-instant-e9f3e07 period
gnuplot "$src/bin/m7_period.gp"
```

These one-period measurements motivated the five-period test below
with half-width 3 and the standard 1.25–2.5 window. The analytic
force was unchanged.

### Five radial periods with local quintic elements

The new series repeats [The orbits](#the-orbits) from $t=0$ to
$96.5$ on each mesh. It uses the later inspiralling past, its
one-orbit hand-over, $M=1$, opposite charges with $q^2=0.005$,
$\ell=0.001$, $d_0=1$, speed $0.2$ and the 1.25–2.5 window.
The instantaneous split uses `RelativeForceProxy`, projects the first
source into the momentum space and raises the field degree to five
in the cube of half-width 3. The mesh extends to outer radius 100.
The extraction radii are unchanged. The step is $h/32$, with orbit and accepted
total force every step and sphere fluxes every $1/16$. The solver
snapshot is `0596d6f` with the same Julia 1.13.4 and TreeAMR 0.3.3
environment as the one-period tests.

**Restart pilot.** Trillium debug job 3120433 ran the full $d/8$
mesh with 195,067,904 active spatial nodes to step 16 both directly
and with a stop at step 8. The non-timing diagnostic rows, joined
flux files and serialized step-16 checkpoints were byte-identical.
The peak Slurm MaxRSS was 82,924,152 KiB. The uninterrupted run
averaged 5.96 s per step for steps 2–16, very early in the hand-over.
The driver exits with code 3 at a requested stop. The pilot checked
all three exits and completed successfully.

**Production baseline.** New binary studies use `bin/binary.jl
--m7-baseline` on a single CPU rank. The preset expands to the Fir
options before checkpoint validation. Supply `--hdiv=4` (default),
`--hdiv=6` or `--hdiv=8` and separate flux and checkpoint paths.
Explicit parameters override preset values. Invocations without
the preset retain their previous behavior. Trillium job 3162928
checked all three expanded checkpoint signatures against the
archived Fir arguments and passed the instantaneous split tests.

Use `jobs/m7_period.sh local8 8 SECONDS new 96.5` for the five-period
Slurm job and likewise for `local4` and `local6`, replacing
`SECONDS` by the allocation time less 1200 s. The driver writes
checkpoints every two hours and before reaching that budget.
For a continuation replace `new` by the preceding job ID.
Each job writes under `/scratch/eschnett/claude/tw-m7-five-dec14`
in a directory named by the case and job ID, separate from both
the original M7 and the shorter runs.

**Comparison convention.** `bin/m7_five.jl` uses the mean and
four-point interpolation conventions of `bin/orbits.jl`. For phase
both pairs use the $d/4$ times and the order uses the signed ratio
at the last such sample in each period. A separate column gives the
order at the interpolated endpoint. The force differences use the
coarser mesh of each pair and the crossing times of both meshes.
These measure inter-resolution differences in the accepted total
force. The published series has no corresponding accepted force
records.

The published phase series uses the three archived Symmetry runs
together, including the circle correction to the energies already
applied by `bin/collect_m7.py`. The new series uses the Trillium past
at all resolutions. Each series uses its own initial radial frequency.
The original Trillium runs provide a separate comparison with the
same past as the new series through five periods at $d/4$ and $d/6$
and two at $d/8$. See [the historical series](#the-orbits) and
the discussion of the two initial rates above.

**Five-period results.** In every period the peak phase differences
between meshes were smaller than in published M7. In period five
they were smaller by factors of 298 for $d/4$ versus $d/6$ and 28.7
for $d/6$ versus $d/8$. The endpoint differences have opposite signs for
the two pairs in every period, so the three meshes give no positive
convergence order by the original test. The data establish better
agreement under refinement. They leave open the size of the error
shared by the three meshes.

| Mesh | Fir job | Steps | Active spatial nodes | Median step (s) | Allocation time |
|---|---:|---:|---:|---:|---:|
| $d/4$ | 10607581 | 12,352 | 40,898,560 | 4.84 | 16 h 42 min |
| $d/6$ | 10607580 | 18,528 | 100,873,728 | 9.13 | 47 h 28 min |
| $d/8$ | 10607579 | 24,704 | 195,067,904 | 16.86 | 120 h |

Each run used one 192-core node and finished in one allocation with
1,545 flux samples. Through $t=44$ the non-timing observables and all
705 flux samples at $d/4$ and $d/6$ exactly reproduced the earlier
one-period runs. Trillium jobs 3127108 and 3141042 checked those two
resolutions. Symmetry jobs 641435 and 641446 checked the phase at
shared time samples. Trillium job 3162838 reduced the full series
and ran the original orbit analysis on both datasets. The historical
report reproduced the archived Symmetry report byte for byte.

**Orbital radius.** Each particle has radius $r=d/2$ about the
instantaneous midpoint. In the $d/8$ baseline the separation goes
from $1$ at $t=0$ to $0.992010025777$ at $t=96.5$. Thus the orbital
radius goes from $0.5$ to $0.496005012889$, a decrease of 0.799%.
The published $d/8$ run ended at radius $0.496005210252$.
This includes the hand-over and the short interval after period five.

**Shrinkage.** In each cell the first number is published M7 and
the second is the new run. The first table gives the mean separation
rate in units of $10^{-5}$. The second gives
$\langle\dot d\rangle/\langle\dot d_c\rangle-1$ in the same units.
A negative residual means slower shrinkage than the circular model.

| Period | $d/4$ | $d/6$ | $d/8$ |
|---:|---:|---:|---:|
| 1 | −8.219106 → −8.217602 | −8.217360 → −8.217605 | −8.216947 → −8.217609 |
| 2 | −8.239569 → −8.238814 | −8.238166 → −8.238841 | −8.238359 → −8.238842 |
| 3 | −8.260821 → −8.260089 | −8.258922 → −8.260115 | −8.259627 → −8.260120 |
| 4 | −8.281967 → −8.281400 | −8.280968 → −8.281439 | −8.280909 → −8.281443 |
| 5 | −8.305065 → −8.302724 | −8.302465 → −8.302796 | −8.302250 → −8.302784 |

| Period | $d/4$ | $d/6$ | $d/8$ |
|---:|---:|---:|---:|
| 1 | +16.9 → −1.32 | −4.27 → −1.29 | −9.32 → −1.27 |
| 2 | +6.88 → −2.17 | −10.1 → −1.84 | −7.70 → −1.86 |
| 3 | +4.80 → −3.93 | −18.1 → −3.62 | −9.52 → −3.59 |
| 4 | −0.21 → −6.93 | −12.1 → −6.51 | −12.8 → −6.45 |
| 5 | +16.6 → −11.5 | −14.5 → −10.6 | −17.1 → −10.8 |

The largest absolute $d/6$ to $d/8$ change of the mean rate fell
from $7.05\times10^{-9}$ to $1.19\times10^{-10}$. Using interpolated
separation differences at the exact period boundaries instead gives
$7.10\times10^{-9}$ and $5.09\times10^{-11}$. The new fine meshes agree
more closely with each other than with the circular model. Their
residuals average $-4.78\times10^{-5}$ and $-4.79\times10^{-5}$.
Both grow in magnitude over the five periods. This comparison alone
cannot attribute that trend to the model or to numerical error.

**Eccentricity.** Fit the fixed initial radial frequency and the
quadratic trend from hand-over through $t=96.5$. The two fine
results agree to the displayed digits.

| Mesh | Published | New |
|---|---:|---:|
| $d/4$ | 1.0293e-5 | 9.9370e-6 |
| $d/6$ | 1.0008e-5 | 9.9435e-6 |
| $d/8$ | 9.9852e-6 | 9.9435e-6 |

**Phase.** Peak absolute phase differences are in radians. The last
two columns are the signed differences at the exact period endpoint
for the new runs.

| Period | Published $4-6$ | New $4-6$ | Published $6-8$ | New $6-8$ | End $4-6$ | End $6-8$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.935e-6 | 3.595e-8 | 1.913e-7 | 9.723e-10 | +3.596e-8 | −2.504e-10 |
| 2 | 1.230e-5 | 5.196e-8 | 7.869e-7 | 3.938e-9 | +5.143e-8 | −3.828e-9 |
| 3 | 2.056e-5 | 7.349e-8 | 1.062e-6 | 9.410e-9 | +6.196e-8 | −9.037e-9 |
| 4 | 3.013e-5 | 1.034e-7 | 4.583e-7 | 1.764e-8 | +6.538e-8 | −1.764e-8 |
| 5 | 4.074e-5 | 1.366e-7 | 7.344e-7 | 2.560e-8 | +6.312e-8 | −2.502e-8 |

The last sampled endpoints have the same signs. Restricting both
pairs to the times they share exactly, spaced by $1/64$, changes
the new peaks by at most $2.18\times10^{-11}$ and $4.23\times10^{-13}$
rad. Interpolation is immaterial at this scale.

The phase still changes appreciably between methods. With the same
past the peak change at $d/6$ reaches $1.42\times10^{-5}$ rad in
period five. At $d/8$ the changes with the same past are
$1.01\times10^{-6}$ and $2.92\times10^{-6}$ rad in the first two
periods. The complete published $d/8$ run differs from the new one
by $1.01\times10^{-5}$ rad in period five, including the change of
past. The small new mesh differences provide no absolute reference
for deciding how much of these shifts belongs to either method.

**Force and work.** Each row gives peak absolute differences between
the new runs at the indicated resolutions. The last two columns
restrict the comparison to the body crossing a face. There were 412
events across the first mesh pair and 578 across the second.

| Mesh pair | Period | Radial | Tangential | Crossing radial | Crossing tangential |
|---|---:|---:|---:|---:|---:|
| $d/4,d/6$ | 1 | 1.16e-8 | 1.23e-8 | 6.28e-9 | 1.12e-8 |
| | 2 | 7.78e-9 | 1.00e-8 | 7.19e-9 | 8.42e-9 |
| | 3 | 9.80e-9 | 9.33e-9 | 8.89e-9 | 7.09e-9 |
| | 4 | 1.00e-8 | 1.22e-8 | 9.52e-9 | 1.20e-8 |
| | 5 | 1.08e-8 | 1.43e-8 | 1.04e-8 | 1.25e-8 |
| $d/6,d/8$ | 1 | 5.65e-9 | 8.85e-9 | 4.82e-9 | 7.74e-9 |
| | 2 | 6.01e-9 | 1.22e-8 | 5.65e-9 | 1.21e-8 |
| | 3 | 6.60e-9 | 7.45e-9 | 4.96e-9 | 7.08e-9 |
| | 4 | 3.91e-9 | 9.44e-9 | 3.28e-9 | 9.40e-9 |
| | 5 | 5.47e-9 | 1.03e-8 | 5.27e-9 | 9.19e-9 |

The radial differences fall for every period. The tangential
differences do not fall uniformly. In period two the fine pair has
a larger tangential difference than the coarse pair and nearly the
entire peak occurs at crossings. Over five periods the maximum
mechanical work defects are $1.32\times10^{-9}$, $1.31\times10^{-9}$
and $1.31\times10^{-9}$. The accepted force-equation residual peaks
at $1.01\times10^{-10}$ at all three resolutions. These checks do
not demonstrate convergence of the force to an absolute tolerance.

**Energy and flux.** Each cell gives the ratio of mean outward
flux to mean orbital energy loss less one, published → new, in
units of $10^{-4}$. The flux interval is the emission period shifted
by $R$. The fifth emission period ends at $95.904$ in the new runs,
so even the smallest extraction sphere would require data past
$99.9$. No fifth-period flux is inferred.

| Mesh | Period | $R=4$ | $R=6$ | $R=8$ | $R=12$ |
|---|---:|---:|---:|---:|---:|
| $d/4$ | 1 | 0.619 → 0.920 | 4.40 → 5.10 | 4.65 → 5.25 | 18.3 → 19.2 |
| | 2 | 1.83 → 1.12 | 5.58 → 5.33 | 5.65 → 5.41 | 19.5 → 19.3 |
| | 3 | 1.35 → 1.06 | 5.19 → 5.32 | 5.23 → 5.36 | 19.2 → 19.3 |
| | 4 | 1.75 → 1.23 | 5.54 → 5.52 | 5.52 → 5.52 | 19.5 → 19.5 |
| $d/6$ | 1 | 1.20 → 0.238 | 2.70 → 2.35 | 3.28 → 2.93 | 8.95 → 8.62 |
| | 2 | 2.17 → 0.669 | 3.69 → 2.81 | 4.27 → 3.38 | 9.93 → 9.04 |
| | 3 | 2.45 → 0.552 | 3.98 → 2.71 | 4.52 → 3.25 | 10.2 → 8.94 |
| | 4 | 1.63 → 0.307 | 3.18 → 2.48 | 3.73 → 3.04 | 9.37 → 8.66 |
| $d/8$ | 1 | 1.32 → 0.372 | 2.46 → 1.65 | 2.18 → 1.37 | 5.91 → 5.09 |
| | 2 | 1.72 → 1.00 | 2.90 → 2.31 | 2.60 → 2.01 | 6.34 → 5.75 |
| | 3 | 1.58 → 0.847 | 2.76 → 2.16 | 2.44 → 1.83 | 6.20 → 5.60 |
| | 4 | 1.30 → 0.541 | 2.48 → 1.86 | 2.16 → 1.54 | 5.81 → 5.19 |

At $d/8$ the mean orbital loss grows from $3.29879\times10^{-6}$ to
$3.36834\times10^{-6}$ over the five periods. All 16 available
fine-mesh balance residuals are smaller than in published M7.
The largest is $5.75\times10^{-4}$ at $R=12$. The innermost balance
is better at $d/6$ than at $d/8$ in all four periods. The outermost
balance improves with resolution but remains the largest residual,
as in the original runs.

**Reproduction.** On Trillium the joined inputs are under
`tw-m7-five-dec14/joined/local{4,6,8}/JOBID/` and the Symmetry files
under `tw-m7-five-dec14/reference/symmetry-h{4,6,8}.{rows,flux}`.
The original reduction is in `m7-final/3162838` in that study.
From the staged source directory in a CPU allocation run

```sh
src=$PWD
base=/scratch/eschnett/claude/tw-m7-five-dec14
mkdir -p "$base/reanalysis"
cd "$base/reanalysis"
julia --project="$src" -t 192,0 "$src/bin/m7_five.jl" "$base" \
  /scratch/eschnett/claude/studies /scratch/eschnett/claude/tw-m7-period-dec12/joined
gnuplot "$src/bin/m7_five.gp"
```

Omitting both trailing directories skips the matched-past and
one-period controls. `--reference` reduces just the historical runs.
For the two new coarser resolutions use `--pair` and plot with
`gnuplot -e 'pair=1' "$src/bin/m7_five.gp"`. The phase peaks on the
published grid are in `phase.tsv`, those on shared samples in
`sampling.tsv` and the pairwise measurements on each pair's
coarser grid in `differences.tsv`. The series named `published`,
`matched` and `local` are the Symmetry original, Trillium original
and Fir instantaneous runs, respectively.

## What carried over from TreeWave, and what did not

Carried over: the equation and its variables, the periodic box, the sine
mode and the blast wave with their exact solutions, the 2D viewer of the
blast wave without its refinement panels, `WaveProblem` and the `scatter!` →
`fill_ghosts!` → `map_blocks!` pattern (with `u` copied by a kernel of
its own rather than `scatter!`), the pure right-hand side, the
generic element type, the backend keyword, `ceilint` and `to_backend`,
`convergence_rate`, the static two-level forest of `wave_forest`, and the
conventions in `CLAUDE.md`.

Changed: the ghost width is 1 whatever the order, and the centering is
TreeAMR's element centering, with the element-local operators; there
are `1 + D` exchanges per right-hand side rather than one, each of one
variable; positions, initial data and norms are at the Gauss–Lobatto
nodes under their quadrature; the time step scales as `hₑ/(P+1)²`
rather than `h`; the integrator is IMEXRungeKutta's rather than
OrdinaryDiffEq's.

Carried over, with changes: adaptive refinement. `refine_mark`,
`refinement_buffer`, the chunked cycle and the refreshed global scale
are TreeWave's; the indicator is modal, since Löhner's would fire at
every element face, where the solution jumps; and the dead band between
the thresholds is a factor 1000, not 4 ([The verdict](#the-verdict)).

Not carried over: the travelling pulse, the 1D viewer,
TreeWave's benchmark (this package has its own), the vertex centering,
and the threading test file. The device test file came later, after
TreeHydro's ([On a device](#on-a-device)).

## Possible extensions

- **(proposed)** A cheaper general Laplacian on a full geometry, which
  forms `F^d` at every window point; the shells take it and are now most
  of the ball's right-hand side. `PLAN.md` has it with the other savings
  measured after M8b: a faster build of the shells' tables beyond
  `Float64x2`, and smaller tables and coefficients.
- **(proposed)** A refinement that does not amplify the evolved data's
  jumps across element faces, so that the dead band between the
  thresholds could be narrower (see the open question below).
- The paper's modal filter (eq. 76), as a term in the right-hand side.
  It would bring the sphere's under-resolved return from `(2R₁ − R₂)/2`
  toward `2R₁ − R₂` at the cost of the energy's exact invariance; M7
  runs without it, at `R1 = 100` (the owner, 2026-11-29).
- A comparison with TreeWave's finite differences at equal cost: same
  number of points and same wall clock.
- **(proposed)** A low-storage (2N) explicit Runge–Kutta method in
  IMEXRungeKutta, for the inspiral. Its RK4 keeps the state and five
  scratch arrays, OrdinaryDiffEq's about nine; a 2N scheme keeps two in
  all, which matters where memory sets the box size, as in
  `INSPIRAL-PLAN.md`'s table. It would also cut the stage arithmetic, a
  quarter of a 64-thread step ([Threads on
  Symmetry](#threads-on-symmetry)), by about half.
- The paper's averaging post-processing (its eq. 98–100) for plotting;
  the transfer has it already ([The averaging](#the-averaging)).
- A 1D viewer and a subprocess thread-count test, as in TreeWave.
- **(proposed)** Cheaper transfer, if the cost gate is to be met (see
  [The transfer's cost](#the-transfers-cost)): `INSPIRAL.md`'s exterior
  and core split. The plan's first step, `q = P + 1` far from the
  particles, does not pay, since nearly all the far rule's elements are
  in the window's transition, where the window's polynomial needs
  `q = P + 3` ([Quadrature](#quadrature), "The window's edge"). A wider
  transition would let a smaller `q` do there. The nested rule's own cost,
  its breakpoints, allocations and per-point basis products, is most of
  its time.
- **(proposed)** The particles on a device: `PLAN.md`'s "Particles on a
  device", after the far rule's gate.
- A smooth reading kernel of width about `hₑ` for the forces
  (`INSPIRAL.md`, "The transfer operator", and M4's fallback in
  `HISTORY.md`, "Gates of the finished milestones"), should the gradient's
  jump that the averaged reading leaves matter.
- **(proposed)** The binary in a quarter ball, `x ≥ 0` and `z ≥ 0` with a
  reflection at `z = 0` and a half-turn at `x = 0` (the owner,
  2026-11-20): a quarter of the mesh and, with the second particle the
  first's image, half the solve, should a run need `d/12` or finer,
  which M7's did not ([The orbits](#the-orbits)). Every read of the
  transfer, which today looks for no images, would have to fold across
  both faces, and the ball's shells take the reflection too ([The
  binary](#the-binary) under "Measured results").
- **(proposed)** A Laplacian of `Π_r` on the support's elements alone in
  the dynamic solve, in place of a whole `wave_rhs!` per stage ([The
  equations of motion](#the-equations-of-motion-1) under "Measured
  results"); deferred to M7, should it need `d/12` or finer, which it
  did not ([The orbits](#the-orbits)).

## Open questions

- Whether the coarse ghost's degree loss should be removed. The
  energy-compatible `R` keeps the energy an exact invariant on a refined
  forest, and in `D ≥ 2` costs the L∞ error part of an order at the
  coarse-fine faces, and the L2 error too where the regular error is
  small, as at a full period at `P = 3` (see [Accuracy](#accuracy)). The
  remedy is a degree-preserving compatible operator through a finer
  mortar, upstream in TreeAMR, and the decision is the owner's.
- Whether refining evolved data can be made harmless. Today it is
  avoided by thresholds three orders apart, which keep the ring's
  surroundings at the cap before it arrives and so cost work (61–90% of
  the uniform run's node-steps on the blast wave). The mechanism is
  inferred, not shown: the transfer is exact at the nodes and the same
  mesh from exact data is fine, which points at the face jumps a finer
  element weights more. A transfer that projects them out, or a modal
  filter, would be candidates, at a cost in conservation or energy.
- Whether truncation should stay the default for a linear problem,
  where it costs accuracy in `u` and buys no stability (both schemes are
  linearly stable).
- What to do about the cost of the projection, about 90 times the wave
  equation's work where M2's gate (`HISTORY.md`, "Gates of the finished
  milestones") asked for ten (see [The transfer's
  cost](#the-transfers-cost)). It is accepted for now and to be revisited,
  probably with threading or a device.
- Whether the far rule's kernels reach the speed their source
  evaluations allow, now that they are balanced over all threads (M4):
  on M3's uniform box they reached about half of it (see [The
  transfer's cost](#the-transfers-cost)); not measured since.
- The quadrature error on the elements the window's spheres cut, which
  `INSPIRAL.md`'s `10⁻¹²` does not cover (see [Quadrature](#quadrature)):
  whether it matters, and if so a split at `R₁` and `R₂` like the one at
  the support, or a smoother window.
- Whether the binary should take a wider window. The source between
  `R₁ = 1.25` and `R₂ = 2.5` rings the grid's field at `ω hₑ ≈ 8` to 9;
  the force carries it at about 1 % of `F_RR`, and the binary's solved
  `ä` reads it times `ω²`, 1 to 2 % of `ä` away from the faces and up
  to three times `ä` at a face crossing. Twice the window takes both
  down 10 to 30 times and leaves the orbit as it was, but needs a
  finest cube twice as wide, four times the nodes and twice the step;
  why the ringing grows from `t ≈ 4` and then falls is not understood.
  Whether `ä`'s remaining jump at a face, 2 % rms and at most 15 %,
  should be smoothed, as the averaging smooths the force's.
  Neither reaches the orbit: writing the source with the predictor's
  `ä` changes neither `ä` nor the orbit ([The binary](#the-binary)
  under "Measured results").
- How to cure the dynamic binary's breathing instability above
  `q² ≈ 0.02`, which the movie's `q² = 0.2` needs ([The breathing
  instability](#the-breathing-instability)); M7 runs at `q² = 0.005`
  with the solved `ä` and needs none. The loop runs through the
  order-3 near field's `ä` term, which the solved `ä` writes into the
  source and the predictor's `a⃛` and `a⃜` do not follow. Candidates,
  none chosen **(proposed)**:
  - the source with the predictor's `ä` (`source_addot = :predicted`),
    so far an experiment. The model gives it a gain below 0.2, and at
    `q² = 0.2` it is stable to `t = 20` at `d/2` and `d/4`. At
    `q² = 0.005` and 0.01 it changes neither the forces nor the orbit by
    more than `10⁻³` of the radiation reaction. At 0.2 the tangential
    force against the dipole's is 0.3 % above the small charges' (the
    breathing instability's "What the predictor's `ä` costs");
  - `a⃛` and `a⃜` from the solved jets' history, which would make `σ`
    vanish but brings back an equation of higher order in time;
  - the near field to order 2, which is stable at `q² = 0.2`. Its
    radial force has the wrong sign and does not converge, and its
    inspiral at 0.2 is the standard window's (the breathing instability's
    "Two cures side by side");
  - a wider window, which alone slows the growth (0.24 per unit at
    `2.5–5`) without removing it. With the predictor's `ä` it is stable
    at `q² = 0.2`, quiets the solved jets to within 4 % of the
    predictor's, and agrees between `d/2` and `d/4` to `10⁻⁴`, at 1.0
    to 2.1 times the cost. Its loss rate leans on the predictor ten
    times as much as the standard window's: the predictor's inertia
    moved it from 2.2 % above the standard window's at 0.2 to 2.6 %
    below, and a drag in the predictor in place of the radiation
    reaction to 0.5 % below (the breathing instability's "The
    predictor's drag");
  - the source with the predictor's `ä` plus a running mean of the solved
    `ä`'s departure from it (`source_addot = :corrected`), an
    experiment. It holds `q² = 0.2`, is no more accurate than the
    predictor's `ä`, has a margin that shrinks as `q²/τ`, keeps state
    outside the state vector, and at `d/2` takes up the face crossings'
    noise (the breathing instability's "The corrected `ä`").

  The standard window with the predictor's `ä`, its inertia holding the
  other charge's potential, is the candidate **(proposed)**: it is
  stable at `q² = 0.2`, its loss rate is within 0.4 % of the low
  charge's and moved by 0.4 % when the predictor changed, and `d/2` and
  `d/4` agree on it to 0.06 % ("The predictor with the potential", "The
  energy's velocity terms"). The eccentricity of `0.039q²` that remains
  is M6b's, from releasing a circle without its `ḋ`. A drag in the
  predictor changes its loss rate by less than `10⁻⁴`, so it needs none;
  the wide window needs one to come within 0.5 % of it ("The
  predictor's drag"). With the predicted or corrected `ä` the forces still
  read the solved `ä` (`dynamic_residual` builds the forces' jets from
  the unknowns, the source's from `sourced`), so the particle feels a
  field other than `Φ_r + WΨ̂` of the source's jets, by
  `∂F₁/∂ä₂ · (ä − ä_source)`, about `0.3 δä/ä` of the radiation
  reaction at `d = 1`. On a prescribed circle with a misstated `ä`, the
  source's `ä` is the nearer reading (the breathing instability's
  "Which `ä` the forces should read"). The remainder does not keep the
  near field of `ä − ä_source`, and `σ` leaves the force off along
  `δä` by `0.52 δä/ä` of the radiation reaction when it reads the
  source's `ä`, and by `0.84 δä/ä` when it reads the solved one; along
  `ȧ` by 0.62 and 0.78. In the predictor's own pattern, its `a⃛` and
  `a⃜` off by 4 and 13.5 times as much of themselves as its `ä`, their
  part of `σ` cancels `ä`'s in the standard window, to `0.110 δä/ä`
  reading the solved `ä` and `0.009` reading the source's, and swamps
  it in the wide one, to a push of 4.47 and 4.59. At `q² = 0.2` that is
  `8·10⁻⁴` and `6·10⁻⁵` of the radiation reaction in the standard
  window, and the predictor's drag runs move by 1.1 to 1.3 times what
  it predicts. So with the standard window either reading costs less
  than `10⁻³`; what the loop model makes of the term is not known
  **(open)**.
- What the `10⁻⁴` left in M7's orbits is ([The orbits](#the-orbits)):
  `ḋ` at `d/6` and `d/8` is `1.1·10⁻⁴` below `circular_orbit`'s, the
  size of the adiabatic term it leaves out, and the flux through the
  spheres extrapolates to 0.3 to `1.7·10⁻⁴` above the orbital energy's
  loss, which the energy's `κv⁶` terms or the field's energy near the
  particles might be; neither is derived. And what sets the phase's
  floor of `10⁻⁶` rad between `d/6` and `d/8`.
