# Whether the inspiral's growing loss-rate deficit follows the speed or
# the geometry in units of `d`. In the movie's run (`inspiral_movie.jl`'s
# `movie-q2-h4`, `q² = 0.2`, `ℓ = 0.04`, `d/4`), `κ` over the exact
# circular power at the current speed falls from 0.994 in the first
# orbit after the hand-over to 0.983 in the fourth, as `d⁻⁵`, while the
# window, `hₑ` and `ℓ` stay fixed and so grow in units of `d`. Two
# `bin/binary.jl` binaries at `d = 1` separate the two:
#
# - `fast`: `v = 0.226`, the fourth orbit's speed and `|ḋ|`, with the
#   standard geometry (window `1.25–2.5`, `hₑ = 1/4`, `ℓ = 0.04`); a
#   deficit near 0.983 follows the speed, near 0.994 the geometry;
# - `scaled`: `v = 0.2`, with window, `hₑ` and `ℓ` all `4/3` times the
#   standard (window `1.667–3.333`, `hₑ = 1/3`, `ℓ = 0.0533`), the
#   geometry of `d = 0.75`, as near the fourth orbit's `0.778` as the
#   mesh allows; the converse;
# - `drag`: the movie's binary itself, `v = 0.2` to `t = 72`, with the
#   predictor's drag (`--predictor-drag=0.93`, "The predictor's drag"),
#   whose deficit with the energy's order `v⁴` stays within `10⁻³`
#   through `d = 0.765`, where the movie's fell 0.0065 behind.
#
# All as the movie: the predictor's `ä` in the source, the orbit's plane
# halfway between element faces, the hand-over over one orbit; `fast`
# and `scaled` then two whole orbits, `drag` the movie's span, about 15
# hours (12.6). A row every second step. Neither alone set the
# deficit: the energy lacked the interaction's order `v⁴`, and the rest
# was the predictor's missing drag ("The movie" under "Measured
# results" in `CODE.md`). One AMD node per run:
#
#     simlaunch submit <study> jobs/deficit.jl --site symmetry --run fast
bd = "bin/binary.jl --q2=0.2 --source-addot=predicted --levels=3 --w0=4 --R1=50 --hshell=1 --every=2"

(name = "deficit",
 description = "TreeWaveOLDG: whether the inspiral's loss-rate deficit follows the speed or the geometry",
 pin = true,
 site = (symmetry = (time = "24:00:00",),),
 after = (cmd = raw"for d in $SIMLAUNCH_JOBDIRS; do echo \"== $d\"; tail -n 40 \"$d/output.log\"; done",),
 run = [(label = "smoke",
         cmd = "bin/binary.jl --q2=0.2 --source-addot=predicted --ell=0.04 --v=0.226 --hdiv=2 --levels=1 --w0=4 --R1=8 --rx1=10 --rx2=12 --oz=0.25 --tend=0.25"),
        (label = "fast",
         cmd = "$bd --v=0.226 --hdiv=4 --ell=0.04 --oz=0.125 --tend=42"),
        (label = "scaled",
         cmd = "$bd --v=0.2 --hdiv=3 --ell=0.05333 --window=1.6667,3.3333 --oz=0.16667 --tend=48"),
        (label = "drag",
         cmd = "$bd --v=0.2 --hdiv=4 --ell=0.04 --oz=0.125 --predictor-drag=0.93 --tend=72")])
