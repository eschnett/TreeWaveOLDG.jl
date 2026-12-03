# Whether a closure's forces should read the source's `ä` or the actual
# one (`CODE.md`, the open item at the end of "What the predictor's `ä`
# costs"): `bin/addot_mismatch.jl`'s two runs of the binary's prescribed
# circle side by side, the source of one written with a misstated `ä`.
# Four nested cubes at `w0 = 4` (a periodic box of side 64), so that the
# faces' error reaches the window after `t ≈ 20`; to `t = 12`, three
# quarters of an orbit and several light crossings of the window, a row
# every fourth step. One AMD node per run:
#
# - `e<eps>-h<n>`: `eps = 1` along `ä` at `d/2` and `d/4`, whether
#   `Fsig` holds with resolution;
# - `em1-h2`, `e025-h2`: `eps = −1` and `0.25` at `d/2`, whether it is
#   linear in `ä − ä_B`;
# - `adot-h2`: `eps = 1` along `−ȧ`, as the predictor's bias is, at
#   `d/2`, the error along the orbit;
# - `adot-wide-h2`: the same with the wide window, `2.5–5`, on three
#   cubes at `w0 = 8` (the same box), so that the window's ball stays on
#   the finest level;
# - `drag-h2`, `drag-wide-h2`: `eps = 1` in the pattern of the
#   predictor's missing drag (`--direction=drag`), in both windows, as
#   `adot-h2` and `adot-wide-h2`; `drag025-h2`, `eps = 0.25` with the
#   standard window, whether it is linear when `a⃜` misses by 13.5
#   times itself;
# - `smoke`: two levels at `d/2` to `t = 0.25`; `smoke-wide`, the same
#   along `−ȧ` with the wide window at `w0 = 8`.
#
#     simlaunch snapshot . --study twoldg-<commit> --rev <commit> --note "<what it is for>"
#     simlaunch prepare twoldg-<commit> --site symmetry --spec jobs/addot_mismatch.jl
#     simlaunch submit twoldg-<commit> jobs/addot_mismatch.jl --site symmetry --run smoke
#     simlaunch submit twoldg-<commit> jobs/addot_mismatch.jl --site symmetry --run e1-h2
am = "bin/addot_mismatch.jl --levels=4 --w0=4 --tend=12 --fevery=4"
aw = "bin/addot_mismatch.jl --levels=3 --w0=8 --window=2.5,5 --tend=12 --fevery=4"

(name = "addot_mismatch",
 description = "TreeWaveOLDG: forces reading the source's ä or the actual one",
 pin = true,
 site = (symmetry = (time = "12:00:00",),),
 after = (cmd = raw"for d in $SIMLAUNCH_JOBDIRS; do echo \"== $d\"; tail -n 40 \"$d/output.log\"; done",),
 run = [(label = "smoke",
         cmd = "bin/addot_mismatch.jl --hdiv=2 --levels=2 --tend=0.25 --fevery=4"),
        (label = "e1-h2", cmd = "$am --hdiv=2 --eps=1"),
        (label = "e1-h4", cmd = "$am --hdiv=4 --eps=1"),
        (label = "em1-h2", cmd = "$am --hdiv=2 --eps=-1"),
        (label = "e025-h2", cmd = "$am --hdiv=2 --eps=0.25"),
        (label = "smoke-wide",
         cmd = "bin/addot_mismatch.jl --hdiv=2 --levels=2 --w0=8 --window=2.5,5 --direction=adot --tend=0.25 --fevery=4"),
        (label = "adot-h2", cmd = "$am --hdiv=2 --eps=1 --direction=adot"),
        (label = "adot-wide-h2", cmd = "$aw --hdiv=2 --eps=1 --direction=adot"),
        (label = "drag-h2", cmd = "$am --hdiv=2 --eps=1 --direction=drag"),
        (label = "drag-wide-h2", cmd = "$aw --hdiv=2 --eps=1 --direction=drag"),
        (label = "drag025-h2", cmd = "$am --hdiv=2 --eps=0.25 --direction=drag")])
