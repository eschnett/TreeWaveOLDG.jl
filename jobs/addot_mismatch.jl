# Whether a closure's forces should read the source's `ä` or the actual
# one (`CODE.md`, the open item at the end of "What the predictor's `ä`
# costs"): `bin/addot_mismatch.jl`'s two runs of the binary's prescribed
# circle side by side, the source of one written with `ä`, `a⃛` and `a⃜`
# scaled by `1 + eps`. Four nested cubes at `w0 = 4` (a periodic box of
# side 64), so that the faces' error reaches the window after `t ≈ 20`;
# to `t = 12`, three quarters of an orbit and several light crossings of
# the window, a row every fourth step. One AMD node per run:
#
# - `e<eps>-h<n>`: `eps = 1` at `d/2` and `d/4`, whether `Fsig` holds
#   with resolution;
# - `em1-h2`, `e025-h2`: `eps = −1` and `0.25` at `d/2`, whether it is
#   linear in `ä − ä_B`;
# - `smoke`: two levels at `d/2` to `t = 0.25`.
#
#     simlaunch snapshot . --study twoldg-<commit> --rev <commit> --note "<what it is for>"
#     simlaunch prepare twoldg-<commit> --site symmetry --spec jobs/addot_mismatch.jl
#     simlaunch submit twoldg-<commit> jobs/addot_mismatch.jl --site symmetry --run smoke
#     simlaunch submit twoldg-<commit> jobs/addot_mismatch.jl --site symmetry --run e1-h2
am = "bin/addot_mismatch.jl --levels=4 --w0=4 --tend=12 --fevery=4"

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
        (label = "e025-h2", cmd = "$am --hdiv=2 --eps=0.25")])
