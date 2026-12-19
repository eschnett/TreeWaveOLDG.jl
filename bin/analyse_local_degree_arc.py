"""Compare prescribed-arc runs with the independently integrated finite-body force."""
import argparse
import csv
import math
from pathlib import Path


def rows(root, job, tag):
    with (root / str(job) / "rows.tsv").open() as stream:
        return [row for row in csv.reader(stream, delimiter="\t") if row and row[0] == tag]


def read_reference(root, jobs):
    ref = {}
    for job in jobs:
        for row in rows(root, job, "curvedref"):
            t = float(row[4])
            if t in ref:
                raise ValueError(f"duplicate reference at {t}")
            ref[t] = tuple(map(float, row[5:8])), tuple(map(float, row[11:14]))
    if not ref:
        raise ValueError("reference is empty")
    return ref


def read_series(root, job, ref, stop):
    result = []
    mode, h, offset = None, None, None
    for row in rows(root, job, "arc"):
        if mode is None:
            mode, h, offset = row[1:4]
        assert row[1:4] == [mode, h, offset]
        t = float(row[4])
        f, v = map(float, row[6:9]), tuple(map(float, row[9:12]))
        fref, vref = ref[t]
        assert math.dist(v, vref) < 1.e-14
        err = tuple(a-b for a, b in zip(f, fref))
        power = sum(a*b for a, b in zip(err, v))
        result.append((t, row[5] == "true", err, power))
    times = [r[0] for r in result]
    if not times or times[0] != 0 or times[-1] != stop or times != sorted(ref):
        raise ValueError(f"incomplete or unmatched times in job {job}")
    return mode, int(h), int(offset), result


def integrate(data):
    work = [0.]
    for left, right in zip(data, data[1:]):
        work.append(work[-1]+(right[0]-left[0])*(left[3]+right[3])/2)
    return work


def thin(data, cadence):
    # Always retain off-grid samples and all crossing/bracketing times,
    # even when a face crossing coincides with a dyadic output time.
    marked = set()
    for t, crossing, _, _ in data:
        if crossing:
            marked.update((t-1/128, t, t+1/128))
    def keep(t):
        i = cadence*t
        return t == data[-1][0] or t in marked or not i.is_integer() or i % 2 == 0
    return [r for r in data if keep(r[0])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reference", nargs="+", type=int, required=True)
    p.add_argument("--check-reference", nargs="+", type=int)
    p.add_argument("--series", nargs="+", type=int, required=True)
    p.add_argument("--pair", nargs=2, type=int, action="append", default=[])
    p.add_argument("--output", type=Path)
    p.add_argument("--cadence", type=int, default=64)
    p.add_argument("--stop", type=float, default=3.)
    args = p.parse_args()
    ref = read_reference(args.root, args.reference)
    if args.check_reference:
        check = read_reference(args.root, args.check_reference)
        print("refcheck", len(check), max(math.dist(f, ref[t][0]) for t,(f,_) in check.items()))
    data = {}
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    print("job mode hdiv offset n ncross peakForce tPeak crossingForce Wfinal maxAbsW coarseMinusFineW")
    for job in args.series:
        mode, h, offset, series = read_series(args.root, job, ref, args.stop)
        data[job] = series
        work = integrate(series)
        norms = [math.hypot(*r[2]) for r in series]
        cross = [(t, f) for (t, c, _, _), f in zip(series, norms) if c]
        peak = max(norms)
        delta = integrate(thin(series, args.cadence))[-1] - work[-1]
        print(job, mode, h, offset, len(series), len(cross), f"{peak:.8g}",
              series[norms.index(peak)][0], f"{max(x[1] for x in cross):.8g}",
              f"{work[-1]:.8g}", f"{max(map(abs, work)):.8g}", f"{delta:.8g}")
        if args.output:
            with (args.output / f"{job}.tsv").open("w") as f:
                print("t\tcrossing\tdFx\tdFy\tdFz\tforce_norm\twork", file=f)
                for (t,c,err,_), n, w in zip(series, norms, work):
                    print(t, int(c), *err, n, w, sep="\t", file=f)
    for a,b in args.pair:
        left, right = data[a], data[b]
        diff = [math.dist(x[2], y[2]) for x,y in zip(left,right)]
        print("pair", a, b, "peak", max(diff), "crossing",
              max(d for d,r in zip(diff,left) if r[1]),
              "Wfinal", integrate(right)[-1]-integrate(left)[-1])


if __name__ == "__main__":
    main()
