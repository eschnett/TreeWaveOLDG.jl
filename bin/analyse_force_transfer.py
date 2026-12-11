"""Summarize the prescribed force controls across face offsets on the cluster."""
import argparse
import math
from pathlib import Path


def load_series(directory, job):
    rows = (directory / str(job) / "rows.tsv").read_text().splitlines()
    data = [r.split("\t") for r in rows if r.startswith(("translation\t", "transfer\t", "retarded\t", "exactjet\t"))]
    if len(data) != 17:
        raise ValueError(f"job {job} has {len(data)} samples")
    time_column = {"transfer": 6, "translation": 5, "retarded": 4, "exactjet": 5}
    times = [float(r[time_column[r[0]]]) for r in data]
    if times != [i / 128 for i in range(17)]:
        raise ValueError(f"job {job} has an unexpected time grid")
    return data


def curved_summary(directory, reference_job, archived, changed, degree_five, exact_only=()):
    def read(job, prefix):
        lines = (directory / str(job) / "rows.tsv").read_text().splitlines()
        return [r.split("\t") for r in lines if r.startswith(prefix + "\t")]

    ref = read(reference_job, "curvedref")
    times = [i/32 for i in range(17)]
    if [float(r[4]) for r in ref] != times:
        raise ValueError("incomplete curved reference")
    print("curved_hdiv\tvariant\tmax_norm\tcrossing\twork")
    def compare(data, start, time_col, h, tag):
        if [float(r[time_col]) for r in data] != times:
            raise ValueError("curved force time grid differs")
        errors = [tuple(float(a)-float(b) for a, b in zip(r[start:start+3], s[5:8]))
                  for r, s in zip(data, ref)]
        norms = [math.hypot(*e) for e in errors]
        power = [sum(float(v)*f for v, f in zip(s[11:14], e)) for s, e in zip(ref, errors)]
        work = sum((a+b)/64 for a, b in zip(power, power[1:]))
        print(h, tag, f"{max(norms):.7e}", f"{norms[8]:.7e}", f"{work:.7e}", sep="\t")
    for job in list(archived) + list(exact_only):
        allrows = read(job, "force")
        for name in (("exact",) if job in exact_only else ("exact", "instant")):
            rows = [r for r in allrows if r[3] == name]
            if rows:
                compare(rows, 6, 4, rows[0][2], name)
    for job in changed + degree_five:
        rows = read(job, "curved")
        if job in degree_five:
            compare(rows, 7, 6, rows[0][1], "P5")
        else:
            compare(rows, 7, 6, rows[0][1], "first")
            compare(rows, 10, 6, rows[0][1], "both")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--translation", nargs="+", type=int, required=True)
    parser.add_argument("--transfer", nargs="+", type=int, required=True)
    parser.add_argument("--ref", type=int, required=True)
    parser.add_argument("--degree-five", nargs="*", type=int, default=[])
    parser.add_argument("--exact-jet", nargs="*", type=int, default=[])
    parser.add_argument("--timestep-pair", nargs=2, action="append", type=int, default=[])
    parser.add_argument("--initial", nargs="*", type=int, default=[])
    parser.add_argument("--curved-ref", type=int)
    parser.add_argument("--curved-exact-only", nargs="*", type=int, default=[])
    parser.add_argument("--curved-archive", nargs="*", type=int, default=[])
    parser.add_argument("--curved-transfer", nargs="*", type=int, default=[])
    parser.add_argument("--curved-degree-five", nargs="*", type=int, default=[])
    args = parser.parse_args()
    ref = load_series(args.directory, args.ref)
    # Reference column 6 is the full retarded force, 7 its gradient check
    # and 8 the boosted contribution removed by the numerical force.
    exact = [float(r[6]) - float(r[8]) for r in ref]
    speed = [float(r[5]) for r in ref]
    groups = {}
    original = {}

    def record(key, vectors, velocities):
        peak = max(math.hypot(*v) for v in vectors)
        cross = math.hypot(*vectors[8])
        power = [sum(x * y for x, y in zip(v, u)) for v, u in zip(vectors, velocities)]
        work = sum((a + b) / 256 for a, b in zip(power, power[1:]))
        phase_rows = groups.setdefault(key, [])
        phase_rows.append((peak, cross, work))

    for job in args.translation:
        data = load_series(args.directory, job)
        h = int(data[0][1])
        original[("uniform", h, *data[0][2:4])] = [list(map(float, r[15:18])) for r in data]
        for k, tag in enumerate(("frozen", "eq1", "eq2", "baseline")):
            vectors = [tuple(map(float, r[6+3*k:9+3*k])) for r in data]
            record(("uniform", h, tag), vectors, [(.12, .16, 0.)]*17)
        defect = max(float(r[-1]) for r in data)
        print("closure", job, f"{defect:.5e}", sep="\t")

    for job in args.transfer:
        data = load_series(args.directory, job)
        h, accelerated, changed = int(data[0][1]), data[0][4] == "true", data[0][5] == "true"
        name = "accelerated" if accelerated else "uniform"
        if accelerated and not changed:
            original[(name, h, *data[0][2:4])] = [list(map(float, r[7:10])) for r in data]
        velocities = [(0., v, 0.) for v in speed] if accelerated else [(.12, .16, 0.)]*17
        for k, tag in enumerate(("first", "both") if changed else ("baseline", "moments")):
            vectors = [tuple(map(float, r[7+3*k:10+3*k])) for r in data]
            if accelerated:
                vectors = [(x, y-f, z) for (x, y, z), f in zip(vectors, exact)]
            record((name, h, tag), vectors, velocities)

    for job in args.degree_five + args.exact_jet:
        data = load_series(args.directory, job)
        h = int(data[0][1])
        if job in args.exact_jet:
            start, tag = 6, "exact-jet"
        else:
            start, tag = 7, "P5"
        vectors = [(float(r[start]), float(r[start+1])-f, float(r[start+2]))
                   for r, f in zip(data, exact)]
        record(("accelerated", h, tag), vectors, [(0., v, 0.) for v in speed])

    for job, finer in args.timestep_pair:
        a, b = (load_series(args.directory, j) for j in (job, finer))
        if a[0][1:6] != b[0][1:6]:
            raise ValueError("timestep comparison requires identical studies")
        for i in (7, 10):
            gap = max(math.dist(list(map(float, x[i:i+3])), list(map(float, y[i:i+3])))
                      for x, y in zip(a, b))
            print("half-step", job, finer, "original-readout" if i == 7 else "adjusted-readout",
                  f"{gap:.5e}", sep="\t")

    for job in args.initial:
        lines = (args.directory / str(job) / "rows.tsv").read_text().splitlines()
        d = [r.split("\t") for r in lines if r.startswith("initial_moments\t")]
        if len(d) != 17:
            raise ValueError(f"incomplete constrained-data control {job}")
        h, curved, accelerated = int(d[0][1]), d[0][4] == "true", d[0][5] == "true"
        times = [float(r[7]) for r in d]
        corr = [list(map(float, r[8:11])) for r in d]
        if curved:
            if times != [i/32 for i in range(17)]:
                raise ValueError("curved initial-data time grid differs")
            rr = (args.directory / str(args.curved_ref) / "rows.tsv").read_text().splitlines()
            refrows = [r.split() for r in rr if r.startswith("curvedref")]
            archived = []
            for j in args.curved_archive:
                rr = (args.directory / str(j) / "rows.tsv").read_text().splitlines()
                archived += [r.split() for r in rr if r.startswith("force") and
                             r.split()[2:4] == [str(h), "instant"]]
            if len(archived) != 17:
                raise ValueError("curved initial-data comparison needs one projected series per width")
            errors = [[float(a)+b-float(c) for a,b,c in zip(r[6:9], k, s[5:8])]
                      for r, k, s in zip(archived, corr, refrows)]
            powers = [sum(x*float(y) for x,y in zip(e,r[11:14])) for e,r in zip(errors,refrows)]
            print("curved-initial", h, *[f"{v:.7e}" for v in
                  (math.hypot(*errors[0]), max(math.hypot(*e) for e in errors),
                   math.hypot(*errors[8]), sum((a+b)/64 for a,b in zip(powers,powers[1:])))], sep="\t")
        else:
            if times != [i/128 for i in range(17)]:
                raise ValueError("initial-data time grid differs")
            name = "accelerated" if accelerated else "uniform"
            base = original[(name, h, *d[0][2:4])]
            errors = [[a+b for a,b in zip(f,c)] for f,c in zip(base,corr)]
            if accelerated:
                for e, f in zip(errors,exact):
                    e[1] -= f
            velocities = [(0., v, 0.) for v in speed] if accelerated else [(.12, .16, 0.)]*17
            record((name, h, "initial-moments"), errors, velocities)
            print("initial-force", job, f"{math.hypot(*errors[0]):.6e}", sep="\t")

    print("motion\thdiv\tvariant\tnphase\tmax_norm\tmax_crossing\tmin_work\tmax_work")
    for key, values in sorted(groups.items()):
        peaks, crosses, works = zip(*values)
        summary = max(peaks), max(crosses), min(works), max(works)
        print(*key, len(peaks), *[f"{x:.7e}" for x in summary], sep="\t")

    if args.curved_ref:
        curved_summary(args.directory, args.curved_ref, args.curved_archive,
                       args.curved_transfer, args.curved_degree_five, args.curved_exact_only)


if __name__ == "__main__":
    main()
