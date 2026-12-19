"""Summarize matched exact-split and instantaneous prescribed-motion rows."""

import argparse
import math
from collections import defaultdict


def read_runs(files):
    forces, fields = defaultdict(dict), defaultdict(dict)
    for filename in files:
        with open(filename, encoding="utf-8") as rows:
            for line in rows:
                record = line.rstrip().split("\t")
                if record[0] not in ("force", "field"):
                    continue
                kind, amplitude, resolution, method, time, *values = record
                trajectory = amplitude if amplitude == "uniform" else float(amplitude)
                key = trajectory, int(resolution), method
                t = float(time)
                if kind == "force":
                    distance, *force = map(float, values)
                    if len(force) != 3 or not all(map(math.isfinite, force)):
                        raise ValueError(f"Invalid force at t={t} in {filename}")
                    if t == 0.25 and abs(distance) > 2e-13:
                        raise ValueError(f"{filename} missed the prescribed face crossing")
                    forces[key][t] = force
                else:
                    probe, variable, value, reference = values
                    sample = float(value), float(reference)
                    if not all(map(math.isfinite, sample)):
                        raise ValueError(f"Invalid field at t={t} in {filename}")
                    fields[key][t, int(probe), int(variable)] = sample
    return forces, fields


def compare(files):
    forces, fields = read_runs(files)
    times = {i / 32 for i in range(17)}
    field_samples = {(t, point, var) for t in times for point in (1, 2) for var in (1, 2)}
    controls = {(a, h) for a, h, _ in forces}
    for amplitude, h in sorted(controls, key=lambda key: (str(key[0]), key[1])):
        exact, instant = (amplitude, h, "exact"), (amplitude, h, "instant")
        if any(set(forces[k]) != times or set(fields[k]) != field_samples for k in (instant, exact)):
            raise ValueError(f"Incomplete run at amplitude {amplitude}, hdiv {h}")
        delta = {t: math.dist(forces[instant][t], forces[exact][t]) for t in times}
        label = "uniform" if amplitude == "uniform" else f"amplitude={amplitude:g}"
        print(f"{label} hdiv={h} max_force_split={max(delta.values()):.9e} "
              f"crossing_force_split={delta[0.25]:.9e} peak_time={max(delta, key=delta.get):g}")
        for var in (1, 2):
            where = [key for key in field_samples if key[2] == var]
            split = max(abs(fields[instant][k][0] - fields[exact][k][0]) for k in where)
            ret = max(abs(fields[instant][k][0] - fields[instant][k][1]) for k in where)
            refname = "boosted" if amplitude == "uniform" else "retarded"
            print(f"  var={var} max_field_split={split:.9e} max_field_{refname}={ret:.9e}")
        for k in (exact, instant):
            if amplitude == "uniform":
                errors = {t: math.hypot(*v) for t,v in forces[k].items()}
                print(f"  {k[2]} max_absolute_force={max(errors.values()):.9e} "
                      f"crossing_absolute_force={errors[.25]:.9e}")
            coarse = (amplitude, h // 2, k[2])
            if coarse in forces:
                difference = {t: math.dist(forces[k][t], forces[coarse][t]) for t in times}
                print(f"  {k[2]} max_force_refinement={max(difference.values()):.9e} "
                      f"crossing_force_refinement={difference[0.25]:.9e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", nargs="+", help="complete validation TSV files")
    compare(parser.parse_args().rows)
