"""Compare matched crossing runs, prescribed binaries, and the frozen force readout."""
import argparse
import math
from collections import defaultdict
from itertools import chain

from compare_instantaneous_controls import read_runs

TIMES = {i / 32 for i in range(17)}


def read_lines(filename):
    with open(filename, encoding="utf-8") as rows:
        yield from rows


def subtract(a, b):
    return tuple(x - y for x, y in zip(a, b))


def force_differences(filename, reference=None):
    runs, _ = read_runs([filename])
    key, = {(a, h) for a, h, _ in runs}
    exact = runs.get((*key, "exact"), reference)
    instant = runs[key + ("instant",)]
    if exact is None or set(exact) != TIMES or set(instant) != TIMES:
        raise ValueError(f"Incomplete force histories in {filename}")
    return key, {t: subtract(instant[t], exact[t]) for t in TIMES}, exact


def crossing(new, baseline):
    base_key, original, reference = force_differences(baseline)
    key, diff, exact = force_differences(new, reference)
    if key != base_key:
        raise ValueError("Resolution or trajectory mismatch")
    peak = max(math.hypot(*v) for v in diff.values())
    change = max(math.dist(diff[t], original[t]) for t in TIMES)
    ref_change = max(math.dist(exact[t], reference[t]) for t in TIMES)
    print(f"h=1/{key[1]} peak={peak:.8e} crossing={math.hypot(*diff[.25]):.8e} "
          f"max_change_in_split_difference={change:.8e} max_change_in_reference={ref_change:.8e}")


def frozen_rows(filename):
    for line in read_lines(filename):
        fields = line.split()
        if not fields or not (fields[0] == "frozen" or fields[0].startswith("phase-")):
            continue
        parts = tuple(map(float, fields[5:]))
        if len(parts) != 6 or not all(map(math.isfinite, parts)):
            raise ValueError(f"Invalid force components in {filename}")
        field, momentum = parts[:3], parts[3:]
        total = tuple(a + b for a, b in zip(field, momentum))
        yield fields[0], int(fields[1]), int(fields[3]), float(fields[4]), field, momentum, total


def frozen(file, evolved):
    rows = defaultdict(dict)
    for kind, h, order, t, field, momentum, total in frozen_rows(file):
        if kind == "frozen":
            rows[h, order][t] = field, momentum, total
    differences = {}
    for filename in evolved:
        (amplitude, h), diff, _ = force_differences(filename)
        if amplitude != .08:
            raise ValueError("Frozen test uses the two-frequency trajectory")
        differences[h] = diff
    for h in sorted({h for h, _ in rows}):
        lo, hi = rows[h, 2], rows[h, 3]
        if set(lo) != TIMES or set(hi) != TIMES:
            raise ValueError(f"Incomplete frozen samples at 1/{h}")
        peaks = [max(math.hypot(*sample[i]) for sample in hi.values()) for i in range(3)]
        increment = max(math.dist(lo[t][2], hi[t][2]) for t in TIMES)
        print(f"h=1/{h} frozen_max={peaks[2]:.8e} field_part={peaks[0]:.8e} "
              f"momentum_part={peaks[1]:.8e} order3_increment={increment:.8e}")
        if h in differences:
            error = {t: math.dist(differences[h][t], hi[t][2]) for t in TIMES}
            print(f"  evolution_difference max={max(error.values()):.8e} "
                  f"initial={error[0.]:.8e} crossing={error[.25]:.8e}")


def phase(file):
    rows = defaultdict(dict)
    for kind, h, order, t, _, _, total in frozen_rows(file):
        if kind.startswith("phase-") and t == .25:
            rows[kind, h][order] = total
    for (kind, h), values in sorted(rows.items()):
        print(f"{kind} h=1/{h} order2={math.hypot(*values[2]):.8e} "
              f"order3_increment={math.dist(values[3], values[2]):.8e}")


def binary(file, projected=None):
    data = defaultdict(dict)
    widths = set()
    files = [file, projected] if projected else [file]
    for line in chain.from_iterable(map(read_lines, files)):
        fields = line.split()
        if fields and fields[0] == "binary_force":
            _, h, scheme, time, body, distance, jerk, *force = fields
            widths.add(int(h))
            key = float(time), int(body)
            if key == (.25, 1) and abs(float(distance)) > 2e-13:
                raise ValueError("Body 1 missed the face at the crossing")
            values = float(jerk), tuple(map(float, force))
            if len(force) != 3 or not all(map(math.isfinite, (values[0], *values[1]))):
                raise ValueError("Invalid binary measurement")
            data[scheme][key] = values
    h, = widths
    required = {(t, body) for t in TIMES for body in (1, 2)}
    schemes = ["baseline", "relative"]
    if projected:
        schemes += ["baseline-projected", "relative-projected"]
    for scheme in schemes:
        if set(data[scheme]) != required or set(data["exact"]) != required:
            raise ValueError(f"Incomplete {scheme} or exact-split binary")
        delta = {k: math.dist(data[scheme][k][1], data["exact"][k][1]) for k in required}
        rms = math.sqrt(sum(v*v for v in delta.values()) / len(delta))
        print(f"h=1/{h} {scheme} peak={max(delta.values()):.8e} rms={rms:.8e} "
              f"body1_crossing={delta[.25, 1]:.8e} "
              f"max_jerk_gap={max(v[0] for v in data[scheme].values()):.8e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    compare = commands.add_parser("crossing")
    compare.add_argument("new")
    compare.add_argument("baseline")
    readout = commands.add_parser("frozen")
    readout.add_argument("file")
    readout.add_argument("evolved", nargs="*")
    commands.add_parser("phase").add_argument("file")
    pair = commands.add_parser("binary")
    pair.add_argument("file")
    pair.add_argument("--projected")
    args = vars(parser.parse_args())
    handlers = {"crossing": crossing, "frozen": frozen, "phase": phase, "binary": binary}
    handlers[args.pop("mode")](**args)
