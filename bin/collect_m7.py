"""Join the orbit observables and flux across completed M7 checkpoint segments."""

import argparse
import math
from pathlib import Path

QUANTITIES = ("d", "ddot", "phase", "omega", "energy")
CONSTANTS = ("G", "q2", "Omega_r", "onset", "dt", "steps")


def collect(run, output, legacy_circle_energy=False):
    constants, rows, flux = {}, {}, {}
    header = None
    motion = None
    for log in sorted(run.glob("[0-9]*-*/output.log")):
        values, start = {}, None
        metadata = {}
        for line in log.open(encoding="utf-8", errors="replace"):
            fields = line.rstrip().split("\t")
            if len(fields) != 9 or fields[1] not in ("binary", "binary-instantaneous",
                    "binary-instantaneous-relative", "binary-instantaneous-projected",
                    "binary-instantaneous-relative-projected"):
                continue
            if motion is not None and motion != fields[1]:
                raise ValueError(f"Motion scheme changed at {log}")
            motion = fields[1]
            t, key, value = float(fields[6]), fields[7], float(fields[8])
            if key in CONSTANTS + QUANTITIES and not (math.isfinite(value) and math.isfinite(t)):
                raise ValueError(f"Nonfinite {key} at {t} in {log}")
            if key in CONSTANTS:
                if key in constants and constants[key] != value:
                    raise ValueError(f"{key} changed between segments at {log}")
                constants[key] = value
            elif key == "resumed_step":
                start = t
            elif key in QUANTITIES:
                values.setdefault(t, {})[key] = value
                metadata[t] = fields[:6]
        if not values:
            raise ValueError(f"Missing orbit rows in {log}")
        if rows:
            if start is None or start not in rows:
                raise ValueError(f"Missing restart time {start} in preceding rows at {log}")
            rows = {t: pair for t, pair in rows.items() if t <= start}
            flux = {t: line for t, line in flux.items() if t <= start}
        for t, record in values.items():
            if set(record) != set(QUANTITIES):
                raise ValueError(f"Incomplete orbit row at {t} in {log}")
            if legacy_circle_energy:
                # Published processing of the original pre-PR28 Symmetry run.
                d = record["d"]
                speed = d * record["omega"] / 2
                kappa = -constants["q2"] / (4 * math.pi)
                record["energy"] += (33 / 8) * kappa / d * speed**4
            rows[t] = metadata[t], record
        fluxfile, = log.parent.glob("flux-*.tsv")
        with fluxfile.open() as f:
            head = next(f)
            if header is not None and head != header:
                raise ValueError(f"Flux columns changed at {fluxfile}")
            header = head
            for line in f:
                if line.strip():
                    numbers = list(map(float, line.split()))
                    if len(numbers) != len(header.split()) or not all(map(math.isfinite,numbers)):
                        raise ValueError(f"Invalid flux row in {fluxfile}: {line.rstrip()}")
                    flux[numbers[0]] = line
    times = sorted(rows)
    n = int(constants["steps"])
    dt = constants["dt"]
    if len(times) != n + 1 or any(abs(t-i*dt) > 1e-11 for i, t in enumerate(times)):
        raise ValueError(f"Incomplete M7 history in {run}: {len(times)} times for {n} steps")
    if not math.isclose(times[-1], 96.5) or not math.isclose(max(flux), 96.5):
        raise ValueError(f"Missing final M7 sample in {run}")
    stride = max(1, round(0.0625 / dt))
    expected = sorted(set(range(0,n+1,stride)) | {n})
    if len(flux) != len(expected) or any(abs(t-i*dt) > 1e-11 for t,i in zip(sorted(flux),expected)):
        raise ValueError(f"Missing extraction times in {run}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".rows").open("w") as f:
        def emit(meta, t, key, value):
            print(*meta, t, key, value, sep="\t", file=f)
        for key, value in constants.items():
            emit(rows[times[0]][0], 0., key, value)
        for t in times:
            meta, values = rows[t]
            for key, value in values.items():
                emit(meta, t, key, value)
    with output.with_suffix(".flux").open("w") as f:
        f.write(header)
        f.writelines(flux[t] for t in sorted(flux))
    print(f"{run}: {len(times)} times, {len(flux)} flux samples, through {times[-1]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output_prefix", type=Path)
    parser.add_argument("--legacy-circle-energy", action="store_true")
    args = parser.parse_args()
    collect(args.run, args.output_prefix, args.legacy_circle_energy)
