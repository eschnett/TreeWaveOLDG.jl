"""Format two complete bin/orbits.jl reports at their reported precision."""
import argparse
import math
import re
from pathlib import Path


def checked(row):
    for value in row:
        if value != "-" and not math.isfinite(float(value)):
            raise ValueError(f"Invalid measurement {value}")
    return tuple("—" if value == "-" else value for value in row)


def read_report(path):
    periods, eccentricity, phase = {}, {}, {}
    h = None
    for line in path.read_text().splitlines():
        row = line.split()
        if m := re.match(r"hdiv = (\d+): \d+ rows to t = ([^,]+),", line):
            h = int(m[1])
            if float(m[2]) != 96.5:
                raise ValueError(f"Incomplete d/{h} run in {path}")
        elif line.startswith("phase convergence,"):
            h = None
        elif row and row[0] == "eccentricity":
            eccentricity[h], = checked([row[1].rstrip(";")])
        elif row and row[0].isdigit():
            n = int(row[0])
            if h is None:
                if len(row) != 4 or n in phase:
                    raise ValueError(f"Unexpected phase row in {path}: {line}")
                phase[n] = checked(row[1:3])
            else:
                if len(row) != 10 or (h,n) in periods:
                    raise ValueError(f"Unexpected orbit row in {path}: {line}")
                periods[h,n] = checked(row[3:])
    expected = {(h,n) for h in (4,6,8) for n in range(1,6)}
    if set(periods) != expected or set(eccentricity) != {4,6,8} or set(phase) != set(range(1,6)):
        raise ValueError(f"Missing resolutions or periods in {path}")
    for (h,n),values in periods.items():
        if any((value == "—") != (n == 5) for value in values[3:]):
            raise ValueError(f"Unexpected flux coverage at d/{h}, period {n} in {path}")
    return periods,eccentricity,phase


def table(heading, columns, rows):
    print(f"**{heading}**\n")
    print("| " + " | ".join(columns) + " |")
    print("|" + "---:|"*len(columns))
    for row in rows:
        print("| " + " | ".join(map(str,row)) + " |")
    print()


def compare_phase(path):
    values = {}
    for line in path.read_text().splitlines():
        if line.startswith("reference\t"):
            continue
        reference,h,n,peak,endpoint = line.split()
        key = reference,int(h),int(n)
        if key in values:
            raise ValueError(f"Duplicate phase comparison {key}")
        values[key],_ = checked((peak,endpoint))
    expected = {("full",h,n) for h in (4,6,8) for n in range(1,6)}
    matched = {("matched-past",8,n) for n in (1,2)}
    if set(values) != expected | matched:
        raise ValueError(f"Unexpected reference coverage in {path}")
    print("The $d/4$ and $d/6$ references use the same initial past. At $d/8$ "
          "the complete historical reference uses the earlier past, and the "
          "matched-past reference covers the first two periods.\n")
    table("Maximum absolute old-to-new phase difference in radians",
          ["Period","Matched $d/4$","Matched $d/6$","Historical $d/8$","Matched $d/8$"],
          ([n,*(values["full",h,n] for h in (4,6,8)),values.get(("matched-past",8,n),"—")]
           for n in range(1,6)))


def format_report(old,new,phase_file):
    widths, ns = (4,6,8), range(1,6)
    op,oe,oph = read_report(old)
    np,ne,nph = read_report(new)
    table("Mean separation rate per radial period",
          ["Period",*(f"{name} $d/{h}$" for h in widths for name in ("M7","Instantaneous"))],
          ([n,*(data[h,n][0] for h in widths for data in (op,np))] for n in ns))
    table("Mean rate divided by the circular-orbit prediction, less one",
          ["Period",*(f"M7 → instantaneous at $d/{h}$" for h in widths)],
          ([n,*(f"{op[h,n][2]} → {np[h,n][2]}" for h in widths)] for n in ns))
    table("Fitted eccentricity",["Resolution","M7","Instantaneous"],
          ([f"$d/{h}$",oe[h],ne[h]] for h in widths))
    table("Maximum interresolution phase difference in radians",
          ["Period","M7 $d/4,d/6$","Instantaneous $d/4,d/6$","M7 $d/6,d/8$","Instantaneous $d/6,d/8$"],
          ([n,oph[n][0],nph[n][0],oph[n][1],nph[n][1]] for n in ns))
    if phase_file:
        compare_phase(phase_file)
    print("Each flux cell gives the published M7 value followed by the instantaneous value. "
          "The emission window is shifted by the extraction radius.\n")
    table("Retarded flux divided by the orbital energy loss, less one",
          ["Period","Resolution","$R=4$","$R=6$","$R=8$","$R=12$"],
          ([n,f"$d/{h}$", *(f"{op[h,n][i]} → {np[h,n][i]}" for i in range(3,7))]
           for n in ns for h in widths if op[h,n][3:] != ("—",)*4 or np[h,n][3:] != ("—",)*4))
    print("All fifth-period retarded extraction intervals extend past $t=96.5$.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("published",type=Path)
    parser.add_argument("instantaneous",type=Path)
    parser.add_argument("--phase",type=Path,help="compare_m7_phase.jl output including its matched d/8 reference")
    args = parser.parse_args()
    format_report(args.published,args.instantaneous,args.phase)
