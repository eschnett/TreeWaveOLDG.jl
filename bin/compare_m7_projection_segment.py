"""Compare a pair of released M7 segments and verify the baseline against production."""
import argparse
import math
from collections import defaultdict


def load(filename):
    runs = defaultdict(dict)
    widths = set()
    with open(filename) as file:
        for line in file:
            parts = line.split()
            if not parts or parts[0] != "segment":
                continue
            _, width, scheme, step, time, body, d, phase, *values = parts
            widths.add(int(width))
            x = tuple(map(float,values))
            if len(x) != 15 or not all(map(math.isfinite, (float(d),float(phase),*x))):
                raise ValueError(f"Invalid observation at {time}")
            key = int(step),int(body)
            if key in runs[scheme]:
                raise ValueError(f"Repeated {scheme} sample at {time}")
            runs[scheme][key] = dict(time=float(time),d=float(d),phase=float(phase),
                                     z=x[:3],v=x[3:6],a=x[6:9],j=x[9:12],f=x[12:])
    h, = widths
    if set(runs) != {"baseline","projected"}:
        raise ValueError("Expected both treatments")
    steps = sorted({step for step,k in runs["baseline"]})
    if steps != list(range(steps[0],steps[0]+12*h+1)):
        raise ValueError("Incomplete released segment")
    required = {(step,k) for step in steps for k in (1,2)}
    if any(set(data) != required for data in runs.values()):
        raise ValueError("Mismatched body or step coverage")
    return h, steps, runs["baseline"], runs["projected"]


def compare(filename, production):
    h,steps,base,proj = load(filename)
    prod_samples = {}
    for b in base.values():
        prod_samples[b["time"],"d"] = b["d"]
        prod_samples[b["time"],"phase"] = b["phase"]
    for (_,k), b in base.items():
        for name in ("z","v"):
            for axis,x in zip("xyz",b[name]):
                prod_samples[b["time"],f"{name}{k}{axis}"] = x
    original = {}
    quantities = {key for t,key in prod_samples}
    with open(production) as file:
        for line in file:
            p = line.split()
            if len(p) == 9 and p[1] == "binary-instantaneous" and p[7] in quantities:
                key = float(p[6]),p[7]
                if key in prod_samples:
                    original[key] = float(p[8])
    if set(original) != set(prod_samples):
        raise ValueError("Missing production samples")
    production_diff = max(abs(original[k]-x) for k,x in prod_samples.items())
    print(f"hdiv={h} baseline_max_abs_vs_production={production_diff:.10e}")
    peaks = {q:0. for q in ("d","phase","z","v","a","j","f")}
    work = 0.
    for step in steps:
        for k in (1,2):
            key = step,k
            b,p = base[key],proj[key]
            if b["time"] != p["time"]:
                raise ValueError("Time mismatch")
            for q in peaks:
                delta = abs(p[q]-b[q]) if q in ("d","phase") else math.dist(p[q],b[q])
                peaks[q] = max(peaks[q],delta)
            if step == steps[0]:
                print(f"  body={k} initial_dF={math.dist(b['f'],p['f']):.10e} "
                      f"initial_da={math.dist(b['a'],p['a']):.10e} initial_dj={math.dist(b['j'],p['j']):.10e}")
            else:
                prev = base[step-1,k]
                for i in (0,1):
                    if math.floor(h*b["z"][i]) != math.floor(h*prev["z"][i]):
                        crossing_peak = max(math.dist(proj[idx]["f"],base[idx]["f"])
                                            for idx in ((step-1,k),key))
                        print(f"  crossing body={k} axis={'xy'[i]} t={prev['time']:.8f}..{b['time']:.8f} "
                              f"bracketing_dF={crossing_peak:.10e}")
            weight = .5 if step in (steps[0],steps[-1]) else 1.
            work += weight*sum(vp*fp-vb*fb for vp,fp,vb,fb in zip(p["v"],p["f"],b["v"],b["f"]))
    dt = base[steps[1],1]["time"]-base[steps[0],1]["time"]
    print("  " + " ".join(f"max_{q}={val:.10e}" for q,val in peaks.items()))
    print(f"  delta_integrated_vF={work*dt:.10e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows")
    parser.add_argument("production")
    args = parser.parse_args()
    compare(args.rows,args.production)
