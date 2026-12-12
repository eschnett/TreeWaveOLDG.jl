"""Compare short, fully coupled binaries with a uniform-degree spatial reference."""
import argparse
import csv
import math
from pathlib import Path


def joined_rows(root, jobs):
    rows = []
    config = None
    for i, job in enumerate(jobs):
        with (root / str(job) / "rows.tsv").open() as stream:
            part = list(csv.reader(stream, delimiter="\t"))
        current, = [r for r in part if r and r[0] == "config"]
        # A restart can span the introduction of explicit taper parameters.
        if len(current) == 13:
            width = "3.0" if current[1] == "local" else "0.0"
            current = current + [width, "2.75", "3.75", "6"]
        if config is None:
            config = current
            rows.append(config)
        if config != current:
            raise ValueError(f"segment parameters differ in {job}")
        first = next(r for r in part if r and r[0] == "coupled")
        if i:
            previous = next(r for r in reversed(rows) if r[0] == "coupled")
            if (len(first) != len(previous) or first[1] != previous[1] or
                    not all(math.isclose(float(x), float(y), abs_tol=1e-12, rel_tol=1e-12)
                            for x, y in zip(first[1:], previous[1:]))):
                raise ValueError(f"restart does not match the preceding endpoint at {job}")
        rows.extend(r for r in part if r and r[0] != "config" and not
                    (i and r[0] in ("derivative", "coupled") and r[1] == first[1]))
    return rows


def read_run(root, job, segments=None):
    rows = joined_rows(root, segments or [job])
    config, = [r for r in rows if r and r[0] == "config"]
    mode, h, offset = config[1], int(config[2]), int(config[3])
    samples = []
    fd = {}
    for r in rows:
        if r[0] == "derivative":
            fd[float(r[1]), float(r[2])] = float(r[3])
        if r[0] != "coupled":
            continue
        t, phase, d, mech, energy, power, res, jres, it, *body = map(float, r[1:])
        if len(body) != 18 or not all(map(math.isfinite, map(float,r[1:]))):
            raise ValueError(f"invalid coupled sample in {job}")
        f, z, v = (body[:3], body[3:6]), (body[6:9],body[9:12]), (body[12:15],body[15:18])
        # All physical masses are one. Recover the shared Newtonian G
        # from the recorded initial mechanical energy and velocities.
        if not samples:
            G = d*(sum(1/math.sqrt(1-sum(x*x for x in vel))-1 for vel in v)-mech)
        total = []
        for k in (0,1):
            ext = [G*(b-a)/d**3 for a,b in zip(z[k],z[1-k])]
            longitudinal = sum(a*b for a,b in zip(v[k],ext))
            total.append(tuple(s+e-vi*longitudinal for s,e,vi in zip(f[k],ext,v[k])))
        samples.append(dict(t=t, phase=phase, d=d, mech=mech, energy=energy, power=power,
                            res=res, jres=jres, it=it, force=f, total=total,
                            y=body[7], vy=body[13]))
    if [r["t"] for r in samples] != [i/64 for i in range(65)]:
        raise ValueError(f"incomplete time grid for {job}")
    expected = {(t, step) for t in (.375, .5, .75, 1.) for step in (1e-4, 5e-5, 2.5e-5)}
    if set(fd) != expected or not all(map(math.isfinite, fd.values())):
        raise ValueError(f"incomplete directional-derivative checks for {job}")
    width, inner, outer, smooth = map(float, config[13:])
    metadata = dict(box=float(config[7]), halfwidth=width, taper_start=inner,
                    taper_end=outer, continuity=int(smooth), dt=float(config[5]))
    return (mode,h,offset), samples, fd, float(config[9]), metadata


def simpson(samples, stride=1):
    p = [s["power"] for s in samples[::stride]]
    assert len(p) % 2 == 1
    return stride/(3*64)*(p[0]+p[-1]+4*sum(p[1:-1:2])+2*sum(p[2:-1:2]))


def crossing(samples, plane):
    # Cubic Hermite interpolation of the two measured adjacent positions and
    # velocities locates the control's transverse crossing of the central face.
    for s, u in zip(samples,samples[1:]):
        if s["y"] <= plane <= u["y"]:
            dt = u["t"]-s["t"]
            lo, hi = 0., 1.
            for _ in range(50):
                a = (lo+hi)/2
                y = ((1+2*a)*(1-a)**2*s["y"] + a*(1-a)**2*dt*s["vy"] +
                     a*a*(3-2*a)*u["y"] - a*a*(1-a)*dt*u["vy"])
                if y < plane:
                    lo = a
                else:
                    hi = a
            return s["t"]+dt*(lo+hi)/2
    raise ValueError("body 1 did not cross the central y face")


def compare(job, loaded, refjob, reference, history_dir=None):
    (mode,h,offset), rows, fd, target, geometry = loaded
    _, other, _, _, ref_geometry = reference
    # The shortened hand-over has ended at the first included sample.
    start = 16
    s, r = rows[start:], other[start:]
    phase = [a["phase"]-b["phase"] for a,b in zip(s,r)]
    dist = [a["d"]-b["d"] for a,b in zip(s,r)]
    force = [max(math.dist(x,y) for x,y in zip(a["force"],b["force"])) for a,b in zip(s,r)]
    total = [max(math.dist(x,y) for x,y in zip(a["total"],b["total"])) for a,b in zip(s,r)]
    nearest = round(64*target)
    # End each prefix on a complete Simpson panel. Integrating the power
    # difference directly also avoids subtracting two accumulated works.
    work = simpson(s)
    prefix_work = [0.]
    for i in range(2, len(s), 2):
        dp = [s[k]["power"] - r[k]["power"] for k in range(i-2, i+1)]
        prefix_work.append(prefix_work[-1] + (dp[0] + 4*dp[1] + dp[2])/(3*64))
    de = s[-1]["mech"]-s[0]["mech"]
    ct = crossing(rows,geometry["box"]/2)
    ref_ct = crossing(other,ref_geometry["box"]/2)
    if history_dir:
        history = history_dir/f"{job}.tsv"
        history.parent.mkdir(parents=True,exist_ok=True)
        with history.open("w") as f:
            w=csv.writer(f,delimiter="\t",lineterminator="\n")
            w.writerow(("t","scalar_force_difference","total_force_difference","phase_difference",
                        "separation_difference","power_difference"))
            for a,b,df,dtot,dp,dd in zip(s,r,force,total,phase,dist):
                w.writerow((a["t"],df,dtot,dp,dd,a["power"]-b["power"]))
    return dict(job=job,mode=mode,hdiv=h,offset=offset,reference=refjob,**geometry,
                force_peak=max(force),force_near_face=force[nearest-start],
                total_force_peak=max(total),total_force_near_face=total[nearest-start],
                total_force_peak_time=s[total.index(max(total))]["t"],
                total_force_rms=math.sqrt(sum(x*x for x in total)/len(total)),
                face_sample_distance=abs(rows[nearest]["y"]-geometry["box"]/2),
                crossing_time=ct,crossing_time_difference=ct-ref_ct,
                phase_peak=max(map(abs,phase)),phase_final=phase[-1],
                separation_peak=max(map(abs,dist)),separation_final=dist[-1],
                scalar_work=work,work_difference=prefix_work[-1],
                work_difference_peak=max(map(abs, prefix_work)),
                mechanical_energy_change=de,balance_defect=de-work,
                work_sampling_change=work-simpson(s,2),
                orbital_energy_change=s[-1]["energy"]-s[0]["energy"],
                orbital_energy_change_difference=(s[-1]["energy"]-s[0]["energy"])-
                                                (r[-1]["energy"]-r[0]["energy"]),
                max_force_residual=s[-1]["res"],max_jerk_residual=s[-1]["jres"],
                max_iterations=int(s[-1]["it"]),
                fd_jerk_residual=max(v for (t,eps),v in fd.items() if eps==2.5e-5))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--runs",nargs="+",required=True)
    parser.add_argument("--references",nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--history-dir",type=Path)
    parser.add_argument("--pair",nargs=2,action="append",default=[],
                        help="also report force, phase and work differences of a selected pair")
    parser.add_argument("--segments",nargs="+",action="append",default=[],
                        help="successive jobs of one run, identified by its first job")
    args=parser.parse_args()
    for job in args.runs + args.references + [j for group in args.pair + args.segments for j in group]:
        if Path(job).is_absolute() or ".." in Path(job).parts:
            parser.error("use job directories relative to the input root")
    segments={jobs[0]:jobs for jobs in args.segments}
    jobs = set(args.runs+args.references).union(j for pair in args.pair for j in pair)
    data={j:read_run(args.root,j,segments.get(j)) for j in jobs}
    refs={data[j][0][2]:j for j in args.references}
    if len(refs)!=len(args.references):
        raise ValueError("one reference job is needed per mesh offset")
    result=[]
    for j in args.runs:
        ref=refs[data[j][0][2]]
        result.append(compare(j,data[j],ref,data[ref],args.history_dir))
    with args.output.open("w") as f:
        w=csv.DictWriter(f,fieldnames=result[0],delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    for a,b in args.pair:
        diff=compare(a,data[a],b,data[b])
        print("pair",a,b,*(f"{k}={diff[k]:.6g}" for k in
              ("total_force_peak","phase_peak","phase_final","separation_peak","work_difference")))
    for row in result:
        print(row["job"],row["mode"],row["hdiv"],row["offset"],
              *(f"{row[k]:.5g}" for k in ("force_peak","force_near_face","phase_final",
                "separation_final","work_difference","balance_defect","fd_jerk_residual")))


if __name__ == "__main__":
    main()
