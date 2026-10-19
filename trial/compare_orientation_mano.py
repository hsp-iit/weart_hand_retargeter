#!/usr/bin/env python3
"""Compare WiLoR geometric palm orientation with MANO global root orientation.
Requires scipy, matplotlib, numpy. No hardware access; diagnostic only.
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation


def series(rows, key):
    out=[]
    for r in rows:
        v=r.get(key)
        try:
            a=np.asarray(v,dtype=float)
            if a.shape!=(3,3) or not np.isfinite(a).all():
                out.append(None)
            else:
                out.append(Rotation.from_matrix(a))
        except (TypeError,ValueError):
            out.append(None)
    return out


def analyze(rows, key, start_s, ax):
    t=np.array([float(r.get("timestamp_ms",0))/1000 for r in rows])
    t=t-t[0]
    rots=series(rows,key)
    valid=[i for i,r in enumerate(rots) if r is not None and t[i]>=start_s]
    if len(valid)<10:
        return f"{key}: insufficient data ({len(valid)} matrices)"
    rv=Rotation.from_matrix(np.array([rots[i].as_matrix() for i in valid]))
    # Markley quaternion average to measure static orientation dispersion.
    q=rv.as_quat();q[q@q[0]<0]*=-1
    _,eig=np.linalg.eigh(q.T@q)
    mean=Rotation.from_quat(eig[:,-1]);
    angles=np.rad2deg((mean.inv()*rv).magnitude())
    dt=np.diff(t[valid]);step=np.rad2deg((rv[:-1].inv()*rv[1:]).magnitude())
    ok=(dt>0)&(dt<0.3)
    rate=step[ok]/dt[ok]
    ax.plot(t[valid],angles,label=key,linewidth=1)
    return (f"{key}: N={len(valid)}, dispersion median={np.median(angles):.2f} deg, "
            f"p95={np.percentile(angles,95):.2f} deg; "
            f"step median={np.median(step[ok]):.2f} deg, "
            f"speed p95={np.percentile(rate,95):.1f} deg/s") if np.any(ok) else f"{key}: no valid frame intervals"


def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("jsonl", type=Path)
    pa.add_argument("--after-s",type=float,default=12,help="Skip calibration and initial seconds")
    pa.add_argument("--out",type=Path,default=None)
    a=pa.parse_args()
    rows=[]
    for line in a.jsonl.read_text().splitlines():
        try:
            row=json.loads(line)
            if "timestamp_ms" in row:rows.append(row)
        except ValueError:pass
    if not rows:raise SystemExit("No diagnostic packets with timestamp_ms")
    dest=a.out or a.jsonl.with_name(a.jsonl.stem+"_orientation_comparison.png")
    fig,ax=plt.subplots(figsize=(12,5))
    reports=[]
    for key in ("palm_rotation_raw","palm_rotation_filtered","mano_global_orient_raw"):
        reports.append(analyze(rows,key,a.after_s,ax))
    ax.set(xlabel="Time since first frame [s]",ylabel="Angle from each method's mean [deg]",title="STATIC stability: compare dispersion, not absolute orientation")
    ax.legend();ax.grid(alpha=.3);fig.tight_layout();fig.savefig(dest,dpi=160);plt.close(fig)
    txt=dest.with_suffix(".txt");txt.write_text("\n".join(reports)+"\n")
    print("\n".join(reports));print(f"Saved {dest} and {txt}")

if __name__=="__main__":main()#!/usr/bin/env python3
"""Compare WiLoR geometric palm orientation with MANO global root orientation.
Requires scipy, matplotlib, numpy. No hardware access; diagnostic only.
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation


def series(rows, key):
    out=[]
    for r in rows:
        v=r.get(key)
        try:
            a=np.asarray(v,dtype=float)
            if a.shape!=(3,3) or not np.isfinite(a).all():
                out.append(None)
            else:
                out.append(Rotation.from_matrix(a))
        except (TypeError,ValueError):
            out.append(None)
    return out


def analyze(rows, key, start_s, ax):
    t=np.array([float(r.get("timestamp_ms",0))/1000 for r in rows])
    t=t-t[0]
    rots=series(rows,key)
    valid=[i for i,r in enumerate(rots) if r is not None and t[i]>=start_s]
    if len(valid)<10:
        return f"{key}: insufficient data ({len(valid)} matrices)"
    rv=Rotation.from_matrix(np.array([rots[i].as_matrix() for i in valid]))
    # Markley quaternion average to measure static orientation dispersion.
    q=rv.as_quat();q[q@q[0]<0]*=-1
    _,eig=np.linalg.eigh(q.T@q)
    mean=Rotation.from_quat(eig[:,-1]);
    angles=np.rad2deg((mean.inv()*rv).magnitude())
    dt=np.diff(t[valid]);step=np.rad2deg((rv[:-1].inv()*rv[1:]).magnitude())
    ok=(dt>0)&(dt<0.3)
    rate=step[ok]/dt[ok]
    ax.plot(t[valid],angles,label=key,linewidth=1)
    return (f"{key}: N={len(valid)}, dispersion median={np.median(angles):.2f} deg, "
            f"p95={np.percentile(angles,95):.2f} deg; "
            f"step median={np.median(step[ok]):.2f} deg, "
            f"speed p95={np.percentile(rate,95):.1f} deg/s") if np.any(ok) else f"{key}: no valid frame intervals"


def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("jsonl", type=Path)
    pa.add_argument("--after-s",type=float,default=12,help="Skip calibration and initial seconds")
    pa.add_argument("--out",type=Path,default=None)
    a=pa.parse_args()
    rows=[]
    for line in a.jsonl.read_text().splitlines():
        try:
            row=json.loads(line)
            if "timestamp_ms" in row:rows.append(row)
        except ValueError:pass
    if not rows:raise SystemExit("No diagnostic packets with timestamp_ms")
    dest=a.out or a.jsonl.with_name(a.jsonl.stem+"_orientation_comparison.png")
    fig,ax=plt.subplots(figsize=(12,5))
    reports=[]
    for key in ("palm_rotation_raw","palm_rotation_filtered","mano_global_orient_raw"):
        reports.append(analyze(rows,key,a.after_s,ax))
    ax.set(xlabel="Time since first frame [s]",ylabel="Angle from each method's mean [deg]",title="STATIC stability: compare dispersion, not absolute orientation")
    ax.legend();ax.grid(alpha=.3);fig.tight_layout();fig.savefig(dest,dpi=160);plt.close(fig)
    txt=dest.with_suffix(".txt");txt.write_text("\n".join(reports)+"\n")
    print("\n".join(reports));print(f"Saved {dest} and {txt}")

if __name__=="__main__":main()