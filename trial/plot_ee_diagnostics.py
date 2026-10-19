#!/usr/bin/env python3
"""Create static plots and summary from ee_diagnostic_logger.py JSONL."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser()
p.add_argument('file',type=Path)
p.add_argument('--out',type=Path,default=None)
a=p.parse_args()
rows=[]
with a.file.open() as f:
    for line in f:
        try: rows.append(json.loads(line))
        except ValueError: continue
if len(rows)<3: raise SystemExit('Need at least 3 frames')
out=a.out or a.file.with_suffix('')
out.mkdir(parents=True,exist_ok=True)

def vec(key,shape):
    result=np.full((len(rows),)+shape,np.nan)
    for i,r in enumerate(rows):
        if r.get(key) is None: continue
        try:
            x=np.asarray(r[key],float)
            if x.shape==shape: result[i]=x
        except (ValueError,TypeError): pass
    return result

def angular_change(R):
    v=np.full(len(rows),np.nan)
    for i in range(1,len(rows)):
        if np.isfinite(R[i]).all() and np.isfinite(R[i-1]).all():
            v[i]=np.linalg.norm(Rotation.from_matrix(R[i-1].T@R[i]).as_rotvec())*180/np.pi
    return v

def rel_angle(R):
    v=np.full(len(rows),np.nan)
    inds=np.flatnonzero(np.isfinite(R).all(axis=(1,2)))
    if not len(inds): return v
    R0=R[inds[0]]
    for i in inds:
        v[i]=np.linalg.norm(Rotation.from_matrix(R0.T@R[i]).as_rotvec())*180/np.pi
    return v

t=np.array([float(r.get('timestamp_ms',np.nan))/1000 for r in rows])
if not np.isfinite(t).all() or np.any(np.diff(t)<=0):
    print('WARNING: non-monotonic camera timestamps; using logger reception time')
    t=np.array([float(r['logger_monotonic_s']) for r in rows])
t=t-t[0]
praw=vec('wrist_camera_xyz_unheld',(3,))
pheld=vec('wrist_camera_xyz',(3,))
pkf=vec('wrist_camera_xyz_filtered',(3,))
rraw=vec('palm_rotation_raw',(3,3))
rfilt=vec('palm_rotation_filtered',(3,3))
valid=np.array([bool(r.get('valid',False)) for r in rows])
held=np.array([bool(r.get('depth_held',False)) for r in rows])

fig,axs=plt.subplots(3,1,figsize=(12,9),sharex=True)
for j,ax in enumerate(axs):
    ax.plot(t,praw[:,j],alpha=.6,label='RealSense unheld / raw',lw=1)
    ax.plot(t,pheld[:,j],alpha=.5,label='RealSense held',lw=1)
    ax.plot(t,pkf[:,j],label='Kalman',lw=1.8)
    ax.set_ylabel('XYZ'[j]+' [m]');ax.grid(alpha=.25);ax.legend(loc='best',fontsize=8)
axs[-1].set_xlabel('Camera timestamp relative [s]')
fig.suptitle('Wrist position: depth measurement vs Kalman')
fig.tight_layout();fig.savefig(out/'01_position.png',dpi=160);plt.close(fig)

fig,axs=plt.subplots(2,1,figsize=(12,7),sharex=True)
axs[0].plot(t,rel_angle(rraw),label='Raw palm: angle from initial [deg]',alpha=.65)
axs[0].plot(t,rel_angle(rfilt),label='Filtered palm: angle from initial [deg]')
axs[0].set_ylabel('Rotation magnitude [deg]');axs[0].legend();axs[0].grid(alpha=.25)
rawspeed=angular_change(rraw)/np.r_[np.nan,np.diff(t)]
fspeed=angular_change(rfilt)/np.r_[np.nan,np.diff(t)]
axs[1].plot(t,rawspeed,label='Raw step angular speed',alpha=.6)
axs[1].plot(t,fspeed,label='Filtered step angular speed')
axs[1].set_ylabel('Angular speed [deg/s]');axs[1].set_xlabel('Camera timestamp relative [s]');axs[1].grid(alpha=.25);axs[1].legend()
fig.suptitle('Palm orientation: raw vs 1 Hz SLERP (angle magnitudes, not signed axes)')
fig.tight_layout();fig.savefig(out/'02_orientation.png',dpi=160);plt.close(fig)

fig,axs=plt.subplots(2,1,figsize=(12,6),sharex=True)
axs[0].plot(t,np.r_[np.nan,np.diff(t)]*1000,label='Frame dt [ms]');axs[0].set_ylabel('dt [ms]');axs[0].grid(alpha=.25);axs[0].legend()
axs[1].step(t,valid.astype(int),label='valid',where='post')
axs[1].step(t,held.astype(int),label='depth held',where='post')
axs[1].set_ylim(-.1,1.25);axs[1].set_yticks([0,1]);axs[1].set_xlabel('Camera timestamp relative [s]');axs[1].grid(alpha=.25);axs[1].legend()
fig.suptitle('Tracking status and timing')
fig.tight_layout();fig.savefig(out/'03_quality_timing.png',dpi=160);plt.close(fig)

with (out/'summary.txt').open('w') as f:
    f.write(f'Frames: {len(rows)}\nDuration: {t[-1]:.2f} s\nValid ratio: {np.mean(valid):.3f}\nDepth held ratio: {np.mean(held):.3f}\n')
    good=np.diff(t);good=good[good>0]
    if len(good):f.write(f'Median dt: {np.median(good)*1000:.1f} ms | p95 dt: {np.percentile(good,95)*1000:.1f} ms\n')
    f.write('STATIC TEST ONLY: position sample standard deviation, axes [mm]\n')
    mask=valid & (~held) & np.isfinite(praw).all(axis=1) & np.isfinite(pkf).all(axis=1)
    if mask.sum()>=3:
        f.write('raw: '+str(np.round(np.std(praw[mask],axis=0,ddof=1)*1000,2))+'\n')
        f.write('KF: '+str(np.round(np.std(pkf[mask],axis=0,ddof=1)*1000,2))+'\n')
    f.write('No ground truth and no Panda actual state included. Filter latency not directly measurable from this recording.\n')
print('Saved plots to',out)
