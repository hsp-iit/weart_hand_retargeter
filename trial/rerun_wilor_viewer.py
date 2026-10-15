#!/usr/bin/env python3
"""Rerun live viewer for UDP packets emitted by demo_realsense_filtered.py.

This program visualizes data only: no Panda or XHand commands.
Run on the same machine as the RealSense script, or use --host 0.0.0.0
and configure --udp-host on the publisher to reach the viewer machine.
"""
import argparse
import json
import socket
import time
import numpy as np
import rerun as rr
from wilor_retarget_filter import palm_rotation, TIP_IDS

FINGERS = [
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
]
NAMES = ["thumb", "index", "middle", "ring", "pinky"]
COLORS = [[255, 120, 80], [255, 210, 70], [80, 200, 250], [160, 255, 120], [200, 120, 250]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=5005)
    ap.add_argument('--save', help='Save recording to .rrd instead of spawning viewer')
    args = ap.parse_args()

    rr.init('WiLoR | Panda + XHand Retargeting', spawn=(args.save is None))
    if args.save:
        rr.save(args.save)

    # Independent spaces: do not overlay these until their transformations are calibrated.
    rr.log('wilor_hand', rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log('xhand_targets', rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log('panda_base_diagnostic', rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log('camera_optical', rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    sock.settimeout(1.0)
    print(f'Listening on udp://{args.host}:{args.port} (Ctrl+C to quit)')
    last_frame = None
    last_receive = None
    try:
        while True:
            try:
                packet, _ = sock.recvfrom(65535)
            except socket.timeout:
                continue
            try:
                msg = json.loads(packet)
                P = np.asarray(msg['keypoints_3d'], dtype=float)
                if P.shape != (21, 3) or not np.isfinite(P).all():
                    continue
            except (KeyError, ValueError, TypeError):
                continue
            frame = int(msg.get('frame', 0))
            if last_frame == frame:
                continue
            now = time.monotonic()
            rr.set_time('frame', sequence=frame)
            last_frame = frame
            if last_receive is not None and now > last_receive:
                rr.log('metrics/packet_rate_hz', rr.Scalars(1/(now-last_receive)))
            last_receive = now
            valid = bool(msg.get('valid', False))
            rr.log('metrics/tracking_valid', rr.Scalars(float(valid)))

            rr.log('wilor_hand/landmarks', rr.Points3D(P, radii=0.004, colors=[220, 220, 220], labels=[str(i) for i in range(21)]))
            for name, indices, color in zip(NAMES, FINGERS, COLORS):
                rr.log(f'wilor_hand/skeleton/{name}', rr.LineStrips3D([P[list(indices)]], colors=[color], radii=0.002))
            rr.log('wilor_hand/fingertips_raw', rr.Points3D(P[TIP_IDS], colors=COLORS, radii=0.009, labels=NAMES))

            # Palm-local coordinates are distinct from the WiLoR joint frame.
            try:
                R = palm_rotation(P)
                raw_tips = (R.T @ (P[TIP_IDS]-P[0]).T).T
                rr.log('xhand_targets/raw_fingertips', rr.Points3D(raw_tips, colors=[255, 110, 70], radii=0.006, labels=NAMES))
            except (ValueError, np.linalg.LinAlgError):
                raw_tips = None

            if valid and 'fingertips_palm' in msg:
                filt = np.asarray(msg['fingertips_palm'], dtype=float)
                if filt.shape == (5,3) and np.isfinite(filt).all():
                    rr.log('xhand_targets/filtered_fingertips', rr.Points3D(filt, colors=[70, 240, 130], radii=0.009, labels=NAMES))
                    if raw_tips is not None:
                        err = np.linalg.norm(filt-raw_tips, axis=1)
                        for name, e in zip(NAMES, err):
                            rr.log(f'metrics/filter_distance_m/{name}', rr.Scalars(float(e)))
                        rr.log('xhand_targets/raw_to_filtered', rr.LineStrips3D(np.stack([raw_tips, filt], axis=1), colors=[[255,255,255]]*5, radii=0.0008))

            wrist = msg.get('wrist_camera_xyz')
            if wrist is not None:
                w = np.asarray(wrist, dtype=float)
                if w.shape == (3,) and np.isfinite(w).all():
                    rr.log('camera_optical/wrist_depth_raw', rr.Points3D([w], colors=[255,100,80], radii=0.012))
                    for axis, value in zip('xyz', w):
                        rr.log(f'metrics/wrist_depth_raw_m/{axis}', rr.Scalars(float(value)))

            if valid and 'ee_target' in msg:
                T = np.asarray(msg['ee_target'], dtype=float)
                if T.shape == (4,4) and np.isfinite(T).all():
                    p = T[:3,3]
                    R = T[:3,:3]
                    rr.log('panda_base_diagnostic/ee_position', rr.Points3D([p], colors=[90,220,255], radii=0.014))
                    for axis, color, i in [('x',[255,70,70],0), ('y',[70,255,70],1), ('z',[70,120,255],2)]:
                        rr.log(f'panda_base_diagnostic/ee_axis_{axis}', rr.Arrows3D(origins=[p], vectors=[R[:,i]*0.10], colors=[color], radii=0.002))
                        rr.log(f'metrics/ee_target_m/{axis}', rr.Scalars(float(p[i])))
    except KeyboardInterrupt:
        print('Viewer stopped.')
    finally:
        sock.close()

if __name__ == '__main__':
    main()
