#!/usr/bin/env python3
"""Record raw WEART IMU samples (accelerometer + gyroscope) to CSV.

Talks to the WEART middleware directly: stop weart_combined_controller and
weart_all_fingers_publisher first, only one WEART client may be connected.

Every SDK sample is captured through a callback (no polling, so nothing is
skipped) and kept in memory; the CSV is written when the recording ends.

The recording is guided:
  1. hand still (resting on the table) for --static-s seconds -> alignment,
     noise and bias; use --static-s 600 and --duration 600 for an Allan
     deviation recording
  2. free motion until --duration or CTRL+C. See README.md for protocols.

Examples:
    python3 record_weart_imu.py                       # palm IMU, 10 s still, then move
    python3 record_weart_imu.py --points palm,index --duration 60
    python3 record_weart_imu.py --static-s 600 --duration 600 --out results/static_10min.csv
"""

from __future__ import annotations

import argparse
import threading
import time
from datetime import datetime
from pathlib import Path

from weart_stream import START_MODES, POINT_NAMES, WeartImuStream, write_csv


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", default="palm", help=f"comma separated, from {POINT_NAMES}")
    ap.add_argument("--hand", default="right", choices=("right", "left"))
    ap.add_argument("--static-s", type=float, default=10.0, help="still phase at the start [s]")
    ap.add_argument("--duration", type=float, default=0.0, help="total length [s], 0 = until CTRL+C")
    ap.add_argument("--calibrate", action="store_true", help="run WEART tracking calibration first")
    ap.add_argument("--start-mode", default="auto", choices=START_MODES,
                    help="basic: no finger tracking (fingertips not needed); raw: no start command; "
                         "hand: SDK default, needs the fingertips; auto: try basic, raw, hand")
    ap.add_argument("--out", type=Path, help="CSV path (default results/rec_<timestamp>.csv)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    names = [n.strip() for n in args.points.split(",") if n.strip()]
    out = args.out or HERE / "results" / f"rec_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    lock = threading.Lock()
    state = {"phase": "static", "recording": False}

    def on_sample(s):
        with lock:
            if state["recording"]:
                rows.append((s, state["phase"]))

    stream = WeartImuStream(names, on_sample, hand=args.hand, calibrate=args.calibrate,
                            start_mode=args.start_mode)
    t_start = None
    try:
        input(f"\nRest the hand on the table, completely still, then press Enter "
              f"(still phase: {args.static_s:g} s)...")
        stream.start()
        with lock:
            state["recording"] = True
        t_start = time.perf_counter()
        print("Recording. Keep still...")
        while time.perf_counter() - t_start < args.static_s:
            left = args.static_s - (time.perf_counter() - t_start)
            print(f"\r  still for {left:5.1f} s more ", end="", flush=True)
            time.sleep(0.2)
        with lock:
            state["phase"] = "motion"
        print("\a\nNow MOVE (follow your protocol). CTRL+C to stop.")
        last, last_counts = time.perf_counter(), dict(stream.counts)
        while args.duration <= 0 or time.perf_counter() - t_start < args.duration:
            time.sleep(0.5)
            now, counts = time.perf_counter(), dict(stream.counts)
            rates = "  ".join(f"{n}: {(counts[n] - last_counts[n]) / (now - last):5.1f} Hz" for n in names)
            print(f"\r  t={now - t_start:6.1f} s  {rates} ", end="", flush=True)
            last, last_counts = now, counts
        print()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        stream.stop()

    with lock:
        rows = list(rows)
    if not rows:
        print("No samples recorded, nothing written.")
        return 1
    write_csv(out, rows, t_start if t_start is not None else rows[0][0].host_time)
    span = rows[-1][0].host_time - rows[0][0].host_time
    for n in names:
        c = sum(1 for s, _ in rows if s.point == n)
        print(f"  {n}: {c} samples, {c / max(span, 1e-9):.1f} Hz average")
    print(f"Saved {out}")
    print(f"Next: python3 analyze_recording.py {out} --point {names[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
