#!/usr/bin/env python3
"""Live palm position from the WEART glove IMU, with no robot in the loop.

Streams the raw IMU of one glove sensor, runs every estimator of
strapdown.py in real time (the same code used by the simulation) and shows:

  * 3D view: current position + recent trail of each estimator, and a
    virtual "robot target" driven in clutch mode by --drive (default ekf);
    this is the end-effector command a robot would receive
  * x / y / z vs time; the bottom bar marks when the hand is detected still
  * status: sample rate, alignment, stillness, clutch state

Start with the hand resting still: the first --align-s seconds align the
IMU. The raw data is saved on exit, so the session can be re-analyzed with
analyze_recording.py or replayed here with --replay.

Keys in the plot window:
  r   re-align (hold the hand still; all estimators restart)
  z   zero: the current positions become the origin
  c   clutch: engage / disengage the virtual robot target
  q   quit (or close the window)

Examples:
    python3 live_palm_tracker.py                          # palm IMU, right hand
    python3 live_palm_tracker.py --point index --methods zupt,ekf
    python3 live_palm_tracker.py --params results/static_10min_palm_imu_params.json --gyro-axes=y,-x,z
    python3 live_palm_tracker.py --replay results/live_20261019_101500.csv --speed 2
"""

from __future__ import annotations

import argparse
import queue
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from imu_model import G, PRESETS, ImuErrorModel  # noqa: E402
from strapdown import METHODS, EstimatorConfig, PalmEstimator  # noqa: E402
from weart_stream import (START_MODES, POINT_NAMES, CsvReplayStream, SampleClock, WeartImuStream,  # noqa: E402
                          axes_matrix, write_csv)
import plotting  # noqa: E402
from plotting import GRID, SURFACE, TEXT, TEXT_2, TRUTH, color, plt  # noqa: E402


TRAIL_S = 3.0           # 3D trail length
TARGET_TRAIL_S = 10.0
RATE_WINDOW = 200       # samples used for the displayed rate


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--point", choices=POINT_NAMES, help="default: palm live, the first sensor of a replayed file")
    ap.add_argument("--hand", default="right", choices=("right", "left"))
    ap.add_argument("--calibrate", action="store_true", help="run WEART tracking calibration first")
    ap.add_argument("--start-mode", default="auto", choices=START_MODES,
                    help="basic: no finger tracking (fingertips not needed); raw: no start command; "
                         "hand: SDK default, needs the fingertips; auto: try basic, raw, hand")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--drive", default="ekf", help="estimator that moves the virtual robot target")
    ap.add_argument("--params", type=Path, help="JSON error model from analyze_recording.py (EKF tuning)")
    ap.add_argument("--align-s", type=float, default=3.0)
    ap.add_argument("--acc-axes", default="x,y,z")
    ap.add_argument("--gyro-axes", default="x,y,z", help="e.g. --gyro-axes=y,-x,z (see --check-axes)")
    ap.add_argument("--time-source", default="uniform", choices=("uniform", "host"),
                    help="uniform: rebuilt from the arrival order (SDK stamps overlap, see SampleClock)")
    ap.add_argument("--range-m", type=float, default=0.5, help="half size of the plotted workspace [m]")
    ap.add_argument("--history-s", type=float, default=20.0, help="time window of the x/y/z plots [s]")
    ap.add_argument("--replay", type=Path, help="replay a recorded CSV instead of the glove")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor")
    ap.add_argument("--out", type=Path, help="raw CSV path (default results/live_<timestamp>.csv)")
    ap.add_argument("--no-save", action="store_true")
    return ap.parse_args()


class LivePipeline:
    """Turns raw samples into estimator outputs; all calls on the GUI thread except on_sample."""

    def __init__(self, args, methods):
        model = ImuErrorModel.from_json(args.params) if args.params else PRESETS["typical"]
        self.cfg = EstimatorConfig.from_model(model, align_s=args.align_s)
        self.methods = methods
        self.drive = args.drive
        self.est = {m: PalmEstimator(m, self.cfg) for m in methods}
        self.acc_M = axes_matrix(args.acc_axes)
        self.gyro_M = axes_matrix(args.gyro_axes)
        self.time_source = args.time_source
        self.clock = SampleClock()
        self.host_origin = None
        self.queue: queue.Queue = queue.Queue()
        self.raw_rows = []
        self.phase = "static"
        self.rate_times = deque(maxlen=RATE_WINDOW)
        n = int(args.history_s * 250)
        self.hist_t = deque(maxlen=n)
        self.hist_p = {m: deque(maxlen=n) for m in methods}
        self.hist_still = deque(maxlen=n)
        self.hist_target = deque(maxlen=n)
        self.offset = {m: np.zeros(3) for m in methods}
        self.engaged = False
        self.target = np.zeros(3)
        self.anchor_p = np.zeros(3)
        self.anchor_target = np.zeros(3)
        self.t_now = 0.0

    # -- SDK / replay thread ------------------------------------------------
    def on_sample(self, s) -> None:
        self.queue.put(s)

    # -- GUI thread ----------------------------------------------------------
    def process(self) -> None:
        while True:
            try:
                s = self.queue.get_nowait()
            except queue.Empty:
                break
            self.raw_rows.append((s, self.phase))
            self.rate_times.append(s.host_time)
            self._feed(s)

    def _feed(self, s) -> None:
        t = self.clock.update(s.host_time)
        if self.time_source == "host":
            if self.host_origin is None:
                self.host_origin = s.host_time
            t = s.host_time - self.host_origin
        acc = self.acc_M @ np.asarray(s.acc_g) * G
        gyro = self.gyro_M @ np.deg2rad(np.asarray(s.gyro_dps))
        for e in self.est.values():
            e.update(t, acc, gyro)
        self.t_now = t
        if not self.aligned:
            return
        if self.phase != "motion":
            self.phase = "motion"
        p_drive = self.position(self.drive)
        if self.engaged:
            self.target = self.anchor_target + (p_drive - self.anchor_p)
        self.hist_t.append(t)
        for m in self.methods:
            self.hist_p[m].append(self.position(m))
        self.hist_still.append(self.est[self.drive].still)
        self.hist_target.append(self.target.copy())

    @property
    def aligned(self) -> bool:
        return all(e.aligned for e in self.est.values())

    @property
    def align_progress(self) -> float:
        return min(e.align_progress for e in self.est.values())

    @property
    def rate_hz(self) -> float:
        if len(self.rate_times) < 2:
            return 0.0
        span = self.rate_times[-1] - self.rate_times[0]
        return (len(self.rate_times) - 1) / span if span > 0 else 0.0

    def position(self, m: str) -> np.ndarray:
        return self.est[m].p - self.offset[m]

    def realign(self) -> None:
        for e in self.est.values():
            e.reset()
        self.offset = {m: np.zeros(3) for m in self.methods}
        self.engaged = False
        self.target = np.zeros(3)
        self.phase = "realign"
        for h in (self.hist_t, self.hist_still, self.hist_target, *self.hist_p.values()):
            h.clear()

    def zero(self) -> None:
        for m in self.methods:
            self.offset[m] = self.est[m].p.copy()
        self.anchor_p = np.zeros(3)
        self.anchor_target = self.target.copy()

    def toggle_clutch(self) -> None:
        self.engaged = not self.engaged
        if self.engaged:
            self.anchor_p = self.position(self.drive)
            self.anchor_target = self.target.copy()


class LiveView:
    def __init__(self, pipe: LivePipeline, args, title: str):
        self.pipe = pipe
        self.range = args.range_m
        self.history_s = args.history_s
        for key in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[key] = [b for b in plt.rcParams[key] if b not in ("r", "z", "c")]

        self.fig = plt.figure(figsize=(14, 7.5))
        self.fig.canvas.manager.set_window_title("WEART palm tracker")
        gs = self.fig.add_gridspec(3, 2, width_ratios=(1.0, 1.25), left=0.03, right=0.98,
                                   top=0.92, bottom=0.17, hspace=0.25)
        r = self.range
        ax = self.ax3 = self.fig.add_subplot(gs[:, 0], projection="3d")
        ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m] (up)")
        ax.set_title(title, loc="left")
        self.trail, self.dot = {}, {}
        for m in pipe.methods:
            self.trail[m], = ax.plot([], [], [], color=color(m), linewidth=1.2, label=m)
            self.dot[m], = ax.plot([], [], [], "o", color=color(m), markersize=7)
        self.target_trail, = ax.plot([], [], [], color=TRUTH, linewidth=1.0, linestyle="--")
        self.target_dot, = ax.plot([], [], [], "*", color=TRUTH, markersize=14,
                                   label=f"robot target ({pipe.drive}, clutch)")
        ax.legend(loc="upper left", fontsize=8)
        self.banner = ax.text2D(0.5, 0.5, "", transform=ax.transAxes, ha="center", va="center",
                                fontsize=16, fontweight="bold", color=TEXT)

        self.axes_t = []
        self.lines_t = {}
        self.still_lines = []
        for i, name in enumerate(("x", "y", "z")):
            a = self.fig.add_subplot(gs[i, 1])
            a.set_ylim(-r * 100, r * 100)
            a.set_ylabel(f"{name} [cm]")
            for m in pipe.methods:
                self.lines_t[(m, i)], = a.plot([], [], color=color(m), linewidth=1.2)
            sl, = a.plot([], [], color=TEXT_2, linewidth=5, solid_capstyle="butt")
            self.still_lines.append(sl)
            self.axes_t.append(a)
        self.axes_t[0].set_title("Position per axis (bar at the bottom = detected still)", loc="left")
        self.axes_t[-1].set_xlabel("time [s]")

        self.status = self.fig.text(0.03, 0.02, "", fontsize=10, family="monospace", color=TEXT,
                                    bbox={"facecolor": SURFACE, "edgecolor": GRID, "boxstyle": "round"})
        self.fig.text(0.98, 0.965, "keys: r re-align · z zero · c clutch · q quit",
                      ha="right", fontsize=9, color=TEXT_2)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def on_key(self, event) -> None:
        if event.key == "r":
            self.pipe.realign()
        elif event.key == "z":
            self.pipe.zero()
        elif event.key == "c":
            self.pipe.toggle_clutch()

    def update(self, _frame):
        pipe = self.pipe
        pipe.process()
        r = self.range
        if not pipe.aligned:
            self.banner.set_text(f"KEEP STILL\naligning {pipe.align_progress * 100:3.0f} %")
        else:
            self.banner.set_text("")

        if pipe.hist_t:
            t = np.fromiter(pipe.hist_t, float)
            trail = t >= t[-1] - TRAIL_S
            for m in pipe.methods:
                p = np.clip(np.asarray(pipe.hist_p[m]), -r, r)
                self.trail[m].set_data_3d(*p[trail].T)
                self.dot[m].set_data_3d(*p[-1:].T)
                for i in range(3):
                    self.lines_t[(m, i)].set_data(t, p[:, i] * 100)
            tg = np.clip(np.asarray(pipe.hist_target), -r, r)
            ttrail = t >= t[-1] - TARGET_TRAIL_S
            self.target_trail.set_data_3d(*tg[ttrail].T)
            self.target_dot.set_data_3d(*tg[-1:].T)
            still = np.fromiter(pipe.hist_still, bool)
            y = np.where(still, -r * 100 * 0.97, np.nan)
            for a, sl in zip(self.axes_t, self.still_lines):
                sl.set_data(t, y)
                a.set_xlim(max(t[0], t[-1] - self.history_s), max(t[-1], t[0] + 1.0))
        else:
            for line in [*self.trail.values(), *self.dot.values(), self.target_trail, self.target_dot]:
                line.set_data_3d([], [], [])

        mode = pipe.time_source
        drive = pipe.est[pipe.drive]
        lines = [
            f"rate {pipe.clock.rate_hz:6.1f} Hz | time {mode:<8} | t {pipe.t_now:7.1f} s | "
            f"{'STILL ' if drive.still else 'moving'} | clutch {'ENGAGED ' if pipe.engaged else 'released'} | "
            f"target [{pipe.target[0] * 100:6.1f} {pipe.target[1] * 100:6.1f} {pipe.target[2] * 100:6.1f}] cm",
            "  ".join(f"{m}: |p| {np.linalg.norm(pipe.position(m)) * 100:7.1f} cm" for m in pipe.methods),
        ]
        self.status.set_text("\n".join(lines))
        return []


def main() -> int:
    args = parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if args.drive not in methods:
        methods.append(args.drive)
    pipe = LivePipeline(args, methods)

    if args.replay:
        stream = CsvReplayStream(args.replay, args.point, pipe.on_sample, speed=args.speed)
        title = f"replay {args.replay.name} ({args.speed:g}x)"
    else:
        stream = WeartImuStream([args.point or "palm"], pipe.on_sample, hand=args.hand, calibrate=args.calibrate,
                                start_mode=args.start_mode)
        title = f"live WEART {args.hand} {args.point or 'palm'} IMU"
        input(f"Rest the hand still (on the table) and press Enter; alignment takes {args.align_s:g} s...")

    from matplotlib.animation import FuncAnimation

    try:
        stream.start()
        view = LiveView(pipe, args, title)
        view.anim = FuncAnimation(view.fig, view.update, interval=50, cache_frame_data=False)
        plotting.show()
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()

    pipe.process()
    print(f"{len(pipe.raw_rows)} samples, last rate {pipe.rate_hz:.1f} Hz")
    for m in methods:
        print(f"  {m:<7} final position {np.round(pipe.position(m) * 100, 1)} cm")
    save = not args.no_save and (args.out is not None or not args.replay)
    if save and pipe.raw_rows:
        out = args.out or HERE / "results" / f"live_{datetime.now():%Y%m%d_%H%M%S}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        write_csv(out, pipe.raw_rows, pipe.raw_rows[0][0].host_time)
        print(f"raw data saved to {out}\n  analyze: python3 analyze_recording.py {out} --static-s {args.align_s:g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
