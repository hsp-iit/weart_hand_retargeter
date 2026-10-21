#!/usr/bin/env python3
"""Live wrist position from two WEART gloves with THREE IMUs on the arm, no robot.

Same as live_arm_tracker.py plus a second IMU on the upper arm:

    right glove   palm module on the forearm, 2-3 cm above the wrist crease
    left glove    palm module on the outer side of the upper arm, about midway
    left glove    one fingertip (thimble) on the back/opposite side of the
                  upper arm, at about the same height as the palm module; it
                  does not need to be exactly opposite (its cable is short):
                  the calibration finds how each IMU sits on the arm
    shoulder      fixed point: sit with the back against the backrest

Each upper-arm IMU has its own orientation filter and calibration; the
upper-arm direction is their average (--upper-arm-fusion). Both are bolted
to the same bone, so they should agree: the status line shows how much they
disagree, which measures how much the modules move on the soft tissue.

All three IMUs are read through one WEART connection (stop
weart_combined_controller first). The window shows the arm as a stick
figure from the shoulder (thin lines: the elbow according to each upper-arm
IMU), the wrist trail, and wrist x/y/z vs time.

Calibration, guided by the banner in the window:
  1. let the arm hang straight down, relaxed and still: alignment and
     pose "down" are captured automatically (~4 s)
  2. raise the arm straight forward, horizontal, palm down, hold, press 2
Then move. Every few minutes, hold pose 2 again and press h (heading reset).

Keys:
  2  capture pose forward (full calibration)
  h  heading reset (hold pose forward)
  d  capture pose down again (arm hanging; then press 2 again)
  r  restart (arm hanging still: re-align and recalibrate)
  q  quit

The raw data of all IMUs is saved on exit together with the key presses,
so --replay reproduces the session exactly (also with another
--upper-arm-fusion, to compare the IMUs on the same movement).

Examples:
    python3 live_arm_tracker_dual.py --upper-arm-cm 30 --forearm-cm 26 --back-point thumb
    python3 live_arm_tracker_dual.py --replay results/arm_dual_live_20261020_101500.csv
    python3 live_arm_tracker_dual.py --replay results/arm_dual_live_20261020_101500.csv --upper-arm-fusion palm
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from arm_chain import ArmConfig, ArmTracker  # noqa: E402
from imu_model import G  # noqa: E402
from weart_stream import (START_MODES, POINT_NAMES, CsvReplayStream, SampleClock, WeartImuStream, axes_matrix,
                          is_dummy_sample, write_csv)  # noqa: E402
import plotting  # noqa: E402
from plotting import GRID, SURFACE, TEXT, TEXT_2, TRUTH, plt  # noqa: E402


ARM_COLOR = "#2a78d6"
# IMU name -> arm segment. "upper_arm" is the left palm module, "upper_arm_back" the left fingertip.
SENSORS = {"upper_arm": "upper_arm", "upper_arm_back": "upper_arm", "forearm": "forearm"}
SENSOR_NAMES = tuple(SENSORS)
SENSOR_COLORS = {"upper_arm": "#eb6834", "upper_arm_back": "#1baf7a"}
FUSIONS = {
    "mean": {"upper_arm": 1.0, "upper_arm_back": 1.0},
    "palm": {"upper_arm": 1.0, "upper_arm_back": 0.0},
    "back": {"upper_arm": 0.0, "upper_arm_back": 1.0},
}
AXIS_COLORS = ("#e34948", "#008300", "#2a78d6")
TRAIL_S = 5.0
KEY_REPEAT_S = 0.5      # a held key auto-repeats: events closer than this are one press
KEYS = ("2", "h", "d", "r")
BANNERS = {
    "aligning": "LET THE ARM HANG DOWN, STILL\naligning {p:3.0f} %",
    "capturing_down": "HOLD STILL\ncapturing pose down",
    "need_down": "LET THE ARM HANG DOWN, STILL\nthen press d",
    "need_forward": "ARM STRAIGHT FORWARD\nhorizontal, palm down — hold and press 2",
    "capturing_forward": "HOLD THE ARM FORWARD, STILL\ncapturing",
    "capturing_heading": "HOLD THE ARM FORWARD, STILL\nheading reset",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--forearm-hand", default="right", choices=("right", "left"),
                    help="glove whose module is on the forearm/wrist")
    ap.add_argument("--upper-arm-hand", default="left", choices=("right", "left"),
                    help="glove whose module is on the upper arm")
    ap.add_argument("--point", default="palm", choices=POINT_NAMES,
                    help="module IMU used on both gloves (forearm and outer upper arm)")
    ap.add_argument("--back-point", default="thumb", choices=("thumb", "index", "middle"),
                    help="left-glove fingertip strapped on the back of the upper arm (the one plugged in)")
    ap.add_argument("--upper-arm-fusion", default="mean", choices=tuple(FUSIONS),
                    help="mean: average both upper-arm IMUs; palm / back: use only that one")
    ap.add_argument("--upper-arm-cm", type=float, default=30.0, help="shoulder joint -> elbow joint")
    ap.add_argument("--forearm-cm", type=float, default=26.0, help="elbow joint -> wrist joint")
    ap.add_argument("--acc-axes", default="x,y,z")
    ap.add_argument("--gyro-axes", default="x,y,z")
    ap.add_argument("--calibrate", action="store_true", help="run WEART tracking calibration first")
    ap.add_argument("--start-mode", default="auto", choices=START_MODES,
                    help="basic: no finger tracking (fingertips not needed); raw: no start command; "
                         "hand: SDK default, needs the fingertips; auto: try basic, raw, hand")
    ap.add_argument("--range-m", type=float, default=0.7, help="half size of the plotted workspace [m]")
    ap.add_argument("--history-s", type=float, default=30.0)
    ap.add_argument("--replay", type=Path, help="replay a CSV saved by this tool")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--out", type=Path, help="CSV path (default results/arm_dual_live_<timestamp>.csv)")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--ros-publish", action="store_true", help="publish live arm state to ROS 2")
    ap.add_argument("--ros-topic", default="/weart/arm_state", help="ROS 2 arm state topic")
    ap.add_argument("--max-imu-age-s", type=float, default=0.25,
                    help="maximum time since either IMU sample; loss requires recalibration")
    return ap.parse_args()


def events_path(csv_path: Path) -> Path:
    return csv_path.with_suffix(".keys.json")


class ArmPipeline:
    def __init__(self, args, replay_keys=None):
        self.cfg = ArmConfig(upper_arm_m=args.upper_arm_cm / 100, forearm_m=args.forearm_cm / 100)
        self.tracker = ArmTracker(self.cfg, sensors=SENSORS, weights=FUSIONS[args.upper_arm_fusion])
        self.acc_M = axes_matrix(args.acc_axes)
        self.gyro_M = axes_matrix(args.gyro_axes)
        self.clocks = {s: SampleClock() for s in SENSOR_NAMES}
        self.queue: queue.Queue = queue.Queue()
        self.raw_rows = []
        self.key_log = []
        self.pending_keys = deque(sorted(replay_keys or []))
        self.last_host = None
        self.last_key_seen = {}
        n = int(args.history_s * 120)
        self.hist_t = deque(maxlen=n)
        self.hist_wrist = deque(maxlen=n)
        self.joints = None
        self.t_now = 0.0
        self.last_segment = {s: None for s in SENSOR_NAMES}
        self.max_imu_age = args.max_imu_age_s
        self.calibration_epoch = 0
        self.sensor_fault = False
        self.dummy_samples = 0

    def invalidate(self, reason: str) -> None:
        self.tracker.reset()
        self.clocks = {s: SampleClock() for s in SENSOR_NAMES}
        self.last_segment = {s: None for s in SENSOR_NAMES}
        self.joints = None
        self.hist_t.clear()
        self.hist_wrist.clear()
        self.calibration_epoch += 1
        self.sensor_fault = True
        print(f"{reason}; arm calibration reset", flush=True)

    def fresh(self, now: float) -> bool:
        return all(t is not None and 0 <= now - t <= self.max_imu_age for t in self.last_segment.values())

    def on_sample(self, s) -> None:
        self.queue.put(s)

    def process(self) -> None:
        while True:
            try:
                s = self.queue.get_nowait()
            except queue.Empty:
                break
            while self.pending_keys and s.host_time >= self.pending_keys[0][0]:
                self._apply_key(self.pending_keys.popleft()[1])
            self.raw_rows.append((s, self.tracker.stage))
            self.last_host = s.host_time
            self._feed(s)

    def _feed(self, s) -> None:
        seg = s.point
        if seg not in self.last_segment:
            self.invalidate("Unknown IMU source")
            return
        previous = self.last_segment[seg]
        if not np.isfinite(s.host_time):
            self.invalidate("Invalid IMU sample time")
            return
        if is_dummy_sample(s.acc_g, s.gyro_dps):
            # Middleware placeholder (accelerometer exactly 0): no data, not a fault.
            self.dummy_samples += 1
            return
        if previous is not None and (s.host_time < previous or s.host_time - previous > self.max_imu_age):
            self.invalidate(f"{seg} IMU stream interrupted")
        self.last_segment[seg] = s.host_time
        t = self.clocks[seg].update(s.host_time)
        acc = self.acc_M @ np.asarray(s.acc_g) * G
        gyro = self.gyro_M @ np.deg2rad(np.asarray(s.gyro_dps))
        self.tracker.update(seg, t, acc, gyro)
        if seg == "forearm":
            self.t_now = t
            if self.tracker.ready:
                self.joints = self.tracker.joints()
                self.hist_t.append(t)
                self.hist_wrist.append(self.joints[2])

    def key(self, k: str) -> None:
        """User key press: logged with the data position so a replay repeats it."""
        if self.last_host is not None:
            self.key_log.append((self.last_host, k))
        self._apply_key(k)

    def _apply_key(self, k: str) -> None:
        tr = self.tracker
        now = self.last_host if self.last_host is not None else 0.0
        held = now - self.last_key_seen.get(k, -1e9) < KEY_REPEAT_S
        self.last_key_seen[k] = now
        if held or (tr.capture is not None and k in ("2", "h", "d")):
            return
        if k in KEYS:
            self.calibration_epoch += 1
        if k == "2":
            tr.start_capture("forward")
        elif k == "h":
            tr.start_capture("heading")
        elif k == "d":
            tr.start_capture("down")
        elif k == "r":
            tr.reset()
            self.joints = None
            self.hist_t.clear()
            self.hist_wrist.clear()

    def rates(self) -> dict:
        return {s: c.rate_hz for s, c in self.clocks.items()}


class RosArmPublisher:
    """One atomic state message per view update; a new session invalidates old latches."""

    def __init__(self, topic: str, max_age: float):
        import rclpy
        from rclpy.duration import Duration
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from std_msgs.msg import String

        self.rclpy = rclpy
        self.String = String
        rclpy.init(args=[])
        self.node = rclpy.create_node("weart_arm_tracker_dual")
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                         reliability=ReliabilityPolicy.BEST_EFFORT,
                         lifespan=Duration(seconds=max_age))
        self.publisher = self.node.create_publisher(String, topic, qos)
        self.session = uuid.uuid4().hex
        self.sequence = 0
        print(f"Publishing arm state on {topic}", flush=True)

    def publish(self, pipe, stream):
        now = time.perf_counter()
        source_fresh = bool(stream.receiving and pipe.fresh(now))
        if not source_fresh and any(t is not None for t in pipe.last_segment.values()) and not pipe.sensor_fault:
            pipe.invalidate("IMU data stale or connection lost")
        if source_fresh:
            pipe.sensor_fault = False
        tr = pipe.tracker
        ready = bool(source_fresh and tr.ready and tr.capture is None and pipe.joints is not None)
        data = {"version": 1, "session": self.session, "sequence": self.sequence,
                "calibration_epoch": pipe.calibration_epoch, "ready": ready,
                "stage": tr.stage, "source_fresh": source_fresh}
        if ready:
            p = np.asarray(tr.joints()[2], dtype=float)
            R = np.asarray(tr.segment_R("forearm"), dtype=float)
            if not np.isfinite(p).all() or not np.isfinite(R).all():
                pipe.invalidate("Invalid arm pose")
                data.update(ready=False, stage=pipe.tracker.stage, calibration_epoch=pipe.calibration_epoch)
            else:
                data.update(position_m=p.tolist(), rotation=R.tolist(),
                            upper_arm_disagreement_deg=tr.disagreement_deg("upper_arm"))
        msg = self.String()
        msg.data = json.dumps(data, allow_nan=False, separators=(",", ":"))
        self.publisher.publish(msg)
        self.sequence += 1

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


class ArmView:
    def __init__(self, pipe: ArmPipeline, args, title: str, stream=None, ros_publisher=None):
        self.pipe = pipe
        self.stream = stream
        self.ros_publisher = ros_publisher
        self.range = args.range_m
        self.history_s = args.history_s
        self.fusion = args.upper_arm_fusion
        for key in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[key] = [b for b in plt.rcParams[key] if b not in KEYS]

        self.fig = plt.figure(figsize=(14, 7.5))
        self.fig.canvas.manager.set_window_title("WEART arm tracker (3 IMUs)")
        gs = self.fig.add_gridspec(3, 2, width_ratios=(1.0, 1.2), left=0.03, right=0.98,
                                   top=0.92, bottom=0.19, hspace=0.25)
        r = self.range
        ax = self.ax3 = self.fig.add_subplot(gs[:, 0], projection="3d")
        ax.set_xlim(-0.2, r); ax.set_ylim(-r / 1.6, r / 1.6); ax.set_zlim(-r, r / 1.6)
        ax.set_box_aspect((r + 0.2, 2 * r / 1.6, r + r / 1.6))
        ax.set_xlabel("x forward [m]"); ax.set_ylabel("y left [m]"); ax.set_zlabel("z up [m]")
        ax.view_init(elev=15, azim=-60)
        ax.set_title(title, loc="left")
        ax.plot([0], [0], [0], "o", markersize=12, markerfacecolor=SURFACE, markeredgecolor=TRUTH,
                markeredgewidth=2, label="shoulder (fixed)")
        self.arm, = ax.plot([], [], [], "-o", color=ARM_COLOR, linewidth=4, markersize=6,
                            markerfacecolor=SURFACE, label="upper arm + forearm")
        self.trail, = ax.plot([], [], [], color=TEXT_2, linewidth=1.0, label=f"wrist, last {TRAIL_S:g} s")
        self.ua_lines = {n: ax.plot([], [], [], color=c, linewidth=1.5,
                                    label=f"upper arm by {'palm module' if n == 'upper_arm' else 'fingertip'}")[0]
                         for n, c in SENSOR_COLORS.items()}
        self.frame = [ax.plot([], [], [], color=c, linewidth=2)[0] for c in AXIS_COLORS]
        ax.legend(loc="upper left", fontsize=8)
        self.banner = ax.text2D(0.5, 0.55, "", transform=ax.transAxes, ha="center", va="center",
                                fontsize=15, fontweight="bold", color=TEXT)

        self.axes_t, self.lines_t = [], []
        for i, name in enumerate(("x forward", "y left", "z up")):
            a = self.fig.add_subplot(gs[i, 1])
            a.set_ylim(-r * 100, r * 100)
            a.set_ylabel(f"{name} [cm]")
            line, = a.plot([], [], color=ARM_COLOR, linewidth=1.3)
            self.axes_t.append(a)
            self.lines_t.append(line)
        self.axes_t[0].set_title("Wrist position relative to the shoulder", loc="left")
        self.axes_t[-1].set_xlabel("time [s]")
        self.status = self.fig.text(0.03, 0.01, "", fontsize=10, family="monospace", color=TEXT,
                                    bbox={"facecolor": SURFACE, "edgecolor": GRID, "boxstyle": "round"})
        self.fig.text(0.98, 0.965, "keys: 2 pose forward · h heading reset · d pose down · r restart · q quit",
                      ha="right", fontsize=9, color=TEXT_2)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def on_key(self, event) -> None:
        if event.key in KEYS:
            self.pipe.key(event.key)

    def update(self, _frame):
        pipe = self.pipe
        pipe.process()
        if self.ros_publisher is not None:
            self.ros_publisher.publish(pipe, self.stream)
        tr = pipe.tracker
        stage = tr.stage
        progress = min(f.progress for f in tr.filters.values()) * 100
        banner = BANNERS.get(stage, "").format(p=progress)
        if tr.capture is not None and tr.capture.get("moving"):
            banner += "\n(moving: waiting until still)"
        elif stage == "need_forward" and "REJECTED" in tr.report:
            banner = "POSE REJECTED: arm not horizontal\n" + banner
        self.banner.set_text(banner)

        if pipe.joints is not None and tr.ready:
            S, E, W = pipe.joints
            self.arm.set_data_3d(*np.array([S, E, W]).T)
            Rf = tr.segment_R("forearm")
            for i, line in enumerate(self.frame):
                end = W + 0.08 * Rf[:, i]
                line.set_data_3d(*np.array([W, end]).T)
            for n, line in self.ua_lines.items():
                Ei = S + tr.cfg.upper_arm_m * tr.sensor_R(n)[:, 0]
                line.set_data_3d(*np.array([S, Ei]).T)
            t = np.fromiter(pipe.hist_t, float)
            w = np.asarray(pipe.hist_wrist)
            recent = t >= t[-1] - TRAIL_S
            self.trail.set_data_3d(*w[recent].T)
            for i, (a, line) in enumerate(zip(self.axes_t, self.lines_t)):
                line.set_data(t, w[:, i] * 100)
                a.set_xlim(max(t[0], t[-1] - self.history_s), max(t[-1], t[0] + 1.0))
        else:
            for line in (self.arm, self.trail, *self.frame, *self.ua_lines.values()):
                line.set_data_3d([], [], [])

        rates = "  ".join(f"{s}: {r:5.1f} Hz" for s, r in pipe.rates().items())
        link = ""
        if self.stream is not None and hasattr(self.stream, "receiving"):
            link = " | WEART CONNECTION LOST" if not self.stream.receiving else ""
            if self.stream.bad_messages:
                link += f" | skipped msgs {self.stream.bad_messages}"
            if self.stream.dummy_samples:
                link += f" | dropped empty samples {self.stream.dummy_samples}"
        lines = [f"{rates} | t {pipe.t_now:7.1f} s | {stage}{link}"]
        if pipe.joints is not None and tr.ready:
            _, E, W = pipe.joints
            elev = {s: np.degrees(np.arcsin(np.clip(-tr.sensor_R(s)[2, 0], -1, 1))) for s in SENSOR_NAMES}
            lines.append(f"wrist [{W[0] * 100:6.1f} {W[1] * 100:6.1f} {W[2] * 100:6.1f}] cm | "
                         f"elbow [{E[0] * 100:6.1f} {E[1] * 100:6.1f} {E[2] * 100:6.1f}] cm | "
                         f"elbow angle {tr.elbow_angle_deg():5.1f}°")
            lines.append(f"below horizontal (90 = down): upper arm palm {elev['upper_arm']:+4.0f}° "
                         f"fingertip {elev['upper_arm_back']:+4.0f}° forearm {elev['forearm']:+4.0f}° | "
                         f"upper-arm IMUs disagree {tr.disagreement_deg('upper_arm'):4.1f}° "
                         f"(fusion {self.fusion})")
            lines.append(tr.report)
        else:
            lines.append(tr.report or "waiting for calibration")
        self.status.set_text("\n".join(lines))
        return []


def main() -> int:
    args = parse_args()
    if args.forearm_hand == args.upper_arm_hand:
        raise SystemExit("--forearm-hand and --upper-arm-hand must be different gloves (one right, one left)")
    if not np.isfinite(args.max_imu_age_s) or args.max_imu_age_s <= 0:
        raise SystemExit("--max-imu-age-s must be positive and finite")
    if args.replay and args.ros_publish:
        raise SystemExit("ROS publishing is unavailable during replay")

    replay_keys = None
    if args.replay:
        kp = events_path(args.replay)
        if kp.exists():
            replay_keys = [tuple(e) for e in json.loads(kp.read_text())]
        else:
            print(f"no {kp.name}: press 2 / h yourself at the right moments")
    pipe = ArmPipeline(args, replay_keys)

    if args.replay:
        stream = CsvReplayStream(args.replay, list(SENSOR_NAMES), pipe.on_sample, speed=args.speed)
        title = f"replay {args.replay.name} ({args.speed:g}x)"
    else:
        sources = [("forearm", args.forearm_hand, args.point), ("upper_arm", args.upper_arm_hand, args.point),
                   ("upper_arm_back", args.upper_arm_hand, args.back_point)]
        stream = WeartImuStream([], pipe.on_sample, calibrate=args.calibrate, sources=sources,
                                start_mode=args.start_mode)
        title = (f"live: forearm = {args.forearm_hand} glove, upper arm = {args.upper_arm_hand} glove "
                 f"{args.point} + {args.back_point}")
        input("Strap the modules and the fingertip, sit against the backrest, "
              "let the arm hang down still and press Enter...")

    from matplotlib.animation import FuncAnimation

    publisher = None
    try:
        stream.start()
        if args.ros_publish:
            publisher = RosArmPublisher(args.ros_topic, args.max_imu_age_s)
        view = ArmView(pipe, args, title, stream, publisher)
        view.anim = FuncAnimation(view.fig, view.update, interval=50, cache_frame_data=False)
        plotting.show()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if publisher is not None:
                publisher.close()
        finally:
            stream.stop()

    pipe.process()
    print(f"{len(pipe.raw_rows)} samples | " + " ".join(f"{s} {r:.1f} Hz" for s, r in pipe.rates().items()))
    if pipe.joints is not None:
        print(f"last wrist position {np.round(pipe.joints[2] * 100, 1)} cm")
    save = not args.no_save and (args.out is not None or not args.replay)
    if save and pipe.raw_rows:
        out = args.out or HERE / "results" / f"arm_dual_live_{datetime.now():%Y%m%d_%H%M%S}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = pipe.raw_rows[0][0].host_time
        write_csv(out, pipe.raw_rows, t0)
        events_path(out).write_text(json.dumps([(h - t0, k) for h, k in pipe.key_log]) + "\n")
        print(f"saved {out} (+ {events_path(out).name})\n  replay: python3 live_arm_tracker_dual.py --replay {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
