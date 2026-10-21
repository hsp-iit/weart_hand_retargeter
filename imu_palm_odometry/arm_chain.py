#!/usr/bin/env python3
"""Wrist position from two IMUs on the arm (case B), without double integration.

    glove 1 (right glove)  on the forearm, just above the wrist joint
    glove 2 (left glove)   on the outer upper arm, 3-6 cm above the elbow
    fixed point            the shoulder (torso against a backrest)

Each IMU only needs its orientation, from a gyro + gravity complementary
filter (AttitudeFilter). The wrist is then

    wrist = shoulder + L_upper_arm * x_upper_arm + L_forearm * x_forearm

where x_* is the direction of each segment's long axis in a common world
frame. Two calibration poses tell how each module sits on its segment and
give both IMUs the same heading:

    pose "down"     arm hanging straight down, still (also used to align)
    pose "forward"  arm straight forward, horizontal, palm down

World frame: origin at the shoulder, x forward (pose "forward"), z up,
y = z x x (to the left). Segment frame: x along the segment toward the
hand, z = back of the hand side in pose "forward", y = z x x.

Heading drifts slowly (no magnetometer): hold pose "forward" again and run
a heading reset every few minutes.

The same ArmTracker runs in simulate_arm.py and live_arm_tracker.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imu_model import G, so3_exp


SEGMENTS = ("upper_arm", "forearm")
EZ = np.array([0.0, 0.0, 1.0])
DOWN = np.array([0.0, 0.0, -1.0])


@dataclass
class ArmConfig:
    upper_arm_m: float = 0.30        # shoulder joint centre -> elbow joint centre
    forearm_m: float = 0.26          # elbow joint centre -> wrist joint centre
    align_s: float = 3.0             # still time at start (arm hanging) for bias + tilt
    capture_s: float = 1.0           # averaging time of a calibration pose
    kp: float = 0.3                  # gravity correction gain [1/s]
    ki: float = 0.005                # gyro bias learning gain
    acc_gate: float = 0.05 * G       # no gravity correction when | |f| - g | exceeds this
    still_rate: float = float(np.deg2rad(10.0))  # rad/s, a pose is captured only below this
    max_forward_tilt_deg: float = 20.0  # pose forward rejected if a segment is further from horizontal


def level_from_gravity(f: np.ndarray) -> np.ndarray:
    """Body -> world rotation with zero yaw whose world z is along the measured up."""
    roll = np.arctan2(f[1], f[2])
    pitch = np.arctan2(-f[0], np.hypot(f[1], f[2]))
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return Ry @ Rx


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def orthonormalize(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt


class AttitudeFilter:
    """Orientation of one IMU: gyro integration corrected toward gravity (Mahony).

    Roll and pitch stay bounded because gravity is always observable; yaw is
    gyro-only and drifts slowly. The first `align_s` seconds must be still.
    """

    def __init__(self, cfg: ArmConfig):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.buffer = []
        self.aligned = False
        self.R = np.eye(3)            # sensor -> this filter's own z-up frame
        self.bias = np.zeros(3)
        self.g_ref = G
        self.t_prev = None
        self.gyro_prev = None
        self.steps = 0

    @property
    def progress(self) -> float:
        if self.aligned:
            return 1.0
        if not self.buffer:
            return 0.0
        return min(1.0, (self.buffer[-1][0] - self.buffer[0][0]) / self.cfg.align_s)

    def update(self, t: float, acc: np.ndarray, gyro: np.ndarray) -> None:
        cfg = self.cfg
        if not self.aligned:
            self.buffer.append((t, acc, gyro))
            if t - self.buffer[0][0] < cfg.align_s:
                return
            A = np.array([b[1] for b in self.buffer])
            W = np.array([b[2] for b in self.buffer])
            self.R = level_from_gravity(A.mean(axis=0))
            self.bias = W.mean(axis=0)
            self.g_ref = float(np.linalg.norm(A, axis=1).mean())
            self.t_prev = t
            self.gyro_prev = gyro
            self.aligned = True
            self.buffer = []
            return

        dt = t - self.t_prev
        gyro_prev = self.gyro_prev
        self.t_prev, self.gyro_prev = t, gyro
        if dt <= 0.0:
            return
        # Same convention as strapdown.py: a sample's rate holds until the next sample.
        w = gyro_prev - self.bias
        n = float(np.linalg.norm(acc))
        dev = abs(n - self.g_ref)
        if n > 0.0 and dev < cfg.acc_gate:
            k = 1.0 - dev / cfg.acc_gate
            e = np.cross(acc / n, self.R.T @ EZ)
            w = w + cfg.kp * k * e
            self.bias = self.bias - cfg.ki * k * e * dt
        self.R = self.R @ so3_exp(w * dt)
        self.steps += 1
        if self.steps % 200 == 0:
            self.R = orthonormalize(self.R)


class ArmTracker:
    """Attitude filters + calibration + forward kinematics of the arm.

    `sensors` maps each IMU name to the segment it is strapped to; by default
    one IMU per segment, named like the segment. Several IMUs on the same
    segment each get their own filter and calibration, and the segment
    orientation is their weighted average (`weights`, default equal).
    """

    def __init__(self, cfg: ArmConfig, sensors: dict | None = None, weights: dict | None = None):
        self.cfg = cfg
        self.sensors = dict(sensors) if sensors else {s: s for s in SEGMENTS}
        missing = [seg for seg in SEGMENTS if seg not in self.sensors.values()]
        if missing:
            raise ValueError(f"no IMU on segment(s) {missing}")
        self.weights = {n: 1.0 for n in self.sensors}
        self.weights.update(weights or {})
        self.filters = {n: AttitudeFilter(cfg) for n in self.sensors}
        self.reset_calibration()

    # -- state -----------------------------------------------------------------
    def reset(self) -> None:
        for f in self.filters.values():
            f.reset()
        self.reset_calibration()

    def reset_calibration(self) -> None:
        self.axis = {}        # per IMU: segment long axis in sensor coordinates
        self.mount = {}       # per IMU: segment -> sensor rotation (columns: segment axes in sensor coords)
        self.heading = {}     # per IMU: yaw that maps its filter frame onto the common world frame
        self.capture = None
        self.down_done = False
        self.forward_done = False
        self.report = ""

    @property
    def aligned(self) -> bool:
        return all(f.aligned for f in self.filters.values())

    @property
    def ready(self) -> bool:
        return self.forward_done

    @property
    def stage(self) -> str:
        if not self.aligned:
            return "aligning"
        if self.capture is not None:
            return f"capturing_{self.capture['kind']}"
        if not self.down_done:
            return "need_down"
        if not self.forward_done:
            return "need_forward"
        return "tracking"

    # -- input -----------------------------------------------------------------
    def update(self, sensor: str, t: float, acc: np.ndarray, gyro: np.ndarray) -> None:
        f = self.filters[sensor]
        f.update(t, acc, gyro)
        if self.capture is not None and f.aligned:
            if np.linalg.norm(gyro - f.bias) > self.cfg.still_rate:
                # Still moving into the pose: restart the averaging window.
                for d in self.capture["data"].values():
                    d.clear()
                self.capture["moving"] = True
                return
            self.capture["moving"] = False
            data = self.capture["data"][sensor]
            data.append((t, f.R.copy()))
            if all(len(d) > 1 and d[-1][0] - d[0][0] >= self.cfg.capture_s
                   for d in self.capture["data"].values()):
                self._finish_capture()
        elif self.aligned and not self.down_done and self.capture is None:
            # Alignment happens in pose "down": capture it right away.
            self.start_capture("down")

    def start_capture(self, kind: str) -> bool:
        """kind: 'down', 'forward' (full calibration) or 'heading' (yaw only, pose forward)."""
        if kind not in ("down", "forward", "heading"):
            raise ValueError(kind)
        if not self.aligned or (kind != "down" and not self.down_done):
            return False
        if kind == "heading" and not self.forward_done:
            kind = "forward"
        self.capture = {"kind": kind, "data": {n: [] for n in self.sensors}, "moving": False}
        return True

    def _finish_capture(self) -> None:
        kind = self.capture["kind"]
        data = {s: np.array([R for _, R in d]) for s, d in self.capture["data"].items()}
        self.capture = None
        if kind == "down":
            for s in self.sensors:
                a = np.einsum("nji,j->ni", data[s], DOWN).mean(axis=0)
                self.axis[s] = a / np.linalg.norm(a)
            self.down_done = True
            self.forward_done = False
            self.report = "pose down captured"
            return
        v = {s: np.einsum("nij,j->ni", data[s], self.axis[s]).mean(axis=0) for s in self.sensors}
        tilt = {s: float(np.degrees(np.arctan2(v[s][2], np.hypot(v[s][0], v[s][1])))) for s in self.sensors}
        lines = [f"{s} {tilt[s]:+.0f}° from horizontal" for s in self.sensors]
        if max(abs(x) for x in tilt.values()) > self.cfg.max_forward_tilt_deg:
            # Heading from a near-vertical segment is meaningless: keep the old calibration.
            self.report = (f"pose {kind} REJECTED ({', '.join(lines)}): raise the arm straight "
                           f"forward to shoulder height, hold still, press the key again")
            return
        for s in self.sensors:
            a = self.axis[s]
            self.heading[s] = -np.arctan2(v[s][1], v[s][0])
            if kind == "forward":
                c = np.einsum("nji,j->ni", data[s], EZ).mean(axis=0)
                c = c - (c @ a) * a
                c /= np.linalg.norm(c)
                self.mount[s] = np.column_stack([a, np.cross(c, a), c])
        self.forward_done = True
        self.report = f"pose {kind} captured: " + ", ".join(lines)

    # -- output ----------------------------------------------------------------
    def sensor_R(self, sensor: str) -> np.ndarray:
        """Segment -> world rotation as seen by one IMU."""
        return rot_z(self.heading[sensor]) @ self.filters[sensor].R @ self.mount[sensor]

    def segment_sensors(self, segment: str) -> list:
        return [n for n, s in self.sensors.items() if s == segment]

    def segment_R(self, segment: str) -> np.ndarray:
        """Segment -> world rotation (x along the segment toward the hand)."""
        names = self.segment_sensors(segment)
        if len(names) == 1:
            return self.sensor_R(names[0])
        # Weighted chordal mean of the per-IMU estimates (exact for equal rotations).
        M = sum(self.weights[n] * self.sensor_R(n) for n in names)
        return orthonormalize(M)

    def disagreement_deg(self, segment: str) -> float:
        """Largest angle between the long axes the IMUs of one segment report."""
        axes = [self.sensor_R(n)[:, 0] for n in self.segment_sensors(segment)]
        worst = 0.0
        for i in range(len(axes)):
            for j in range(i + 1, len(axes)):
                worst = max(worst, float(np.degrees(np.arccos(np.clip(axes[i] @ axes[j], -1.0, 1.0)))))
        return worst

    def joints(self):
        """Shoulder, elbow and wrist positions in the world frame [m]."""
        shoulder = np.zeros(3)
        elbow = shoulder + self.cfg.upper_arm_m * self.segment_R("upper_arm")[:, 0]
        wrist = elbow + self.cfg.forearm_m * self.segment_R("forearm")[:, 0]
        return shoulder, elbow, wrist

    def elbow_angle_deg(self) -> float:
        a = self.segment_R("upper_arm")[:, 0]
        b = self.segment_R("forearm")[:, 0]
        return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))
