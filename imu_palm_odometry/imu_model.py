#!/usr/bin/env python3
"""Ground-truth palm trajectories and a MEMS IMU error model.

All quantities are SI (m, s, rad). The world frame is z-up with gravity along
-z; R maps IMU-body vectors into the world frame. The accelerometer measures
specific force f = R^T (a - g), so a still IMU reads +|g| along world up.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np


G = 9.80665
GRAVITY_W = np.array([0.0, 0.0, -G])

# Ground truth is generated on a grid this many times finer than the IMU rate
# so the numerical derivatives are much more accurate than the integrator.
OVERSAMPLE = 10

SCENARIOS = ("static", "reach", "pick_place", "slow", "continuous")


# --------------------------------------------------------------------------
# SO(3) helpers
# --------------------------------------------------------------------------

def skew(w: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -w[2], w[1]],
        [w[2], 0.0, -w[0]],
        [-w[1], w[0], 0.0],
    ])


def so3_exp(w: np.ndarray) -> np.ndarray:
    th = float(np.sqrt(w @ w))
    K = skew(w)
    if th < 1e-9:
        return np.eye(3) + K
    return np.eye(3) + (np.sin(th) / th) * K + ((1.0 - np.cos(th)) / th**2) * (K @ K)


def so3_log_batch(R: np.ndarray) -> np.ndarray:
    """Rotation vectors of a stack of rotation matrices (N, 3, 3) -> (N, 3)."""
    cos = np.clip((np.trace(R, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
    th = np.arccos(cos)
    vee = np.stack([
        R[:, 2, 1] - R[:, 1, 2],
        R[:, 0, 2] - R[:, 2, 0],
        R[:, 1, 0] - R[:, 0, 1],
    ], axis=1)
    sin = np.sin(th)
    factor = np.where(th < 1e-6, 0.5, th / (2.0 * np.where(sin == 0.0, 1.0, sin)))
    return vee * factor[:, None]


def rpy_to_R(rpy: np.ndarray) -> np.ndarray:
    """Rz(yaw) Ry(pitch) Rx(roll) for an (N, 3) array of [roll, pitch, yaw]."""
    r, p, y = rpy[:, 0], rpy[:, 1], rpy[:, 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    R = np.empty((len(rpy), 3, 3))
    R[:, 0, 0] = cy * cp
    R[:, 0, 1] = cy * sp * sr - sy * cr
    R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp
    R[:, 1, 1] = sy * sp * sr + cy * cr
    R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp
    R[:, 2, 1] = cp * sr
    R[:, 2, 2] = cp * cr
    return R


# --------------------------------------------------------------------------
# Ground-truth trajectories
# --------------------------------------------------------------------------

@dataclass
class Trajectory:
    t: np.ndarray           # (N,) s, sampled at the IMU rate
    p: np.ndarray           # (N, 3) m, palm position in world
    a: np.ndarray           # (N, 3) m/s^2, palm acceleration in world
    R: np.ndarray           # (N, 3, 3) body -> world
    segment_id: np.ndarray  # (N,) index of the deliberate movement, -1 while holding
    align_s: float          # initial still period available for alignment
    name: str


def _min_jerk(t: np.ndarray, knots_t: np.ndarray, knots_q: np.ndarray):
    """Piecewise minimum-jerk interpolation through knots (zero vel/acc at each knot)."""
    seg = np.clip(np.searchsorted(knots_t, t, side="right") - 1, 0, len(knots_t) - 2)
    T = knots_t[seg + 1] - knots_t[seg]
    tau = np.clip((t - knots_t[seg]) / np.where(T > 0, T, 1.0), 0.0, 1.0)
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    dq = knots_q[seg + 1] - knots_q[seg]
    q = knots_q[seg] + s[:, None] * dq
    moving = (np.linalg.norm(dq, axis=1) > 1e-9) & (tau > 0.0) & (tau < 1.0)
    return q, seg, moving


def _sway(t: np.ndarray, rng: np.random.Generator, sway_mm: float, align_s: float):
    """Involuntary hand motion: slow postural sway plus ~10 Hz physiological tremor.

    During alignment the hand rests on a table, so sway fades in afterwards.
    """
    dp = np.zeros((len(t), 3))
    drpy = np.zeros((len(t), 3))
    if sway_mm <= 0.0:
        return dp, drpy
    for axis in range(3):
        for _ in range(3):
            f = rng.uniform(0.1, 0.8)
            dp[:, axis] += (sway_mm * 1e-3 / 3.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        f = rng.uniform(8.0, 12.0)
        dp[:, axis] += 0.02e-3 * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        f = rng.uniform(0.2, 1.0)
        drpy[:, axis] += np.deg2rad(0.3 * sway_mm) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    tau = np.clip((t - align_s) / 0.5, 0.0, 1.0)
    env = (10 * tau**3 - 15 * tau**4 + 6 * tau**5)[:, None]
    return env * dp, env * drpy


def _knots(name: str, duration_s: float, align_s: float, rng: np.random.Generator):
    """Waypoints [t, x, y, z, roll, pitch, yaw] for the min-jerk scenarios."""
    q0 = np.array([0.0, 0.0, 0.0, np.deg2rad(5.0), np.deg2rad(-10.0), 0.0])
    knots = [(0.0, q0), (align_s, q0)]
    t = align_s
    q = q0.copy()

    def add(dt, target):
        nonlocal t, q
        t += dt
        q = np.asarray(target, dtype=float)
        knots.append((t, q.copy()))

    if name == "static":
        add(duration_s - align_s, q0)
    elif name == "reach":
        far = q0 + np.array([0.30, 0.05, 0.08, 0.0, np.deg2rad(20.0), np.deg2rad(15.0)])
        while t < duration_s:
            add(1.0, far)
            add(1.5, far)
            add(1.0, q0)
            add(1.5, q0)
    elif name == "pick_place":
        while t < duration_s:
            target = np.concatenate([
                rng.uniform([-0.2, -0.2, -0.1], [0.2, 0.2, 0.15]),
                np.deg2rad(rng.uniform([-35, -35, -45], [35, 35, 45])),
            ])
            dist = np.linalg.norm(target[:3] - q[:3])
            add(float(np.clip(dist / 0.35, 0.6, 2.5)) + 0.3, target)
            add(rng.uniform(0.4, 2.0), target)
    elif name == "slow":
        # ~3 cm/s drags: the hardest case for a stillness detector.
        direction = 1.0
        while t < duration_s:
            target = q + np.array([0.15 * direction, 0.0, 0.0, 0.0, 0.0, 0.0])
            add(5.0, target)
            add(2.0, target)
            direction = -direction
    else:
        raise ValueError(f"unknown min-jerk scenario: {name}")
    return np.array([k[0] for k in knots]), np.array([k[1] for k in knots])


def make_scenario(
    name: str,
    duration_s: float,
    rate_hz: float,
    rng: np.random.Generator,
    align_s: float = 3.0,
    sway_mm: float = 1.0,
) -> Trajectory:
    dt_fine = 1.0 / (rate_hz * OVERSAMPLE)
    n_fine = int(round(duration_s / dt_fine)) + 1
    tf = np.arange(n_fine) * dt_fine

    if name == "continuous":
        # Figure-eight with wrist rotation and no pauses after alignment.
        tau = np.clip((tf - align_s) / 2.0, 0.0, 1.0)
        env = (10 * tau**3 - 15 * tau**4 + 6 * tau**5)[:, None]
        tm = tf - align_s
        p = env * np.stack([
            0.15 * np.sin(2 * np.pi * tm / 4.0),
            0.08 * np.sin(4 * np.pi * tm / 4.0),
            0.05 * np.sin(2 * np.pi * tm / 6.0),
        ], axis=1)
        rpy = np.array([np.deg2rad(5.0), np.deg2rad(-10.0), 0.0]) + env * np.deg2rad(np.stack([
            15 * np.sin(2 * np.pi * tm / 5.0),
            10 * np.sin(2 * np.pi * tm / 7.0),
            20 * np.sin(2 * np.pi * tm / 4.0),
        ], axis=1))
        seg = np.full(n_fine, -1)
    else:
        kt, kq = _knots(name, duration_s, align_s, rng)
        q, seg_idx, moving = _min_jerk(tf, kt, kq)
        p, rpy = q[:, :3], q[:, 3:]
        seg = np.where(moving, seg_idx, -1)

    dp, drpy = _sway(tf, rng, sway_mm, align_s)
    p = p + dp
    rpy = rpy + drpy

    a = np.gradient(np.gradient(p, dt_fine, axis=0), dt_fine, axis=0)
    sl = slice(None, None, OVERSAMPLE)
    return Trajectory(
        t=tf[sl], p=p[sl], a=a[sl], R=rpy_to_R(rpy[sl]),
        segment_id=seg[sl], align_s=align_s, name=name,
    )


# --------------------------------------------------------------------------
# IMU error model
# --------------------------------------------------------------------------

@dataclass
class ImuErrorModel:
    """Per-axis 1-sigma error terms of a MEMS IMU. Defaults = a typical consumer part."""

    rate_hz: float = 100.0
    acc_noise_density: float = 1.5e-3            # m/s^2/sqrt(Hz)   (~150 ug/sqrt(Hz))
    acc_bias_sigma: float = 0.15                 # m/s^2 turn-on bias (~15 mg)
    acc_bias_rw: float = 2e-4                    # m/s^2/sqrt(s)    bias random walk
    acc_scale_sigma: float = 0.01                # fraction
    acc_misalign_sigma: float = float(np.deg2rad(0.5))  # rad, cross-axis
    acc_quant: float = 0.0                       # m/s^2 per LSB, 0 = none
    gyro_noise_density: float = float(np.deg2rad(0.01))  # rad/s/sqrt(Hz)
    gyro_bias_sigma: float = float(np.deg2rad(1.0))      # rad/s turn-on bias
    gyro_bias_rw: float = float(np.deg2rad(0.005))       # rad/s/sqrt(s)
    gyro_scale_sigma: float = 0.01
    gyro_misalign_sigma: float = float(np.deg2rad(0.5))
    gyro_quant: float = 0.0                      # rad/s per LSB
    timestamp_res_s: float = 1e-3                # timestamp quantization
    timestamp_jitter_s: float = 0.0              # timestamp noise
    drop_prob: float = 0.0                       # probability of losing a sample

    def to_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> "ImuErrorModel":
        data = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in data.items() if k in known})

    def only(self, source: str) -> "ImuErrorModel":
        """Copy of this model where every error term is zero except `source`."""
        keep = set(ERROR_SOURCES[source])
        zeroed = {f.name: 0.0 for f in fields(self) if f.name != "rate_hz" and f.name not in keep}
        return replace(self, **zeroed)


ERROR_SOURCES = {
    "acc noise": ("acc_noise_density",),
    "acc bias": ("acc_bias_sigma", "acc_bias_rw"),
    "acc scale/misalign": ("acc_scale_sigma", "acc_misalign_sigma"),
    "gyro noise": ("gyro_noise_density",),
    "gyro bias": ("gyro_bias_sigma", "gyro_bias_rw"),
    "gyro scale/misalign": ("gyro_scale_sigma", "gyro_misalign_sigma"),
    "quantization": ("acc_quant", "gyro_quant"),
    "timing": ("timestamp_res_s", "timestamp_jitter_s", "drop_prob"),
}

PRESETS = {
    "ideal": ImuErrorModel(**{f.name: 0.0 for f in fields(ImuErrorModel) if f.name != "rate_hz"}),
    # After a careful multi-pose accelerometer calibration.
    "calibrated": ImuErrorModel(
        acc_bias_sigma=0.02, acc_scale_sigma=0.002, acc_misalign_sigma=float(np.deg2rad(0.1)),
        gyro_scale_sigma=0.002, gyro_misalign_sigma=float(np.deg2rad(0.1)),
    ),
    "typical": ImuErrorModel(),
    # Uncalibrated, noisy, coarse resolution, wireless link with jitter and drops.
    "poor": ImuErrorModel(
        acc_noise_density=4e-3, acc_bias_sigma=0.4, acc_bias_rw=1e-3, acc_scale_sigma=0.02,
        acc_quant=1e-3 * G, gyro_noise_density=float(np.deg2rad(0.02)),
        gyro_bias_rw=float(np.deg2rad(0.02)), gyro_scale_sigma=0.02,
        gyro_quant=float(np.deg2rad(0.06)), timestamp_jitter_s=2e-3, drop_prob=0.02,
    ),
}


@dataclass
class ImuData:
    t: np.ndarray     # (M,) timestamps seen by the estimator, s
    acc: np.ndarray   # (M, 3) specific force, m/s^2, body frame
    gyro: np.ndarray  # (M, 3) angular rate, rad/s, body frame
    idx: np.ndarray   # (M,) index of each sample in the ground-truth trajectory


def _sensor_matrix(rng, scale_sigma, misalign_sigma) -> np.ndarray:
    M = np.eye(3) + np.diag(rng.normal(0.0, scale_sigma, 3))
    off = rng.normal(0.0, misalign_sigma, (3, 3))
    np.fill_diagonal(off, 0.0)
    return M + off


def simulate_imu(traj: Trajectory, model: ImuErrorModel, rng: np.random.Generator) -> ImuData:
    n = len(traj.t)
    dt = 1.0 / model.rate_hz

    f_true = np.einsum("nji,nj->ni", traj.R, traj.a - GRAVITY_W)
    rel = np.einsum("nji,njk->nik", traj.R[:-1], traj.R[1:])
    w_true = np.vstack([so3_log_batch(rel) / dt, np.zeros((1, 3))])
    w_true[-1] = w_true[-2]

    def corrupt(x, noise, bias, bias_rw, scale, misalign, quant):
        M = _sensor_matrix(rng, scale, misalign)
        b = rng.normal(0.0, bias, 3) + np.cumsum(rng.normal(0.0, bias_rw * np.sqrt(dt), (n, 3)), axis=0)
        y = x @ M.T + b + rng.normal(0.0, noise * np.sqrt(model.rate_hz), (n, 3))
        if quant > 0.0:
            y = np.round(y / quant) * quant
        return y

    acc = corrupt(f_true, model.acc_noise_density, model.acc_bias_sigma, model.acc_bias_rw,
                  model.acc_scale_sigma, model.acc_misalign_sigma, model.acc_quant)
    gyro = corrupt(w_true, model.gyro_noise_density, model.gyro_bias_sigma, model.gyro_bias_rw,
                   model.gyro_scale_sigma, model.gyro_misalign_sigma, model.gyro_quant)

    stamps = traj.t + rng.normal(0.0, model.timestamp_jitter_s, n)
    if model.timestamp_res_s > 0.0:
        stamps = np.round(stamps / model.timestamp_res_s) * model.timestamp_res_s
    stamps = np.maximum.accumulate(stamps)

    keep = rng.random(n) >= model.drop_prob
    keep[0] = True
    idx = np.flatnonzero(keep)
    return ImuData(t=stamps[idx], acc=acc[idx], gyro=gyro[idx], idx=idx)
