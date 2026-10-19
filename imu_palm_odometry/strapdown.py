#!/usr/bin/env python3
"""Palm position estimators that double-integrate one IMU.

Every estimator is a streaming object (PalmEstimator.update, one sample at
a time) so the very same code runs in the simulation, in the offline
analysis and live on the glove (live_palm_tracker.py).

    naive   gyro -> orientation, rotate accel to world, remove gravity,
            integrate twice. Only the startup alignment is applied.
    damped  naive + velocity leak (v *= exp(-dt/tau)). Bounds velocity
            drift but also shrinks slow real motions.
    zupt    naive + Zero-velocity UPdaTes: when the hand is detected still,
            velocity is reset to zero, roll/pitch are re-levelled from
            gravity and the gyro bias is re-estimated.
    ekf     15-state error-state Kalman filter (position, velocity,
            attitude, accel bias, gyro bias) corrected with zero velocity,
            zero angular rate and gravity whenever the hand is still.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from imu_model import ImuErrorModel, so3_exp, skew


METHODS = ("naive", "damped", "zupt", "ekf")


@dataclass
class EstimatorConfig:
    align_s: float = 3.0                         # still time at startup used for alignment
    stationary_window_s: float = 0.2             # stillness must hold for this long
    stationary_acc_tol: float = 0.3              # m/s^2, | |f| - g_ref |
    stationary_acc_std: float = 0.12             # m/s^2, per-axis std of f inside the window
    stationary_gyro_tol: float = float(np.deg2rad(10.0))  # rad/s, |w - b_g|
    damping_tau_s: float = 1.0
    releveling_gain: float = 0.02                # per still sample
    gyro_bias_gain: float = 0.001                # per still sample (slow: the hand still sways)
    # EKF process noise: should describe the real sensor (analyze_recording.py measures it).
    acc_noise_density: float = 1.5e-3
    gyro_noise_density: float = float(np.deg2rad(0.01))
    acc_bias_rw: float = 2e-4
    gyro_bias_rw: float = float(np.deg2rad(0.005))
    acc_bias_sigma: float = 0.15
    zupt_sigma: float = 0.02                     # m/s, how still "still" is
    still_rate_sigma: float = float(np.deg2rad(1.0))  # rad/s, residual wrist rotation while still
    gravity_sigma: float = 0.1                   # m/s^2, residual hand motion while still
    hold_sigma: float = 0.001                    # m, position anchor for the rest of a pause

    @classmethod
    def from_model(cls, model: ImuErrorModel, **overrides) -> "EstimatorConfig":
        # Never let the filter believe a noise term is exactly zero.
        cfg = cls(
            acc_noise_density=max(model.acc_noise_density, 1e-4),
            gyro_noise_density=max(model.gyro_noise_density, 1e-5),
            acc_bias_rw=max(model.acc_bias_rw, 1e-5),
            gyro_bias_rw=max(model.gyro_bias_rw, 1e-6),
            acc_bias_sigma=max(model.acc_bias_sigma, 0.01),
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


@dataclass
class Estimate:
    p: np.ndarray           # (N, 3) m
    v: np.ndarray           # (N, 3) m/s
    stationary: np.ndarray  # (N,) bool, what the detector decided
    k0: int                 # last alignment sample; p[:k0+1] == 0


@dataclass
class Alignment:
    k0: int
    R0: np.ndarray
    gyro_bias: np.ndarray
    g_ref: float            # gravity magnitude as this accelerometer sees it


def align(t: np.ndarray, acc: np.ndarray, gyro: np.ndarray, align_s: float) -> Alignment:
    """Level the IMU from the mean specific force; yaw is defined as zero.

    The hand is never perfectly still, so each gravity sample is rotated into
    the frame of the first sample with the gyro before averaging, and the
    levelled attitude is then propagated to the end of the window.
    """
    mask = (t - t[0]) <= align_s
    k0 = int(np.flatnonzero(mask)[-1])
    bg = gyro[mask].mean(axis=0)
    rel = np.eye(3)
    f = np.zeros(3)
    for k in range(k0 + 1):
        f += rel @ acc[k]
        if k < k0:
            rel = rel @ so3_exp((gyro[k] - bg) * (t[k + 1] - t[k]))
    f /= k0 + 1
    roll = np.arctan2(f[1], f[2])
    pitch = np.arctan2(-f[0], np.hypot(f[1], f[2]))
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return Alignment(
        k0=k0,
        R0=Ry @ Rx @ rel,
        gyro_bias=bg,
        g_ref=float(np.linalg.norm(acc[mask], axis=1).mean()),
    )


class StillnessDetector:
    """Causal detector: still if the whole trailing window is quiet.

    |f| alone misses horizontal accelerations (it changes by only a^2 / 2g),
    so the per-axis spread of f inside the window is tested as well. Motion
    at constant velocity remains invisible to any IMU-only detector.
    """

    def __init__(self, cfg: EstimatorConfig, al: Alignment, window: int):
        self.cfg = cfg
        self.g_ref = al.g_ref
        self.gyro_bias = al.gyro_bias
        self.window = max(2, window)
        self.acc = deque(maxlen=self.window)
        self.quiet = deque(maxlen=self.window)

    def update(self, acc: np.ndarray, gyro: np.ndarray) -> bool:
        cfg = self.cfg
        self.acc.append(acc)
        self.quiet.append(
            abs(float(np.linalg.norm(acc)) - self.g_ref) < cfg.stationary_acc_tol
            and float(np.linalg.norm(gyro - self.gyro_bias)) < cfg.stationary_gyro_tol
        )
        if len(self.acc) < self.window or not all(self.quiet):
            return False
        return bool(np.all(np.var(np.asarray(self.acc), axis=0) < cfg.stationary_acc_std**2))


class PalmEstimator:
    """Streaming palm position estimator.

    The first `cfg.align_s` seconds are buffered for alignment (the hand must
    be still); afterwards every update() integrates one sample. reset()
    starts a new alignment.
    """

    def __init__(self, method: str, cfg: EstimatorConfig):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}, choose from {METHODS}")
        self.method = method
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.buffer = []
        self.aligned = False
        self.align_still = []
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.still = False

    @property
    def align_progress(self) -> float:
        if self.aligned:
            return 1.0
        if not self.buffer:
            return 0.0
        return min(1.0, (self.buffer[-1][0] - self.buffer[0][0]) / self.cfg.align_s)

    def update(self, t: float, acc: np.ndarray, gyro: np.ndarray) -> np.ndarray:
        if not self.aligned:
            if not self.buffer or t - self.buffer[0][0] <= self.cfg.align_s:
                self.buffer.append((t, np.asarray(acc, float), np.asarray(gyro, float)))
                return self.p
            self._finish_alignment()
        self._step(t, np.asarray(acc, float), np.asarray(gyro, float))
        return self.p

    def _finish_alignment(self) -> None:
        cfg = self.cfg
        t = np.array([b[0] for b in self.buffer])
        acc = np.array([b[1] for b in self.buffer])
        gyro = np.array([b[2] for b in self.buffer])
        al = align(t, acc, gyro, cfg.align_s)
        dt = np.median(np.diff(t)) if len(t) > 1 else 0.01
        self.detector = StillnessDetector(cfg, al, int(round(cfg.stationary_window_s / max(dt, 1e-4))))
        self.align_still = [self.detector.update(a, g) for a, g in zip(acc, gyro)]
        self.still = self.align_still[-1]
        self.g_w = np.array([0.0, 0.0, -al.g_ref])
        self.R = al.R0.copy()
        self.bg = al.gyro_bias.copy()
        self.ba = np.zeros(3)
        self.t_prev = t[-1]
        self.gyro_prev = gyro[-1]
        self.a_prev = self.R @ acc[-1] + self.g_w
        self.k0 = len(t) - 1
        self.buffer = []
        self.aligned = True
        if self.method == "ekf":
            self._init_ekf(fs=1.0 / max(dt, 1e-4), n_align=len(t))

    def _init_ekf(self, fs: float, n_align: int) -> None:
        cfg = self.cfg
        I3 = np.eye(3)
        # Error state [dp, dv, dtheta, dba, dbg]. At alignment a horizontal accel
        # bias is indistinguishable from a tilt: dtheta = [f]x dba / |f|^2.
        f0 = self.R.T @ (-self.g_w)
        J = skew(f0) / (f0 @ f0)
        Sb = cfg.acc_bias_sigma**2 * I3
        P = np.zeros((15, 15))
        P[0:6, 0:6] = 1e-8 * np.eye(6)
        P[6:9, 6:9] = J @ Sb @ J.T + np.diag([1e-8, 1e-8, 1e-8])
        P[6:9, 9:12] = J @ Sb
        P[9:12, 6:9] = (J @ Sb).T
        P[9:12, 9:12] = Sb
        P[12:15, 12:15] = (cfg.gyro_noise_density**2 * fs / max(n_align, 1) + 1e-10) * I3
        self.P = P
        gyro_var = cfg.gyro_noise_density**2 * fs
        # Rows: zero velocity, zero rate, gravity, and (after the first still
        # sample of a pause) position held at the anchor. Without the anchor the
        # cross-covariances let every still update push the position around.
        self.H = np.zeros((12, 15))
        self.H[0:3, 3:6] = I3
        self.H[3:6, 12:15] = I3
        self.H[6:9, 9:12] = I3
        self.H[9:12, 0:3] = I3
        self.Rm = np.diag([cfg.zupt_sigma**2] * 3 + [gyro_var + cfg.still_rate_sigma**2] * 3
                          + [cfg.gravity_sigma**2] * 3 + [cfg.hold_sigma**2] * 3)
        self.p_hold = None

    def _step(self, t: float, acc: np.ndarray, gyro: np.ndarray) -> None:
        self.still = self.detector.update(acc, gyro)
        dt = t - self.t_prev
        gyro_prev = self.gyro_prev
        self.t_prev, self.gyro_prev = t, gyro
        if dt <= 0.0:
            return
        if self.method == "ekf":
            self._step_ekf(dt, acc, gyro, gyro_prev)
            return

        cfg = self.cfg
        self.R = self.R @ so3_exp((gyro_prev - self.bg) * dt)
        zupt = self.method == "zupt" and self.still
        if zupt:
            self.bg += cfg.gyro_bias_gain * (gyro - self.bg)
            u = self.R @ acc
            u /= np.linalg.norm(u)
            self.R = so3_exp(cfg.releveling_gain * np.cross(u, np.array([0.0, 0.0, 1.0]))) @ self.R

        a = self.R @ acc + self.g_w
        v_new = self.v + 0.5 * (self.a_prev + a) * dt
        if self.method == "damped":
            v_new *= np.exp(-dt / cfg.damping_tau_s)
        if zupt:
            v_new = np.zeros(3)
        self.p = self.p + 0.5 * (self.v + v_new) * dt
        self.v = v_new
        self.a_prev = a

    def _step_ekf(self, dt, acc, gyro, gyro_prev) -> None:
        cfg = self.cfg
        I3 = np.eye(3)
        w = gyro_prev - self.bg
        self.R = self.R @ so3_exp(w * dt)
        f = acc - self.ba
        a = self.R @ f + self.g_w
        v_new = self.v + 0.5 * (self.a_prev + a) * dt
        self.p = self.p + 0.5 * (self.v + v_new) * dt
        self.v = v_new

        F = np.eye(15)
        F[0:3, 3:6] = I3 * dt
        F[3:6, 6:9] = -self.R @ skew(f) * dt
        F[3:6, 9:12] = -self.R * dt
        F[6:9, 6:9] = so3_exp(-w * dt)
        F[6:9, 12:15] = -I3 * dt
        q = np.concatenate([
            np.zeros(3),
            np.full(3, cfg.acc_noise_density**2 * dt),
            np.full(3, cfg.gyro_noise_density**2 * dt),
            np.full(3, cfg.acc_bias_rw**2 * dt),
            np.full(3, cfg.gyro_bias_rw**2 * dt),
        ])
        P = F @ self.P @ F.T + np.diag(q)

        if not self.still:
            self.p_hold = None
        else:
            hold = self.p_hold is not None
            n = 12 if hold else 9
            H, Rm = self.H[:n], self.Rm[:n, :n]
            u = self.R.T @ (-self.g_w)
            H[6:9, 6:9] = skew(u)
            r = [-self.v, gyro - self.bg, acc - (u + self.ba)]
            if hold:
                r.append(self.p_hold - self.p)
            r = np.concatenate(r)
            S = H @ P @ H.T + Rm
            K = np.linalg.solve(S, H @ P).T
            dx = K @ r
            IKH = np.eye(15) - K @ H
            P = IKH @ P @ IKH.T + K @ Rm @ K.T
            self.p = self.p + dx[0:3]
            self.v = self.v + dx[3:6]
            self.R = self.R @ so3_exp(dx[6:9])
            self.ba = self.ba + dx[9:12]
            self.bg = self.bg + dx[12:15]
            a = self.R @ (acc - self.ba) + self.g_w
            if not hold:
                self.p_hold = self.p.copy()

        self.P = P
        self.a_prev = a


def run_estimator(method: str, t, acc, gyro, cfg: EstimatorConfig) -> Estimate:
    """Batch helper: feeds a whole recording through a PalmEstimator."""
    est = PalmEstimator(method, cfg)
    n = len(t)
    p = np.zeros((n, 3))
    v = np.zeros((n, 3))
    still = np.zeros(n, bool)
    for k in range(n):
        est.update(t[k], acc[k], gyro[k])
        p[k], v[k], still[k] = est.p, est.v, est.still
    if not est.aligned:
        raise ValueError(f"recording shorter than the {cfg.align_s:g} s alignment")
    still[: est.k0 + 1] = est.align_still
    return Estimate(p=p, v=v, stationary=still, k0=est.k0)
