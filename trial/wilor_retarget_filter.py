"""WiLoR -> filtered Panda end-effector pose and XHand fingertip targets.

Requires: numpy, scipy. Does NOT issue robot commands.
Coordinate assumptions:
 * landmarks: 21x3 WiLoR 3D joints, in one consistent Euclidean frame,
   already unmirrored/corrected for handedness by the caller.
 * wrist_camera_xyz: metric wrist position in the RealSense color optical frame.
 * T_base_ee0: safe initial Panda end-effector pose in base frame.
 * Camera directions and robot directions need deliberate mapping using R_map.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

TIP_IDS = [4, 8, 12, 16, 20]


def unit(v):
    norm = np.linalg.norm(v)
    if norm < 1e-8:
        raise ValueError('Degenerate hand landmark geometry')
    return v / norm


def palm_rotation(P):
    """Columns: +x index -> pinky, +y wrist -> knuckles, +z palm normal.

    Signs of +z depend on whether input is left/right hand. Rotation is
    orthonormal and proper; perform side/calibration validation visually.
    """
    x = unit(P[17] - P[5])
    y0 = ((P[5] + P[9] + P[13] + P[17]) / 4.0) - P[0]
    y = unit(y0 - x * np.dot(y0, x))
    z = unit(np.cross(x, y))
    return np.column_stack((x, y, z))


class OneEuro:
    def __init__(self, min_cutoff=1.2, beta=0.04, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x = None
        self.dx = None

    @staticmethod
    def alpha(dt, cutoff):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return dt / (dt + tau)

    def update(self, x, dt):
        x = np.asarray(x, dtype=float)
        if self.x is None:
            self.x = x.copy()
            self.dx = np.zeros_like(x)
            return self.x.copy()
        dt = max(float(dt), 1e-4)
        d_raw = (x - self.x) / dt
        ad = self.alpha(dt, self.d_cutoff)
        self.dx = self.dx + ad * (d_raw - self.dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self.alpha(dt, cutoff)
        self.x = self.x + a * (x - self.x)
        return self.x.copy()


class PositionKalman:
    """3D position/velocity constant-velocity KF with variable dt."""
    def __init__(self, acceleration_std=1.0, measurement_std=0.008):
        self.a_std = acceleration_std
        self.measurement_std = measurement_std
        self.x = None
        self.P = None

    def update(self, z, dt):
        z = np.asarray(z, dtype=float).reshape(3)
        if self.x is None:
            self.x = np.r_[z, np.zeros(3)]
            self.P = np.diag([0.01**2]*3 + [0.3**2]*3)
            return z.copy()
        dt = max(float(dt), 1e-4)
        A = np.eye(6)
        A[:3, 3:] = np.eye(3) * dt
        G = np.vstack((np.eye(3)*(0.5*dt*dt), np.eye(3)*dt))
        Q = self.a_std**2 * (G @ G.T)
        self.x = A @ self.x
        self.P = A @ self.P @ A.T + Q
        H = np.c_[np.eye(3), np.zeros((3,3))]
        R = self.measurement_std**2 * np.eye(3)
        innov = z - H @ self.x
        K = np.linalg.solve((H @ self.P @ H.T + R).T,
                            (self.P @ H.T).T).T
        self.x += K @ innov
        I = np.eye(6)
        self.P = (I-K@H) @ self.P @ (I-K@H).T + K@R@K.T
        return self.x[:3].copy()


def slerp_matrix(old, new, alpha):
    # scipy guarantees continuous interpolation between SO(3) rotations.
    r = Rotation.from_matrix(np.stack((old, new), axis=0))
    return Slerp([0, 1], r)([float(np.clip(alpha, 0, 1))])[0].as_matrix()


@dataclass
class RetargetOutput:
    ee_target: np.ndarray               # (4,4), Panda base -> EE
    fingertips_palm: np.ndarray         # (5,3), WiLoR units in palm-local frame
    fingertips_normalized: np.ndarray   # (5,3), dimensionless, palm-width normalized
    wrist_camera_filtered: np.ndarray   # (3,), metric RealSense optical frame
    palm_rotation_filtered: np.ndarray  # (3,3), filtered hand orientation
    valid: bool
    status: str


class WiLoRRetargetFilter:
    def __init__(self, T_base_ee0, R_map=None, position_scale=1.0,
                 max_wrist_speed=1.5, orientation_cutoff_hz=1.5,
                 kalman_acceleration_std=0.6, kalman_measurement_std=0.012):
        self.T0 = np.asarray(T_base_ee0, dtype=float).reshape(4,4).copy()
        if not np.allclose(self.T0[:3,:3].T @ self.T0[:3,:3], np.eye(3), atol=1e-3):
            raise ValueError('T_base_ee0 must contain a proper rotation matrix')
        self.R_map = np.eye(3) if R_map is None else np.asarray(R_map, dtype=float).reshape(3,3)
        self.scale = np.broadcast_to(np.asarray(position_scale, float), (3,)).copy()
        self.max_wrist_speed = max_wrist_speed
        self.orientation_cutoff = orientation_cutoff_hz
        self.kalman_acceleration_std = kalman_acceleration_std
        self.kalman_measurement_std = kalman_measurement_std
        self.kf = PositionKalman(self.kalman_acceleration_std,
                                 self.kalman_measurement_std)
        self.tips_filter = OneEuro()
        self.t_prev = None
        self.raw_wrist_prev = None
        self.p0 = None
        self.R_hand0 = None
        self.R_filtered = None
        self.last_good = None

    def reset(self):
        # Preserve the selected tuning after a short tracking interruption.
        self.kf = PositionKalman(self.kalman_acceleration_std,
                                 self.kalman_measurement_std)
        self.tips_filter = OneEuro()
        self.t_prev = self.raw_wrist_prev = self.p0 = None
        self.R_hand0 = self.R_filtered = self.last_good = None

    def update(self, landmarks_3d, wrist_camera_xyz, timestamp):
        """Return None before first valid sample; then invalid samples are held.

        Invalid samples return last pose/tips with valid=False: caller MUST NOT
        actuate using invalid outputs; stop/hold safely on robot controller.
        """
        try:
            P = np.asarray(landmarks_3d, dtype=float).reshape(21,3)
            wrist = np.asarray(wrist_camera_xyz, dtype=float).reshape(3)
            t = float(timestamp)
            if not (np.all(np.isfinite(P)) and np.all(np.isfinite(wrist)) and np.isfinite(t)):
                raise ValueError('Non-finite measurement')
            if self.t_prev is not None and t <= self.t_prev:
                raise ValueError('Non-monotonic timestamps')
            dt = (t - self.t_prev) if self.t_prev is not None else 1/30
            if dt > 0.5 and self.t_prev is not None:
                # A slow first inference or a temporary detector loss must not
                # poison every later frame with the old timestamp.  Hold the
                # previous target for this frame, then initialize safely from
                # the next measurement (zero position/orientation delta).
                last_good = self.last_good
                self.reset()
                if last_good is None:
                    return None
                return RetargetOutput(last_good.ee_target.copy(),
                                      last_good.fingertips_palm.copy(),
                                      last_good.fingertips_normalized.copy(),
                                      last_good.wrist_camera_filtered.copy(),
                                      last_good.palm_rotation_filtered.copy(),
                                      False,
                                      'Tracking gap: target held; reinitializing')
            if self.raw_wrist_prev is not None:
                speed = np.linalg.norm(wrist - self.raw_wrist_prev) / max(dt,1e-4)
                if speed > self.max_wrist_speed:
                    last_good = self.last_good
                    self.reset()
                    if last_good is None:
                        return None
                    return RetargetOutput(last_good.ee_target.copy(),
                                          last_good.fingertips_palm.copy(),
                                          last_good.fingertips_normalized.copy(),
                                          last_good.wrist_camera_filtered.copy(),
                                          last_good.palm_rotation_filtered.copy(),
                                          False,
                                          'Wrist jump: target held; reinitializing')
            palm_width = np.linalg.norm(P[5] - P[17])
            if not (0.025 < palm_width < 0.25):
                raise ValueError('Unexpected palm width: check WiLoR units')
            R_hand = palm_rotation(P)
            # Palm coordinates relative to a stable palm origin (wrist landmark).
            tips = (R_hand.T @ (P[TIP_IDS] - P[0]).T).T
            tips_norm = tips / palm_width
            if self.p0 is None:
                self.p0 = wrist.copy()
                self.R_hand0 = R_hand.copy()
                self.R_filtered = R_hand.copy()
            p = self.kf.update(wrist, dt)
            a = dt / (dt + 1/(2*np.pi*self.orientation_cutoff))
            self.R_filtered = slerp_matrix(self.R_filtered, R_hand, a)
            tips_norm_filt = self.tips_filter.update(tips_norm, dt)
            # Keep metric palm targets in the same consistent WiLoR hand-size scale.
            tips_filt = tips_norm_filt * palm_width
            T = self.T0.copy()
            delta_cam = p - self.p0
            T[:3,3] = self.T0[:3,3] + self.R_map @ (self.scale * delta_cam)
            R_delta = self.R_hand0.T @ self.R_filtered
            # Relative rotation in the initialized hand frame; applied to EE0.
            T[:3,:3] = self.T0[:3,:3] @ R_delta
            self.t_prev = t
            self.raw_wrist_prev = wrist.copy()
            self.last_good = RetargetOutput(T, tips_filt, tips_norm_filt,
                                            p.copy(), self.R_filtered.copy(),
                                            True, 'ok')
            return self.last_good
        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
            if self.last_good is None:
                return None
            return RetargetOutput(self.last_good.ee_target.copy(),
                                  self.last_good.fingertips_palm.copy(),
                                  self.last_good.fingertips_normalized.copy(),
                                  self.last_good.wrist_camera_filtered.copy(),
                                  self.last_good.palm_rotation_filtered.copy(),
                                  False, str(exc))
