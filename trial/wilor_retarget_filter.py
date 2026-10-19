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
                 kalman_acceleration_std=0.6, kalman_measurement_std=0.012,
                 position_deadband_m=0.005, adaptive_deadband_max_m=0.020,
                 adaptive_omega_start_deg_s=20.0, adaptive_omega_full_deg_s=100.0,
                 calibration_seconds=7.0):
        self.T0 = np.asarray(T_base_ee0, dtype=float).reshape(4,4).copy()
        if not np.allclose(self.T0[:3,:3].T @ self.T0[:3,:3], np.eye(3), atol=1e-3):
            raise ValueError('T_base_ee0 must contain a proper rotation matrix')
        self.R_map = np.eye(3) if R_map is None else np.asarray(R_map, dtype=float).reshape(3,3)
        self.scale = np.broadcast_to(np.asarray(position_scale, float), (3,)).copy()
        self.max_wrist_speed = max_wrist_speed
        self.position_deadband_m = float(position_deadband_m)
        if self.position_deadband_m < 0:
            raise ValueError("position_deadband_m must be >= 0")
        self.adaptive_deadband_max_m = float(adaptive_deadband_max_m)
        self.omega_start = float(adaptive_omega_start_deg_s)
        self.omega_full = float(adaptive_omega_full_deg_s)
        self.calibration_seconds = float(calibration_seconds)
        if not (0 <= self.position_deadband_m <= self.adaptive_deadband_max_m
                and 0 <= self.omega_start < self.omega_full
                and self.calibration_seconds > 0):
            raise ValueError("Invalid calibration/adaptive deadband settings")
        self.calibration_start = None
        self.calib_valid_seconds = 0.0
        self.calib_last_accepted_t = None
        self.calib_last_seen_t = None
        self.calib_reject_counts = {}
        self.calibration_diagnostics = {}
        self.calib_wrist = []
        self.calib_rot = []
        self.calibrated = False
        self.calibration_status = "Waiting for one open, stable right hand"
        self.translation_anchor = None
        self.translation_output = np.zeros(3)
        self.angular_speed_deg_s = 0.0
        self.deadband_effective_m = self.position_deadband_m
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
        self.fault_latched = False

    def pause_after_ready(self, reason):
        """Latch a safe pause; never change calibration or emit a valid command."""
        self.fault_latched = True
        self.calibration_status = "PAUSED: " + reason + "; restart for recalibration"
        if self.last_good is None:
            return None
        last = self.last_good
        return RetargetOutput(last.ee_target.copy(), last.fingertips_palm.copy(),
                              last.fingertips_normalized.copy(),
                              last.wrist_camera_filtered.copy(),
                              last.palm_rotation_filtered.copy(), False,
                              self.calibration_status)

    def reset(self):
        # Preserve the selected tuning after a short tracking interruption.
        self.kf = PositionKalman(self.kalman_acceleration_std,
                                 self.kalman_measurement_std)
        self.tips_filter = OneEuro()
        self.t_prev = self.raw_wrist_prev = self.p0 = None
        self.R_hand0 = self.R_filtered = self.last_good = None
        self.calibration_start = None
        self.calib_valid_seconds = 0.0
        self.calib_last_accepted_t = None
        self.calib_last_seen_t = None
        self.calib_reject_counts = {}
        self.calibration_diagnostics = {}
        self.calib_wrist = []
        self.calib_rot = []
        self.calibrated = False
        self.fault_latched = False
        self.calibration_status = "Tracking interrupted: calibration restart"
        self.translation_anchor = None
        self.translation_output = np.zeros(3)
        self.angular_speed_deg_s = 0.0
        self.deadband_effective_m = self.position_deadband_m

    def _calib_reject(self, reason, timestamp):
        self.calib_reject_counts[reason] = self.calib_reject_counts.get(reason, 0) + 1
        self.calibration_diagnostics["last_rejection"] = reason
        self.calibration_diagnostics["reject_counts"] = dict(self.calib_reject_counts)
        # A short occlusion/outlier pauses acquisition, rather than destroying
        # a good multi-second sample window. Long losses restart the window.
        if (self.calib_last_accepted_t is not None and
                timestamp - self.calib_last_accepted_t > 1.0):
            self.calib_wrist.clear()
            self.calib_rot.clear()
            self.calib_valid_seconds = 0.0
            self.calib_last_accepted_t = None
            self.calibration_start = None
            self.calibration_diagnostics["window_restart"] = reason
        self.calibration_status = (f"CALIBRATING {self.calib_valid_seconds:.1f}/"
                                   f"{self.calibration_seconds:.1f} s; waiting: {reason}")

    def update(self, landmarks_3d, wrist_camera_xyz, timestamp, calibration_eligible=True):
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
            if self.fault_latched:
                return self.pause_after_ready("tracking fault latched")
            if self.t_prev is not None and t <= self.t_prev:
                raise ValueError('Non-monotonic timestamps')
            dt = (t - self.t_prev) if self.t_prev is not None else 1/30
            if dt > 0.5 and self.t_prev is not None:
                if self.calibrated:
                    return self.pause_after_ready("frame gap > 0.5 s")
                # A slow first inference or a temporary detector loss must not
                # poison every later frame with the old timestamp.  Hold the
                # previous target for this frame, then initialize safely from
                # the next measurement (zero position/orientation delta).
                self._calib_reject("frame_gap_over_500ms", t)
                self.t_prev = None
                self.raw_wrist_prev = None
                last_good = self.last_good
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
                    if self.calibrated:
                        return self.pause_after_ready("wrist velocity jump")
                    self._calib_reject("wrist_speed_outlier", t)
                    self.t_prev = None
                    self.raw_wrist_prev = None
                    last_good = self.last_good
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
            # WEART-compatible reference acquisition. Use 7 seconds of accepted
            # observations; reject isolated uncertain measurements without resetting.
            # Finger extension is diagnostic only because WEART occludes fingertips.
            fingers_extended_count = sum(
                np.linalg.norm(P[tip] - P[0]) > 1.13 * np.linalg.norm(P[pip] - P[0])
                for tip, pip in ((8,6), (12,10), (16,14), (20,18))
            )
            if not self.calibrated:
                self.calibration_diagnostics["fingers_extended_count"] = int(fingers_extended_count)
                self.calibration_diagnostics["progress_s"] = float(self.calib_valid_seconds)
                self.calibration_diagnostics["required_s"] = float(self.calibration_seconds)
                self.calibration_diagnostics["accepted_samples"] = len(self.calib_wrist)
                self.calibration_diagnostics["reject_counts"] = dict(self.calib_reject_counts)
                if not calibration_eligible:
                    self._calib_reject("multiple_hands_or_depth_held", t)
                    return None
                pos_offset = 0.0
                angle_offset = 0.0
                if self.calib_wrist:
                    pos_offset = float(np.linalg.norm(wrist - np.median(self.calib_wrist, axis=0)))
                    # Reject gross 3D flips, not small keypoint noise. The final
                    # orientation reference is obtained from the accepted rotations.
                    angle_offset = float(np.rad2deg(
                        Rotation.from_matrix(self.calib_rot[-1].T @ R_hand).magnitude()))
                self.calibration_diagnostics["position_offset_mm"] = pos_offset * 1000.0
                self.calibration_diagnostics["angular_step_deg"] = angle_offset
                # 50 mm / 35 deg are acquisition outlier limits, NOT guarantees
                # of accuracy. Downstream pose changes still require gating.
                reason = None
                if pos_offset > 0.050:
                    reason = "wrist_position_outlier"
                elif angle_offset > 35.0:
                    reason = "palm_orientation_outlier"
                if reason:
                    self._calib_reject(reason, t)
                    return None
                if self.calib_last_accepted_t is not None:
                    interval = t - self.calib_last_accepted_t
                    if interval > 1.0:
                        self.calib_wrist.clear()
                        self.calib_rot.clear()
                        self.calib_valid_seconds = 0.0
                    else:
                        # Count supported observation time, not missing time.
                        self.calib_valid_seconds += min(interval, 0.12)
                if self.calibration_start is None:
                    self.calibration_start = t
                self.calib_last_accepted_t = t
                self.calib_wrist.append(wrist.copy())
                self.calib_rot.append(R_hand.copy())
                if len(self.calib_wrist) > 200:
                    self.calib_wrist.pop(0)
                    self.calib_rot.pop(0)
                self.calibration_diagnostics["progress_s"] = float(self.calib_valid_seconds)
                self.calibration_diagnostics["accepted_samples"] = len(self.calib_wrist)
                if self.calib_valid_seconds < self.calibration_seconds:
                    self.calibration_status = (f"CALIBRATING WEART-compatible: "
                                               f"{self.calib_valid_seconds:.1f}/{self.calibration_seconds:.1f} s")
                    return None
                if len(self.calib_wrist) < 45:
                    self.calibration_status = "CALIBRATING: waiting for sufficient distinct samples"
                    return None
                # Robust central reference on SO(3): Markley quaternion average,
                # using quaternions aligned in sign to the first sample.
                Rs = Rotation.from_matrix(np.asarray(self.calib_rot))
                quats = Rs.as_quat()
                dots = quats @ quats[0]
                quats[dots < 0] *= -1
                cov = quats.T @ quats
                vals, vecs = np.linalg.eigh(cov)
                mean_quat = vecs[:, np.argmax(vals)]
                mean_rot = Rotation.from_quat(mean_quat)
                rot_errors = np.rad2deg((mean_rot.inv() * Rs).magnitude())
                pos_errors = np.linalg.norm(np.asarray(self.calib_wrist) -
                                            np.median(self.calib_wrist, axis=0), axis=1)
                self.calibration_diagnostics["p95_rotation_dispersion_deg"] = float(np.percentile(rot_errors, 95))
                self.calibration_diagnostics["p95_position_dispersion_mm"] = float(np.percentile(pos_errors, 95)*1000)
                # A noisy WEART pose must not be silently accepted merely because
                # it survived seven seconds. Keep listening until a stable window.
                if np.percentile(rot_errors, 95) > 25.0 or np.percentile(pos_errors, 95) > 0.035:
                    self._calib_reject("unstable_7s_window", t)
                    self.calib_wrist.clear()
                    self.calib_rot.clear()
                    self.calib_valid_seconds = 0.0
                    self.calib_last_accepted_t = None
                    return None
                self.p0 = np.median(self.calib_wrist, axis=0)
                self.R_hand0 = mean_rot.as_matrix()
                self.R_filtered = self.R_hand0.copy()
                self.kf = PositionKalman(self.kalman_acceleration_std, self.kalman_measurement_std)
                self.translation_anchor = self.p0.copy()
                self.translation_output = np.zeros(3)
                self.calibrated = True
                self.calibration_status = "READY"
                self.calibration_diagnostics["ready"] = True
                self.t_prev = None
                self.raw_wrist_prev = None
            # Palm coordinates relative to a stable palm origin (wrist landmark).
            tips = (R_hand.T @ (P[TIP_IDS] - P[0]).T).T
            tips_norm = tips / palm_width
            p = self.kf.update(wrist, dt)
            a = dt / (dt + 1/(2*np.pi*self.orientation_cutoff))
            R_before = self.R_filtered.copy()
            self.R_filtered = slerp_matrix(self.R_filtered, R_hand, a)
            instant_omega = np.rad2deg(Rotation.from_matrix(R_before.T @ self.R_filtered).magnitude()) / max(dt, 1e-4)
            omega_alpha = dt / (dt + 0.15)
            self.angular_speed_deg_s += omega_alpha * (instant_omega - self.angular_speed_deg_s)
            blend = float(np.clip((self.angular_speed_deg_s - self.omega_start) /
                                  (self.omega_full - self.omega_start), 0.0, 1.0))
            self.deadband_effective_m = (self.position_deadband_m +
                                         blend * (self.adaptive_deadband_max_m - self.position_deadband_m))
            tips_norm_filt = self.tips_filter.update(tips_norm, dt)
            # Keep metric palm targets in the same consistent WiLoR hand-size scale.
            tips_filt = tips_norm_filt * palm_width
            T = self.T0.copy()
            # Moving anchor keeps the deadband active even after large translations.
            # No intentional motion is lost forever: once displacement crosses the
            # adaptive radius, the excess is integrated into the commanded target.
            error = p - self.translation_anchor
            radius = float(np.linalg.norm(error))
            if radius > self.deadband_effective_m and radius > 1e-9:
                increment = error * (1.0 - self.deadband_effective_m / radius)
                self.translation_output += increment
                self.translation_anchor += increment
            delta_cam = self.translation_output.copy()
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