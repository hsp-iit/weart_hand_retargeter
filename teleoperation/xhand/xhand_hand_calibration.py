"""
Operator hand calibration shared by the WiLoR -> XHand retargeters (wilor_xhand_retargeter.py,
wilor_xhand_ik_retargeter.py, wilor_xhand_dex_retargeter.py). Only numpy and yaml, so the bridges that do not use
dex-retargeting do not need torch.

Two poses are recorded with WiLoR:
  1. the open hand, fingers straight: mapped to straight XHand fingers and to XHand thumb rotation 0;
  2. the thumb tip touching the pinky tip: its thumb rotation is mapped to XHand's maximum thumb rotation (105 deg).
The median keypoints of both poses are saved, in the wrist frame, so each retargeter derives what it needs. All
bridges read and write the same file by default.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import yaml

DEFAULT_CALIBRATION = Path(__file__).absolute().parent / "xhand_right" / "open_hand_calibration.yaml"
# Minimum number of WiLoR frames before a calibration step is accepted
MIN_CALIBRATION_FRAMES = 10
# Time to move from the open hand to the pinky pinch during calibration
CALIBRATION_PAUSE_S = 2.0
# Smallest accepted thumb rotation between the open hand and the pinky pinch
MIN_THUMB_ROTATION_RANGE_DEG = 20.0

# Rotation from the wrist frame estimated by estimate_frame_from_hand_points to the frame of the
# robot hand base link: z along the fingers, y towards the index finger, x out of the palm
OPERATOR2MANO_RIGHT = np.array(
    [
        [0, 0, -1],
        [-1, 0, 0],
        [0, 1, 0],
    ]
)

# Human keypoint chains (MediaPipe / OpenPose order) from finger base to tip, keyed by (base, tip)
FINGER_CHAINS = {
    (2, 4): [2, 3, 4],
    (5, 8): [5, 6, 7, 8],
    (9, 12): [9, 10, 11, 12],
    (13, 16): [13, 14, 15, 16],
    (17, 20): [17, 18, 19, 20],
}
FINGER_NAMES = {
    (2, 4): "thumb",
    (5, 8): "index",
    (9, 12): "middle",
    (13, 16): "ring",
    (17, 20): "pinky",
}


def estimate_frame_from_hand_points(keypoint_3d_array: np.ndarray) -> np.ndarray:
    """
    Compute the 3D coordinate frame (orientation only) of the wrist from 21 hand keypoints.
    Same as SingleHandDetector.estimate_frame_from_hand_points in dex-retargeting's example/vector_retargeting.
    """
    assert keypoint_3d_array.shape == (21, 3)
    points = keypoint_3d_array[[0, 5, 9], :]

    # Compute vector from palm to the first joint of middle finger
    x_vector = points[0] - points[2]

    # Normal fitting with SVD
    points = points - np.mean(points, axis=0, keepdims=True)
    u, s, v = np.linalg.svd(points)

    normal = v[2, :]

    # Gram–Schmidt Orthonormalize
    x = x_vector - np.sum(x_vector * normal) * normal
    x = x / np.linalg.norm(x)
    z = np.cross(x, normal)

    # We assume that the vector from pinky to index is similar the z axis in MANO convention
    if np.sum(z * (points[1] - points[2])) < 0:
        normal *= -1
        z *= -1
    frame = np.stack([x, normal, z], axis=1)
    return frame


def keypoints_to_wrist_frame(keypoints_3d: np.ndarray) -> np.ndarray:
    """
    Express 21 hand keypoints (MediaPipe / OpenPose order) in the wrist frame expected by dex-retargeting.
    The input can be in any frame (camera, headset, world) since the global rotation and translation are removed.
    """
    keypoints_3d = np.asarray(keypoints_3d, dtype=np.float64)
    keypoints_3d = keypoints_3d - keypoints_3d[0:1, :]
    wrist_rot = estimate_frame_from_hand_points(keypoints_3d)
    return keypoints_3d @ wrist_rot @ OPERATOR2MANO_RIGHT


def thumb_rotation_deg(joint_pos: np.ndarray) -> float:
    """
    Rotation of the human thumb metacarpal (CMC -> MCP keypoints) about the finger axis, in degrees, from keypoints
    in the wrist frame (keypoints_to_wrist_frame). Like XHand's thumb rotation: about 0 with the thumb sideways in the
    palm plane, growing as the thumb swings in front of the palm, highest when it reaches the pinky. Unlike the
    thumb tip, the metacarpal does not move when the thumb only flexes.
    """
    metacarpal = joint_pos[2] - joint_pos[1]
    return float(np.rad2deg(np.arctan2(metacarpal[0], metacarpal[1])))


def thumb_rotation_fraction(keypoints_3d: np.ndarray, thumb_rotation_range: Tuple[float, float]) -> float:
    """Human thumb rotation mapped to [0, 1]: 0 at the open hand, 1 at the pinky pinch of thumb_rotation_range."""
    low, high = thumb_rotation_range
    rotation = thumb_rotation_deg(keypoints_to_wrist_frame(keypoints_3d))
    return float(np.clip((rotation - low) / (high - low), 0.0, 1.0))


def open_hand_measurements(keypoints_3d: np.ndarray) -> Dict[str, dict]:
    """
    Measure each finger of an open hand, keyed by FINGER_NAMES:
      - curl_ratio: base -> tip distance / length of the keypoint chain, 1 for a straight finger;
      - direction: unit base -> tip vector in the wrist frame.
    WiLoR / MANO open fingers are never fully straight: they are a bit shorter and point a bit towards the palm.
    """
    joint_pos = keypoints_to_wrist_frame(keypoints_3d)
    measurements = {}
    for (base, tip), chain in FINGER_CHAINS.items():
        vector = joint_pos[tip] - joint_pos[base]
        chain_length = np.sum(np.linalg.norm(np.diff(joint_pos[chain], axis=0), axis=1))
        measurements[FINGER_NAMES[(base, tip)]] = {
            "curl_ratio": float(np.linalg.norm(vector) / chain_length),
            "direction": (vector / np.linalg.norm(vector)).tolist(),
        }
    return measurements


@dataclass
class HandCalibration:
    """
    open_hand: open_hand_measurements() of the open hand (used by the dex-retargeting bridge).
    thumb_rotation_range: thumb_rotation_deg() of (open hand, pinky pinch), or None if not calibrated.
    open_keypoints / pinch_keypoints: median (21, 3) keypoints of both poses in the wrist frame, or None in files
        written before they were saved (the analytic and IK bridges then skip the finger calibration).
    """

    open_hand: Dict[str, dict]
    thumb_rotation_range: Optional[Tuple[float, float]] = None
    open_keypoints: Optional[np.ndarray] = None
    pinch_keypoints: Optional[np.ndarray] = None

    @classmethod
    def load(cls, path: Union[str, Path]) -> "HandCalibration":
        with Path(path).open() as f:
            saved = yaml.safe_load(f)
        thumb_rotation = saved.get("thumb_rotation")
        open_keypoints = saved.get("open_hand_keypoints")
        pinch_keypoints = saved.get("pinky_pinch_keypoints")
        return cls(
            open_hand=saved["open_hand"],
            thumb_rotation_range=(
                (float(thumb_rotation["open_deg"]), float(thumb_rotation["pinky_pinch_deg"]))
                if thumb_rotation is not None
                else None
            ),
            open_keypoints=np.asarray(open_keypoints, dtype=float) if open_keypoints is not None else None,
            pinch_keypoints=np.asarray(pinch_keypoints, dtype=float) if pinch_keypoints is not None else None,
        )

    def save(self, path: Union[str, Path], num_frames: int):
        saved = {"open_hand": self.open_hand}
        if self.thumb_rotation_range is not None:
            saved["thumb_rotation"] = {
                "open_deg": self.thumb_rotation_range[0],
                "pinky_pinch_deg": self.thumb_rotation_range[1],
            }
        if self.open_keypoints is not None:
            saved["open_hand_keypoints"] = np.round(self.open_keypoints, 6).tolist()
        if self.pinch_keypoints is not None:
            saved["pinky_pinch_keypoints"] = np.round(self.pinch_keypoints, 6).tolist()
        saved["num_frames"] = int(num_frames)
        saved["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            yaml.safe_dump(saved, f, sort_keys=False, default_flow_style=None)

    def summary(self) -> str:
        ratios = ", ".join(f"{name} {self.open_hand[name]['curl_ratio']:.3f}" for name in FINGER_NAMES.values())
        if self.thumb_rotation_range is None:
            thumb = "thumb rotation not calibrated"
        else:
            thumb = (
                f"thumb rotation {self.thumb_rotation_range[0]:.1f} deg (open hand) -> 0, "
                f"{self.thumb_rotation_range[1]:.1f} deg (pinky pinch) -> max"
            )
        keypoints = "" if self.open_keypoints is not None else "; no open-hand keypoints (recalibrate to save them)"
        return f"curl ratios {ratios}; {thumb}{keypoints}"


class HandCalibrator:
    """
    Records a HandCalibration from WiLoR frames: feed() every frame with the (21, 3) keypoints and a monotonic time
    in seconds; it returns the calibration once both steps are done, None before. Instructions are reported through
    the info / warning / error callbacks (e.g. a ROS logger's methods).
    """

    def __init__(
        self,
        step_s: float,
        info: Callable[[str], None] = print,
        warning: Callable[[str], None] = print,
        error: Callable[[str], None] = print,
    ):
        self.step_s = float(step_s)
        self.info, self.warning, self.error = info, warning, error
        self.phase = "open"
        self.start = None
        self.open_frames = []
        self.pinch_frames = []
        self.warning(
            f"CALIBRATION 1/2: hold the right hand fully open, fingers straight, for {self.step_s:.1f} s once WiLoR "
            "tracks it. Nothing is published until calibration is done."
        )

    def feed(self, keypoints_3d: np.ndarray, now: float) -> Optional[HandCalibration]:
        try:
            joint_pos = keypoints_to_wrist_frame(keypoints_3d)
        except (ValueError, np.linalg.LinAlgError):
            return None
        if self.start is None:
            self.start = now
            self.info("Hand tracked, calibrating: keep it open...")

        if self.phase == "open":
            self.open_frames.append(joint_pos)
            if now - self.start < self.step_s or len(self.open_frames) < MIN_CALIBRATION_FRAMES:
                return None
            self.phase = "pinky_pinch"
            self.start = now + CALIBRATION_PAUSE_S
            self.warning(
                f"CALIBRATION 2/2: touch the pinky tip with the thumb tip, in {CALIBRATION_PAUSE_S:.0f} s, "
                f"and hold it for {self.step_s:.1f} s."
            )
            return None

        if now < self.start:
            return None
        self.pinch_frames.append(joint_pos)
        if now - self.start < self.step_s or len(self.pinch_frames) < MIN_CALIBRATION_FRAMES:
            return None

        open_keypoints = np.median(np.stack(self.open_frames), axis=0)
        pinch_keypoints = np.median(np.stack(self.pinch_frames), axis=0)
        thumb_rotation_range = (
            float(np.median([thumb_rotation_deg(frame) for frame in self.open_frames])),
            float(np.median([thumb_rotation_deg(frame) for frame in self.pinch_frames])),
        )
        if thumb_rotation_range[1] - thumb_rotation_range[0] < MIN_THUMB_ROTATION_RANGE_DEG:
            self.error(
                f"Thumb rotation barely changed between open hand ({thumb_rotation_range[0]:.1f} deg) and pinky "
                f"pinch ({thumb_rotation_range[1]:.1f} deg): not using it. Recalibrate, touching the pinky tip with "
                "the thumb tip in step 2."
            )
            thumb_rotation_range = None
        self.phase = "done"
        return HandCalibration(
            open_hand=open_hand_measurements(open_keypoints),
            thumb_rotation_range=thumb_rotation_range,
            open_keypoints=open_keypoints,
            pinch_keypoints=pinch_keypoints,
        )

    @property
    def num_frames(self) -> int:
        return len(self.open_frames) + len(self.pinch_frames)
