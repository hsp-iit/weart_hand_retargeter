"""Retarget WiLoR hand keypoints to the right XHand with dex-retargeting (https://github.com/dexsuite/dex-retargeting)."""

import ctypes
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import yaml


def _preload_mkl():
    """
    The pixi python has cap_net_raw/cap_net_admin (needed by the XHand EtherCAT driver), so the dynamic loader runs
    in secure mode and ignores LD_LIBRARY_PATH. conda-forge torch then cannot find the MKL libraries it links to.
    Loading them by absolute path first makes them available to torch.
    """
    lib_dir = os.path.join(sys.prefix, "lib")
    for name in ("libmkl_core.so.2", "libmkl_gnu_thread.so.2", "libmkl_intel_lp64.so.2"):
        path = os.path.join(lib_dir, name)
        if os.path.exists(path):
            ctypes.CDLL(path, mode=os.RTLD_LAZY | os.RTLD_GLOBAL)


if "torch" not in sys.modules:
    _preload_mkl()

from dex_retargeting.retargeting_config import RetargetingConfig  # noqa: E402

from xhand_hand_calibration import (  # noqa: E402
    FINGER_CHAINS,
    FINGER_NAMES,
    keypoints_to_wrist_frame,
    open_hand_measurements,
    thumb_rotation_deg,
)

_HERE = Path(__file__).absolute().parent
# URDF paths in the configs are relative to this directory
ASSET_DIR = _HERE
DEFAULT_CONFIG = _HERE / "xhand_right" / "dex_retargeting_xhand_right.yml"

# Proximal phalanx of each finger, keyed by (base, next joint). A finger's base -> tip vector barely changes length
# when XHand bends its distal joint, so it cannot tell a knuckle bend from a distal curl; this vector fixes the
# knuckle angle. Its human direction is kept and its length set to the robot's.
PROXIMAL_SEGMENTS = {
    (2, 3): "thumb",
    (5, 6): "index",
    (9, 10): "middle",
    (13, 14): "ring",
    (17, 18): "pinky",
}
# Thumb tip -> fingertip pinch vectors, keyed by the human fingertip index. Only the finger whose tip is closest to the
# thumb tip is pulled towards it, fading in as the human distance drops (see XHandRetargeter); the others are inactive.
THUMB_TIP = 4
PINCH_TIPS = {8: "index", 12: "middle", 16: "ring", 20: "pinky"}
# XHand thumb rotation about the palm's finger axis: 0 = thumb sideways in the palm plane, 105 deg = in front of
# the palm (opposition). With a thumb rotation range it follows the human thumb metacarpal directly, see
# thumb_rotation_deg(), instead of being optimized.
THUMB_ROTATION_JOINT = "right_hand_thumb_bend_joint"
# Wrist -> middle finger base, on the human hand and on XHand
HUMAN_PALM_INDICES = (0, 9)
ROBOT_PALM_LINKS = ("right_hand_link", "right_hand_mid_link1")


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation matrix taking the direction of a onto the direction of b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    axis = np.cross(a, b)
    sin, cos = np.linalg.norm(axis), float(np.dot(a, b))
    if sin < 1e-9:
        if cos > 0:
            return np.eye(3)
        raise ValueError("Open-hand finger direction is opposite to the robot finger")
    k = axis / sin
    skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sin * skew + (1 - cos) * skew @ skew


class XHandRetargeter:
    """
    Real-time retargeting from WiLoR hand keypoints to the right XHand.

    Usage:
        retargeter = XHandRetargeter()
        # every frame, keypoints = WiLoR out["pred_keypoints_3d"][i] for a right hand, shape (21, 3)
        qpos = retargeter.retarget(keypoints)  # (12,) joint angles in rad, ordered as retargeter.joint_names
    """

    def __init__(
        self,
        config_path: Union[str, Path] = DEFAULT_CONFIG,
        joint_names: Optional[List[str]] = None,
        open_hand_calibration: Optional[Dict[str, dict]] = None,
        pinch_near: float = 0.4,
        pinch_far: float = 0.7,
        pinch_relax: float = 1.0,
        thumb_rotation_range: Optional[Tuple[float, float]] = None,
    ):
        """
        Args:
            config_path: Vector retargeting config. Vectors whose human indices span a whole finger
                (see FINGER_CHAINS) are rescaled per finger, all the others by palm size.
            joint_names: Order of the returned joint angles. Defaults to the XHand controller order from
                xhand_right/joint_names_xhand_right.yaml.
            open_hand_calibration: The operator's open hand, from open_hand_measurements(), mapped to straight robot
                fingers. None disables the calibration.
            pinch_near, pinch_far: Human thumb tip -> fingertip distances, in palm lengths (wrist -> middle finger
                base). Below pinch_near the robot tips are driven into contact; above pinch_far the pinch vector is
                inactive; in between it fades. Only the finger closest to the thumb is considered.
            pinch_relax: While pinching, the thumb's and the pinching finger's own pose vectors are relaxed by
                pinch_relax * pinch weight, so they do not hold the tips apart. 0 keeps them, 1 lets the pinch win.
            thumb_rotation_range: (min, max) human thumb_rotation_deg(), mapped linearly onto XHand's thumb rotation
                from 0 to its upper limit, e.g. (open hand, thumb touching the pinky tip). None lets the optimizer
                choose the thumb rotation like the other joints.
        """
        self.pinch_near = pinch_near
        self.pinch_far = pinch_far
        self.pinch_relax = pinch_relax
        self._config_path = config_path
        if joint_names is None:
            with (
                ASSET_DIR / "xhand_right" / "joint_names_xhand_right.yaml"
            ).open() as f:
                joint_names = [
                    name for name in yaml.safe_load(f)["controller_joint_names"] if name
                ]
        self._robot_joint_names = joint_names
        self.thumb_rotation_range = None
        self._build()

        robot_joint_names = self.retargeting.joint_names
        self.joint_names = joint_names
        self._robot_to_output = np.array(
            [robot_joint_names.index(name) for name in joint_names]
        )

        optimizer = self.retargeting.optimizer
        if optimizer.retargeting_type != "VECTOR":
            raise ValueError("XHandRetargeter only supports vector retargeting configs")
        self._origin_indices = optimizer.target_link_human_indices[0, :]
        self._task_indices = optimizer.target_link_human_indices[1, :]

        # Robot vectors at the zero pose (fingers straight), used to rescale the human vectors
        robot = optimizer.robot
        robot.compute_forward_kinematics(np.zeros(robot.dof))

        def link_pos(name):
            return robot.get_link_pose(robot.get_link_index(name))[:3, 3]

        self._robot_vectors = np.stack(
            [
                link_pos(task) - link_pos(origin)
                for origin, task in zip(
                    optimizer.origin_link_names, optimizer.task_link_names
                )
            ]
        )
        self._robot_lengths = np.linalg.norm(self._robot_vectors, axis=1)
        # Vectors spanning a whole human finger chain are rescaled per finger, proximal phalanges get the robot
        # length, the others are rescaled by palm size
        self._finger_chains = [
            FINGER_CHAINS.get((origin, task))
            for origin, task in zip(self._origin_indices, self._task_indices)
        ]
        self._proximal_fingers = [
            PROXIMAL_SEGMENTS.get((origin, task))
            for origin, task in zip(self._origin_indices, self._task_indices)
        ]
        self._robot_palm_length = np.linalg.norm(
            link_pos(ROBOT_PALM_LINKS[1]) - link_pos(ROBOT_PALM_LINKS[0])
        )
        self._pinch_vectors = [
            i
            for i, (origin, task) in enumerate(zip(self._origin_indices, self._task_indices))
            if origin == THUMB_TIP and task in PINCH_TIPS
        ]
        self._links = [
            (robot.get_link_index(origin), robot.get_link_index(task))
            for origin, task in zip(optimizer.origin_link_names, optimizer.task_link_names)
        ]
        # Pose vectors of the thumb (thumb chain, thumb phalanx, wrist -> thumb tip) and of each finger (from its base)
        thumb_vectors = [
            i
            for i, (origin, task) in enumerate(zip(self._origin_indices, self._task_indices))
            if i not in self._pinch_vectors and (origin in (1, 2, 3) or task == THUMB_TIP)
        ]
        self._pinch_related = {
            i: thumb_vectors
            + [
                j
                for j, origin in enumerate(self._origin_indices)
                if j not in self._pinch_vectors and origin == self._task_indices[i] - 3
            ]
            for i in self._pinch_vectors
        }
        self.set_open_hand_calibration(open_hand_calibration)
        self.set_thumb_rotation_range(thumb_rotation_range)

    def _build(self):
        """Build the solver; with a thumb rotation range, the thumb rotation is a fixed input instead of optimized."""
        RetargetingConfig.set_default_urdf_dir(str(ASSET_DIR))
        override = None
        if self.thumb_rotation_range is not None:
            override = {
                "target_joint_names": [
                    name for name in self._robot_joint_names if name != THUMB_ROTATION_JOINT
                ]
            }
        self.retargeting = RetargetingConfig.load_from_file(self._config_path, override).build()
        self._fixed_qpos = np.zeros(len(self.retargeting.optimizer.idx_pin2fixed))

    def set_thumb_rotation_range(self, thumb_rotation_range: Optional[Tuple[float, float]]):
        """See __init__. Rebuilds the solver when switching between a fixed and an optimized thumb rotation."""
        if thumb_rotation_range is not None:
            thumb_rotation_range = (float(thumb_rotation_range[0]), float(thumb_rotation_range[1]))
            if thumb_rotation_range[1] <= thumb_rotation_range[0]:
                raise ValueError(f"Thumb rotation range {thumb_rotation_range} must be increasing")
        rebuild = (thumb_rotation_range is None) != (self.thumb_rotation_range is None)
        self.thumb_rotation_range = thumb_rotation_range
        if rebuild:
            self._build()
        robot = self.retargeting.optimizer.robot
        self._thumb_rotation_limits = robot.joint_limits[robot.dof_joint_names.index(THUMB_ROTATION_JOINT)]

    def reset(self):
        """Call when tracking is lost for a while, so the next solve does not start from a stale pose."""
        self.retargeting.reset()

    # Kept for scripts written against the earlier API, see xhand_hand_calibration.open_hand_measurements
    open_hand_calibration = staticmethod(open_hand_measurements)

    def set_open_hand_calibration(self, calibration: Optional[Dict[str, dict]]):
        """
        Map the operator's open hand to straight robot fingers: each finger's curl ratio is divided by its open-hand
        one (capped at 1), and the four fingers are rotated so their open-hand direction becomes the straight robot
        finger. The thumb only gets the curl ratio: an open human thumb does not match XHand's thumb zero pose.
        Proximal phalanx vectors get the same rotation as their finger.
        """
        self.calibration = calibration
        self._open_ratios = np.ones(len(self._finger_chains))
        self._open_rotations = np.tile(np.eye(3), (len(self._finger_chains), 1, 1))
        if calibration is None:
            return
        finger_rotations = {}
        for i, chain in enumerate(self._finger_chains):
            if chain is None:
                continue
            finger = FINGER_NAMES[(chain[0], chain[-1])]
            self._open_ratios[i] = calibration[finger]["curl_ratio"]
            if finger != "thumb":
                self._open_rotations[i] = rotation_between(
                    np.asarray(calibration[finger]["direction"]), self._robot_vectors[i]
                )
            finger_rotations[finger] = self._open_rotations[i]
        for i, finger in enumerate(self._proximal_fingers):
            if finger in finger_rotations:
                self._open_rotations[i] = finger_rotations[finger]

    def retarget(self, keypoints_3d: np.ndarray) -> np.ndarray:
        """
        Args:
            keypoints_3d: (21, 3) right-hand keypoints in meters, MediaPipe / OpenPose order (0 = wrist,
                4/8/12/16/20 = fingertips), e.g. WiLoR out["pred_keypoints_3d"]. Must not be mirrored:
                for WiLoR, keep only detections with is_right == 1, as they come out of the model.
        Returns:
            (len(joint_names),) joint angles in radians, ordered as self.joint_names.
        """
        joint_pos = keypoints_to_wrist_frame(np.asarray(keypoints_3d, dtype=np.float64))
        ref_value = (
            joint_pos[self._task_indices, :] - joint_pos[self._origin_indices, :]
        )

        # Human and XHand proportions differ (XHand fingers all have the same length), so a single scaling factor
        # cannot match them. Finger vectors keep the human direction and curl ratio (base-tip distance / chain
        # length), applied to the robot finger length. The other vectors are scaled by robot / human palm length.
        # The open-hand calibration (identity without one) corrects the finger direction and curl ratio.
        human_palm_length = np.linalg.norm(
            joint_pos[HUMAN_PALM_INDICES[1]] - joint_pos[HUMAN_PALM_INDICES[0]]
        )
        palm_scale = self._robot_palm_length / human_palm_length
        for i, chain in enumerate(self._finger_chains):
            if self._proximal_fingers[i] is not None:
                ref_value[i] = (
                    self._open_rotations[i] @ ref_value[i] / np.linalg.norm(ref_value[i]) * self._robot_lengths[i]
                )
                continue
            if chain is None:
                ref_value[i] *= palm_scale
                continue
            chain_length = np.sum(
                np.linalg.norm(np.diff(joint_pos[chain], axis=0), axis=1)
            )
            length = np.linalg.norm(ref_value[i])
            ratio = min(1.0, length / chain_length / self._open_ratios[i])
            ref_value[i] = (
                self._open_rotations[i] @ ref_value[i] / length * ratio * self._robot_lengths[i]
            )

        if self.thumb_rotation_range is not None:
            low, high = self.thumb_rotation_range
            fraction = np.clip((thumb_rotation_deg(joint_pos) - low) / (high - low), 0.0, 1.0)
            lower, upper = self._thumb_rotation_limits
            self._fixed_qpos[:] = lower + fraction * (upper - lower)

        self._gate_pinches(ref_value, joint_pos, human_palm_length)

        qpos = self.retargeting.retarget(ref_value, fixed_qpos=self._fixed_qpos)
        return qpos[self._robot_to_output]

    def _gate_pinches(self, ref_value: np.ndarray, joint_pos: np.ndarray, human_palm_length: float):
        """
        Pinch vectors are only wanted while pinching: on an open hand, matching thumb -> fingertip vectors asks for
        a finger spread XHand cannot do and curls the fingers. A pinch vector with weight w gets the target
        (1 - w) * current robot vector + w * (1 - w) * human vector. At w = 0 it asks for no change; it settles at
        (1 - w) * human vector, so the robot gap closes as the human one does, and reaches contact at w = 1.
        """
        if not self._pinch_vectors:
            return
        distances = np.array(
            [
                np.linalg.norm(joint_pos[self._task_indices[i]] - joint_pos[THUMB_TIP])
                for i in self._pinch_vectors
            ]
        ) / human_palm_length
        closest = int(np.argmin(distances))
        robot = self.retargeting.optimizer.robot
        robot.compute_forward_kinematics(self.retargeting.get_qpos(self._fixed_qpos))

        def current(i):
            origin, task = self._links[i]
            return robot.get_link_pose(task)[:3, 3] - robot.get_link_pose(origin)[:3, 3]

        for n, i in enumerate(self._pinch_vectors):
            weight = 0.0
            if n == closest:
                weight = float(
                    np.clip((self.pinch_far - distances[n]) / (self.pinch_far - self.pinch_near), 0.0, 1.0)
                )
                relax = self.pinch_relax * weight
                for j in self._pinch_related[i]:
                    ref_value[j] = (1 - relax) * ref_value[j] + relax * current(j)
            ref_value[i] = (1 - weight) * current(i) + weight * (1 - weight) * ref_value[i]
