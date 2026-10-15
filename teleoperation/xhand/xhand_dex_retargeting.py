"""Retarget WiLoR hand keypoints to the right XHand with dex-retargeting (https://github.com/dexsuite/dex-retargeting)."""

import ctypes
import os
import sys
from pathlib import Path
from typing import List, Optional, Union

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

_HERE = Path(__file__).absolute().parent
# URDF paths in the configs are relative to this directory
ASSET_DIR = _HERE
DEFAULT_CONFIG = _HERE / "xhand_right" / "dex_retargeting_xhand_right.yml"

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
# Wrist -> middle finger base, on the human hand and on XHand
HUMAN_PALM_INDICES = (0, 9)
ROBOT_PALM_LINKS = ("right_hand_link", "right_hand_mid_link1")


def estimate_frame_from_hand_points(keypoint_3d_array: np.ndarray) -> np.ndarray:
    """
    Compute the 3D coordinate frame (orientation only) of the wrist from 21 hand keypoints.
    Same as SingleHandDetector.estimate_frame_from_hand_points in example/vector_retargeting.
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
    keypoints_3d = keypoints_3d - keypoints_3d[0:1, :]
    wrist_rot = estimate_frame_from_hand_points(keypoints_3d)
    return keypoints_3d @ wrist_rot @ OPERATOR2MANO_RIGHT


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
    ):
        """
        Args:
            config_path: Vector retargeting config. Vectors whose human indices span a whole finger
                (see FINGER_CHAINS) are rescaled per finger, all the others by palm size.
            joint_names: Order of the returned joint angles. Defaults to the XHand controller order from
                xhand_right/joint_names_xhand_right.yaml.
        """
        RetargetingConfig.set_default_urdf_dir(str(ASSET_DIR))
        self.retargeting = RetargetingConfig.load_from_file(config_path).build()

        if joint_names is None:
            with (
                ASSET_DIR / "xhand_right" / "joint_names_xhand_right.yaml"
            ).open() as f:
                joint_names = [
                    name for name in yaml.safe_load(f)["controller_joint_names"] if name
                ]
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

        # Robot lengths at the zero pose (fingers straight), used to rescale the human vectors
        robot = optimizer.robot
        robot.compute_forward_kinematics(np.zeros(robot.dof))

        def link_pos(name):
            return robot.get_link_pose(robot.get_link_index(name))[:3, 3]

        robot_vectors = np.stack(
            [
                link_pos(task) - link_pos(origin)
                for origin, task in zip(
                    optimizer.origin_link_names, optimizer.task_link_names
                )
            ]
        )
        self._robot_lengths = np.linalg.norm(robot_vectors, axis=1)
        # Vectors spanning a whole human finger chain are rescaled per finger, the others by palm size
        self._finger_chains = [
            FINGER_CHAINS.get((origin, task))
            for origin, task in zip(self._origin_indices, self._task_indices)
        ]
        self._robot_palm_length = np.linalg.norm(
            link_pos(ROBOT_PALM_LINKS[1]) - link_pos(ROBOT_PALM_LINKS[0])
        )

    def reset(self):
        """Call when tracking is lost for a while, so the next solve does not start from a stale pose."""
        self.retargeting.reset()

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
        palm_scale = self._robot_palm_length / np.linalg.norm(
            joint_pos[HUMAN_PALM_INDICES[1]] - joint_pos[HUMAN_PALM_INDICES[0]]
        )
        for i, chain in enumerate(self._finger_chains):
            if chain is None:
                ref_value[i] *= palm_scale
                continue
            chain_length = np.sum(
                np.linalg.norm(np.diff(joint_pos[chain], axis=0), axis=1)
            )
            ref_value[i] *= self._robot_lengths[i] / chain_length

        qpos = self.retargeting.retarget(ref_value)
        return qpos[self._robot_to_output]
