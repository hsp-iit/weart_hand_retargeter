#!/usr/bin/env python3
"""Geometry IK retargeter: WiLoR MANO landmarks -> 12-DOF right XHand.

The solver uses the supplied XHand URDF through Pinocchio.  It fits the three
distal landmarks of every finger (PIP, DIP, tip) to their XHand counterparts,
after a rigid palm-frame alignment.  The alignment deliberately removes global
wrist position/orientation, which WiLoR monocular 3-D cannot estimate reliably.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares


def default_urdf_path() -> str:
    """Locate the robot model without requiring the original developer's home."""
    if os.environ.get("XHAND_URDF"):
        return str(Path(os.environ["XHAND_URDF"]).expanduser())
    relative = Path("robotera/xhand1/urdf/Xhand-urdf/xhand_right/urdf/xhand_right.urdf")
    workspace = Path(__file__).resolve().parents[2]
    candidates = [
        workspace.parent / "ergocub2-design-hand" / relative,
        Path("/usr/local/robot/ergocub2-design-hand") / relative,
        Path("/home/panda-admin/users/lgori/ergocub2-design-hand") / relative,
    ]
    return str(next((path for path in candidates if path.is_file()), candidates[0]))


DEFAULT_URDF = default_urdf_path()
JOINT_NAMES = (
    "thumb_abduction", "thumb_mcp", "thumb_ip", "index_abduction",
    "index_mcp", "index_pip_dip", "middle_mcp", "middle_pip_dip",
    "ring_mcp", "ring_pip_dip", "pinky_mcp", "pinky_pip_dip",
)
# Conservative human-operated limits: the URDF permits up to 1.919 rad on
# flexion, but the requested operating cap is 90 degrees.
LOWER = np.array([0.0, 0.0, 0.0, -0.174, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
UPPER = np.array([1.832, 1.570, 1.570, 0.174, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570])

# Pinocchio's URDF configuration order differs from the XHand SDK order above.
PIN_FROM_XHAND = np.array([3, 4, 5, 6, 7, 10, 11, 8, 9, 0, 1, 2])
FEATURE_FRAMES = (
    "right_hand_thumb_rota_link1", "right_hand_thumb_rota_link2", "right_hand_thumb_rota_tip",
    "right_hand_index_rota_link1", "right_hand_index_rota_link2", "right_hand_index_rota_tip",
    "right_hand_mid_link1", "right_hand_mid_link2", "right_hand_mid_tip",
    "right_hand_ring_link1", "right_hand_ring_link2", "right_hand_ring_tip",
    "right_hand_pinky_link1", "right_hand_pinky_link2", "right_hand_pinky_tip",
)
# WiLoR points corresponding to PIP, DIP and tip; thumb starts one landmark earlier.
FEATURE_KEYPOINTS = np.array([2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20])
# Each FEATURE_KEYPOINTS triplet is PIP, DIP, tip. The corresponding MANO
# MCP/CMC is used to lengthen the digit without changing its observed bend.
FEATURE_GROUPS = (
    (slice(0, 3), 1),   # thumb: CMC -> MCP/IP/tip
    (slice(3, 6), 5),   # index: MCP -> PIP/DIP/tip
    (slice(6, 9), 9),   # middle
    (slice(9, 12), 13), # ring
    (slice(12, 15), 17), # little
)


def procrustes_rotation(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return centered source/target after best proper rigid alignment."""
    source_centered = source - source.mean(axis=0)
    target_centered = target - target.mean(axis=0)
    u, _, vt = np.linalg.svd(source_centered.T @ target_centered)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return source_centered @ rotation, target_centered, rotation


class XHandIK:
    def __init__(
        self,
        urdf_path: str,
        *,
        regularization: float = 0.015,
        max_nfev: int = 25,
        finger_extension_m: float = 0.0,
    ):
        path = Path(urdf_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"XHand URDF not found: {path}. Set XHAND_URDF or pass "
                "--ros-args -p urdf_path:=/path/to/xhand_right.urdf"
            )
        self.model = pin.buildModelFromUrdf(str(path))
        if self.model.nq != 12:
            raise ValueError(f"Expected 12 XHand DoF in URDF, got {self.model.nq}")
        self.data = self.model.createData()
        self.frame_ids = [self.model.getFrameId(name) for name in FEATURE_FRAMES]
        if any(frame_id == len(self.model.frames) for frame_id in self.frame_ids):
            raise ValueError("Required fingertip frame absent from XHand URDF")
        self.regularization = float(regularization)
        self.max_nfev = int(max_nfev)
        self.finger_extension_m = float(finger_extension_m)
        self.previous = np.zeros(12)
        self.robot_scale = self._robot_palm_width()

    def _extend_finger_targets(
        self, target: np.ndarray, palm_relative_points: np.ndarray
    ) -> np.ndarray:
        """Lengthen every WiLoR digit by finger_extension_m at its tip.

        The intermediate landmarks are scaled about their MCP/CMC. Therefore
        the digit's measured curvature is preserved, while a 0.02 m setting
        makes the fitted tip target 2 cm farther from the palm.
        """
        if abs(self.finger_extension_m) < 1e-9:
            return target

        extended = target.copy()
        for feature_slice, base_keypoint in FEATURE_GROUPS:
            base = palm_relative_points[base_keypoint]
            feature_points = target[feature_slice]
            tip_length = float(np.linalg.norm(feature_points[-1] - base))
            if tip_length < 1e-6:
                continue
            extension_scale = 1.0 + self.finger_extension_m / tip_length
            extended[feature_slice] = base + extension_scale * (feature_points - base)
        return extended

    def _forward_points(self, xhand_q: np.ndarray) -> np.ndarray:
        pin_q = np.asarray(xhand_q, dtype=float)[PIN_FROM_XHAND]
        pin.forwardKinematics(self.model, self.data, pin_q)
        pin.updateFramePlacements(self.model, self.data)
        return np.array([self.data.oMf[frame_id].translation for frame_id in self.frame_ids])

    def _robot_palm_width(self) -> float:
        # Distance between index and little-finger bases at zero pose.
        zero = np.zeros(12)
        pin_q = zero[PIN_FROM_XHAND]
        pin.forwardKinematics(self.model, self.data, pin_q)
        pin.updateFramePlacements(self.model, self.data)
        index = self.data.oMf[self.model.getFrameId("right_hand_index_bend_link")].translation
        pinky = self.data.oMf[self.model.getFrameId("right_hand_pinky_link1")].translation
        return float(np.linalg.norm(index - pinky))

    def solve(self, keypoints: np.ndarray) -> tuple[np.ndarray, float]:
        points = np.asarray(keypoints, dtype=float)
        if points.shape != (21, 3) or not np.isfinite(points).all():
            raise ValueError("expected 21 finite 3-D WiLoR keypoints")
        palm_width = float(np.linalg.norm(points[5] - points[17]))
        if palm_width < 1e-5:
            raise ValueError("degenerate WiLoR palm")
        # Preserve relative hand shape but scale it to the robot palm width.
        palm_relative_points = (points - points[0]) * (self.robot_scale / palm_width)
        target = self._extend_finger_targets(
            palm_relative_points[FEATURE_KEYPOINTS], palm_relative_points
        )
        previous = self.previous.copy()

        def residual(q: np.ndarray) -> np.ndarray:
            robot = self._forward_points(q)
            robot_aligned, target_centered, _ = procrustes_rotation(robot, target)
            geometry = (robot_aligned - target_centered).ravel()
            smoothness = self.regularization * (q - previous)
            return np.concatenate((geometry, smoothness))

        solution = least_squares(
            residual, previous, bounds=(LOWER, UPPER), method="trf",
            max_nfev=self.max_nfev, ftol=1e-6, xtol=1e-6, gtol=1e-6,
        )
        self.previous = np.clip(solution.x, LOWER, UPPER)
        geometry_error = residual(self.previous)[:45].reshape(-1, 3)
        rmse_m = float(np.sqrt(np.mean(np.square(geometry_error))))
        return self.previous.copy(), rmse_m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ros-args", action="store_true", help=argparse.SUPPRESS)
    parser.parse_known_args()
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray

    class WiLoRXHandIKNode(Node):
        def __init__(self):
            super().__init__("wilor_xhand_ik_retargeter")
            self.declare_parameter("input_topic", "/wilor/right_hand/keypoints_3d")
            self.declare_parameter("output_topic", "/xhand/wilor_ik_joint_positions")
            self.declare_parameter("quality_topic", "/xhand/wilor_ik_rmse_m")
            self.declare_parameter("udp_port", 5005)
            self.declare_parameter("urdf_path", DEFAULT_URDF)
            self.declare_parameter("low_pass_alpha", 0.35)
            self.declare_parameter("regularization", 0.015)
            self.declare_parameter("max_nfev", 25)
            self.declare_parameter("finger_extension_m", 0.02)
            self.ik = XHandIK(
                str(self.get_parameter("urdf_path").value),
                regularization=float(self.get_parameter("regularization").value),
                max_nfev=int(self.get_parameter("max_nfev").value),
                finger_extension_m=float(
                    self.get_parameter("finger_extension_m").value
                ),
            )
            self.q = np.zeros(12)
            self.alpha = float(self.get_parameter("low_pass_alpha").value)
            self.pub = self.create_publisher(Float64MultiArray, self.get_parameter("output_topic").value, 10)
            self.quality_pub = self.create_publisher(Float64MultiArray, self.get_parameter("quality_topic").value, 10)
            self.raw_pub = self.create_publisher(Float64MultiArray, self.get_parameter("input_topic").value, 10)
            self.create_subscription(Float64MultiArray, self.get_parameter("input_topic").value, self.callback, 10)
            self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.udp_socket.bind(("127.0.0.1", int(self.get_parameter("udp_port").value)))
            self.udp_socket.setblocking(False)
            self.create_timer(0.005, self.udp_callback)
            extension_cm = 100.0 * self.ik.finger_extension_m
            self.get_logger().info(
                "WiLoR -> XHand IK ready; no EtherCAT output. "
                f"Finger extension: {extension_cm:.1f} cm."
            )

        def callback(self, message: Float64MultiArray) -> None:
            self.process(np.asarray(message.data, dtype=float))

        def udp_callback(self) -> None:
            latest = None
            while True:
                try:
                    latest, _ = self.udp_socket.recvfrom(4096)
                except BlockingIOError:
                    break
            if latest is None:
                return
            try:
                values = np.asarray(json.loads(latest)["keypoints_3d"], dtype=float).reshape(-1)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                self.get_logger().warning(f"Ignoring malformed WiLoR UDP packet: {error}")
                return
            if values.size != 63:
                self.get_logger().warning(f"Ignoring {values.size} values; expected 63.")
                return
            self.raw_pub.publish(Float64MultiArray(data=values.tolist()))
            # The subscription above receives this local ROS publication and
            # calls process().  Do not solve twice per camera frame.

        def process(self, values: np.ndarray) -> None:
            if values.size != 63:
                return
            try:
                target, rmse_m = self.ik.solve(values.reshape(21, 3))
            except ValueError as error:
                self.get_logger().warning(f"Ignoring WiLoR keypoints: {error}")
                return
            self.q += float(np.clip(self.alpha, 0.0, 1.0)) * (target - self.q)
            self.pub.publish(Float64MultiArray(data=self.q.tolist()))
            self.quality_pub.publish(Float64MultiArray(data=[rmse_m]))

    rclpy.init()
    node = WiLoRXHandIKNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
