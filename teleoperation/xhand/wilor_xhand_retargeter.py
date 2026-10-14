#!/usr/bin/env python3
"""Retarget 21 WiLoR/MANO joints to the 12-DOF right XHand.

Input `/wilor/right_hand/keypoints_3d` is Float64MultiArray containing the
21 MANO joints flattened as `[wrist, thumb1..4, index1..4, ..., pinky1..4]`,
each joint ordered x,y,z.  The node only publishes proposed targets by default;
it never opens EtherCAT or commands the hand.
"""

from __future__ import annotations

import argparse
import json
import math
import socket

import numpy as np

JOINT_NAMES = (
    "thumb_abduction", "thumb_mcp", "thumb_ip", "index_abduction",
    "index_mcp", "index_pip_dip", "middle_mcp", "middle_pip_dip",
    "ring_mcp", "ring_pip_dip", "pinky_mcp", "pinky_pip_dip",
)
# Conservative operating limits verified against xhand_right.urdf.  The URDF
# permits 1.919 rad on the eight non-thumb flexion axes; teleoperation is
# intentionally capped at the requested 90 degrees (pi/2).
LOWER = np.array([0.0, 0.0, 0.0, -0.174, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
UPPER = np.array([1.832, 1.570, 1.570, 0.174, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570])


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise ValueError("degenerate WiLoR keypoints")
    return vector / norm


def bend(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Flexion in radians: 0 for a straight chain a-b-c."""
    cosine = float(np.clip(np.dot(_unit(b - a), _unit(c - b)), -1.0, 1.0))
    return math.acos(cosine)


def _scaled(angle: float, maximum: float, human_range: float) -> float:
    return float(np.clip(angle / human_range, 0.0, 1.0) * maximum)


def _signed_angle(a: np.ndarray, b: np.ndarray, normal: np.ndarray) -> float:
    return math.atan2(float(np.dot(normal, np.cross(a, b))), float(np.dot(a, b)))


def retarget_keypoints(keypoints: np.ndarray, *, thumb_abduction_offset: float = 0.92,
                       index_abduction_offset: float = 0.0) -> np.ndarray:
    """Convert a finite `(21, 3)` MANO joint array to clipped XHand radians.

    Direct correspondences are `thumb MCP`, `thumb IP`, and each non-thumb
    `MCP`.  XHand lacks human DIP joints, therefore every `*_pip_dip` actuator
    receives PIP + DIP flexion.  The XHand index lateral axis receives the
    index-vs-middle spread; the thumb lateral axis receives thumb abduction in
    the palm frame.  Offsets are calibration parameters, not learned values.
    """
    points = np.asarray(keypoints, dtype=float)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("expected 21 finite 3D keypoints with shape (21, 3)")

    wrist = points[0]
    lateral = _unit(points[5] - points[17])       # pinky -> index
    forward = _unit(points[9] - wrist)            # wrist -> middle MCP
    normal = _unit(np.cross(lateral, forward))
    # Re-orthogonalise to make the basis stable under perspective noise.
    forward = _unit(np.cross(normal, lateral))

    q = np.zeros(12, dtype=float)
    thumb_direction = _unit(points[2] - points[1])
    thumb_in_palm = _unit(thumb_direction - np.dot(thumb_direction, normal) * normal)
    q[0] = thumb_abduction_offset + _signed_angle(forward, thumb_in_palm, normal)
    q[1] = _scaled(bend(points[0], points[1], points[2]), UPPER[1], 1.4)
    q[2] = _scaled(bend(points[1], points[2], points[3]) + bend(points[2], points[3], points[4]), UPPER[2], 2.4)

    index_direction = _unit(points[6] - points[5])
    middle_direction = _unit(points[10] - points[9])
    q[3] = index_abduction_offset + _signed_angle(middle_direction, index_direction, normal)
    for base, output in ((5, 4), (9, 6), (13, 8), (17, 10)):
        q[output] = _scaled(bend(wrist, points[base], points[base + 1]), UPPER[output], 1.5)
        distal = bend(points[base], points[base + 1], points[base + 2]) + bend(points[base + 1], points[base + 2], points[base + 3])
        q[output + 1] = _scaled(distal, UPPER[output + 1], 2.5)
    return np.clip(q, LOWER, UPPER)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ros-args", action="store_true", help=argparse.SUPPRESS)
    parser.parse_known_args()  # rclpy parses ROS arguments below.
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray

    class WiLoRXHandNode(Node):
        def __init__(self):
            super().__init__("wilor_xhand_retargeter")
            self.declare_parameter("input_topic", "/wilor/right_hand/keypoints_3d")
            self.declare_parameter("output_topic", "/xhand/wilor_joint_positions")
            self.declare_parameter("udp_port", 5005)
            self.declare_parameter("publish_target_topic", False)
            self.declare_parameter("low_pass_alpha", 0.25)
            self.declare_parameter("thumb_abduction_offset", 0.92)
            self.declare_parameter("index_abduction_offset", 0.0)
            self.q = np.zeros(12)
            self.alpha = float(self.get_parameter("low_pass_alpha").value)
            udp_port = int(self.get_parameter("udp_port").value)
            self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.udp_socket.bind(("127.0.0.1", udp_port))
            self.udp_socket.setblocking(False)
            self.pub = self.create_publisher(Float64MultiArray, self.get_parameter("output_topic").value, 10)
            # Relay the raw WiLoR MANO points to ROS as well.  This is useful
            # for inspecting/calibrating the vision result independently of
            # the 12-DOF retargeted command.
            self.raw_pub = self.create_publisher(
                Float64MultiArray, self.get_parameter("input_topic").value, 10
            )
            self.target_pub = self.create_publisher(Float64MultiArray, "/xhand/target_joint_positions", 10)
            self.create_subscription(Float64MultiArray, self.get_parameter("input_topic").value, self.callback, 10)
            self.create_timer(0.005, self.udp_callback)
            self.get_logger().info(f"WiLoR -> XHand listening on udp://127.0.0.1:{udp_port}; no EtherCAT output.")

        def callback(self, message):
            values = np.asarray(message.data, dtype=float)
            self.process(values)

        def udp_callback(self):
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
            raw = Float64MultiArray(data=values.tolist())
            self.raw_pub.publish(raw)
            self.process(values)

        def process(self, values):
            if values.size != 63:
                self.get_logger().warning(f"Ignoring {values.size} values; expected 63.")
                return
            try:
                target = retarget_keypoints(
                    values.reshape(21, 3),
                    thumb_abduction_offset=float(self.get_parameter("thumb_abduction_offset").value),
                    index_abduction_offset=float(self.get_parameter("index_abduction_offset").value),
                )
            except ValueError as error:
                self.get_logger().warning(f"Ignoring WiLoR keypoints: {error}")
                return
            self.q += float(np.clip(self.alpha, 0.0, 1.0)) * (target - self.q)
            out = Float64MultiArray(data=self.q.tolist())
            self.pub.publish(out)
            if self.get_parameter("publish_target_topic").value:
                self.target_pub.publish(out)

    rclpy.init()
    node = WiLoRXHandNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:
        # The ROS signal handler invalidates the context before the executor
        # wakes up on SIGTERM.  Suppress only that normal shutdown race.
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        # ROS may already have shut down the context after SIGINT/SIGTERM.
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
