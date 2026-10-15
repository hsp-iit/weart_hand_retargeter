#!/usr/bin/env python3
"""
ROS 2 node: WiLoR right-hand keypoints -> dex-retargeting -> 12 XHand joint targets.

Drop-in alternative to wilor_xhand_retargeter.py / wilor_xhand_ik_retargeter.py, with the same inputs:
  - UDP JSON packets {"keypoints_3d": [63 floats]} on 127.0.0.1:<udp_port>, relayed to <input_topic>;
  - or, with udp_port:=0, Float64MultiArray (63 floats) on <input_topic>.
The 21 keypoints are in WiLoR / OpenPose order (wrist, thumb1..4, index1..4, ..., pinky1..4), x,y,z each.

It publishes Float64MultiArray with the 12 targets in XHand SDK order on <output_topic>. It never opens EtherCAT:
run weart_xhand_direct_retargeter.py with replay_joint_topic:=<output_topic> to move the hand.
"""

import json
import socket
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from xhand_dex_retargeting import DEFAULT_CONFIG, XHandRetargeter

# Same conservative operating limits as the other WiLoR bridges: flexion capped at 90 degrees, XHand SDK order
LOWER = np.array([0.0, 0.0, 0.0, -0.174, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
UPPER = np.array(
    [1.832, 1.570, 1.570, 0.174, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570]
)


class WiLoRXHandDexRetargeterNode(Node):
    def __init__(self):
        super().__init__("wilor_xhand_dex_retargeter")
        self.declare_parameter("input_topic", "/wilor/right_hand/keypoints_3d")
        self.declare_parameter("output_topic", "/xhand/wilor_dex_joint_positions")
        self.declare_parameter("udp_port", 5005)
        self.declare_parameter("config_path", str(DEFAULT_CONFIG))
        # Restart the solver from scratch when no hand was seen for this long
        self.declare_parameter("reset_after_s", 0.5)

        self.retargeter = XHandRetargeter(self.get_parameter("config_path").value)
        self.reset_after_s = float(self.get_parameter("reset_after_s").value)
        self.last_frame_time = None
        self.num_frames = 0

        input_topic = self.get_parameter("input_topic").value
        output_topic = self.get_parameter("output_topic").value
        self.pub = self.create_publisher(Float64MultiArray, output_topic, 10)

        udp_port = int(self.get_parameter("udp_port").value)
        if udp_port > 0:
            # Relay the raw WiLoR keypoints to ROS for inspection, and retarget them directly. Not subscribing to
            # input_topic here, otherwise every UDP frame would be processed twice.
            self.raw_pub = self.create_publisher(Float64MultiArray, input_topic, 10)
            self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.udp_socket.bind(("127.0.0.1", udp_port))
            self.udp_socket.setblocking(False)
            self.create_timer(0.005, self.udp_callback)
            source = f"udp://127.0.0.1:{udp_port} (relayed to {input_topic})"
        else:
            self.create_subscription(
                Float64MultiArray, input_topic, self.topic_callback, 10
            )
            source = input_topic
        self.get_logger().info(
            f"WiLoR -> dex-retargeting -> XHand: {source} -> {output_topic}; no EtherCAT output."
        )
        self.get_logger().info(f"Output order: {self.retargeter.joint_names}")

    def topic_callback(self, msg: Float64MultiArray):
        self.process(np.asarray(msg.data, dtype=float))

    def udp_callback(self):
        # Drain the socket and keep only the newest packet
        latest = None
        while True:
            try:
                latest, _ = self.udp_socket.recvfrom(4096)
            except BlockingIOError:
                break
        if latest is None:
            return
        try:
            values = np.asarray(
                json.loads(latest)["keypoints_3d"], dtype=float
            ).reshape(-1)
        except (KeyError, TypeError, ValueError) as error:
            self.get_logger().warning(
                f"Ignoring malformed WiLoR UDP packet: {error}",
                throttle_duration_sec=1.0,
            )
            return
        if values.size == 63:
            self.raw_pub.publish(Float64MultiArray(data=values.tolist()))
        self.process(values)

    def process(self, values: np.ndarray):
        if values.size != 63 or not np.all(np.isfinite(values)):
            self.get_logger().warning(
                f"Ignoring WiLoR keypoints: expected 63 finite values, got {values.size}.",
                throttle_duration_sec=1.0,
            )
            return

        now = time.monotonic()
        if (
            self.last_frame_time is not None
            and now - self.last_frame_time > self.reset_after_s
        ):
            self.retargeter.reset()
        self.last_frame_time = now

        try:
            qpos = self.retargeter.retarget(values.reshape(21, 3))
        except (ValueError, np.linalg.LinAlgError) as error:
            self.get_logger().warning(
                f"Retargeting failed: {error}", throttle_duration_sec=1.0
            )
            return
        qpos = np.clip(qpos, LOWER, UPPER)
        self.pub.publish(Float64MultiArray(data=qpos.tolist()))

        self.num_frames += 1
        if self.num_frames % 30 == 0:
            self.get_logger().info(
                "q = " + np.array2string(qpos, precision=2, suppress_small=True)
            )


def main():
    rclpy.init()
    node = WiLoRXHandDexRetargeterNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
