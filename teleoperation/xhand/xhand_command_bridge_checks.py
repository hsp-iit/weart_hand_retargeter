"""Dry-run ROS regression checks; never connect to XHAND or WEART hardware.

Run with an isolated ROS domain:
  pixi run --as-is env ROS_DOMAIN_ID=197 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
    python -B teleoperation/xhand/xhand_command_bridge_checks.py
"""

import time
import unittest
from unittest.mock import Mock

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String

from weart_xhand_direct_retargeter import LOWER, UPPER, WeartXHandDirectRetargetingNode


class CommandBridgeTests(unittest.TestCase):
    def start_bridge(self, lerobot=False, extra_args=()):
        rclpy.init(args=[
            "--ros-args", "-p", "enable_hardware:=false",
            "-p", f"lerobot_control_mode:={str(lerobot).lower()}",
            "-p", "max_speed_rad_s:=1.0", *extra_args,
        ])
        self.addCleanup(rclpy.shutdown)
        bridge = WeartXHandDirectRetargetingNode()
        self.addCleanup(bridge.destroy_node)
        bridge.timer.cancel()
        bridge.tactile_timer.cancel()
        bridge.driver.command = Mock()
        peer = Node("xhand_bridge_test_peer")
        self.addCleanup(peer.destroy_node)
        executor = SingleThreadedExecutor()
        executor.add_node(bridge)
        executor.add_node(peer)
        self.addCleanup(executor.shutdown)
        return bridge, peer, executor

    def spin_until(self, executor, condition):
        deadline = time.monotonic() + 3.0
        while not condition() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.02)
        self.assertTrue(condition(), "ROS message/discovery timed out")

    def check_source(self, lerobot, extra_args=()):
        bridge, peer, executor = self.start_bridge(lerobot, extra_args)
        selected = bridge.replay_joint_topic if lerobot else bridge.dex_joint_topic
        other = bridge.dex_joint_topic if lerobot else bridge.replay_joint_topic
        topics = {sub.topic_name for sub in bridge.subscriptions}
        self.assertEqual(topics, {selected, "/speech/recognized"})
        self.assertNotIn(
            "/xhand/weart_joint_positions",
            {pub.topic_name for pub in bridge.publishers},
        )
        active_pub = peer.create_publisher(Float64MultiArray, selected, 10)
        inactive_pub = peer.create_publisher(Float64MultiArray, other, 10)
        self.spin_until(executor, lambda: active_pub.get_subscription_count() == 1)
        self.assertEqual(inactive_pub.get_subscription_count(), 0)
        inactive_pub.publish(Float64MultiArray(data=[0.8] * 12))
        bridge.control_step()
        bridge.driver.command.assert_not_called()
        self.assertIsNone(bridge.command_target)

        active_pub.publish(Float64MultiArray(data=[0.1] * 12))
        self.spin_until(executor, lambda: bridge.command_target is not None)
        np.testing.assert_allclose(bridge.command_target, 0.1)
        bridge.control_step()
        bridge.driver.command.assert_called_once()
        self.assertTrue(np.all(bridge.current_q > 0))

    def test_dex_source(self):
        self.check_source(False)

    def test_lerobot_source(self):
        self.check_source(True)

    def test_custom_dex_topic(self):
        self.check_source(False, ["-p", "dex_joint_topic:=/test/dex"])

    def test_custom_replay_topic(self):
        self.check_source(True, ["-p", "replay_joint_topic:=/test/replay"])

    def test_validation_joint_limits_and_speed_after_waiting(self):
        bridge, _, _ = self.start_bridge()
        for data in ([], [0.0] * 11, [0.0] * 13, [float("nan")] * 12,
                     [float("inf")] * 12):
            bridge.joint_command_callback(Float64MultiArray(data=data))
            self.assertIsNone(bridge.command_target)
        bridge.now_s = Mock(return_value=100.0)
        bridge.last_control_time_s = 0.0
        bridge.control_step()
        bridge.driver.command.assert_not_called()
        bridge.joint_command_callback(Float64MultiArray(data=[100.0] * 12))
        np.testing.assert_array_equal(bridge.command_target, UPPER)
        bridge.now_s.return_value = 100.02
        bridge.control_step()
        self.assertTrue(np.all(bridge.current_q <= 0.02000001))
        self.assertTrue(np.all(bridge.current_q > 0))
        bridge.joint_command_callback(Float64MultiArray(data=[float("nan")] * 12))
        np.testing.assert_array_equal(bridge.command_target, UPPER)
        bridge.joint_command_callback(Float64MultiArray(data=[-100.0] * 12))
        np.testing.assert_array_equal(bridge.command_target, LOWER)

    def test_tactile_feedback_and_reset_without_joint_commands(self):
        bridge, peer, executor = self.start_bridge()
        fingers = ("thumb", "index", "middle", "ring", "little")
        forces = {name: np.array([0.0, 0.0, 5.0 * (i + 1)])
                  for i, name in enumerate(fingers)}
        raw = {name: np.full((120, 3), float(i))
               for i, name in enumerate(fingers)}
        measured = np.arange(12, dtype=float) / 10.0
        bridge.driver.read_measured_state = Mock(return_value=(measured, forces, raw))
        bridge.driver.reset_tactile_sensors_sdk = Mock()
        received = {}
        topics = ("joint_positions", "tactile_forces", "tactile_raw_forces",
                  "tactile_normalized", "tactile_force_norms")
        for name in topics:
            peer.create_subscription(
                Float64MultiArray, f"/xhand/{name}",
                lambda msg, key=name: received.__setitem__(key, list(msg.data)), 20,
            )
        publishers = (bridge.joint_state_pub, bridge.tactile_force_pub,
                      bridge.tactile_raw_vectors_pub, bridge.tactile_norm_pub,
                      bridge.tactile_raw_pub)
        self.spin_until(executor, lambda: all(p.get_subscription_count() for p in publishers))
        bridge.tactile_step()
        self.spin_until(executor, lambda: len(received) == len(topics))
        np.testing.assert_array_equal(received["joint_positions"], measured)
        np.testing.assert_allclose(received["tactile_normalized"], [0.25, 0.5, 0.75])
        np.testing.assert_allclose(received["tactile_force_norms"], [5.0, 10.0, 15.0])
        np.testing.assert_array_equal(
            received["tactile_forces"], np.concatenate(list(forces.values())),
        )
        np.testing.assert_array_equal(
            received["tactile_raw_forces"], np.concatenate(list(raw.values())).ravel(),
        )
        bridge.voice_reset_callback(String(data="azzera"))
        bridge.control_step()
        bridge.driver.reset_tactile_sensors_sdk.assert_called_once()
        bridge.driver.command.assert_not_called()


if __name__ == "__main__":
    unittest.main()
