"""Check impact force pulses with the real SDK and a simulated WEART client."""

import copy
import unittest
from unittest.mock import MagicMock, patch

import rclpy
from std_msgs.msg import Float64MultiArray

from weart_combined_controller.combined_controller import CombinedController
from weart_interfaces.msg import WeartFingerState
from rclpy.node import Node


class FakeWeartClient:
    def __init__(self):
        self.messages = []
        self.connected = True
        self.fail_force = None
        self.stopped = False

    def IsConnected(self):
        return self.connected

    def _sendMessage(self, message):
        if message.getID() == "force" and message._force[0] == self.fail_force:
            raise RuntimeError("simulated force send failure")
        self.messages.append(copy.deepcopy(message))

    def Stop(self):
        self.stopped = True

    def Close(self):
        self.connected = False


class ImpactForcePulseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init(
            args=["--ros-args", "-p", "tactile_sensor:=xhand", "-p", "xhand_smoothing_alpha:=1.0"],
            domain_id=157,
        )

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.now = 1.0
        self.clock = patch(
            "weart_combined_controller.combined_controller.time.monotonic",
            side_effect=lambda: self.now,
        )
        self.clock.start()
        # Tracking publication is unrelated to these force-path checks. Keep
        # real ROS standard-message publishers and the real WEART SDK, without
        # requiring a matching compiled tracking-message typesupport library.
        create_publisher = Node.create_publisher
        def publisher(node, message_type, *args, **kwargs):
            if message_type is WeartFingerState:
                return MagicMock()
            return create_publisher(node, message_type, *args, **kwargs)
        with patch.object(Node, "create_publisher", publisher):
            self.node = CombinedController()
        self.node.force_log_period_s = 0.0
        self.client = FakeWeartClient()
        self.node._client = self.client
        self.node._configure_haptics()
        self.commands = []
        self.node._force_command_publishers["thumb"].publish = MagicMock(
            side_effect=lambda message: self.commands.append(message.data)
        )
        self.node._impact_publishers["thumb"].publish = MagicMock()

    def tearDown(self):
        self.client.fail_force = None
        self.client.connected = True
        self.node.shutdown()
        self.node._haptic_telemetry.close()
        self.node.destroy_node()
        self.clock.stop()

    def begin(self, base=0.8):
        self.node._send_force("thumb", base)
        self.node._start_impact("thumb", self.now, 4.0, 80.0)

    def tick(self, now):
        self.now = now
        self.node._tick_impacts()

    def test_full_transition_from_high_base_and_latest_force_restoration(self):
        self.begin()
        self.assertEqual(self.commands, [0.8, 0.0])
        self.node._on_xhand_tactile(Float64MultiArray(data=[0.7, 0.0, 0.0]))
        self.tick(1.019)
        self.assertEqual(self.commands, [0.8, 0.0])
        self.tick(1.021)
        self.assertEqual(self.commands, [0.8, 0.0, 1.0])
        self.node._on_xhand_tactile(Float64MultiArray(data=[0.6, 0.0, 0.0]))
        self.assertEqual(self.node._last_force_commands["thumb"], 1.0)
        self.tick(1.100)
        self.assertEqual(self.commands[-1], 1.0)
        self.tick(1.102)
        restored = 0.6 * self.node.xhand_weart_max_force
        self.assertEqual(self.commands, [0.8, 0.0, 1.0, restored])
        self.assertFalse(self.node._force_pulse_active("thumb"))
        self.assertFalse(any(message.getID() == "texture" for message in self.client.messages))
        wire_values = [
            message._force[0] for message in self.client.messages
            if message.getID() == "force" and message._actuationPoint == self.node._haptics["thumb"].actuationPointFlag
        ]
        distinct = [value for index, value in enumerate(wire_values) if index == 0 or value != wire_values[index - 1]]
        self.assertEqual(distinct, [0.8, 0.0, 1.0, restored])

    def test_pulse_bypasses_base_maximum_and_smoothing(self):
        self.node.xhand_weart_max_force = 0.68
        self.node.xhand_smoothing_alpha = 0.35
        self.node._on_xhand_tactile(Float64MultiArray(data=[1.0, 0.0, 0.0]))
        base = self.node._base_force_commands["thumb"]
        self.assertAlmostEqual(base, 0.238)
        self.node._start_impact("thumb", self.now, 4.0, 80.0)
        self.tick(1.021)
        self.assertEqual(self.commands[-1], 1.0)
        self.tick(1.102)
        self.assertAlmostEqual(self.commands[-1], base)

    def test_release_during_peak_restores_zero(self):
        self.begin()
        self.tick(1.021)
        self.node._stop_effect("thumb")
        self.assertEqual(self.commands[-1], 1.0)
        self.tick(1.102)
        self.assertEqual(self.commands[-1], 0.0)
        self.assertFalse(self.node._effect_active["thumb"])

    def test_watchdog_cancels_with_zero(self):
        self.begin()
        self.node._last_force_update["thumb"] = 1.0
        self.tick(1.021)
        self.now = 1.6
        self.node._watchdog()
        self.assertEqual(self.commands[-1], 0.0)
        self.assertFalse(self.node._force_pulse_active("thumb"))
        before = list(self.commands)
        self.tick(1.7)
        self.assertEqual(self.commands, before)

    def test_shutdown_cancels_with_zero(self):
        self.begin()
        self.tick(1.021)
        self.node.shutdown()
        self.assertEqual(self.commands[-1], 0.0)
        self.assertFalse(self.node._force_pulse_active("thumb"))
        self.assertTrue(self.client.stopped)

    def test_failed_reset_does_not_advance_to_peak(self):
        self.node._send_force("thumb", 0.8)
        self.client.fail_force = 0.0
        self.node._start_impact("thumb", self.now, 4.0, 80.0)
        self.tick(1.2)
        self.assertNotIn(1.0, self.commands)
        self.assertEqual(self.commands[-1], 0.8)
        self.assertFalse(self.node._force_pulse_active("thumb"))
        self.node._impact_publishers["thumb"].publish.assert_not_called()

    def test_failed_peak_restores_base(self):
        self.begin()
        self.client.fail_force = 1.0
        self.tick(1.021)
        self.assertEqual(self.commands, [0.8, 0.0, 0.8])
        self.assertFalse(self.node._force_pulse_active("thumb"))

    def test_restore_retry_uses_latest_base(self):
        self.begin()
        self.tick(1.021)
        self.node._send_force("thumb", 0.6)
        self.client.fail_force = 0.6
        self.tick(1.102)
        self.assertEqual(self.node._impact_phase["thumb"], "restore")
        self.assertEqual(self.commands[-1], 1.0)
        self.node._send_force("thumb", 0.7)
        self.tick(1.153)
        self.assertEqual(self.commands[-1], 0.7)
        self.assertEqual(self.commands.count(1.0), 1)
        self.assertFalse(self.node._force_pulse_active("thumb"))

    def test_disconnect_during_reset_does_not_send_peak_on_reconnect(self):
        self.begin()
        self.client.connected = False
        self.tick(1.021)
        self.assertEqual(self.node._impact_phase["thumb"], "restore")
        self.client.connected = True
        self.tick(1.072)
        self.assertEqual(self.commands, [0.8, 0.0, 0.8])

    def test_an_active_pulse_is_not_restarted(self):
        self.begin()
        until = self.node._impact_until["thumb"]
        self.now = 1.01
        self.node._start_impact("thumb", self.now, 4.0, 80.0)
        self.assertEqual(self.commands, [0.8, 0.0])
        self.assertEqual(self.node._impact_until["thumb"], until)

    def test_vibration_mode_preserves_continuous_pressure(self):
        self.node.xhand_impact_mode = "vibration"
        self.node._configure_haptics()
        self.begin()
        self.assertEqual(self.commands, [0.8])
        self.assertTrue(self.node._haptics["thumb"].weArtTexture.active)
        self.node._send_force("thumb", 0.7)
        self.tick(1.081)
        self.assertEqual(self.commands, [0.8, 0.7])
        self.assertFalse(self.node._haptics["thumb"].weArtTexture.active)
        self.assertEqual(self.node._haptics["thumb"].weArtForce.value, 0.7)

    def test_force_topic_triggers_pulse_even_above_normalization_full_scale(self):
        self.node._on_xhand_tactile(Float64MultiArray(data=[1.0, 0.0, 0.0]))
        self.node._on_xhand_forces(Float64MultiArray(data=[0., 0., 30.] + [0.] * 6))
        self.now = 1.05
        self.node._on_xhand_forces(Float64MultiArray(data=[0., 0., 34.] + [0.] * 6))
        self.assertEqual(self.commands, [0.68, 0.0])
        self.assertEqual(self.node._impact_phase["thumb"], "reset")
        self.assertIsNone(self.node._impact_phase["index"])
        self.tick(1.071)
        self.assertEqual(self.commands[-1], 1.0)
        self.tick(1.152)
        self.assertEqual(self.commands[-1], 0.68)

    def test_force_topic_detects_direction_change(self):
        self.node._on_xhand_tactile(Float64MultiArray(data=[0.5, 0.0, 0.0]))
        self.node._on_xhand_forces(Float64MultiArray(data=[0., 0., 3.] + [0.] * 6))
        self.now = 1.05
        self.node._on_xhand_forces(Float64MultiArray(data=[1.8, 0., 2.4] + [0.] * 6))
        self.assertEqual(self.commands[-1], 0.0)
        self.assertTrue(self.node._force_pulse_active("thumb"))

    def test_force_topic_cannot_trigger_when_normalized_input_is_stale(self):
        self.node._on_xhand_tactile(Float64MultiArray(data=[0.5, 0.0, 0.0]))
        self.now = 2.0
        self.node._on_xhand_forces(Float64MultiArray(data=[0., 0., 3.] + [0.] * 6))
        self.now = 2.05
        self.node._on_xhand_forces(Float64MultiArray(data=[0., 0., 7.] + [0.] * 6))
        self.assertFalse(self.node._force_pulse_active("thumb"))

    def test_force_topic_can_be_disabled(self):
        self.node.xhand_impact_enabled = False
        self.node._on_xhand_tactile(Float64MultiArray(data=[0.5, 0.0, 0.0]))
        self.node._on_xhand_forces(Float64MultiArray(data=[0., 0., 3.] + [0.] * 6))
        self.now = 1.05
        self.node._on_xhand_forces(Float64MultiArray(data=[0., 0., 7.] + [0.] * 6))
        self.assertFalse(self.node._force_pulse_active("thumb"))


if __name__ == "__main__":
    unittest.main()
