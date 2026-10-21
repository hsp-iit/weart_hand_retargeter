#!/usr/bin/env python3
"""Topic-driven Robotera XHAND bridge with tactile feedback for WEART.

Joint commands are Float64MultiArray messages with 12 radians in SDK order:
  - lerobot_control_mode=false (default): subscribe to dex_joint_topic;
  - lerobot_control_mode=true: subscribe to replay_joint_topic from LeRobot.

WEART tracking never drives the joints. XHAND tactile and measured joint
publishers remain available; xhand_tactile_to_weart_haptics.py (or the combined
WEART controller) forwards normalized tactile forces to the WEART devices.
The selected command source is configured at startup. The last valid target
is retained until another valid command arrives.
"""

from __future__ import annotations

import atexit
import select
import sys
import termios
import threading
import tty
from pathlib import Path

import numpy as np

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String


try:
    from xhand_controller import xhand_control

    XHAND_CONTROLLER_AVAILABLE = True
except Exception:
    robotera_site_packages = Path("/usr/local/lib/python3.12/dist-packages")
    if robotera_site_packages.exists():
        sys.path.append(str(robotera_site_packages))
    try:
        from xhand_controller import xhand_control

        XHAND_CONTROLLER_AVAILABLE = True
    except Exception:
        xhand_control = None
        XHAND_CONTROLLER_AVAILABLE = False

JOINT_NAMES = (
    "right_hand_thumb_bend_joint",
    "right_hand_thumb_rota_joint1",
    "right_hand_thumb_rota_joint2",
    "right_hand_index_bend_joint",
    "right_hand_index_joint1",
    "right_hand_index_joint2",
    "right_hand_mid_joint1",
    "right_hand_mid_joint2",
    "right_hand_ring_joint1",
    "right_hand_ring_joint2",
    "right_hand_pinky_joint1",
    "right_hand_pinky_joint2",
)

# Limits from robotera/xhand1/urdf/Xhand-urdf/xhand_right/urdf/xhand_right.urdf
LOWER = np.array([0.0, -0.698, 0.0, -0.174, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
UPPER = np.array([1.833, 1.570, 1.570, 0.174, 1.919, 1.919, 1.919, 1.919, 1.919, 1.919, 1.919, 1.919])
VELOCITY = np.array([16.63, 16.63, 28.38, 28.38, 16.63, 28.38, 16.63, 28.38, 16.63, 28.38, 16.63, 28.38])
TACTILE_SENSOR_IDS = tuple(range(0x11, 0x16))


def normalize_tactile_force(
    force_vector: np.ndarray,
    *,
    full_scale_n: float,
    deadband_n: float,
) -> float:
    magnitude = float(np.linalg.norm(force_vector))
    value = (magnitude - deadband_n) / max(full_scale_n - deadband_n, 1.0e-9)
    return float(np.clip(value, 0.0, 1.0))


class XHandDirectDriver:
    def __init__(
        self,
        *,
        enabled: bool,
        hand_id: int,
        protocol: str,
        ethercat_ifname: str,
        serial_port: str,
        baud_rate: int,
        kp: int,
        ki: int,
        kd: int,
        tor_max: int,
        control_mode: int,
    ):
        self.enabled = bool(enabled)
        self.hand_id = int(hand_id)
        self.protocol = str(protocol)
        self.ethercat_ifname = str(ethercat_ifname)
        self.serial_port = str(serial_port)
        self.baud_rate = int(baud_rate)
        self.kp = int(kp)
        self.ki = int(ki)
        self.kd = int(kd)
        self.tor_max = int(tor_max)
        self.control_mode = int(control_mode)
        self.dev = None

    def connect(self) -> None:
        if not self.enabled:
            print("[XHAND] hardware output DISABLED (dry-run).", flush=True)
            return
        if not XHAND_CONTROLLER_AVAILABLE:
            raise RuntimeError("Python package 'xhand_controller' is not available.")

        self.dev = xhand_control.XHandControl()
        if self.protocol == "EtherCAT":
            ports = list(self.dev.enumerate_devices("EtherCAT"))
            print(f"[XHAND] EtherCAT ports: {ports}", flush=True)
            ifname = self.ethercat_ifname or (ports[0] if ports else "")
            if not ifname:
                raise RuntimeError("No EtherCAT interface found for XHAND.")
            reply = self.dev.open_ethercat(ifname)
        elif self.protocol == "RS485":
            reply = self.dev.open_serial(self.serial_port, self.baud_rate)
        else:
            raise ValueError(f"Unsupported XHAND protocol: {self.protocol}")

        if reply.error_code != 0:
            raise RuntimeError(f"Failed to open XHAND: {reply.error_message}")

        print(f"[XHAND] connected via {self.protocol}.", flush=True)
        self.log_version_info()

    def log_version_info(self) -> None:
        sdk_version = self.dev.get_sdk_version()
        print(f"[XHAND] software SDK version: {sdk_version}", flush=True)

        version_reply, hw_version = self.dev.read_version(self.hand_id, 0)
        if version_reply.error_code == 0:
            print(f"[XHAND] hardware version (joint 0): {hw_version}", flush=True)
        else:
            print(f"[XHAND] failed to read hardware version: {version_reply.error_message}", flush=True)

        info_reply, info = self.dev.read_device_info(self.hand_id)
        if info_reply.error_code == 0:
            print(
                f"[XHAND] device info: serial_number={info.serial_number[0:16]!r} "
                f"hand_id={info.hand_id} ev_hand={info.ev_hand}",
                flush=True,
            )
        else:
            print(f"[XHAND] failed to read device info: {info_reply.error_message}", flush=True)

    def disconnect(self) -> None:
        if self.dev is not None:
            self.dev.close_device()
            self.dev = None
            print("[XHAND] disconnected.", flush=True)

    def command(self, q: np.ndarray) -> None:
        if not self.enabled:
            return
        if self.dev is None:
            raise RuntimeError("XHAND output enabled but device is not connected.")

        cmd = xhand_control.HandCommand_t()
        for i, value in enumerate(np.asarray(q, dtype=float).reshape(12)):
            finger = cmd.finger_command[i]
            finger.id = i
            finger.kp = self.kp
            finger.ki = self.ki
            finger.kd = self.kd
            finger.position = float(value)
            finger.tor_max = self.tor_max
            finger.mode = self.control_mode

        reply = self.dev.send_command(self.hand_id, cmd)
        if reply.error_code != 0:
            raise RuntimeError(f"Failed to send XHAND command: {reply.error_message}")

    def reset_tactile_sensors_sdk(self) -> None:
        if not self.enabled:
            return
        if self.dev is None:
            raise RuntimeError("XHAND is not connected.")

        for sensor_id in TACTILE_SENSOR_IDS:
            reply = self.dev.reset_sensor(self.hand_id, sensor_id)
            if reply.error_code != 0:
                raise RuntimeError(
                    f"Failed to reset XHAND tactile sensor 0x{sensor_id:02x}: "
                    f"{reply.error_message}"
                )
            print(
                f"[XHAND] SDK reset_sensor OK: sensor_id=0x{sensor_id:02x}",
                flush=True,
            )

    def read_measured_state(
        self, force_update: bool = False
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Return 12 joints, resultant fingertip forces, and every tactile taxel.

        ``calc_force`` is the SDK's force resultant for one fingertip.  In
        contrast, ``raw_force`` contains the 120 individual force vectors of
        that fingertip, ordered exactly as supplied by the Robotera SDK.
        """
        if not self.enabled:
            return np.zeros(12, dtype=float), {}, {}
        if self.dev is None:
            raise RuntimeError("XHAND is not connected.")

        reply, state = self.dev.read_state(self.hand_id, bool(force_update))
        if reply.error_code != 0:
            raise RuntimeError(f"Failed to read XHAND state: {reply.error_message}")

        joints = np.array([float(finger.position) for finger in state.finger_state], dtype=float)
        if joints.size < 12:
            raise RuntimeError(f"XHAND returned {joints.size} joints; expected 12.")

        # Robotera SDK exposes sensor_data[0..4] in fingertip order.
        forces: dict[str, np.ndarray] = {}
        raw_forces: dict[str, np.ndarray] = {}
        for sensor_index, finger_name in enumerate(("thumb", "index", "middle", "ring", "little")):
            sensor = state.sensor_data[sensor_index]
            force = sensor.calc_force
            forces[finger_name] = np.array(
                [float(force.fx), float(force.fy), float(force.fz)],
                dtype=float,
            )
            raw_forces[finger_name] = np.array(
                [[float(taxel.fx), float(taxel.fy), float(taxel.fz)] for taxel in sensor.raw_force],
                dtype=float,
            )
        return joints[:12], forces, raw_forces

class WeartXHandDirectRetargetingNode(Node):
    def __init__(
        self,
        *,
        default_enable_hardware: bool = True,
        node_name: str = "weart_xhand_direct_retargeter",
    ):
        super().__init__(node_name)

        self.declare_parameter("control_rate_hz", 30.0)
        self.declare_parameter("enable_hardware", default_enable_hardware)
        self.declare_parameter("hand_id", 0)
        self.declare_parameter("protocol", "EtherCAT")
        self.declare_parameter("ethercat_ifname", "")
        self.declare_parameter("serial_port", "/dev/ttyUSB0")
        self.declare_parameter("baud_rate", 3000000)
        self.declare_parameter("kp", 50)
        self.declare_parameter("ki", 0)
        self.declare_parameter("kd", 0)
        self.declare_parameter("tor_max", 300)
        self.declare_parameter("control_mode", 3)
        self.declare_parameter("low_pass_alpha", 0.25)
        self.declare_parameter("max_speed_rad_s", 1.5)
        self.declare_parameter("publish_xhand_tactile", True)
        self.declare_parameter("tactile_rate_hz", 20.0)
        self.declare_parameter("tactile_full_scale_n", 20.0)
        self.declare_parameter("tactile_deadband_n", 0.0)
        self.declare_parameter("enable_voice_tactile_reset", True)
        self.declare_parameter("voice_tactile_reset_topic", "/speech/recognized")
        self.declare_parameter("voice_tactile_reset_phrase", "azzera")
        self.declare_parameter("lerobot_control_mode", False)
        self.declare_parameter("dex_joint_topic", "/xhand/wilor_dex_joint_positions")
        self.declare_parameter("replay_joint_topic", "/xhand/replay_joint_positions")

        self.low_pass_alpha = float(self.get_parameter("low_pass_alpha").value)
        self.max_speed_rad_s = float(self.get_parameter("max_speed_rad_s").value)
        self.publish_xhand_tactile = bool(self.get_parameter("publish_xhand_tactile").value)
        self.tactile_full_scale_n = float(self.get_parameter("tactile_full_scale_n").value)
        self.tactile_deadband_n = float(self.get_parameter("tactile_deadband_n").value)
        self.enable_voice_tactile_reset = bool(self.get_parameter("enable_voice_tactile_reset").value)
        self.voice_tactile_reset_phrase = str(
            self.get_parameter("voice_tactile_reset_phrase").value
        ).strip().lower()
        self.lerobot_control_mode = bool(self.get_parameter("lerobot_control_mode").value)
        self.dex_joint_topic = str(self.get_parameter("dex_joint_topic").value)
        self.replay_joint_topic = str(self.get_parameter("replay_joint_topic").value)
        self.command_topic = (
            self.replay_joint_topic if self.lerobot_control_mode else self.dex_joint_topic
        )

        self.current_q = np.zeros(12, dtype=float)
        self.command_target: np.ndarray | None = None
        self.last_control_time_s = self.now_s()

        self.driver = XHandDirectDriver(
            enabled=bool(self.get_parameter("enable_hardware").value),
            hand_id=int(self.get_parameter("hand_id").value),
            protocol=str(self.get_parameter("protocol").value),
            ethercat_ifname=str(self.get_parameter("ethercat_ifname").value),
            serial_port=str(self.get_parameter("serial_port").value),
            baud_rate=int(self.get_parameter("baud_rate").value),
            kp=int(self.get_parameter("kp").value),
            ki=int(self.get_parameter("ki").value),
            kd=int(self.get_parameter("kd").value),
            tor_max=int(self.get_parameter("tor_max").value),
            control_mode=int(self.get_parameter("control_mode").value),
        )
        self.driver.connect()
        if self.driver.enabled:
            measured_q, _, _ = self.driver.read_measured_state(force_update=False)
            self.current_q = np.clip(measured_q, LOWER, UPPER)

        self.create_subscription(
            Float64MultiArray,
            self.command_topic,
            self.joint_command_callback,
            20,
        )
        if self.enable_voice_tactile_reset:
            voice_topic = str(self.get_parameter("voice_tactile_reset_topic").value)
            self.create_subscription(String, voice_topic, self.voice_reset_callback, 20)
            self.get_logger().info(
                f"Voice tactile reset enabled: topic={voice_topic} "
                f"phrase='{self.voice_tactile_reset_phrase}'"
            )

        self.target_pub = self.create_publisher(Float64MultiArray, "/xhand/target_joint_positions", 20)
        # Measured state for recorder consumers. This node is the only EtherCAT
        # owner, so downstream processes must subscribe instead of opening XHand.
        self.joint_state_pub = self.create_publisher(Float64MultiArray, "/xhand/joint_positions", 20)
        self.tactile_force_pub = self.create_publisher(Float64MultiArray, "/xhand/tactile_forces", 20)
        self.tactile_raw_vectors_pub = self.create_publisher(
            Float64MultiArray, "/xhand/tactile_raw_forces", 20
        )
        self.tactile_norm_pub = self.create_publisher(Float64MultiArray, "/xhand/tactile_normalized", 20)
        self.tactile_raw_pub = self.create_publisher(Float64MultiArray, "/xhand/tactile_force_norms", 20)

        rate_hz = float(self.get_parameter("control_rate_hz").value)
        self.timer = self.create_timer(1.0 / max(rate_hz, 1.0), self.control_step)
        tactile_rate_hz = float(self.get_parameter("tactile_rate_hz").value)
        self.tactile_timer = None
        if self.publish_xhand_tactile:
            self.tactile_timer = self.create_timer(
                1.0 / max(tactile_rate_hz, 1.0),
                self.tactile_step,
            )

        self.reset_tactile_requested = threading.Event()
        self.reset_tactile_cooldown_s = 0.5
        self.last_reset_tactile_time = -float("inf")
        self.keyboard_stop = threading.Event()
        self.keyboard_thread = None
        self.keyboard_fd = None
        self.keyboard_original_settings = None
        if self.driver.enabled:
            self.start_keyboard_listener()

        self.get_logger().info("XHAND joint command bridge started.")
        if self.driver.enabled:
            self.get_logger().warning("XHAND HARDWARE OUTPUT ENABLED.")
        else:
            self.get_logger().warning("Dry-run mode: publishing /xhand/target_joint_positions only.")
        if self.publish_xhand_tactile:
            self.get_logger().info("Publishing XHAND tactile values on /xhand/tactile_normalized.")
        source = "LeRobot" if self.lerobot_control_mode else "Dex"
        self.get_logger().info(f"Joint command source: {source} on {self.command_topic}.")

    def start_keyboard_listener(self) -> None:
        if not sys.stdin.isatty():
            self.get_logger().info(
                "stdin is not a TTY; Shift+X tactile SDK reset shortcut is disabled."
            )
            return

        self.keyboard_fd = sys.stdin.fileno()
        self.keyboard_original_settings = termios.tcgetattr(self.keyboard_fd)
        tty.setcbreak(self.keyboard_fd)
        atexit.register(self.restore_keyboard_terminal)
        self.keyboard_thread = threading.Thread(
            target=self.keyboard_listener_loop,
            daemon=True,
        )
        self.keyboard_thread.start()
        self.get_logger().info("Press Shift+X to reset XHAND tactile sensors via SDK.")

    def keyboard_listener_loop(self) -> None:
        try:
            while not self.keyboard_stop.is_set():
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if not ready:
                    continue
                char = sys.stdin.read(1)
                if char == "X":
                    self.reset_tactile_requested.set()
        except Exception as exc:
            self.get_logger().warning(f"Keyboard listener stopped: {exc}")

    def restore_keyboard_terminal(self) -> None:
        if self.keyboard_fd is None or self.keyboard_original_settings is None:
            return
        try:
            termios.tcsetattr(
                self.keyboard_fd,
                termios.TCSADRAIN,
                self.keyboard_original_settings,
            )
        except Exception as exc:
            self.get_logger().warning(f"Failed to restore terminal settings: {exc}")
        finally:
            self.keyboard_fd = None
            self.keyboard_original_settings = None

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def voice_reset_callback(self, msg: String) -> None:
        text = msg.data.strip().lower()
        if self.voice_tactile_reset_phrase and self.voice_tactile_reset_phrase in text:
            self.reset_tactile_requested.set()
            self.get_logger().info(f"Voice tactile reset requested: {msg.data!r}")

    def joint_command_callback(self, msg: Float64MultiArray) -> None:
        values = np.asarray(msg.data, dtype=float)
        if values.size != 12 or not np.all(np.isfinite(values)):
            self.get_logger().warning(
                f"Ignoring invalid XHAND joint target with {values.size} values.",
                throttle_duration_sec=1.0,
            )
            return
        self.command_target = np.clip(values, LOWER, UPPER)

    def execute_external_target(self) -> None:
        """Filter and limit commands from the single selected topic."""
        now_s = self.now_s()
        dt = max(now_s - self.last_control_time_s, 1e-3)
        self.last_control_time_s = now_s
        # Keep the timer current while waiting, so startup waiting time does
        # not become a large allowed motion step on the first command.
        if self.command_target is None:
            return
        low_pass = self.current_q + self.low_pass_alpha * (self.command_target - self.current_q)
        max_step = np.minimum(VELOCITY, self.max_speed_rad_s) * dt
        self.current_q = np.clip(
            self.current_q + np.clip(low_pass - self.current_q, -max_step, max_step),
            LOWER,
            UPPER,
        )
        msg = Float64MultiArray()
        msg.data = [float(value) for value in self.current_q]
        self.target_pub.publish(msg)
        try:
            self.driver.command(self.current_q)
        except Exception as exc:
            self.get_logger().error(
                f"XHAND external command failed: {exc}", throttle_duration_sec=1.0
            )

    def control_step(self) -> None:
        if self.reset_tactile_requested.is_set():
            self.reset_tactile_requested.clear()
            now_s = self.now_s()
            if now_s - self.last_reset_tactile_time >= self.reset_tactile_cooldown_s:
                self.last_reset_tactile_time = now_s
                try:
                    self.driver.reset_tactile_sensors_sdk()
                    self.get_logger().info("XHAND tactile sensors reset via SDK (Shift+X).")
                except Exception as exc:
                    self.get_logger().error(f"Failed to reset XHAND tactile sensors via SDK: {exc}")

        self.execute_external_target()

    def tactile_step(self) -> None:
        try:
            measured_joints, tactile_forces, tactile_raw_forces = self.driver.read_measured_state(
                force_update=False
            )
        except Exception as exc:
            self.get_logger().warning(
                f"XHAND tactile read failed: {exc}",
                throttle_duration_sec=1.0,
            )
            return

        joint_msg = Float64MultiArray()
        joint_msg.data = [float(value) for value in measured_joints]
        self.joint_state_pub.publish(joint_msg)

        tactile_msg = Float64MultiArray()
        tactile_msg.data = [
            float(value)
            for finger_name in ("thumb", "index", "middle", "ring", "little")
            for value in tactile_forces.get(finger_name, np.zeros(3))
        ]
        self.tactile_force_pub.publish(tactile_msg)

        # Five fingertips × 120 taxels × (fx, fy, fz).  Ordering is
        # thumb/index/middle/ring/little, then the SDK's taxel order, then xyz.
        raw_vectors_msg = Float64MultiArray()
        raw_vectors_msg.data = [
            float(component)
            for finger_name in ("thumb", "index", "middle", "ring", "little")
            for taxel in tactile_raw_forces.get(finger_name, np.zeros((120, 3)))
            for component in taxel
        ]
        self.tactile_raw_vectors_pub.publish(raw_vectors_msg)

        normalized = {
            name: normalize_tactile_force(
                force_vector,
                full_scale_n=self.tactile_full_scale_n,
                deadband_n=self.tactile_deadband_n,
            )
            for name, force_vector in tactile_forces.items()
        }
        raw_msg = Float64MultiArray()
        raw_msg.data = [
            float(np.linalg.norm(tactile_forces.get(name, np.zeros(3))))
            for name in ("thumb", "index", "middle")
        ]
        self.tactile_raw_pub.publish(raw_msg)

        msg = Float64MultiArray()
        msg.data = [
            float(normalized.get("thumb", 0.0)),
            float(normalized.get("index", 0.0)),
            float(normalized.get("middle", 0.0)),
        ]
        self.tactile_norm_pub.publish(msg)

    def destroy_node(self):
        self.keyboard_stop.set()
        if self.keyboard_thread is not None and self.keyboard_thread.is_alive():
            self.keyboard_thread.join(timeout=0.5)
        self.restore_keyboard_terminal()
        try:
            self.driver.disconnect()
        finally:
            return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WeartXHandDirectRetargetingNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
