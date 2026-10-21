#!/usr/bin/env python3
"""
ROS 2 node: WiLoR right-hand keypoints -> dex-retargeting -> 12 XHand joint targets.

Drop-in alternative to wilor_xhand_retargeter.py / wilor_xhand_ik_retargeter.py, with the same inputs:
  - UDP JSON packets {"keypoints_3d": [63 floats]} on 127.0.0.1:<udp_port>, relayed to <input_topic>;
  - or, with udp_port:=0, Float64MultiArray (63 floats) on <input_topic>.
The 21 keypoints are in WiLoR / OpenPose order (wrist, thumb1..4, index1..4, ..., pinky1..4), x,y,z each.

It publishes Float64MultiArray with the 12 targets in XHand SDK order on <output_topic>. It never opens EtherCAT:
run weart_xhand_direct_retargeter.py with lerobot_control_mode:=false and
dex_joint_topic:=<output_topic> to move the hand.

Calibration: with calibrate_s:=3.0, the operator
  1. holds the hand fully open for the first 3 s of tracking: each finger's curl ratio and direction are mapped to a
     straight robot finger, and the thumb rotation to XHand's 0;
  2. after a short pause, touches the pinky tip with the thumb tip for 3 s: that thumb rotation is mapped to XHand's
     maximum thumb rotation (105 deg).
Both are saved to <calibration_file>, shared with the other WiLoR bridges (xhand_hand_calibration.py); later runs
load it automatically. Nothing is published while calibrating.

When WiLoR sees a deliberate thumb-index pinch, the first six joints are
instead read from xhand_pinch_table.csv.  The gate is intentionally strict:
the tips must be close and middle/ring/pinky must remain extended.  This
avoids treating WiLoR's occasional curled-hand reconstruction as a pinch.
"""

import atexit
import json
import select
import socket
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Float64, Float64MultiArray

from xhand_dex_retargeting import DEFAULT_CONFIG, XHandRetargeter
from xhand_hand_calibration import DEFAULT_CALIBRATION, HandCalibration, HandCalibrator

# Same conservative operating limits as the other WiLoR bridges: flexion capped at 90 degrees, XHand SDK order
LOWER = np.array([0.0, 0.0, 0.0, -0.174, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
UPPER = np.array(
    [1.832, 1.570, 1.570, 0.174, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570, 1.570]
)
PINCH_TABLE_PATH = Path(__file__).with_name("xhand_pinch_table.csv")


def load_pinch_table(path: Path = PINCH_TABLE_PATH) -> np.ndarray:
    """Load [aperture_mm, thumb/index XHand joints], ordered by aperture."""
    table = np.loadtxt(path, delimiter=",", ndmin=2)
    if table.shape[1] != 7 or len(table) < 2 or not np.isfinite(table).all():
        raise ValueError(f"{path}: expected at least two rows of seven finite values")
    if not np.all(np.diff(table[:, 0]) > 0.0):
        raise ValueError(f"{path}: aperture values must be strictly increasing")
    if np.any(table[:, 1:] < LOWER[:6]) or np.any(table[:, 1:] > UPPER[:6]):
        raise ValueError(f"{path}: XHand joints outside operating limits")
    return table


def finger_extension(points: np.ndarray, base: int) -> float:
    """Straightness proxy: 1 for a straight base-to-tip finger, lower when curled."""
    chain = points[base : base + 4]
    length = float(np.sum(np.linalg.norm(np.diff(chain, axis=0), axis=1)))
    if length < 1e-8:
        raise ValueError("zero-length finger")
    return float(np.linalg.norm(chain[-1] - chain[0]) / length)


def pinch_geometry(points: np.ndarray) -> tuple[float, float]:
    """Return thumb-index distance and the least extension of the other fingers.

    Both values are normalized by wrist-to-middle-MCP palm length, except the
    extension which is a dimensionless straightness ratio.
    """
    palm_length = float(np.linalg.norm(points[9] - points[0]))
    if palm_length < 1e-8:
        raise ValueError("zero-length palm")
    tip_distance = float(np.linalg.norm(points[4] - points[8]) / palm_length)
    other_extension = min(finger_extension(points, base) for base in (9, 13, 17))
    return tip_distance, other_extension


def table_pinch_target(
    direct_target: np.ndarray,
    aperture_mm: float,
    table: np.ndarray,
    joint_offsets_rad: np.ndarray,
    other_fingers_max_rad: float,
) -> np.ndarray:
    """Replace thumb/index with the CSV pose; retain the other dex targets."""
    target = np.asarray(direct_target, dtype=float).copy()
    target[:6] = [
        np.interp(aperture_mm, table[:, 0], table[:, joint + 1])
        for joint in range(6)
    ]
    target[:6] += joint_offsets_rad
    target[6:] = np.minimum(target[6:], other_fingers_max_rad)
    return np.clip(target, LOWER, UPPER)


class WiLoRXHandDexRetargeterNode(Node):
    def __init__(self):
        super().__init__("wilor_xhand_dex_retargeter")
        self.declare_parameter("input_topic", "/wilor/right_hand/keypoints_3d")
        self.declare_parameter("output_topic", "/xhand/wilor_dex_joint_positions")
        self.declare_parameter("udp_port", 5005)
        self.declare_parameter("config_path", str(DEFAULT_CONFIG))
        # Restart the solver from scratch when no hand was seen for this long
        self.declare_parameter("reset_after_s", 0.5)
        self.declare_parameter("calibration_file", str(DEFAULT_CALIBRATION))
        # > 0: record a new calibration (open hand, then pinky pinch), this many seconds of tracking each, then save it
        self.declare_parameter("calibrate_s", 0.0)
        # Pinch gating, see XHandRetargeter: thumb tip -> fingertip distances in palm lengths
        self.declare_parameter("pinch_near", 0.4)
        self.declare_parameter("pinch_far", 0.7)
        self.declare_parameter("pinch_relax", 1.0)
        # A separate, deliberately conservative gate for the calibrated CSV
        # trajectory. Distances are thumb-tip/index-tip over palm length.
        self.declare_parameter("pinch_table_enabled", True)
        self.declare_parameter("pinch_tip_distance_enter", 0.28)
        # Other fingers use tip-base / bone-chain length: 1 means straight.
        self.declare_parameter("pinch_other_extension_enter", 0.82)
        # The table has only two commanded states while pinch is latched:
        # 0 mm for close tips, this opening for tips apart.  WiLoR is not
        # reliable enough to command a squeeze beyond contact.
        self.declare_parameter("pinch_table_open_aperture_mm", 25.0)
        self.declare_parameter("pinch_table_joint_offsets_rad", [0.0] * 6)
        self.declare_parameter("pinch_other_fingers_max_rad", 1.0)

        self.retargeter = XHandRetargeter(
            self.get_parameter("config_path").value,
            pinch_near=float(self.get_parameter("pinch_near").value),
            pinch_far=float(self.get_parameter("pinch_far").value),
            pinch_relax=float(self.get_parameter("pinch_relax").value),
        )
        self.reset_after_s = float(self.get_parameter("reset_after_s").value)
        self.last_frame_time = None
        self.num_frames = 0
        self.pinch_table_enabled = bool(self.get_parameter("pinch_table_enabled").value)
        self.pinch_tip_distance_enter = float(
            self.get_parameter("pinch_tip_distance_enter").value
        )
        self.pinch_other_extension_enter = float(
            self.get_parameter("pinch_other_extension_enter").value
        )
        self.pinch_table_open_aperture_mm = float(
            self.get_parameter("pinch_table_open_aperture_mm").value
        )
        self.pinch_other_fingers_max_rad = float(
            self.get_parameter("pinch_other_fingers_max_rad").value
        )
        self.pinch_joint_offsets_rad = np.asarray(
            self.get_parameter("pinch_table_joint_offsets_rad").value, dtype=float
        )
        if not (
            0.0 < self.pinch_tip_distance_enter
            and 0.0 <= self.pinch_other_extension_enter <= 1.0
            and self.pinch_table_open_aperture_mm >= 0.0
            and 0.0 <= self.pinch_other_fingers_max_rad <= UPPER[6]
            and self.pinch_joint_offsets_rad.shape == (6,)
            and np.isfinite(self.pinch_joint_offsets_rad).all()
        ):
            raise ValueError("Invalid pinch-table parameters")
        self.pinch_table = load_pinch_table()
        if not (
            self.pinch_table[0, 0] <= 0.0 <= self.pinch_table[-1, 0]
            and self.pinch_table_open_aperture_mm <= self.pinch_table[-1, 0]
        ):
            raise ValueError("pinch_table_open_aperture_mm is outside xhand_pinch_table.csv")
        self.pinch_active = False
        self.pinch_rearm_required = False
        self.pinch_release_requested = threading.Event()
        self.keyboard_stop = threading.Event()
        self.keyboard_thread = None
        self.keyboard_fd = None
        self.keyboard_original_settings = None
        self.start_keyboard_listener()

        self.calibration_file = Path(self.get_parameter("calibration_file").value)
        self.calibrator = None
        calibrate_s = float(self.get_parameter("calibrate_s").value)
        logger = self.get_logger()
        if calibrate_s > 0:
            self.calibrator = HandCalibrator(calibrate_s, logger.info, logger.warning, logger.error)
        elif self.calibration_file.is_file():
            self.apply_calibration(HandCalibration.load(self.calibration_file))
            logger.info(f"Loaded calibration {self.calibration_file}")
        else:
            logger.warning(
                f"No hand calibration at {self.calibration_file}: an open hand may curl the distal phalanges and "
                "the thumb rotation is optimized. Run once with -p calibrate_s:=3.0."
            )

        input_topic = self.get_parameter("input_topic").value
        output_topic = self.get_parameter("output_topic").value
        self.pub = self.create_publisher(Float64MultiArray, output_topic, 10)
        self.pinch_active_pub = self.create_publisher(Bool, "/xhand/wilor_pinch_active", 10)
        self.pinch_aperture_pub = self.create_publisher(Float64, "/xhand/wilor_pinch_aperture_mm", 10)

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
        self.get_logger().info(
            "CSV pinch gate: thumb/index <= "
            f"{self.pinch_tip_distance_enter:.2f} palm lengths and other fingers >= "
            f"{self.pinch_other_extension_enter:.2f} extended; press 'a' to release."
        )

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

        if self.calibrator is not None:
            calibration = self.calibrator.feed(values.reshape(21, 3), now)
            if calibration is not None:
                calibration.save(self.calibration_file, self.calibrator.num_frames)
                self.calibrator = None
                self.apply_calibration(calibration)
                self.get_logger().info(f"Calibration saved to {self.calibration_file}. Retargeting started.")
            return

        points = values.reshape(21, 3)
        try:
            qpos = self.retargeter.retarget(points)
            tip_distance, other_extension = pinch_geometry(points)
        except (ValueError, np.linalg.LinAlgError) as error:
            self.get_logger().warning(
                f"Retargeting failed: {error}", throttle_duration_sec=1.0
            )
            return
        qpos = np.clip(qpos, LOWER, UPPER)
        self.update_table_pinch(tip_distance, other_extension)
        if self.pinch_active:
            aperture_mm = self.table_pinch_aperture(tip_distance)
            qpos = table_pinch_target(
                qpos,
                aperture_mm,
                self.pinch_table,
                self.pinch_joint_offsets_rad,
                self.pinch_other_fingers_max_rad,
            )
        else:
            aperture_mm = float("nan")
        self.pinch_active_pub.publish(Bool(data=self.pinch_active))
        self.pinch_aperture_pub.publish(Float64(data=aperture_mm))
        self.pub.publish(Float64MultiArray(data=qpos.tolist()))

        self.num_frames += 1
        if self.num_frames % 30 == 0:
            self.get_logger().info(
                "q = " + np.array2string(qpos, precision=2, suppress_small=True)
            )

    def update_table_pinch(self, tip_distance: float, other_extension: float) -> None:
        """Engage from geometry; only an explicit keyboard request releases it."""
        if not self.pinch_table_enabled:
            self.pinch_active = False
            return
        if self.pinch_release_requested.is_set():
            self.pinch_release_requested.clear()
            if self.pinch_active:
                self.pinch_active = False
                self.pinch_rearm_required = True
                self.get_logger().info("CSV pinch released by keyboard.")
            return
        if self.pinch_active:
            return
        active = (
            tip_distance <= self.pinch_tip_distance_enter
            and other_extension >= self.pinch_other_extension_enter
        )
        # After a manual release the fingers must leave the detection region
        # once before the same held pose can engage again.
        if self.pinch_rearm_required:
            if not active:
                self.pinch_rearm_required = False
            return
        if active:
            self.get_logger().info(
                "CSV pinch engaged: tip distance "
                f"{tip_distance:.2f}, other extension {other_extension:.2f}."
            )
        self.pinch_active = active

    def table_pinch_aperture(self, tip_distance: float) -> float:
        """Two-state pinch table: contact for near tips, 25 mm-style open otherwise."""
        if tip_distance <= self.pinch_tip_distance_enter:
            return 0.0
        return self.pinch_table_open_aperture_mm

    def start_keyboard_listener(self) -> None:
        if not sys.stdin.isatty():
            self.get_logger().warning(
                "stdin is not a TTY; CSV pinch can only be released by restarting the node."
            )
            return
        self.keyboard_fd = sys.stdin.fileno()
        self.keyboard_original_settings = termios.tcgetattr(self.keyboard_fd)
        tty.setcbreak(self.keyboard_fd)
        atexit.register(self.restore_keyboard_terminal)
        self.keyboard_thread = threading.Thread(
            target=self.keyboard_listener_loop, daemon=True
        )
        self.keyboard_thread.start()
        self.get_logger().info("Press 'a' to release an engaged CSV pinch.")

    def keyboard_listener_loop(self) -> None:
        try:
            while not self.keyboard_stop.is_set():
                ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                if ready and sys.stdin.read(1) == "a":
                    self.pinch_release_requested.set()
        except Exception as error:
            self.get_logger().warning(f"Keyboard listener stopped: {error}")

    def restore_keyboard_terminal(self) -> None:
        if self.keyboard_fd is None or self.keyboard_original_settings is None:
            return
        try:
            termios.tcsetattr(
                self.keyboard_fd, termios.TCSADRAIN, self.keyboard_original_settings
            )
        except Exception as error:
            self.get_logger().warning(f"Failed to restore terminal settings: {error}")
        finally:
            self.keyboard_fd = None
            self.keyboard_original_settings = None

    def apply_calibration(self, calibration: HandCalibration):
        self.retargeter.set_open_hand_calibration(calibration.open_hand)
        self.retargeter.set_thumb_rotation_range(calibration.thumb_rotation_range)
        self.retargeter.reset()
        self.get_logger().info(f"Hand calibration: {calibration.summary()}")

    def destroy_node(self):
        self.keyboard_stop.set()
        if self.keyboard_thread is not None and self.keyboard_thread.is_alive():
            self.keyboard_thread.join(timeout=0.5)
        self.restore_keyboard_terminal()
        return super().destroy_node()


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
