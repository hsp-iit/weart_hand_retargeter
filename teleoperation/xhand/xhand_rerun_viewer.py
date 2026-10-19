#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Overlay commanded and measured XHand poses in Rerun.

This is deliberately only a ROS subscriber: the direct retargeter remains the
sole EtherCAT owner.  Its default topics are the post-filter command actually
sent to the hand and the measured joint feedback respectively.
"""

from __future__ import annotations

import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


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
DEFAULT_URDF = Path(__file__).with_name("xhand_right") / "xhand_right.urdf"
WORLD_FRAME = "tf#/xhand_overlay/world"
COLORS = {"target": [255, 100, 45, 125], "actual": [45, 185, 255, 180]}


@dataclass
class PreparedUrdf:
    path: Path
    temporary_directory: Any | None = None

    def close(self) -> None:
        if self.temporary_directory is not None:
            self.temporary_directory.cleanup()
            self.temporary_directory = None


def prepare_urdf(urdf_path: Path) -> PreparedUrdf:
    """Make mesh paths absolute, as required by Rerun's URDF loader."""
    tree = ET.parse(urdf_path)
    missing = []
    for mesh in tree.getroot().findall(".//mesh"):
        source = Path(str(mesh.get("filename", "")))
        resolved = source if source.is_absolute() else urdf_path.parent / source
        if not resolved.is_file():
            missing.append(str(source))
        else:
            mesh.set("filename", str(resolved.resolve()))
    if missing:
        raise FileNotFoundError("XHand URDF mesh files not found: " + ", ".join(missing))

    temporary_directory = tempfile.TemporaryDirectory(prefix="xhand-rerun-urdf-")
    path = Path(temporary_directory.name) / "xhand_visual.urdf"
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return PreparedUrdf(path=path, temporary_directory=temporary_directory)


class XHandRerun:
    def __init__(self, urdf_path: Path, spawn_viewer: bool) -> None:
        import rerun as rr
        import rerun.blueprint as rrb
        from rerun.urdf import UrdfTree

        self.rr = rr
        self.prepared_urdf = prepare_urdf(urdf_path)
        rr.init("xhand_target_actual", spawn=spawn_viewer)
        self.recording = rr.get_global_data_recording()
        self.start_time = time.perf_counter()
        self.trees = {
            kind: UrdfTree.from_file_path(
                self.prepared_urdf.path,
                entity_path_prefix=f"xhand_{kind}",
                frame_prefix=f"tf#/xhand_{kind}/",
            )
            for kind in ("target", "actual")
        }

        rr.set_time("stable_time", duration=0.0, recording=self.recording)
        for kind, tree in self.trees.items():
            tree.log_urdf_to_recording(recording=self.recording)
            self._tint(tree, COLORS[kind])
            root = tree.root_link().name
            rr.log(
                f"/xhand_{kind}/{root}",
                rr.Transform3D(
                    translation=[0.0, 0.0, 0.0], parent_frame=WORLD_FRAME,
                    child_frame=f"tf#/xhand_{kind}/{root}",
                ),
                rr.ViewCoordinates.UBR, static=True, recording=self.recording,
            )
        rr.log("/xhand_overlay", rr.CoordinateFrame(WORLD_FRAME), rr.ViewCoordinates.UBR,
               static=True, recording=self.recording)
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Vertical(
                    rrb.Spatial3DView(
                        name="XHAND: TARGET (orange) / ACTUAL (blue)", origin="/",
                        contents=["/xhand_target/**", "/xhand_actual/**", "/xhand_overlay/**"],
                        spatial_information=rrb.SpatialInformation(
                            target_frame=WORLD_FRAME, show_axes=True, show_bounding_box=True,
                        ),
                    ),
                    rrb.TimeSeriesView(
                        name="TRACKING ERROR: actual - target [rad]", origin="/comparison/error",
                        contents=["/comparison/error/**"],
                    ),
                    row_shares=[3.0, 1.0],
                ), collapse_panels=True,
            ), recording=self.recording,
        )

    def _tint(self, tree: Any, rgba: list[int]) -> None:
        links = {tree.root_link().name}
        for joint in tree.joints():
            links.update((joint.parent_link, joint.child_link))
        for link in links:
            for path in tree.get_visual_geometry_paths(link):
                self.rr.log(path, self.rr.Asset3D.from_fields(albedo_factor=rgba),
                            static=True, recording=self.recording)

    def _set_time(self) -> None:
        self.rr.set_time("stable_time", duration=time.perf_counter() - self.start_time,
                         recording=self.recording)

    def log_pose(self, kind: str, q: np.ndarray) -> None:
        self._set_time()
        values = dict(zip(JOINT_NAMES, np.asarray(q, dtype=float), strict=True))
        for joint in self.trees[kind].joints():
            value = values.get(joint.name)
            if value is not None:
                self.rr.log(f"/xhand_{kind}/transforms", joint.compute_transform(float(value)),
                            recording=self.recording)

    def log_error(self, error: np.ndarray) -> None:
        self._set_time()
        for name, value in zip(JOINT_NAMES, error, strict=True):
            self.rr.log(f"/comparison/error/{name}", self.rr.Scalars([float(value)]),
                        recording=self.recording)

    def close(self) -> None:
        self.recording.flush(timeout_sec=2.0)
        self.prepared_urdf.close()


class XHandRerunViewerNode(Node):
    def __init__(self) -> None:
        super().__init__("xhand_rerun_viewer")
        self.declare_parameter("urdf_path", str(DEFAULT_URDF))
        self.declare_parameter("target_topic", "/xhand/target_joint_positions")
        self.declare_parameter("actual_topic", "/xhand/joint_positions")
        self.declare_parameter("spawn_viewer", True)
        urdf_path = Path(str(self.get_parameter("urdf_path").value)).expanduser().resolve()
        self.viewer = XHandRerun(urdf_path, bool(self.get_parameter("spawn_viewer").value))
        self.target_q = np.zeros(12)
        self.actual_q = np.zeros(12)
        self.have_actual = False
        target_topic = str(self.get_parameter("target_topic").value)
        actual_topic = str(self.get_parameter("actual_topic").value)
        self.create_subscription(Float64MultiArray, target_topic, self.on_target, 20)
        self.create_subscription(Float64MultiArray, actual_topic, self.on_actual, 20)
        self.get_logger().info(f"Rerun target: {target_topic}; actual: {actual_topic}")

    def _q(self, values: Any, source: str) -> np.ndarray:
        q = np.asarray(values, dtype=float).reshape(-1)
        if q.size != 12 or not np.all(np.isfinite(q)):
            raise ValueError(f"{source}: expected 12 finite joint values, got {q.size}")
        return q

    def on_target(self, msg: Float64MultiArray) -> None:
        try:
            self.target_q = self._q(msg.data, "target")
            self.viewer.log_pose("target", self.target_q)
            if self.have_actual:
                self.viewer.log_error(self.actual_q - self.target_q)
        except ValueError as exc:
            self.get_logger().warning(str(exc), throttle_duration_sec=1.0)

    def on_actual(self, msg: Float64MultiArray) -> None:
        try:
            self.actual_q = self._q(msg.data, "actual")
            self.have_actual = True
            self.viewer.log_pose("actual", self.actual_q)
            self.viewer.log_error(self.actual_q - self.target_q)
        except ValueError as exc:
            self.get_logger().warning(str(exc), throttle_duration_sec=1.0)

    def destroy_node(self):
        try:
            self.viewer.close()
        finally:
            return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = XHandRerunViewerNode()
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
