#!/usr/bin/env python3
"""Capture and compare WiLoR open/closed/pinch hand poses from a ROS topic.

Capture a still pose for a few seconds, then compare the resulting JSON files.
The script uses medians rather than single frames to reduce WiLoR jitter.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from wilor_xhand_retargeter import retarget_keypoints


JOINT_LABELS = (
    "wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)


def unit(vector: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(vector))
    if length < 1e-8:
        raise ValueError("zero-length bone")
    return vector / length


def bend(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(np.dot(unit(b - a), unit(c - b)), -1.0, 1.0))))


def features(points: np.ndarray) -> dict[str, float]:
    """Angles in degrees, distances in model units and normalized palm widths."""
    palm_width = float(np.linalg.norm(points[5] - points[17]))
    if palm_width < 1e-8:
        raise ValueError("invalid palm width")
    out: dict[str, float] = {
        "palm_width": palm_width,
        "thumb_index_tip_distance": float(np.linalg.norm(points[4] - points[8])),
        "thumb_index_tip_distance_over_palm": float(np.linalg.norm(points[4] - points[8]) / palm_width),
    }
    for finger, base in (("thumb", 1), ("index", 5), ("middle", 9), ("ring", 13), ("pinky", 17)):
        # MANO publishes wrist then MCP, not the metacarpal joint before MCP.
        # This is useful as a pose proxy but is *not* a true anatomical MCP
        # flexion: a naturally spread open hand can have a large value.
        out[f"{finger}_mcp_pose_proxy_deg"] = bend(points[0], points[base], points[base + 1])
        out[f"{finger}_distal_flex_deg"] = (
            bend(points[base], points[base + 1], points[base + 2])
            + bend(points[base + 1], points[base + 2], points[base + 3])
        )
    return out


def capture(args: argparse.Namespace) -> None:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float64MultiArray

    rclpy.init()
    samples: list[np.ndarray] = []

    class Collector(Node):
        def __init__(self):
            super().__init__("wilor_gesture_check")
            self.create_subscription(Float64MultiArray, args.topic, self.callback, 20)

        def callback(self, message: Float64MultiArray) -> None:
            raw = np.asarray(message.data, dtype=float)
            if raw.size == 63 and np.isfinite(raw).all():
                samples.append(raw.reshape(21, 3))

    node = Collector()
    deadline = time.monotonic() + args.duration
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()

    if not samples:
        raise SystemExit(f"No valid 63-value messages received on {args.topic}.")
    points = np.median(np.stack(samples), axis=0)
    try:
        summary = features(points)
        xhand_target = retarget_keypoints(points)
    except ValueError as error:
        raise SystemExit(f"Invalid captured hand geometry: {error}") from error
    result = {
        "label": args.label,
        "topic": args.topic,
        "samples": len(samples),
        "joint_order": JOINT_LABELS,
        "median_keypoints_3d": points.tolist(),
        "features": summary,
        "median_xhand_target_rad": xhand_target.tolist(),
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {len(samples)} samples to {args.output}")
    print(json.dumps(summary, indent=2))
    print("XHand target [rad]:", np.array2string(xhand_target, precision=3))


def compare(args: argparse.Namespace) -> None:
    recordings = [json.loads(Path(path).read_text()) for path in args.files]
    names = [recording.get("label", Path(path).stem) for recording, path in zip(recordings, args.files)]
    fields = (
        "thumb_index_tip_distance_over_palm", "thumb_distal_flex_deg",
        "index_distal_flex_deg", "middle_distal_flex_deg", "ring_distal_flex_deg",
        "pinky_distal_flex_deg",
    )
    print("metric".ljust(42) + "".join(name.rjust(14) for name in names))
    for field in fields:
        print(field.ljust(42) + "".join(f"{recording['features'][field]:14.3f}" for recording in recordings))
    print("\nExpected: open = low distal flexions; closed = high distal flexions; "
          "pinch = low thumb/index distance ratio.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cap = commands.add_parser("capture", help="record one held gesture")
    cap.add_argument("--label", required=True, choices=("open", "closed", "pinch"))
    cap.add_argument("--output", required=True)
    cap.add_argument("--topic", default="/wilor/right_hand/keypoints_3d")
    cap.add_argument("--duration", type=float, default=3.0)
    cap.set_defaults(function=capture)
    comp = commands.add_parser("compare", help="print comparable metrics for saved captures")
    comp.add_argument("files", nargs="+", help="JSON files created by capture")
    comp.set_defaults(function=compare)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
