#!/usr/bin/env python3
"""WEART-driven cap loosening with ready, untwist and release states.

For direct hardware control use ``--ros-args -p lerobot_control_mode:=false``.
Override ``urdf_path`` if the XHand URDF is outside the default LeRobot path.
Run only one XHand retargeter at a time.
"""

from __future__ import annotations

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException

from weart_xhand_cap_direct_twist_retargeter import DirectCapTwistConfig
from weart_xhand_cap_state_retargeter import CapStateConfig, WeartXHandCapStateNode
from weart_xhand_direct_retargeter import LOWER


class WeartXHandCapStateUntwistNode(WeartXHandCapStateNode):
    def __init__(self):
        # Same endpoint values as weart_xhand_cap_direct_untwist_retargeter.py.
        original = DirectCapTwistConfig(
            thumb_inner_rad=float(np.deg2rad(30.0)),
            index_outer_rad=float(LOWER[3]),
            thumb_twist_rad=float(np.deg2rad(100.0)),
            index_twist_rad=0.160,
        )
        super().__init__(
            direction="untwist",
            defaults=CapStateConfig(
                direction="untwist",
                cap_diameter_mm=original.cap_diameter_mm,
                thumb_add_min=min(original.thumb_inner_rad, original.thumb_twist_rad),
                thumb_add_max=max(original.thumb_inner_rad, original.thumb_twist_rad),
                index_add_min=min(original.index_outer_rad, original.index_twist_rad),
                index_add_max=max(original.index_outer_rad, original.index_twist_rad),
                weart_thumb_add_end=0.2,
            ),
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WeartXHandCapStateUntwistNode()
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
