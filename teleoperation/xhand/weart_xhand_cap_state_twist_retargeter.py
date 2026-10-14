#!/usr/bin/env python3
"""WEART-driven cap tightening with ready, twist and release states.

For direct hardware control use ``--ros-args -p lerobot_control_mode:=false``.
Override ``urdf_path`` if the XHand URDF is outside the default LeRobot path.
Run only one XHand retargeter at a time.
"""

from __future__ import annotations

import rclpy
from rclpy.executors import ExternalShutdownException

from weart_xhand_cap_direct_twist_retargeter import DirectCapTwistConfig
from weart_xhand_cap_state_retargeter import CapStateConfig, WeartXHandCapStateNode


class WeartXHandCapStateTwistNode(WeartXHandCapStateNode):
    def __init__(self):
        original = DirectCapTwistConfig()
        super().__init__(
            direction="twist",
            defaults=CapStateConfig(
                direction="twist",
                cap_diameter_mm=original.cap_diameter_mm,
                thumb_add_min=min(original.thumb_inner_rad, original.thumb_twist_rad),
                thumb_add_max=max(original.thumb_inner_rad, original.thumb_twist_rad),
                index_add_min=min(original.index_outer_rad, original.index_twist_rad),
                index_add_max=max(original.index_outer_rad, original.index_twist_rad),
                weart_thumb_add_end=0.8,
            ),
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WeartXHandCapStateTwistNode()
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
