#!/usr/bin/env python3
"""WEART -> XHand profile for a calibrated thumb/index precision pinch.

WEART supplies thumb and index closure and thumb adduction on typed finger
state topics, but no measured index lateral angle. The index lateral target
here is a calibrated pinch pose, blended in only while both fingers close.
The base XHand node owns the typed subscriptions and loads their ROS libraries
for the capability-enabled Python used by EtherCAT. Run one retargeter at a time.
"""

from __future__ import annotations

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException

from weart_xhand_direct_retargeter import (
    LOWER,
    UPPER,
    WeartXHandDirectRetargetingNode,
)


def smoothstep(value: float, start: float, end: float) -> float:
    if not 0.0 <= start < end <= 1.0:
        raise ValueError("pinch_start and pinch_full must satisfy 0 <= start < full <= 1")
    t = float(np.clip((value - start) / (end - start), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def precision_pinch_target(
    direct_target: np.ndarray,
    thumb_closure: float,
    index_closure: float,
    *,
    pinch_start: float,
    pinch_full: float,
    index_neutral_rad: float,
    index_pinch_rad: float,
) -> np.ndarray:
    """Add a calibrated index lateral pose to the ordinary 12-joint target.

    The weaker of the two closures controls activation: one moving finger alone
    cannot trigger the pinch pose. This is a synergy, not index angle sensing.
    """
    q = np.asarray(direct_target, dtype=float).copy()
    if q.shape != (12,) or not np.all(np.isfinite(q)):
        raise ValueError("direct_target must contain 12 finite joint values")
    if not np.isfinite([thumb_closure, index_closure]).all():
        raise ValueError("WEART closures must be finite")
    if not np.isfinite([index_neutral_rad, index_pinch_rad]).all():
        raise ValueError("index calibration angles must be finite")
    activation = smoothstep(
        min(float(np.clip(thumb_closure, 0.0, 1.0)),
            float(np.clip(index_closure, 0.0, 1.0))),
        pinch_start,
        pinch_full,
    )
    q[3] = index_neutral_rad + activation * (index_pinch_rad - index_neutral_rad)
    # print(q[3])
    print(f"Pinch activation: {activation:.3f}, index lateral: {q[3]:.3f} rad")
    return np.clip(q, LOWER, UPPER)


class WeartXHandPrecisionPinchNode(WeartXHandDirectRetargetingNode):
    def __init__(self):
        # The pinch angle has to be calibrated for the real hand. Start without
        # commanding motors even though the direct retargeter defaults to on.
        super().__init__(
            default_enable_hardware=True,
            node_name="weart_xhand_precision_pinch_retargeter",
        )
        self.declare_parameter("pinch_start", 0.20)
        self.declare_parameter("pinch_full", 0.60)
        self.declare_parameter("index_neutral_rad", 0.0)
        self.declare_parameter("index_pinch_rad", 0.17)
        self.pinch_start = float(self.get_parameter("pinch_start").value)
        self.pinch_full = float(self.get_parameter("pinch_full").value)
        self.index_neutral_rad = float(self.get_parameter("index_neutral_rad").value)
        self.index_pinch_rad = float(self.get_parameter("index_pinch_rad").value)
        if not 0.0 <= self.pinch_start < self.pinch_full <= 1.0:
            raise ValueError("pinch_start and pinch_full must satisfy 0 <= start < full <= 1")
        if not np.isfinite([self.index_neutral_rad, self.index_pinch_rad]).all():
            raise ValueError("index calibration angles must be finite")
        if not (LOWER[3] <= self.index_neutral_rad <= UPPER[3]
                and LOWER[3] <= self.index_pinch_rad <= UPPER[3]):
            raise ValueError(f"index angles must be in [{LOWER[3]}, {UPPER[3]}] rad")
        self.get_logger().info(
            "Precision pinch profile: index lateral joint "
            f"{self.index_neutral_rad:.3f} -> {self.index_pinch_rad:.3f} rad "
            f"over closure {self.pinch_start:.2f} -> {self.pinch_full:.2f}."
        )

    def target_from_samples(self) -> np.ndarray:
        q = super().target_from_samples()
        thumb = self.samples["thumb"]
        index = self.samples["index"]
        return precision_pinch_target(
            q,
            thumb.closure,
            index.closure,
            pinch_start=self.pinch_start,
            pinch_full=self.pinch_full,
            index_neutral_rad=self.index_neutral_rad,
            index_pinch_rad=self.index_pinch_rad,
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WeartXHandPrecisionPinchNode()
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
