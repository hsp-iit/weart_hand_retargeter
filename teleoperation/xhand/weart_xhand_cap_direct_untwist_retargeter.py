#!/usr/bin/env python3
"""WEART -> XHand: presa diretta e colpi automatici di svitamento del tappo.

Variante di weart_xhand_cap_direct_twist_retargeter.py con gli estremi di
adduzione invertiti. Durante l'avvicinamento pollice e indice sono a +10 e
-10 gradi. Al contatto congela la closure, porta pollice/indice a 100/+10
gradi, apre appena, torna a +10/-10 gradi, richiude e ripete.
"""

from __future__ import annotations

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import Float64, String

from weart_xhand_cap_direct_twist_retargeter import (
    CapTwistCycle,
    DirectCapTwistConfig,
    TipDistanceModel,
)
from weart_xhand_direct_retargeter import LOWER, UPPER, WeartXHandDirectRetargetingNode


class WeartXHandCapDirectUntwistNode(WeartXHandDirectRetargetingNode):
    def __init__(self):
        super().__init__(
            default_enable_hardware=True,
            node_name="weart_xhand_cap_direct_untwist_retargeter",
        )
        self.declare_parameter("urdf_path", "")
        # I nomi dei parametri sono condivisi con il twist. Qui "inner" e'
        # l'estremo di partenza del ciclo, non la posizione anatomica.
        defaults = DirectCapTwistConfig(
            thumb_inner_rad=float(np.deg2rad(30.0)),
            index_outer_rad=float(LOWER[3]),
            thumb_twist_rad=float(np.deg2rad(100.0)),
            index_twist_rad=0.160,
        )
        for name, value in vars(defaults).items():
            self.declare_parameter(name, value)
        self.config = DirectCapTwistConfig(
            **{name: float(self.get_parameter(name).value) for name in vars(defaults)}
        )
        self.distance_model = TipDistanceModel(str(self.get_parameter("urdf_path").value))
        self.cycle = CapTwistCycle(self.config)
        self.phase_pub = self.create_publisher(String, "/xhand/cap_direct_untwist_phase", 10)
        self.distance_pub = self.create_publisher(Float64, "/xhand/cap_tip_distance_mm", 10)
        self.last_phase = self.cycle.phase
        self.get_logger().info(
            "Direct cap untwist: contact at tip distance <= "
            f"{self.config.cap_diameter_mm:.1f} mm; stroke "
            f"thumb {np.degrees(self.config.thumb_inner_rad):.0f}->"
            f"{np.degrees(self.config.thumb_twist_rad):.0f} deg, index "
            f"{np.degrees(self.config.index_outer_rad):.0f}->"
            f"{np.degrees(self.config.index_twist_rad):.0f} deg."
        )

    def target_from_samples(self) -> np.ndarray:
        direct = super().target_from_samples()
        # Distanza valutata sulla posa di ricerca, indipendente dalla
        # adduzione WEART fornita dal retargeter diretto.
        approach = direct.copy()
        approach[0], approach[3] = self.config.thumb_inner_rad, self.config.index_outer_rad
        distance_mm = self.distance_model.distance_mm(approach)
        target = self.cycle.target(
            direct, distance_mm, self.samples["thumb"].closure,
            self.samples["index"].closure, self.now_s(),
        )
        distance = Float64()
        distance.data = distance_mm
        self.distance_pub.publish(distance)
        phase = String()
        phase.data = self.cycle.phase
        self.phase_pub.publish(phase)
        if self.cycle.phase != self.last_phase:
            self.get_logger().info(
                f"Direct cap untwist phase: {self.cycle.phase}; tip distance {distance_mm:.1f} mm"
            )
            self.last_phase = self.cycle.phase
        return target


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WeartXHandCapDirectUntwistNode()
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
