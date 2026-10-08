#!/usr/bin/env python3
"""Variante dello screw retargeter con i parametri scelti per questa XHand.

La macchina a stati e' in weart_xhand_screw_retargeter.py. Questo file usa
una soglia di closure del pollice piu' bassa (0.20); le altre impostazioni,
inclusa la mappatura dell'indice da -10 a +10 gradi da monitor in poi,
sono condivise.
Eredita anche il caricamento delle librerie ROS necessario al Python EtherCAT.
I parametri si possono modificare con
--ros-args -p nome:=valore.
"""

from __future__ import annotations

from dataclasses import dataclass

import rclpy
from rclpy.executors import ExternalShutdownException

from weart_xhand_screw_retargeter import (
    ScrewConfig as BaseScrewConfig,
    ScrewStrokeSynergy,
    WeartXHandScrewNode as BaseScrewNode,
)


@dataclass(frozen=True)
class ScrewConfig(BaseScrewConfig):
    """Valori di questa variante; le altre soglie sono nel modulo base."""

    grasp_on_thumb_closure: float = 0.20


class WeartXHandScrewNode(BaseScrewNode):
    def __init__(self):
        super().__init__(defaults=ScrewConfig(), node_name="weart_xhand_screw_retargeter")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WeartXHandScrewNode()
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
